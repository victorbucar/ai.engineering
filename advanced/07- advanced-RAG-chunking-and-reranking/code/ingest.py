"""Production-style ingestion pipeline for the advanced RAG lesson.

Stages, in order:

    load (txt/md/html, PDF per page via pypdf)
         -> clean (PDF: per page, repeated headers/footers removed)
         -> structure (headings / paragraphs / tables / code)
         -> dedupe documents (exact + MinHash near-duplicate)
         -> chunk (sentence-aware, sized in the embedding model's tokens, page numbers)
         -> dedupe chunks across documents (one shared copy, many owners)
         -> enrich (contextual header, optional LLM context, metadata, PII, injection flag)
         -> quality checks -> embed (batched, retried, cached)
         -> atomic swap into BM25 + vector indexes (shared stable chunk ids)

Design decisions: docs/adr/0001-pdf-pages-claude-contextualizer-cross-doc-dedup.md

What makes it "production-style" compared with `chunk_text()`:
  * stable ids: chunks are keyed by id, never by list position
  * idempotent + incremental: unchanged documents are skipped by content hash,
    changed documents only re-embed the chunks whose text changed, deleted
    documents are removed from every index (`sync` propagates deletes)
  * a failed document goes to a dead-letter list and never leaves the indexes
    half-updated: everything is computed before the old version is replaced
  * the embedding model name is stored with the index, so swapping models
    forces a re-index instead of mixing incompatible vectors
  * access control and metadata filters are applied before retrieval

Kept in memory on purpose so the lesson stays readable. In a real deployment
the dicts below become a vector DB with an ANN index (pgvector, Qdrant...),
a full-text engine for BM25 (OpenSearch, Postgres FTS) and a job queue.
"""
import hashlib
import json
import logging
import math
import random
import re
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from bm25 import IncrementalBM25
from reciprocal_rank_fusion import reciprocal_rank_fusion
from text_analysis import normalize_unicode, tokenize

log = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Document:
    doc_id: str                 # stable id from the source system (path, URL, CMS id)
    text: str
    title: str = ""
    source_uri: str = ""
    # Copied onto every chunk; used for filtering. Special key:
    # "allowed_groups": list of groups that may read it (missing/empty = public).
    metadata: dict = field(default_factory=dict)
    # Per-page text (PDFs). When set, pages are cleaned separately so repeated
    # headers/footers can be removed and chunks get page numbers.
    pages: list = None


# Chunk-level metadata keys. Everything else in Chunk.metadata comes from the
# owning document and is re-derived from the owner's DocRecord when needed.
CHUNK_METADATA_KEYS = ("pii_redactions", "injection_suspect", "page_start", "page_end")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_hash: str
    position: int               # order inside the document
    text: str                   # what the LLM sees and what gets cited
    embed_text: str             # contextual header + text; what gets indexed
    section: str                # "Title > Section > Subsection"
    char_start: int             # span in the cleaned document text
    char_end: int
    token_count: int            # tokens of embed_text, in the embedding model's tokenizer
    metadata: dict
    context: str = ""           # contextualizer output (contextual retrieval), part of embed_text


@dataclass
class DocRecord:
    doc_id: str
    doc_hash: str
    title: str
    source_uri: str
    metadata: dict
    chunk_ids: list
    embedding_model: str
    minhash: list
    version: int
    ingested_at: str


@dataclass
class ChunkingConfig:
    max_tokens: int = 200       # must fit the embedding model's limit (header included)
    min_tokens: int = 30        # smaller trailing chunks are merged into the previous one
    overlap_sentences: int = 1  # sentences repeated at the start of the next chunk


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------

class _HTMLTextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "aside", "form"}
    BLOCK = {"p", "div", "section", "article", "ul", "ol", "table", "pre", "blockquote", "tr", "br"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")  # headings become markdown
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag in self.BLOCK:
            self.parts.append("\n\n" if tag != "tr" else "\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK or re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" if tag != "tr" else "\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html_str):
    """Returns (title, text). Drops script/style/nav/footer boilerplate."""
    parser = _HTMLTextExtractor()
    parser.feed(html_str)
    return parser.title.strip(), "".join(parser.parts)


def load_file(path, metadata=None):
    path = Path(path)
    suffix = path.suffix.lower()
    title, pages = "", None
    if suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
    elif suffix in (".html", ".htm"):
        title, text = html_to_text(path.read_text(encoding="utf-8", errors="replace"))
    elif suffix == ".pdf":
        title, pages = load_pdf_pages(path)
        text = "\n\n".join(pages)
    else:
        raise ValueError(f"unsupported file type: {suffix}")
    meta = {"doc_type": suffix.lstrip("."),
            "source_mtime": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    meta.update(metadata or {})
    return Document(doc_id=path.resolve().as_posix(), text=text, title=title or path.stem,
                    source_uri=path.resolve().as_uri(), metadata=meta, pages=pages)


def load_pdf_pages(path):
    """Returns (title, [page_text, ...]) using pypdf's text layer.

    Scanned pages have no text layer and come back empty: the pipeline reports
    them, and a document with no text at all fails as "needs OCR".
    """
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("PDF support needs `pip install pypdf`") from e
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("encrypted PDF: a password is required")
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).strip()
    return title, [page.extract_text() or "" for page in reader.pages]


def load_directory(root, suffixes=(".txt", ".md", ".html", ".htm", ".pdf")):
    """Returns (documents, errors); one unreadable file doesn't stop the batch."""
    docs, errors = [], []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            try:
                docs.append(load_file(path))
            except Exception as e:  # noqa: BLE001 - recorded, not swallowed
                errors.append((str(path), repr(e)))
    return docs, errors


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f­​‌‍﻿]")


def clean_text(text):
    text = normalize_unicode(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join words hyphenated at line ends
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_pages(pages, edge_lines=2, min_share=0.5, min_pages=3):
    """Clean PDF pages one by one and drop repeated headers/footers.

    A line counts as a header/footer when it sits among the first or last
    `edge_lines` lines of at least `min_share` of the pages that have text
    (and at least `min_pages` such pages). Digits are normalized so
    "Page 3 of 9" matches "Page 4 of 9".

    Returns (text, page_starts, empty_pages, removed_lines): page_starts[i] is
    the offset in `text` where page i+1 begins; empty_pages are 1-based.
    """
    cleaned = [clean_text(page) for page in pages]

    def norm(line):
        return re.sub(r"\d+", "#", line.lower()).strip()

    def edge_indices(lines):
        idx = [i for i, line in enumerate(lines) if line.strip()]
        return set(idx[:edge_lines] + idx[-edge_lines:])

    split = [page.split("\n") for page in cleaned]
    text_pages = [lines for lines, page in zip(split, cleaned) if page]
    counts = Counter()
    for lines in text_pages:
        counts.update({norm(lines[i]) for i in edge_indices(lines)})
    repeated = set()
    if len(text_pages) >= min_pages:
        threshold = max(2, math.ceil(min_share * len(text_pages)))
        repeated = {line for line, n in counts.items() if line and n >= threshold}

    removed, final_pages = set(), []
    for lines in split:
        edges = edge_indices(lines)
        kept = []
        for i, line in enumerate(lines):
            if i in edges and norm(line) in repeated:
                removed.add(line)
            else:
                kept.append(line)
        final_pages.append(re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip())

    page_starts, offset = [], 0
    for page in final_pages:
        page_starts.append(offset)
        offset += len(page) + 2          # the "\n\n" join below
    empty_pages = [i + 1 for i, page in enumerate(final_pages) if not tokenize(page)]
    return "\n\n".join(final_pages), page_starts, empty_pages, sorted(removed)


def content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dedup_key(text):
    """Normalized chunk text used to find duplicate chunks (within and across documents)."""
    return " ".join(tokenize(text))


def build_embed_text(header, context, text):
    return f"{header}\n{context}\n{text}" if context else f"{header}\n{text}"


# ---------------------------------------------------------------------------
# 3. Structure: headings, paragraphs, lists, tables, code
# ---------------------------------------------------------------------------

@dataclass
class _Block:
    kind: str       # heading | paragraph | list | table | code
    text: str
    start: int
    end: int
    level: int = 0


def parse_blocks(cleaned):
    lines, offset = [], 0
    for line in cleaned.split("\n"):
        lines.append((line, offset))
        offset += len(line) + 1

    blocks, i = [], 0
    while i < len(lines):
        line, start = lines[i]
        if not line:
            i += 1
            continue
        heading = re.match(r"(#{1,6})\s+(.*)", line)
        if heading:
            blocks.append(_Block("heading", heading.group(2).strip(), start, start + len(line),
                                 len(heading.group(1))))
            i += 1
            continue
        if line.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j][0].startswith("```"):
                j += 1
            j = min(j, len(lines) - 1)
            end = lines[j][1] + len(lines[j][0])
            blocks.append(_Block("code", cleaned[start:end], start, end))
            i = j + 1
            continue
        kind = "table" if line.startswith("|") else "list" if re.match(r"([-*+]|\d+[.)])\s", line) else "paragraph"
        j = i
        while j + 1 < len(lines):
            nxt = lines[j + 1][0]
            if not nxt or nxt.startswith("#") or nxt.startswith("```"):
                break
            if kind == "table" and not nxt.startswith("|"):
                break
            if kind != "table" and nxt.startswith("|"):
                break
            j += 1
        end = lines[j][1] + len(lines[j][0])
        blocks.append(_Block(kind, cleaned[start:end], start, end))
        i = j + 1

    # Plain-text docs often start with a short title line and no markdown:
    # promote it to a heading so it becomes the document/section title.
    if blocks and not any(b.kind == "heading" for b in blocks) and blocks[0].kind == "paragraph":
        first_line = blocks[0].text.split("\n", 1)
        if len(first_line) == 2 and len(first_line[0].split()) <= 12:
            b = blocks[0]
            title_end = b.start + len(first_line[0])
            blocks[0:1] = [_Block("heading", first_line[0].rstrip("."), b.start, title_end, 1),
                           _Block("paragraph", first_line[1], title_end + 1, b.end)]
    return blocks


_ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "inc", "ltd", "co", "no", "fig", "approx", "u.s"}
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+")


def split_sentences(text, base_offset=0):
    """Returns [(sentence, start, end)]. Periods inside "99.99%" or "status.acme.com"
    don't split because a sentence end must be followed by whitespace."""
    spans, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        before = text[start:m.start()].split()
        if before and before[-1].lower().rstrip(".") in _ABBREVIATIONS:
            continue
        if m.end() < len(text) and text[m.end()].islower():
            continue
        sentence = text[start:m.end()].rstrip()
        spans.append((sentence, base_offset + start, base_offset + start + len(sentence)))
        start = m.end()
    tail = text[start:].rstrip()
    if tail:
        spans.append((tail, base_offset + start, base_offset + start + len(tail)))
    return spans


# ---------------------------------------------------------------------------
# 4. Chunking
# ---------------------------------------------------------------------------

@dataclass
class _Unit:
    text: str
    start: int
    end: int
    kind: str       # sentence | item | table | code
    block: int      # index of the block it came from (paragraph boundary)


def approx_token_count(text):
    """Fallback when no tokenizer is available; real counts come from the embedder."""
    return math.ceil(len(text.split()) * 1.3)


def _block_units(block, block_idx):
    if block.kind == "paragraph":
        # Lines are soft-wrapped: replacing "\n" with " " keeps offsets 1:1.
        return [_Unit(s, a, b, "sentence", block_idx)
                for s, a, b in split_sentences(block.text.replace("\n", " "), block.start)]
    if block.kind == "list":
        units, offset = [], block.start
        for line in block.text.split("\n"):
            units.append(_Unit(line, offset, offset + len(line), "item", block_idx))
            offset += len(line) + 1
        return units
    return [_Unit(block.text, block.start, block.end, block.kind, block_idx)]


def _split_oversized(unit, budget, count_tokens):
    """A single sentence/table/code block larger than the budget."""
    if unit.kind in ("table", "code"):
        rows = unit.text.split("\n")
        # Tables repeat their header row(s) in every piece so each piece is readable alone.
        header = rows[:2] if unit.kind == "table" and len(rows) > 1 and set(rows[1]) <= set("|-: ") else []
        body = rows[len(header):]
        pieces, current = [], []
        for row in body:
            if current and count_tokens("\n".join(header + current + [row])) > budget:
                pieces.append(current)
                current = []
            current.append(row)
        if current:
            pieces.append(current)
        out = []
        for piece in pieces:
            start = unit.start + unit.text.find(piece[0])
            last = unit.start + unit.text.find(piece[-1])
            out.append(_Unit("\n".join(header + piece), start, last + len(piece[-1]), unit.kind, unit.block))
        return out

    words, out, current, current_tokens = unit.text.split(" "), [], [], 0
    for word in words:
        t = count_tokens(word)
        if current and current_tokens + t > budget:
            out.append(current)
            current, current_tokens = [], 0
        current.append(word)
        current_tokens += t
    if current:
        out.append(current)
    units, cursor = [], 0
    for piece in out:
        text = " ".join(piece)
        idx = unit.text.find(text, cursor)
        cursor = idx + len(text)
        units.append(_Unit(text, unit.start + idx, unit.start + cursor, "sentence", unit.block))
    return units


def _pack(units, budget, cfg, count_tokens):
    """Greedy packing of whole sentences up to the budget, with sentence overlap."""
    groups, current, current_tokens = [], [], 0
    for unit in units:
        t = count_tokens(unit.text)
        if t > budget:
            if current:
                groups.append(current)
                current, current_tokens = [], 0
            groups.extend([piece] for piece in _split_oversized(unit, budget, count_tokens))
            continue
        if current and current_tokens + t > budget:
            groups.append(current)
            overlap = []
            for prev in reversed(current[-cfg.overlap_sentences:] if cfg.overlap_sentences else []):
                if prev.kind != "sentence" or sum(count_tokens(u.text) for u in overlap) + count_tokens(prev.text) + t > budget:
                    break
                overlap.insert(0, prev)
            current = overlap
            current_tokens = sum(count_tokens(u.text) for u in current)
        current.append(unit)
        current_tokens += t
    if current:
        groups.append(current)

    # Merge a tiny trailing chunk into the previous one when it fits.
    if len(groups) >= 2:
        last_tokens = sum(count_tokens(u.text) for u in groups[-1])
        if last_tokens < cfg.min_tokens:
            merged = groups[-2] + [u for u in groups[-1] if u not in groups[-2]]
            if sum(count_tokens(u.text) for u in merged) <= budget:
                groups[-2:] = [merged]
    return groups


def _join_units(units):
    text = units[0].text
    for prev, unit in zip(units, units[1:]):
        same_paragraph = prev.block == unit.block and prev.kind == "sentence" and unit.kind == "sentence"
        text += (" " if same_paragraph else "\n") + unit.text
    return text


def chunk_document(doc, cleaned, doc_hash, count_tokens, cfg):
    """Chunks get a header-only embed_text; the pipeline adds contexts afterwards,
    so cross-document duplicates never cost a contextualizer call."""
    blocks = parse_blocks(cleaned)
    title = doc.title or next((b.text for b in blocks if b.kind == "heading" and b.level == 1), doc.doc_id)

    # Group units by section so a chunk never spans two sections.
    sections, path, units = [], [], []
    for idx, block in enumerate(blocks):
        if block.kind == "heading":
            if units:
                sections.append((list(path), units))
                units = []
            path = [p for p in path if p[0] < block.level] + [(block.level, block.text)]
            continue
        units.extend(_block_units(block, idx))
    if units:
        sections.append((list(path), units))

    chunks = []
    for section_path, section_units in sections:
        names = [name for _, name in section_path if name.lower() != title.lower()]
        header = " > ".join([title] + names)
        budget = cfg.max_tokens - count_tokens(header) - 1
        if budget < cfg.min_tokens:
            raise ValueError(f"section header too long for max_tokens={cfg.max_tokens}: {header!r}")
        for group in _pack(section_units, budget, cfg, count_tokens):
            text = _join_units(group)
            text, pii_count = redact_pii(text)
            embed_text = build_embed_text(header, "", text)
            position = len(chunks)
            chunks.append(Chunk(
                chunk_id=content_hash(f"{doc.doc_id}\x00{position}\x00{text}")[:16],
                doc_id=doc.doc_id,
                doc_hash=doc_hash,
                position=position,
                text=text,
                embed_text=embed_text,
                section=header,
                char_start=group[0].start,
                char_end=group[-1].end,
                token_count=count_tokens(embed_text),
                metadata={**doc.metadata, "title": title, "source_uri": doc.source_uri,
                          "pii_redactions": pii_count,
                          "injection_suspect": looks_like_prompt_injection(text)},
            ))

    # Repeated boilerplate inside one document (e.g. a disclaimer on every page).
    seen, unique = set(), []
    for chunk in chunks:
        key = dedup_key(chunk.text)
        if key and key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


# ---------------------------------------------------------------------------
# 5. Security: PII redaction and prompt-injection flagging
# ---------------------------------------------------------------------------

_PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d{1,3}?[ .-]?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
]


def _luhn_ok(number):
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return total % 10 == 0


def redact_pii(text):
    """Regex redaction is a baseline; production often adds an NER model (e.g. Presidio)."""
    count = 0
    for label, pattern in _PII_PATTERNS:
        def replace(m, label=label):
            nonlocal count
            if label == "CARD" and not _luhn_ok(m.group()):
                return m.group()
            count += 1
            return f"[{label}]"
        text = pattern.sub(replace, text)
    return text, count


_INJECTION_PATTERNS = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?)"
    r"|disregard (all |the )?(previous|prior|above|system) (instructions|prompts?)"
    r"|you are now (a|an|in) |system prompt|<\|im_start\|>|\[/?INST\]",
    re.IGNORECASE,
)


def looks_like_prompt_injection(text):
    """Retrieved text is pasted into the prompt, so ingested content is an attack
    surface. Flagged chunks are excluded from search unless explicitly requested."""
    return bool(_INJECTION_PATTERNS.search(text))


# ---------------------------------------------------------------------------
# 6. Near-duplicate detection (MinHash + LSH)
# ---------------------------------------------------------------------------

_MERSENNE = (1 << 61) - 1


class MinHasher:
    def __init__(self, num_perm=64, shingle_size=5, seed=7):
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(num_perm)]
        self.shingle_size = shingle_size

    def signature(self, text):
        tokens = tokenize(text)
        k = self.shingle_size
        shingles = {" ".join(tokens[i:i + k]) for i in range(max(1, len(tokens) - k + 1))}
        hashes = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in shingles]
        return [min((a * h + b) % _MERSENNE for h in hashes) for a, b in self.params]

    @staticmethod
    def similarity(sig_a, sig_b):
        """Estimated Jaccard similarity of the two documents' shingle sets."""
        return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSHIndex:
    """Banding: two documents become candidates if any band of their signatures
    is identical, so a new document is only compared with a few others."""

    def __init__(self, bands=16, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = defaultdict(set)

    def _keys(self, sig):
        return [(b, tuple(sig[b * self.rows:(b + 1) * self.rows])) for b in range(self.bands)]

    def add(self, key, sig):
        for k in self._keys(sig):
            self.buckets[k].add(key)

    def remove(self, key, sig):
        for k in self._keys(sig):
            self.buckets[k].discard(key)

    def candidates(self, sig):
        return set().union(*(self.buckets.get(k, set()) for k in self._keys(sig)))


# ---------------------------------------------------------------------------
# 7. Embedders
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", query_prefix=""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.max_tokens = self.model.max_seq_length - 2   # minus [CLS] and [SEP]
        self.query_prefix = query_prefix                  # e5/bge models want "query: " etc.

    def count_tokens(self, text):
        return len(self.model.tokenizer(text, add_special_tokens=False)["input_ids"])

    def embed(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


class HashingEmbedder:
    """Stateless feature-hashing embedder: no vocabulary, so (unlike the lesson's
    TF-IDF) adding a document never changes existing vectors. Offline fallback."""

    def __init__(self, dim=1024):
        self.dim, self.name, self.max_tokens, self.query_prefix = dim, f"hashing-{dim}", 512, ""

    def count_tokens(self, text):
        return approx_token_count(text)

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text, remove_stop_words=True):
                h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) else -1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


# ---------------------------------------------------------------------------
# 8. Vector index
# ---------------------------------------------------------------------------

class VectorIndex:
    """Exact cosine search over normalized vectors. Swap for HNSW at scale."""

    def __init__(self):
        self.vectors = {}
        self._ids, self._matrix = [], None

    def __len__(self):
        return len(self.vectors)

    def add(self, key, vector):
        self.vectors[key] = np.asarray(vector, dtype=np.float32)
        self._matrix = None

    def remove(self, key):
        if self.vectors.pop(key, None) is not None:
            self._matrix = None

    def search(self, query_vector, top_k=10, allowed_ids=None):
        if not self.vectors:
            return []
        if self._matrix is None:
            self._ids = list(self.vectors)
            self._matrix = np.stack([self.vectors[k] for k in self._ids])
        scores = self._matrix @ np.asarray(query_vector, dtype=np.float32)
        order = np.argsort(-scores)
        results = []
        for i in order:
            key = self._ids[i]
            if allowed_ids is None or key in allowed_ids:
                results.append((key, float(scores[i])))
                if len(results) == top_k:
                    break
        return results


# ---------------------------------------------------------------------------
# 9. The pipeline
# ---------------------------------------------------------------------------

@dataclass
class IngestReport:
    added: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    unchanged: list = field(default_factory=list)
    deleted: list = field(default_factory=list)
    skipped: list = field(default_factory=list)      # (doc_id, reason)
    failed: list = field(default_factory=list)       # dead letter: (doc_id, error)
    warnings: list = field(default_factory=list)     # (chunk_id or doc_id, message)
    chunks_written: int = 0
    chunks_shared: int = 0                           # duplicates of a chunk another document owns
    chunks_embedded: int = 0
    embeddings_from_cache: int = 0
    contexts_generated: int = 0
    contexts_reused: int = 0
    llm_usage: dict = field(default_factory=dict)    # contextualizer token usage for this run
    chunk_tokens: list = field(default_factory=list)
    seconds: float = 0.0

    def __str__(self):
        lines = [
            f"added={len(self.added)} updated={len(self.updated)} unchanged={len(self.unchanged)} "
            f"deleted={len(self.deleted)} skipped={len(self.skipped)} failed={len(self.failed)}",
            f"chunks written={self.chunks_written} shared={self.chunks_shared} embedded={self.chunks_embedded} "
            f"from cache={self.embeddings_from_cache}  ({self.seconds:.2f}s)",
        ]
        if self.contexts_generated or self.contexts_reused:
            lines.append(f"contexts generated={self.contexts_generated} reused={self.contexts_reused}")
        if self.llm_usage:
            lines.append("llm usage: " + " ".join(f"{k}={v}" for k, v in self.llm_usage.items()))
        if self.chunk_tokens:
            t = self.chunk_tokens
            lines.append(f"chunk tokens min={min(t)} mean={sum(t) / len(t):.0f} max={max(t)}")
        lines += [f"skipped {d}: {r}" for d, r in self.skipped]
        lines += [f"FAILED {d}: {e}" for d, e in self.failed]
        lines += [f"warning {c}: {m}" for c, m in self.warnings]
        return "\n".join(lines)


class EmbeddingModelMismatch(Exception):
    pass


class IngestionPipeline:
    def __init__(self, embedder, config=None, contextualizer=None, near_dup_threshold=0.85,
                 batch_size=32, max_retries=3, retry_backoff=0.5, refresh_contexts=False):
        self.embedder = embedder
        self.config = config or ChunkingConfig()
        if self.config.max_tokens > embedder.max_tokens:
            # Anything past the model's limit is silently truncated at embed time.
            raise ValueError(f"max_tokens={self.config.max_tokens} exceeds {embedder.name} "
                             f"limit of {embedder.max_tokens} tokens")
        self.count_tokens = embedder.count_tokens
        # (title, document_text, chunk_text) -> 1-2 sentence context, e.g. ClaudeContextualizer
        self.contextualizer = contextualizer
        # False: an edited document reuses the stored context of every chunk whose text didn't change.
        self.refresh_contexts = refresh_contexts
        self.near_dup_threshold = near_dup_threshold
        self.batch_size, self.max_retries, self.retry_backoff = batch_size, max_retries, retry_backoff

        self.docs = {}                 # doc_id -> DocRecord
        self.chunks = {}               # chunk_id -> Chunk
        self.chunk_owners = {}         # chunk_id -> set of doc_ids that contain this chunk
        self.text_index = {}           # dedup_key(chunk.text) -> chunk_id (cross-document dedup)
        self.hash_to_doc = {}          # doc_hash -> doc_id (exact duplicates)
        self.bm25 = IncrementalBM25()
        self.vectors = VectorIndex()
        self.embedding_cache = {}      # hash(model, embed_text) -> vector
        self.minhasher = MinHasher()
        self.lsh = LSHIndex()

    # -- public API ---------------------------------------------------------

    def ingest(self, documents):
        """Upsert every document. One bad document never stops the batch."""
        report, started = IngestReport(), time.perf_counter()
        usage_before = dict(getattr(self.contextualizer, "usage", {}))
        for doc in documents:
            try:
                self._upsert(doc, report)
            except Exception as e:  # noqa: BLE001 - dead-lettered with the reason
                log.error("ingestion failed for %s: %s", doc.doc_id, e,
                          exc_info=log.isEnabledFor(logging.DEBUG))
                report.failed.append((doc.doc_id, f"{type(e).__name__}: {e}"))
        usage_after = getattr(self.contextualizer, "usage", {})
        if usage_after:
            report.llm_usage = {k: v - usage_before.get(k, 0) for k, v in usage_after.items()}
        report.seconds = time.perf_counter() - started
        return report

    def sync(self, documents):
        """Make the index mirror `documents` exactly: upserts plus deletes for
        any previously ingested document that is no longer in the source."""
        documents = list(documents)
        report = self.ingest(documents)
        present = {d.doc_id for d in documents}
        for doc_id in [d for d in self.docs if d not in present]:
            self.delete(doc_id)
            report.deleted.append(doc_id)
        return report

    def delete(self, doc_id):
        """Reference-counted: a chunk shared with other documents stays indexed
        until its last owner is deleted."""
        record = self.docs.pop(doc_id, None)
        if record is None:
            return False
        for chunk_id in record.chunk_ids:
            owners = self.chunk_owners.get(chunk_id)
            if owners is None:
                continue
            owners.discard(doc_id)
            if owners:
                chunk = self.chunks[chunk_id]
                if chunk.doc_id == doc_id:
                    self._reassign(chunk, min(owners))
                continue
            del self.chunk_owners[chunk_id]
            chunk = self.chunks.pop(chunk_id, None)
            if chunk and self.text_index.get(dedup_key(chunk.text)) == chunk_id:
                del self.text_index[dedup_key(chunk.text)]
            self.bm25.remove(chunk_id)
            self.vectors.remove(chunk_id)
        self.lsh.remove(doc_id, record.minhash)
        if self.hash_to_doc.get(record.doc_hash) == doc_id:
            del self.hash_to_doc[record.doc_hash]
        return True

    def owners(self, chunk_id):
        """Documents that contain this chunk (more than one for shared boilerplate)."""
        return sorted(self.chunk_owners.get(chunk_id, ()))

    def search(self, query, top_k=5, filters=None, user_groups=None, include_flagged=False, candidates=30):
        """Hybrid (vector + BM25, fused with RRF) search over permitted chunks.

        Filters and ACLs are applied *before* ranking, so a user can never get
        a chunk they may not read, and top_k isn't eaten by filtered results.
        """
        allowed = {cid for cid, c in self.chunks.items()
                   if self._visible(c, filters, user_groups, include_flagged)}
        if not allowed:
            return []
        query_vec = self.embedder.embed([self.embedder.query_prefix + query])[0]
        vector_hits = self.vectors.search(query_vec, candidates, allowed)
        bm25_hits = self.bm25.search(query, candidates, allowed)
        fused = reciprocal_rank_fusion([vector_hits, bm25_hits])
        return [(self.chunks[cid], score) for cid, score in fused[:top_k]]

    def stats(self):
        return {"documents": len(self.docs), "chunks": len(self.chunks),
                "shared_chunks": sum(len(o) > 1 for o in self.chunk_owners.values()),
                "bm25_entries": len(self.bm25), "vectors": len(self.vectors),
                "embedding_model": self.embedder.name}

    # -- persistence --------------------------------------------------------

    def save(self, path):
        data = {
            "format_version": 1,
            "embedding_model": self.embedder.name,
            "docs": [asdict(r) for r in self.docs.values()],
            "chunks": [asdict(c) for c in self.chunks.values()],
            "vectors": {k: v.tolist() for k, v in self.vectors.vectors.items()},
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    def load(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["embedding_model"] != self.embedder.name:
            # Vectors from two different models live in different spaces:
            # comparing them gives garbage. Re-ingest instead.
            raise EmbeddingModelMismatch(
                f"index was built with {data['embedding_model']}, pipeline uses {self.embedder.name}")
        for r in data["docs"]:
            record = DocRecord(**r)
            self.docs[record.doc_id] = record
            self.hash_to_doc[record.doc_hash] = record.doc_id
            self.lsh.add(record.doc_id, record.minhash)
            for chunk_id in record.chunk_ids:
                self.chunk_owners.setdefault(chunk_id, set()).add(record.doc_id)
        for c in data["chunks"]:
            chunk = Chunk(**c)   # indexes saved before `context` existed load with context=""
            self.chunks[chunk.chunk_id] = chunk
            self.text_index[dedup_key(chunk.text)] = chunk.chunk_id
            self.bm25.add(chunk.chunk_id, chunk.embed_text)
        for key, vector in data["vectors"].items():
            self.vectors.add(key, vector)

    # -- internals ----------------------------------------------------------

    def _upsert(self, doc, report):
        if doc.pages is not None:
            cleaned, page_starts, empty_pages, removed_lines = clean_pages(doc.pages)
        else:
            cleaned, page_starts, empty_pages, removed_lines = clean_text(doc.text), None, [], []
        if not tokenize(cleaned):
            raise ValueError("no extractable text (empty file, or a scanned PDF that needs OCR)")
        doc_hash = content_hash(cleaned)
        existing = self.docs.get(doc.doc_id)

        if existing and existing.doc_hash == doc_hash and existing.embedding_model == self.embedder.name \
                and existing.metadata == doc.metadata:
            report.unchanged.append(doc.doc_id)
            return

        other = self.hash_to_doc.get(doc_hash)
        if other and other != doc.doc_id:
            report.skipped.append((doc.doc_id, f"exact duplicate of {other}"))
            return
        signature = self.minhasher.signature(cleaned)
        for candidate in self.lsh.candidates(signature) - {doc.doc_id}:
            similarity = MinHasher.similarity(signature, self.docs[candidate].minhash)
            if similarity >= self.near_dup_threshold:
                report.skipped.append((doc.doc_id, f"near-duplicate of {candidate} (~{similarity:.0%} similar)"))
                return

        chunks = chunk_document(doc, cleaned, doc_hash, self.count_tokens, self.config)
        if not chunks:
            raise ValueError("document produced no chunks (headings only?)")
        if page_starts:
            for chunk in chunks:
                chunk.metadata["page_start"] = bisect_right(page_starts, chunk.char_start)
                chunk.metadata["page_end"] = bisect_right(page_starts, max(chunk.char_start, chunk.char_end - 1))
        if empty_pages:
            report.warnings.append((doc.doc_id, f"pages {empty_pages} have no text layer (need OCR)"))
        if removed_lines:
            report.warnings.append((doc.doc_id, f"removed repeated header/footer lines: {removed_lines}"))

        # Cross-document dedup: a chunk another document already owns is shared,
        # not stored, contextualized or embedded again.
        ids_in_order, new_chunks, shared_ids = [], [], []
        for chunk in chunks:
            owner_id = self.text_index.get(dedup_key(chunk.text))
            if owner_id and self.chunk_owners.get(owner_id, set()) - {doc.doc_id}:
                shared_ids.append(owner_id)
                ids_in_order.append(owner_id)
            else:
                new_chunks.append(chunk)
                ids_in_order.append(chunk.chunk_id)

        self._add_contexts(doc, existing, cleaned, chunks[0].metadata["title"], new_chunks, report)
        for chunk in new_chunks:
            report.warnings.extend((chunk.chunk_id, w) for w in self._quality_issues(chunk))

        # Compute everything (contexts and embeddings included) BEFORE touching the
        # indexes: if anything fails, the previous version of the document stays searchable.
        vectors, embedded, cached = self._embed([c.embed_text for c in new_chunks])

        if existing:
            self.delete(doc.doc_id)
        for chunk, vector in zip(new_chunks, vectors):
            self.chunks[chunk.chunk_id] = chunk
            self.chunk_owners[chunk.chunk_id] = {doc.doc_id}
            self.text_index[dedup_key(chunk.text)] = chunk.chunk_id
            self.bm25.add(chunk.chunk_id, chunk.embed_text)
            self.vectors.add(chunk.chunk_id, vector)
        for chunk_id in shared_ids:
            self.chunk_owners[chunk_id].add(doc.doc_id)
        self.docs[doc.doc_id] = DocRecord(
            doc_id=doc.doc_id, doc_hash=doc_hash, title=chunks[0].metadata["title"],
            source_uri=doc.source_uri, metadata=dict(doc.metadata), chunk_ids=ids_in_order,
            embedding_model=self.embedder.name, minhash=signature,
            version=existing.version + 1 if existing else 1,
            ingested_at=datetime.now(timezone.utc).isoformat(),
        )
        self.hash_to_doc[doc_hash] = doc.doc_id
        self.lsh.add(doc.doc_id, signature)

        (report.updated if existing else report.added).append(doc.doc_id)
        report.chunks_written += len(new_chunks)
        report.chunks_shared += len(shared_ids)
        report.chunks_embedded += embedded
        report.embeddings_from_cache += cached
        report.chunk_tokens.extend(c.token_count for c in new_chunks)

    def _add_contexts(self, doc, existing, cleaned, title, new_chunks, report):
        """Contextual retrieval for new chunks only. An edited document reuses the
        stored context of every chunk whose text is unchanged."""
        if not self.contextualizer or not new_chunks:
            return
        previous = {}
        if existing and not self.refresh_contexts:
            for chunk_id in existing.chunk_ids:
                old = self.chunks.get(chunk_id)
                if old and old.context:
                    previous[dedup_key(old.text)] = old.context
        for chunk in new_chunks:
            reused = previous.get(dedup_key(chunk.text))
            if reused:
                chunk.context = reused
                report.contexts_reused += 1
            else:
                chunk.context = self.contextualizer(title, cleaned, chunk.text)
                report.contexts_generated += 1
                if not chunk.context:
                    report.warnings.append((chunk.chunk_id, "contextualizer returned no context (refusal or empty)"))
            chunk.embed_text = build_embed_text(chunk.section, chunk.context, chunk.text)
            chunk.token_count = self.count_tokens(chunk.embed_text)

    def _reassign(self, chunk, new_owner_id):
        """The chunk's primary document was deleted but other owners remain."""
        record = self.docs[new_owner_id]
        chunk_level = {k: chunk.metadata[k] for k in CHUNK_METADATA_KEYS if k in chunk.metadata}
        chunk.doc_id, chunk.doc_hash = record.doc_id, record.doc_hash
        chunk.metadata = {**record.metadata, "title": record.title, "source_uri": record.source_uri,
                          **chunk_level}

    def _quality_issues(self, chunk):
        issues = []
        if chunk.token_count > self.embedder.max_tokens:
            issues.append(f"{chunk.token_count} tokens exceeds model limit; will be truncated")
        if chunk.token_count < self.config.min_tokens:
            issues.append(f"short chunk ({chunk.token_count} tokens)")
        letters = sum(ch.isalnum() for ch in chunk.text)
        if letters / max(1, len(chunk.text)) < 0.5:
            issues.append("mostly non-text characters (bad extraction?)")
        if chunk.metadata["injection_suspect"]:
            issues.append("possible prompt injection; excluded from search by default")
        if chunk.metadata["pii_redactions"]:
            issues.append(f"{chunk.metadata['pii_redactions']} PII value(s) redacted")
        return issues

    def _embed(self, texts):
        """Cache-aware, batched, retried embedding. Returns (vectors, n_embedded, n_cached)."""
        keys = [content_hash(f"{self.embedder.name}\x00{t}") for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.embedding_cache]
        for batch_start in range(0, len(missing), self.batch_size):
            batch = missing[batch_start:batch_start + self.batch_size]
            vectors = self._embed_with_retry([texts[i] for i in batch])
            for i, vector in zip(batch, vectors):
                self.embedding_cache[keys[i]] = np.asarray(vector, dtype=np.float32)
        return [self.embedding_cache[k] for k in keys], len(missing), len(texts) - len(missing)

    def _embed_with_retry(self, texts):
        for attempt in range(self.max_retries + 1):
            try:
                return self.embedder.embed(texts)
            except Exception:  # noqa: BLE001 - re-raised after the last attempt
                if attempt == self.max_retries:
                    raise
                delay = self.retry_backoff * 2 ** attempt * (1 + random.random() * 0.25)
                log.warning("embedding batch failed (attempt %d), retrying in %.2fs", attempt + 1, delay)
                time.sleep(delay)

    def _visible(self, chunk, filters, user_groups, include_flagged):
        """Visible if ANY owning document allows it: shared boilerplate stays
        readable through a public document even if a restricted one also has it."""
        if chunk.metadata.get("injection_suspect") and not include_flagged:
            return False
        chunk_level = {k: chunk.metadata[k] for k in CHUNK_METADATA_KEYS if k in chunk.metadata}
        for owner_id in self.chunk_owners.get(chunk.chunk_id, (chunk.doc_id,)):
            record = self.docs.get(owner_id)
            if record is None:
                continue
            meta = {**record.metadata, "title": record.title, **chunk_level}
            if self._passes(meta, filters, user_groups):
                return True
        return False

    @staticmethod
    def _passes(meta, filters, user_groups):
        allowed_groups = meta.get("allowed_groups")
        if allowed_groups and not set(allowed_groups) & set(user_groups or ()):
            return False
        for key, wanted in (filters or {}).items():
            value = meta.get(key)
            if isinstance(wanted, (list, tuple, set)):
                if value not in wanted:
                    return False
            elif value != wanted:
                return False
        return True


# ---------------------------------------------------------------------------
# 10. Retrieval evaluation that survives re-chunking
# ---------------------------------------------------------------------------

def evaluate_recall_by_doc(pipeline, labeled_queries, k=5, **search_kwargs):
    """Recall@k with relevance labelled by doc_id, not chunk index.

    Chunk indices change every time chunking settings change, which silently
    invalidates a test set; doc_ids don't. A shared chunk counts for every
    document that contains it. Returns (mean_recall, per_query).
    """
    rows = []
    for query, relevant_doc_ids in labeled_queries:
        retrieved = set()
        for chunk, _ in pipeline.search(query, top_k=k, **search_kwargs):
            retrieved.update(pipeline.owners(chunk.chunk_id))
        relevant = set(relevant_doc_ids)
        recall = len(retrieved & relevant) / len(relevant) if relevant else 1.0
        rows.append({"query": query, "recall": recall, "retrieved": sorted(retrieved)})
    return (sum(r["recall"] for r in rows) / len(rows) if rows else 0.0), rows
