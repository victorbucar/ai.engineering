# ADR 0001: PDF pages, Claude contextualizer, cross-document chunk deduplication

- **Status:** Accepted
- **Date:** 2026-12-18
- **Scope:** `code/ingest.py`, `code/contextualizer.py`, `code/ingest_demo.py`

## Context

`ingest.py` is the lesson's production-style ingestion pipeline. A review found three gaps:

1. **PDF loading.** `load_file` called pypdf, but pypdf wasn't installed and the path had never run. All pages were
   merged into one string, so chunks couldn't be cited by page, and headers and footers repeated on every page were
   indexed as content.
2. **Contextualizer.** The pipeline had a `contextualizer` hook but no implementation. Chunks lose context once they
   are cut from their document ("Enterprise contributed $31.8M" doesn't say which company or quarter), which hurts
   both BM25 and vector retrieval.
3. **Duplicate chunks across documents.** Duplicates were only removed within one document. Boilerplate shared by many
   documents (disclaimers, legal footers) became many identical chunks, wasting the index and pushing other results
   out of the top-k.

## Decision

### 1. PDF loading with pypdf, keeping page boundaries
- Extract text per page with `pypdf.PdfReader`; `Document` gains an optional `pages` list.
- Clean each page separately, then **remove repeated headers and footers**: a line among the first or last two lines
  of at least 50% of pages (minimum 3 pages) is dropped. Digits are normalized so "Page 3 of 9" matches "Page 4 of 9".
- Record where each page starts in the cleaned text and store **`page_start` / `page_end` on every chunk** for
  citations.
- Pages with no text (scanned) produce a warning. A document with no text at all fails as before ("needs OCR").
  Encrypted PDFs are tried with an empty password, otherwise they fail with a clear error.
- The PDF title comes from the PDF's metadata when present.

### 2. Contextual retrieval with Claude Haiku 5.5
- New `ClaudeContextualizer` (`contextualizer.py`), model **`claude-haiku-5-5`** (chosen by the project owner).
- Prompt structure: the **whole document is the first, cached content block** (`cache_control: ephemeral`), and the
  chunk plus the instruction follow it. Every chunk of a document then reads the same cached prefix.
  `output_config.effort = "low"`, since the output is 1–2 sentences.
- Haiku 5.5 only caches prefixes of **512 tokens or more**; shorter documents run uncached, which is correct but
  costs full price.
- Documents over ~400k characters (~100k tokens, where Haiku 5.5's price doubles) send a window centred on the chunk.
- Failure handling: a refusal or `max_tokens` stop returns an empty context and the report gets a warning; the chunk
  is still indexed with its header. API errors (after the SDK's own retries) fail the document, its previous version
  stays searchable, and the next run retries it.
- The pipeline owns when contexts are generated: only for **new** chunks, never for cross-document duplicates, and an
  edited document **reuses the stored context** of any chunk whose text is unchanged. `Chunk.context` is stored and
  persisted. `refresh_contexts=True` forces regeneration.
- Token usage (calls, input, cache writes, cache reads, output) is reported in `IngestReport.llm_usage`.

### 3. Cross-document duplicate chunks: one shared copy with multiple owners
- Key: hash of the normalized chunk text, the same normalization the within-document dedup uses.
- A chunk whose text already exists and is owned by another document is **not stored, contextualized or embedded
  again**. The existing chunk gains the new document as an owner.
- **Visibility is the union of owners:** a chunk passes access control and metadata filters if *any* owning document
  allows it.
- **Deletes are reference-counted:** a chunk leaves the indexes only when no owner remains. If the deleted document
  was the chunk's primary owner, the chunk moves to a remaining owner.

## Alternatives considered

| Option | Why not |
|---|---|
| Keep the first copy, drop later duplicates | Deleting the first document loses the text for every other document. If the first document is access-restricted, public documents that contain the same text lose it too. |
| Near-duplicate chunk matching (MinHash per chunk) | More compute and false merges of chunks that differ in small but important details (a number, a date). Documents already get MinHash near-duplicate checks. Could be revisited. |
| Context cache keyed by document hash + chunk text | Always fresh, but editing one sentence regenerates every chunk's context. Reusing by chunk text makes edits cheap; the risk is a slightly stale context, and `refresh_contexts` covers it. |
| Claude Opus 5.5 for contexts | About 40× the price of Haiku 5.5 for a 1–2 sentence task; the project owner chose Haiku 5.5. |
| PyMuPDF / Docling instead of pypdf | Faster or layout-aware, but heavier dependencies. pypdf is pure Python and enough for text-layer PDFs; switching later only touches `load_file`. |

## Consequences

**Positive**
- PDFs are cited by page, and repeated headers and footers no longer pollute chunks.
- Chunks carry document-level context, which improves retrieval; the cached prefix keeps the cost per chunk low.
- Boilerplate is stored and embedded once, with correct access control and deletes.

**Negative / limits**
- Exact chunk dedup only catches text that lands on the same chunk boundaries in each document (typical for
  boilerplate in its own section or paragraph, not for repeated sentences inside larger paragraphs).
- A shared chunk keeps the first document's header and context.
- Contexts are generated one chunk at a time; large backfills would benefit from the Message Batches API (50% cost)
  or parallel workers. That belongs with the job queue discussed separately.
- Contextualization needs `ANTHROPIC_API_KEY`, and running it costs money.
- No OCR: scanned pages are only detected and reported.
