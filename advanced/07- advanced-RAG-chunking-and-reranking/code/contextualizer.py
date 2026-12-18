"""Contextual retrieval: Claude writes 1-2 sentences placing each chunk in its document.

Anthropic's "contextual retrieval" technique. The whole document goes in the
first content block with `cache_control`, so every chunk of that document
reuses the same cached prefix; only the chunk and the instruction change per
call. See docs/adr/0001-pdf-pages-claude-contextualizer-cross-doc-dedup.md.

Needs ANTHROPIC_API_KEY. Haiku 5.5 only caches prefixes of 512+ tokens, so
shorter documents run uncached (correct, just full price).
"""
import anthropic

PROMPT = (
    "<chunk>\n{chunk}\n</chunk>\n"
    "Give a short succinct context (1-2 sentences) to situate this chunk within the "
    "overall document for the purposes of improving search retrieval of the chunk. "
    "Answer only with the succinct context and nothing else."
)


class ClaudeContextualizer:
    """Callable for IngestionPipeline(contextualizer=...): (title, document_text, chunk_text) -> str."""

    def __init__(self, model="claude-haiku-5-5", max_document_chars=400_000, max_tokens=2048, client=None):
        self.client = client or anthropic.Anthropic()  # SDK retries 429/5xx twice by default
        self.model = model
        self.name = f"claude-contextualizer:{model}"
        # ~100k tokens: beyond this Haiku 5.5 doubles its price, and a window
        # around the chunk carries most of the useful context anyway.
        self.max_document_chars = max_document_chars
        self.max_tokens = max_tokens
        self.usage = {"calls": 0, "input_tokens": 0, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 0, "empty_contexts": 0}

    def __call__(self, title, document_text, chunk_text):
        document = self._window(document_text, chunk_text)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={"effort": "low"},
            messages=[{
                "role": "user",
                "content": [
                    # Stable for every chunk of this document -> cached after the first call.
                    {"type": "text", "text": f"<document title=\"{title}\">\n{document}\n</document>",
                     "cache_control": {"type": "ephemeral"}},
                    # Changes per chunk -> after the cache breakpoint.
                    {"type": "text", "text": PROMPT.format(chunk=chunk_text)},
                ],
            }],
        )
        self._record_usage(response.usage)
        if response.stop_reason in ("refusal", "max_tokens"):
            # Haiku 5.5 has no server-side refusal fallback. Index the chunk with
            # its header only rather than failing the whole document.
            self.usage["empty_contexts"] += 1
            return ""
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            self.usage["empty_contexts"] += 1
        return text

    def _window(self, document_text, chunk_text):
        if len(document_text) <= self.max_document_chars:
            return document_text
        anchor = document_text.find(chunk_text[:200])
        center = anchor if anchor >= 0 else len(document_text) // 2
        start = max(0, center - self.max_document_chars // 2)
        return document_text[start:start + self.max_document_chars]

    def _record_usage(self, usage):
        self.usage["calls"] += 1
        for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
            self.usage[key] += getattr(usage, key, 0) or 0
