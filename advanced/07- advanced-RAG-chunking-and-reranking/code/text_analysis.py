"""Shared text analyzer.

Ingestion and querying MUST tokenize the same way, otherwise "encrypted?" in a
query never matches "encrypted" in a document. Every index (BM25, TF-IDF, the
ingestion store) imports `tokenize` from here so there is exactly one analyzer.
"""
import re
import unicodedata

# Keeps tokens like "99.99", "aes-256", "5-7", "x-ratelimit-limit", "q3"
# while dropping surrounding punctuation such as "?" "." "," "(" ")".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")

STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "and", "or",
    "to", "of", "in", "for", "on", "at", "by", "it", "its", "this", "that",
    "with", "from", "as", "what", "how", "why", "when", "where", "do", "does",
    "did", "has", "have", "had", "not", "but", "if", "than", "then", "so",
})


def normalize_unicode(text):
    """NFKC folds look-alike characters (full-width digits, ligatures, nbsp)."""
    return unicodedata.normalize("NFKC", text)


def tokenize(text, remove_stop_words=False):
    tokens = _TOKEN_RE.findall(normalize_unicode(text).lower())
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens
