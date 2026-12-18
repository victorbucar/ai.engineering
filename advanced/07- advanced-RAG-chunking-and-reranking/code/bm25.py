import math
from collections import Counter, defaultdict

from text_analysis import tokenize


def _idf(n_docs, df):
    return math.log((n_docs - df + 0.5) / (df + 0.5) + 1)


class BM25:
    """Batch BM25 over a list of strings; results are (list_index, score)."""

    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_term_counts = []
        self.doc_lengths = []
        self.avg_dl = 0
        self.doc_freqs = {}
        self.n_docs = 0

    def index(self, documents):
        self.docs = documents
        self.n_docs = len(documents)
        # Term counts are computed once here, not on every query.
        self.doc_term_counts = [Counter(tokenize(doc)) for doc in documents]
        self.doc_lengths = [sum(c.values()) for c in self.doc_term_counts]
        self.doc_freqs = {}
        for counts in self.doc_term_counts:
            for word in counts:
                self.doc_freqs[word] = self.doc_freqs.get(word, 0) + 1
        self.avg_dl = sum(self.doc_lengths) / self.n_docs if self.n_docs else 1

    def score(self, query, doc_idx):
        word_counts = self.doc_term_counts[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0
        for term in tokenize(query):
            tf = word_counts.get(term, 0)
            if not tf:
                continue
            idf = _idf(self.n_docs, self.doc_freqs.get(term, 0))
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
            score += idf * tf * (self.k1 + 1) / denominator
        return score

    def search(self, query, top_k=10):
        scores = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class IncrementalBM25:
    """BM25 over an inverted index keyed by stable ids, with add/remove.

    Unlike `BM25`, adding or deleting one chunk does not rebuild the index:
    document frequencies and the total length are updated in place, and a
    query only touches the postings of its own terms.
    """

    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.postings = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_lengths = {}               # doc_id -> length
        self.doc_terms = {}                 # doc_id -> set of terms (for removal)
        self.total_length = 0

    def __len__(self):
        return len(self.doc_lengths)

    def add(self, doc_id, text):
        if doc_id in self.doc_lengths:
            self.remove(doc_id)
        counts = Counter(tokenize(text))
        for term, tf in counts.items():
            self.postings[term][doc_id] = tf
        length = sum(counts.values())
        self.doc_lengths[doc_id] = length
        self.doc_terms[doc_id] = set(counts)
        self.total_length += length

    def remove(self, doc_id):
        if doc_id not in self.doc_lengths:
            return
        for term in self.doc_terms.pop(doc_id):
            self.postings[term].pop(doc_id, None)
            if not self.postings[term]:
                del self.postings[term]
        self.total_length -= self.doc_lengths.pop(doc_id)

    def search(self, query, top_k=10, allowed_ids=None):
        n_docs = len(self.doc_lengths)
        if not n_docs:
            return []
        avg_dl = self.total_length / n_docs
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = _idf(n_docs, len(posting))
            for doc_id, tf in posting.items():
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue
                denominator = tf + self.k1 * (1 - self.b + self.b * self.doc_lengths[doc_id] / avg_dl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / denominator
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
