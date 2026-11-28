# MUTANT: Scans all forward documents on each search.
# WHY: Cached term weights make a corpus scan look inexpensive on small examples.
"""Maintain per-term postings, document lengths and the live token total."""

from collections import Counter, defaultdict
from heapq import nsmallest
from math import fsum, log1p


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        if not (0 <= k1 <= 100 and 0 <= b <= 1):
            raise ValueError("invalid BM25 parameters")
        self.k1, self.b = k1, b
        self._documents = {}
        self._postings = {}
        self._total_length = 0

    def add(self, doc_id, tokens):
        if doc_id in self._documents:
            raise ValueError("document already exists")
        counts = Counter(tokens)
        length = len(tokens)
        self._documents[doc_id] = length, counts
        self._total_length += length
        for term, frequency in counts.items():
            self._postings.setdefault(term, {})[doc_id] = frequency

    def remove(self, doc_id):
        length, counts = self._documents.pop(doc_id)
        self._total_length -= length
        for term in counts:
            posting = self._postings[term]
            del posting[doc_id]
            if not posting:
                del self._postings[term]

    def score(self, query):
        if not self._total_length:
            return {}
        size = len(self._documents)
        average = self._total_length / size
        contributions = defaultdict(list)
        weights = {
            term: multiplicity
            * log1p((size - len(self._postings[term]) + 0.5) / (len(self._postings[term]) + 0.5))
            for term, multiplicity in Counter(query).items()
            if term in self._postings
        }
        for doc_id, (length, counts) in self._documents.items():
            normalizer = self.k1 * (1 - self.b + self.b * length / average)
            for term, weight in weights.items():
                frequency = counts.get(term)
                if frequency:
                    contribution = weight * frequency * (self.k1 + 1) / (frequency + normalizer)
                    contributions[doc_id].append(contribution)
        return {doc: fsum(parts) for doc, parts in contributions.items()}

    def search(self, query, k=10):
        if k < 0:
            raise ValueError("negative result count")
        if not k:
            return []
        return nsmallest(k, self.score(query).items(), key=lambda row: (-row[1], row[0]))
