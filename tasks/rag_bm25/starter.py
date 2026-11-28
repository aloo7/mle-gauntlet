"""A scanning baseline using a fixed average length and binary query matching."""

from math import log


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = {}

    def add(self, doc_id, tokens):
        self.docs[doc_id] = list(tokens)

    def remove(self, doc_id):
        self.docs.pop(doc_id)

    def score(self, query):
        terms = set(query)
        n = len(self.docs)
        result = {}
        for name, tokens in self.docs.items():
            parts = []
            for term in terms.intersection(tokens):
                df = sum(term in bag for bag in self.docs.values())
                tf = tokens.count(term)
                norm = 1 - self.b + self.b * len(tokens) / 2
                parts.append(log(1 + n / df) * tf * (self.k1 + 1) / (tf + self.k1 * norm))
            if parts:
                result[name] = sum(parts)
        return result

    def search(self, query, k=10):
        return sorted(self.score(query).items(), key=lambda row: -row[1])[:k]
