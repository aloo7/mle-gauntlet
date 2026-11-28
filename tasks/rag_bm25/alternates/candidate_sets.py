"""Use sparse candidate sets and score a candidate over its matching query terms."""

from collections import Counter, defaultdict
from math import fsum, log


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        if not (0 <= k1 <= 100 and 0 <= b <= 1):
            raise ValueError("invalid parameters")
        self.k1, self.b = k1, b
        self.bags = {}
        self.lengths = {}
        self.count = 0
        self.by_term = defaultdict(set)

    def add(self, doc_id, tokens):
        if doc_id in self.bags:
            raise ValueError("duplicate document")
        bag = Counter(tokens)
        self.bags[doc_id] = bag
        size = bag.total()
        self.lengths[doc_id] = size
        self.count += size
        for term in bag:
            self.by_term[term].add(doc_id)

    def remove(self, doc_id):
        bag = self.bags.pop(doc_id)
        self.count -= self.lengths.pop(doc_id)
        for term in bag:
            docs = self.by_term[term]
            docs.remove(doc_id)
            if not docs:
                del self.by_term[term]

    def score(self, query):
        if not self.count:
            return {}
        n = len(self.bags)
        weighted = {}
        candidates = set()
        for term, times in Counter(query).items():
            docs = self.by_term.get(term)
            if docs:
                candidates.update(docs)
                # The Lucene expression algebraically reduces to this logarithm.
                weighted[term] = times * log((n + 1) / (len(docs) + 0.5))
        output = {}
        for doc in candidates:
            bag = self.bags[doc]
            denominator = self.k1 * (1 - self.b + self.b * self.lengths[doc] * n / self.count)
            output[doc] = (self.k1 + 1) * fsum(
                weighted[t] * bag[t] / (bag[t] + denominator) for t in weighted.keys() & bag.keys()
            )
        return output

    def search(self, query, k=10):
        if k < 0:
            raise ValueError("negative cutoff")
        by_score = sorted(self.score(query).items(), key=lambda pair: (-pair[1], pair[0]))
        return by_score[:k]
