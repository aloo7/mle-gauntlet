"""Sweep the start/stop events for both coverage layers together."""

import unicodedata
from collections import defaultdict
from itertools import groupby
from math import comb
from operator import itemgetter


def coverage(documents, gold, retrieved):
    events = defaultdict(list)
    for layer, spans in enumerate((gold, retrieved)):
        for span in spans:
            if type(span) is not tuple or len(span) != 3:
                raise ValueError("expected a span tuple")
            name, first, last = span
            if (
                type(name) is not str
                or name not in documents
                or type(first) is not int
                or type(last) is not int
                or not (0 <= first <= last <= len(documents[name]))
            ):
                raise ValueError("invalid span")
            events[name].extend(((first, layer, 1), (last, layer, -1)))

    gold_size = retrieved_size = both = 0
    for stream in events.values():
        depth = [0, 0]
        previous = 0
        for point, hits in groupby(sorted(stream), key=itemgetter(0)):
            width = point - previous
            if depth[0]:
                gold_size += width
            if depth[1]:
                retrieved_size += width
            if all(depth):
                both += width
            for _, layer, sign in hits:
                depth[layer] += sign
            previous = point
    return gold_size, retrieved_size, both


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return ["".join(run) for alphanumeric, run in groupby(text, key=str.isalnum) if alphanumeric]


def scores(text, answers):
    def kept(value):
        return [token for token in normalize(value) if token not in ("a", "an", "the")]

    tokens = kept(text)
    em, best = 0.0, 0.0
    for answer in answers:
        wanted = kept(answer)
        em = max(em, float(tokens == wanted))
        overlap = sum(min(tokens.count(t), wanted.count(t)) for t in set(tokens))
        total = len(tokens) + len(wanted)
        best = max(best, 2 * overlap / total if total else 1.0)
    return em, best


def evaluate(documents, cases):
    rows = []
    for item in cases:
        g, r, both = coverage(documents, item["gold"], item["retrieved"])
        em, f1 = scores(item["prediction"], item["answers"])
        if both == g:
            label = "both_fine" if em else "generation_miss"
        else:
            label = "right_without_evidence" if em else "retrieval_miss"
        rows.append(
            {
                "recall": both / g if g else 1.0,
                "precision": both / r if r else 1.0,
                "em": em,
                "f1": f1,
                "label": label,
            }
        )
    ablations = {}
    for arm in ("oracle", "closed_book"):
        wins = losses = n = 0
        f1 = 0.0
        for item, row in zip(cases, rows, strict=True):
            if item[arm] is None:
                continue
            em, score = scores(item[arm], item["answers"])
            wins += em > row["em"]
            losses += em < row["em"]
            f1 += score - row["f1"]
            n += 1
        total = wins + losses
        # Remove the central probability mass between the two tails.
        middle = sum(comb(total, k) for k in range(min(wins, losses) + 1, max(wins, losses)))
        ablations[arm] = {
            "n": n,
            "delta_em": (wins - losses) / (n or 1),
            "delta_f1": f1 / (n or 1),
            "wins": wins,
            "losses": losses,
            "p_value": ((2**total) - middle) / (2**total),
        }
    return {
        "rows": rows,
        "means": {
            key: sum((row[key] for row in rows), 0.0) / (len(rows) or 1)
            for key in ("recall", "precision", "em", "f1")
        },
        "ablations": ablations,
    }
