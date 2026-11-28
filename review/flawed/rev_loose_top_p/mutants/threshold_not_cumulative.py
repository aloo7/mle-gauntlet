# MUTANT: keeps every token above 1 - top_p instead of using the cumulative sum.
# WHY: confuses min-p with top-p.
import numpy as np


def nucleus(probs, top_p):
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    # Keep a token while the mass before it is still below top_p: the crossing token stays.
    keep = probs[order] > 1 - top_p
    keep[0] = True
    out = np.zeros_like(probs)
    out[order[keep]] = probs[order[keep]]
    return out / out.sum()
