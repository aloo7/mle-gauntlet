# MUTANT: the filter is computed and never applied.
# WHY: the mask was dropped in a refactor.
import numpy as np


def nucleus(probs, top_p):
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    # Keep a token while the mass before it is still below top_p: the crossing token stays.
    keep = np.concatenate([[True], cum[:-1] < top_p])
    out = np.zeros_like(probs)
    out[order] = probs[order]
    return out / out.sum()
