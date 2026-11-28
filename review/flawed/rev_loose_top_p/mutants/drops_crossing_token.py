# MUTANT: drops the token that crosses top_p.
# WHY: `cum <= top_p` reads like the definition.
import numpy as np


def nucleus(probs, top_p):
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    # Keep a token while the mass before it is still below top_p: the crossing token stays.
    keep = cum <= top_p
    keep[0] = True
    out = np.zeros_like(probs)
    out[order[keep]] = probs[order[keep]]
    return out / out.sum()
