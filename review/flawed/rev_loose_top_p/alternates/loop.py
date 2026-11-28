import numpy as np


def nucleus(probs, top_p):
    total, kept = 0.0, []
    for i in sorted(range(len(probs)), key=lambda j: (-probs[j], j)):
        if total >= top_p:
            break
        kept.append(i)
        total += probs[i]
    out = np.zeros_like(probs)
    out[kept] = probs[kept] / probs[kept].sum()
    return out
