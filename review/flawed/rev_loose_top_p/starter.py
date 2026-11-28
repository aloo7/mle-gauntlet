import numpy as np


def nucleus(probs, top_p):
    return np.where(probs > top_p, probs, 0.0)
