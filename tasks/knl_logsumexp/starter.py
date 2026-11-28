import numpy as np


def logsumexp(x, axis=None, keepdims=False):
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out)
    return out


def log_softmax(x, axis=-1):
    return x - logsumexp(x, axis=axis, keepdims=True)
