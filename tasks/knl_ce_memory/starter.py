"""First draft of a chunked cross entropy. It reads like the textbook and is wrong in several places."""

import numpy as np


def chunked_cross_entropy(
    hidden, weight, targets, ignore_index=-100, chunk=256, reduction="mean", label_smoothing=0.0
):
    n_tok, d = hidden.shape
    v = weight.shape[0]
    # all the logits at once: fast to write, and exactly what the memory budget forbids
    logits = hidden @ weight.T
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)

    keep = targets != ignore_index
    onehot = np.zeros_like(probs)
    onehot[np.arange(n_tok), targets] = (
        1.0  # an ignored target of -100 wraps around to the last class
    )
    nll = -np.log(probs[np.arange(n_tok), targets])
    smooth = -np.log(probs).mean(axis=1)
    per_token = (1 - label_smoothing) * nll + label_smoothing * smooth

    n = n_tok  # the mean over every token, ignored or not
    loss = per_token.sum() / n if reduction == "mean" else per_token.sum()

    dz = probs - (1 - label_smoothing) * onehot - label_smoothing / (v - 1)
    grad_hidden = dz @ weight
    grad_weight = dz.T @ hidden  # the 1 / n of the mean is applied to grad_hidden only
    if reduction == "mean":
        grad_hidden = grad_hidden / n
    return loss, grad_hidden, grad_weight
