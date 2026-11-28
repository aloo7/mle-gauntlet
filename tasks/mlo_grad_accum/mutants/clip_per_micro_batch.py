# MUTANT: Gradients are clipped after every micro-batch instead of once on the accumulated gradient.
# WHY: Clipping next to backward() looks like the safe place, and it is a no-op for small gradients.
"""Mutant of the reference solution."""

import math

import torch.nn.functional as F


def _validate(max_norm, l2):
    if max_norm is not None and not max_norm > 0:  # false for NaN as well
        raise ValueError(f"max_norm must be positive or None, got {max_norm!r}")
    if not l2 >= 0:
        raise ValueError(f"l2 must be non-negative, got {l2!r}")


def train_step(model, batches, optimizer, max_norm=None, *, ignore_index=-100, l2=0.0):
    _validate(max_norm, l2)
    model.train()
    params = list(model.parameters())
    for p in params:
        p.grad = None
    trainable = [p for p in params if p.requires_grad]

    # The normaliser N is only known after the last micro-batch, and the batches may be a
    # one-shot generator. So each micro-batch backpropagates its *sum* of token losses (its graph
    # dies right there), and the accumulated gradient is divided by N once at the end.
    n_tokens, ce_sum = 0, 0.0
    for x, y in batches:
        n = int((y != ignore_index).sum())
        if n == 0:
            continue  # nothing to learn from this micro-batch (also covers B == 0)
        logits = model(x)
        total = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=ignore_index,
            reduction="sum",
        )
        total.backward()
        if max_norm is not None:
            sq_ = sum(float((p.grad.double() ** 2).sum()) for p in trainable if p.grad is not None)
            c_ = max_norm / (math.sqrt(sq_) / max(n, 1) + 1e-6)
            if c_ < 1.0:
                for p in trainable:
                    if p.grad is not None:
                        p.grad.mul_(c_)
        n_tokens += n
        ce_sum += float(total.detach())
        del logits, total

    if n_tokens:
        for p in trainable:
            if p.grad is not None:
                p.grad.div_(n_tokens)

    # The regulariser is added once, after the division, so it is not scaled by N.
    reg = 0.0
    if l2 > 0:
        for p in trainable:
            reg += float((p.detach().double() ** 2).sum())
            extra = (2.0 * l2) * p.detach()
            p.grad = extra if p.grad is None else p.grad + extra

    sq = 0.0
    for p in trainable:
        if p.grad is not None:
            sq += float((p.grad.detach().double() ** 2).sum())
    norm = math.sqrt(sq)

    if max_norm is not None:
        coef = max_norm / (norm + 1e-6)
        if coef < 1.0:
            for p in trainable:
                if p.grad is not None:
                    p.grad.mul_(coef)

    optimizer.step()
    loss = (ce_sum / n_tokens if n_tokens else 0.0) + l2 * reg
    return float(loss), float(norm)
