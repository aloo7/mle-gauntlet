"""Alternate: keep the (x, y) tensors, count N first, then weight every micro-batch by 1 / N and
collect gradients with torch.autograd.grad into a dictionary instead of using .backward()."""

import math

import torch


def train_step(model, batches, optimizer, max_norm=None, *, ignore_index=-100, l2=0.0):
    if max_norm is not None and not max_norm > 0:
        raise ValueError("max_norm")
    if not l2 >= 0:
        raise ValueError("l2")
    batches = list(batches)  # tensors only: no graph is kept
    n_total = sum(int((y != ignore_index).sum()) for _, y in batches)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    acc = {}
    ce = 0.0
    for x, y in batches:
        n = int((y != ignore_index).sum())
        if n == 0:
            continue
        logits = model(x)
        logp = torch.log_softmax(logits.reshape(-1, logits.shape[-1]), dim=-1)
        flat = y.reshape(-1)
        keep = flat != ignore_index
        picked = logp[torch.arange(flat.numel()), flat.clamp(min=0, max=logits.shape[-1] - 1)]
        part = -(picked * keep).sum() / n_total
        used = list(trainable)
        grads = torch.autograd.grad(part, used, allow_unused=True)
        for p, g in zip(used, grads, strict=True):
            if g is not None:
                acc[p] = g if p not in acc else acc[p] + g
        ce += float(part.detach())
    reg = 0.0
    if l2 > 0:
        for p in trainable:
            reg += float((p.detach().double() ** 2).sum())
            g = 2.0 * l2 * p.detach()
            acc[p] = g if p not in acc else acc[p] + g
    for p in model.parameters():
        p.grad = acc.get(p)
    norm = math.sqrt(sum(float(torch.linalg.vector_norm(g.double())) ** 2 for g in acc.values()))
    if max_norm is not None:
        coef = max_norm / (norm + 1e-6)
        if coef < 1.0:
            for g in acc.values():
                g.mul_(coef)
    optimizer.step()
    return ce + l2 * reg, norm
