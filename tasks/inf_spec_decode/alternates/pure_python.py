"""Alternate: no NumPy arrays in the logic. Running sums, early exits and a flat loop.

Where the reference builds cumulative sums and searches them, this walks the weights once with a
running float and stops at the first crossing. It also never forms the residual vector: it asks for
`max(p - q, 0)` one entry at a time while it scans.
"""


def _scan(weight_at, size, t):
    acc, last_positive = 0.0, -1
    for i in range(size):
        w = weight_at(i)
        acc += w
        if w > 0:
            last_positive = i
        if acc > t:
            return i
    return last_positive


def speculative_step(target_fn, draft_fn, prefix, gamma, rng, stop_token=None):
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    context = [int(t) for t in prefix]
    drafts, rows = [], []
    for _ in range(gamma):
        q = [float(v) for v in draft_fn(list(context))]
        rows.append(q)
        tok = _scan(q.__getitem__, len(q), rng.random())
        drafts.append(tok)
        context.append(tok)
    base = context[: len(context) - gamma]
    p_all = target_fn([base + drafts[:i] for i in range(gamma + 1)])
    p_rows = [[float(v) for v in row] for row in p_all]

    out = []
    for i in range(gamma):
        x, q, p = drafts[i], rows[i], p_rows[i]
        u = rng.random()
        if not u * q[x] < p[x]:
            total = 0.0
            for j in range(len(p)):
                total += max(p[j] - q[j], 0.0)
            u2 = rng.random()
            if total > 0:
                out.append(_scan(lambda j, p=p, q=q: max(p[j] - q[j], 0.0), len(p), u2 * total))
            else:
                out.append(_scan(p.__getitem__, len(p), u2))
            return out
        out.append(x)
        if x == stop_token:
            return out
    p = p_rows[gamma]
    out.append(_scan(p.__getitem__, len(p), rng.random()))
    return out
