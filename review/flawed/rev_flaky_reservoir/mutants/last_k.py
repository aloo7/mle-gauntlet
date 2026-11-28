# MUTANT: always replaces, so the tail wins.
# WHY: a ring buffer looks like a reservoir.
def reservoir(stream, k, rng):
    out = []
    for i, item in enumerate(stream):
        if i < k:
            out.append(item)
        else:
            j = int(rng.integers(0, i + 1))  # inclusive of i: each item survives with k / (i + 1)
            out[i % k] = item
    return out
