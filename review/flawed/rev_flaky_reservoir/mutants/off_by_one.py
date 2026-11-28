# MUTANT: draws from [0, i) instead of [0, i].
# WHY: integers() excludes its upper end and the loop index is zero based.
def reservoir(stream, k, rng):
    out = []
    for i, item in enumerate(stream):
        if i < k:
            out.append(item)
        else:
            j = int(rng.integers(0, i))  # inclusive of i: each item survives with k / (i + 1)
            if j < k:
                out[j] = item
    return out
