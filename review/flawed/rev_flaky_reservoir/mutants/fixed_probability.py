# MUTANT: replaces with constant probability one half.
# WHY: a half-remembered version of the algorithm.
def reservoir(stream, k, rng):
    out = []
    for i, item in enumerate(stream):
        if i < k:
            out.append(item)
        else:
            j = int(rng.integers(0, 2 * k))  # inclusive of i: each item survives with k / (i + 1)
            if j < k:
                out[j] = item
    return out
