# MUTANT: never replaces anything.
# WHY: the condition was inverted.
def reservoir(stream, k, rng):
    out = []
    for i, item in enumerate(stream):
        if i < k:
            out.append(item)
        else:
            j = int(rng.integers(0, i + 1))  # inclusive of i: each item survives with k / (i + 1)
            if j < 0:
                out[j] = item
    return out
