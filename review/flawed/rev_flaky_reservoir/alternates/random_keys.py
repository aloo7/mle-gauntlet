def reservoir(stream, k, rng):
    keyed = [(float(rng.random()), i, item) for i, item in enumerate(stream)]
    return [item for _, _, item in sorted(keyed)[:k]]
