def variance(x):
    mean, m2 = 0.0, 0.0
    for n, v in enumerate(x.tolist(), 1):
        d = v - mean
        mean += d / n
        m2 += d * (v - mean)
    return m2 / len(x)
