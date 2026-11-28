import math


def variance(x):
    v = x.tolist()
    mean = math.fsum(v) / len(v)
    return math.fsum((a - mean) ** 2 for a in v) / len(v)
