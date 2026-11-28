import numpy as np


def variance(x):
    return float((x**2).mean() - x.mean() ** 2)
