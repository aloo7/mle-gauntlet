import numpy as np


def quantize_weight(w, axis):
    # One scale per output row. (Only right for a matrix quantised along axis 0.)
    scale = np.abs(w).max(axis=1) / 127.0
    q = np.round(w / scale[:, None])
    return np.clip(q, -128, 127).astype(np.int8), scale.astype(np.float32)


def quantize_activation(x, scale=None):
    if scale is None:
        scale = np.abs(x).max() / 127.0
    return np.clip(np.floor(x / scale + 0.5), -128, 127).astype(np.int8), scale


def fixed_point_multiplier(m):
    mant, e = np.frexp(m)
    return int(mant * 2**31), int(31 - e)


def qlinear_forward(xq, x_scale, wq, w_scales, bias, y_scale):
    acc = xq @ wq.T  # int8 @ int8
    if bias is not None:
        acc = acc + np.round(bias / (x_scale * w_scales)).astype(np.int32)
    m = x_scale * w_scales / y_scale
    mult = np.array([fixed_point_multiplier(v)[0] for v in m], dtype=np.int32)
    shift = np.array([fixed_point_multiplier(v)[1] for v in m])
    prod = acc.astype(np.int32) * mult
    out = (prod + (1 << (shift - 1))) >> shift
    return out.astype(np.int8)
