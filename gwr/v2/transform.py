"""v2 变换层：颜色变换、任意尺寸填充、整数 5/3（无损）与浮点 CDF 9/7（有损）小波。"""
import numpy as np

# ---------------- 颜色 ----------------

def ycocg_r_fwd(rgb):
    """可逆 YCoCg-R（整数，无损）。"""
    r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    y = t + (cg >> 1)
    return [y, co, cg]


def ycocg_r_inv(ch):
    y, co, cg = ch
    t = y - (cg >> 1)
    g = cg + t
    b = t - (co >> 1)
    r = b + co
    return np.stack([r, g, b], -1)


def ycocg_fwd_f(rgb):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    return [0.25 * r + 0.5 * g + 0.25 * b, 0.5 * r - 0.5 * b, -0.25 * r + 0.5 * g - 0.25 * b]


def ycocg_inv_f(ch):
    y, co, cg = ch
    return np.stack([y + co - cg, y + cg, y - co - cg], -1)


# ---------------- 尺寸 ----------------

def auto_levels(h, w, max_levels=6, min_ll=8):
    lv = 0
    while lv < max_levels and min(h, w) >> (lv + 1) >= min_ll:
        lv += 1
    return max(lv, 1)


def pad_to(x, levels):
    """对称填充到 2^levels 的倍数。"""
    m = 1 << levels
    h, w = x.shape
    H, W = -(-h // m) * m, -(-w // m) * m
    if (H, W) == (h, w):
        return x
    return np.pad(x, ((0, H - h), (0, W - w)), mode="symmetric")


# ---------------- 5/3 整数 ----------------

def _f53(x):
    e, o = x[0::2].copy(), x[1::2].copy()
    en = np.concatenate([e[1:], e[-1:]])
    d = o - ((e + en) >> 1)
    dp = np.concatenate([d[:1], d[:-1]])
    return np.concatenate([e + ((dp + d + 2) >> 2), d])


def _i53(y):
    n = y.shape[0] // 2
    s, d = y[:n], y[n:]
    dp = np.concatenate([d[:1], d[:-1]])
    e = s - ((dp + d + 2) >> 2)
    en = np.concatenate([e[1:], e[-1:]])
    x = np.empty_like(y)
    x[0::2], x[1::2] = e, d + ((e + en) >> 1)
    return x


# ---------------- 9/7 浮点（CDF，提升实现，对称延拓） ----------------
_A, _B, _G, _D, _K = -1.586134342, -0.05298011854, 0.8829110762, 0.4435068522, 1.149604398


def _f97(x):
    x = x.astype(np.float64).copy()
    e, o = x[0::2], x[1::2]
    o += _A * (e + np.concatenate([e[1:], e[-1:]]))
    e += _B * (o + np.concatenate([o[:1], o[:-1]]))
    o += _G * (e + np.concatenate([e[1:], e[-1:]]))
    e += _D * (o + np.concatenate([o[:1], o[:-1]]))
    return np.concatenate([e * _K, o / _K])


def _i97(y):
    n = y.shape[0] // 2
    e, o = y[:n] / _K, y[n:] * _K
    e = e - _D * (o + np.concatenate([o[:1], o[:-1]]))
    o = o - _G * (e + np.concatenate([e[1:], e[-1:]]))
    e = e - _B * (o + np.concatenate([o[:1], o[:-1]]))
    o = o - _A * (e + np.concatenate([e[1:], e[-1:]]))
    x = np.empty_like(y, dtype=np.float64)
    x[0::2], x[1::2] = e, o
    return x


def _apply(f, blk, axis):
    return np.moveaxis(f(np.moveaxis(blk, axis, 0)), 0, axis)


def dwt2(x, levels, lossless):
    f = _f53 if lossless else _f97
    c = x.astype(np.int64 if lossless else np.float64).copy()
    h, w = c.shape
    for _ in range(levels):
        c[:h, :w] = _apply(f, _apply(f, c[:h, :w], 1), 0)
        h, w = h // 2, w // 2
    return c


def idwt2(c, levels, lossless):
    f = _i53 if lossless else _i97
    c = c.copy()
    H, W = c.shape
    for l in range(levels, 0, -1):
        h, w = H >> (l - 1), W >> (l - 1)
        c[:h, :w] = _apply(f, _apply(f, c[:h, :w], 0), 1)
    return c


def bands(shape, levels):
    """由粗到细：(名称, 层, 方向0..3, 切片)。方向 0=LL 1=HL 2=LH 3=HH。"""
    H, W = shape
    out = [("LL", levels, 0, (slice(0, H >> levels), slice(0, W >> levels)))]
    for l in range(levels, 0, -1):
        h, w = H >> l, W >> l
        out += [(f"HL{l}", l, 1, (slice(0, h), slice(w, 2 * w))),
                (f"LH{l}", l, 2, (slice(h, 2 * h), slice(0, w))),
                (f"HH{l}", l, 3, (slice(h, 2 * h), slice(w, 2 * w)))]
    return out


_gain = {}


def band_gains(shape, levels, lossless):
    """各子带合成基的 L2 范数，用于把像素域步长折算到子带。"""
    key = (shape, levels, lossless)
    if key not in _gain:
        g = {}
        for name, _, _, (sy, sx) in bands(shape, levels):
            c = np.zeros(shape)
            c[(sy.start + sy.stop) // 2, (sx.start + sx.stop) // 2] = 1.0
            g[name] = float(np.sqrt((idwt2(c, levels, False) ** 2).sum()))
        _gain[key] = g
    return _gain[key]
