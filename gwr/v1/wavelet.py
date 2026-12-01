"""整数 5/3 提升小波（JPEG2000 无损核），严格可逆：idwt2(dwt2(x)) == x。"""
import numpy as np


def _fwd1d(x, axis):
    x = np.moveaxis(x, axis, 0)
    even, odd = x[0::2].copy(), x[1::2].copy()
    even_next = np.concatenate([even[1:], even[-1:]], axis=0)
    d = odd - ((even + even_next) >> 1)
    d_prev = np.concatenate([d[:1], d[:-1]], axis=0)
    s = even + ((d_prev + d + 2) >> 2)
    return np.moveaxis(np.concatenate([s, d], axis=0), 0, axis)


def _inv1d(y, axis):
    y = np.moveaxis(y, axis, 0)
    n = y.shape[0] // 2
    s, d = y[:n], y[n:]
    d_prev = np.concatenate([d[:1], d[:-1]], axis=0)
    even = s - ((d_prev + d + 2) >> 2)
    even_next = np.concatenate([even[1:], even[-1:]], axis=0)
    odd = d + ((even + even_next) >> 1)
    x = np.empty((2 * n,) + y.shape[1:], dtype=y.dtype)
    x[0::2], x[1::2] = even, odd
    return np.moveaxis(x, 0, axis)


def dwt2(img, levels):
    c = img.astype(np.int64).copy()
    h, w = c.shape
    for _ in range(levels):
        blk = c[:h, :w]
        blk = _fwd1d(blk, 1)
        blk = _fwd1d(blk, 0)
        c[:h, :w] = blk
        h, w = h // 2, w // 2
    return c


def idwt2(coef, levels):
    c = coef.astype(np.int64).copy()
    H, W = c.shape
    for l in range(levels, 0, -1):
        h, w = H >> (l - 1), W >> (l - 1)
        blk = c[:h, :w]
        blk = _inv1d(blk, 0)
        blk = _inv1d(blk, 1)
        c[:h, :w] = blk
    return c


def band_list(shape, levels):
    """返回由粗到细的子带列表：(名称, 层级, 方向, 切片)。
    顺序即“生长”顺序：先 LL 骨架，再逐层补细节。"""
    H, W = shape
    hL, wL = H >> levels, W >> levels
    bands = [("LL", levels, 0, (slice(0, hL), slice(0, wL)))]
    for l in range(levels, 0, -1):
        h, w = H >> l, W >> l
        bands.append((f"HL{l}", l, 1, (slice(0, h), slice(w, 2 * w))))
        bands.append((f"LH{l}", l, 2, (slice(h, 2 * h), slice(0, w))))
        bands.append((f"HH{l}", l, 3, (slice(h, 2 * h), slice(w, 2 * w))))
    return bands


_gain_cache = {}


def synthesis_gains(shape, levels):
    """每个子带基函数的 L2 范数，用于把统一量化步长折算为各子带步长（使失真在像素域均衡）。"""
    key = (shape, levels)
    if key in _gain_cache:
        return _gain_cache[key]
    gains = {}
    amp = 1 << 16
    for name, _, _, (sy, sx) in band_list(shape, levels):
        c = np.zeros(shape, dtype=np.int64)
        cy = (sy.start + sy.stop) // 2
        cx = (sx.start + sx.stop) // 2
        c[cy, cx] = amp
        rec = idwt2(c, levels).astype(np.float64) / amp
        gains[name] = float(np.sqrt((rec ** 2).sum()))
    _gain_cache[key] = gains
    return gains
