"""分形（IFS / PIFS）压缩：压缩 = 寻找压缩映射 T，解压 = 迭代 x <- T(x) 求不动点。

由 Banach 不动点定理：若 T 是压缩映射（|s|<1），从任意初值迭代都收敛到唯一不动点。
这就是“解压就是求解公式”的字面实现。
"""
import math
import numpy as np

S_BITS, O_BITS = 5, 7
S_MAX = 1.0


def _isometries(b):
    """b: (..., n, n) -> (..., 8, n, n) 8 种旋转/翻转。"""
    out = []
    for k in range(4):
        r = np.rot90(b, k, axes=(-2, -1))
        out.append(r)
        out.append(np.flip(r, axis=-1))
    return np.stack(out, axis=-3)


def _apply_iso(b, idx):
    r = np.rot90(b, idx // 2)
    return np.flip(r, axis=-1) if idx % 2 else r


def _qs(s):
    lv = (1 << S_BITS) - 1
    qi = np.clip(np.rint((s + S_MAX) / (2 * S_MAX) * lv), 0, lv).astype(np.int64)
    return qi, qi / lv * 2 * S_MAX - S_MAX


def _qo(o):
    lv = (1 << O_BITS) - 1
    qi = np.clip(np.rint((o + 255) / 510 * lv), 0, lv).astype(np.int64)
    return qi, qi / lv * 510 - 255


def _domain_pool(img, R):
    D = 2 * R
    H, W = img.shape
    step = R
    ys = list(range(0, H - D + 1, step))
    xs = list(range(0, W - D + 1, step))
    small = img.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))      # 下采样 2x
    doms = np.stack([small[y // 2:y // 2 + R, x // 2:x // 2 + R] for y in ys for x in xs])
    pos = [(y, x) for y in ys for x in xs]
    return _isometries(doms).reshape(-1, R, R), pos


def encode(img, R=8):
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    pool, pos = _domain_pool(img, R)                   # (Nd*8, R, R)
    n = R * R
    Dm = pool.reshape(len(pool), n)
    sd, sdd = Dm.sum(1), (Dm ** 2).sum(1)
    ranges = img.reshape(H // R, R, W // R, R).transpose(0, 2, 1, 3).reshape(-1, n)
    codes = np.zeros((len(ranges), 3), dtype=np.int64)      # 域索引(含等距), qs, qo
    chunk = 256
    for c0 in range(0, len(ranges), chunk):
        Rm = ranges[c0:c0 + chunk]
        sr, srr = Rm.sum(1), (Rm ** 2).sum(1)
        sdr = Rm @ Dm.T                                         # (c, Nd)
        den = n * sdd - sd ** 2
        s = np.where(den[None] > 1e-9, (n * sdr - sd[None] * sr[:, None]) / np.maximum(den[None], 1e-9), 0.0)
        qsi, s = _qs(s)
        o = (sr[:, None] - s * sd[None]) / n
        qoi, o = _qo(o)
        err = (srr[:, None] + s ** 2 * sdd[None] + n * o ** 2
               - 2 * s * sdr - 2 * o * sr[:, None] + 2 * s * o * sd[None])
        best = err.argmin(1)
        ar = np.arange(len(Rm))
        codes[c0:c0 + chunk] = np.stack([best, qsi[ar, best], qoi[ar, best]], 1)
    nbits = math.ceil(math.log2(len(pool))) + S_BITS + O_BITS
    meta = dict(H=H, W=W, R=R, pos=pos)
    return codes, meta, len(codes) * nbits + 64


def decode(codes, meta, iters=12, x0=None, return_trace=False):
    H, W, R = meta["H"], meta["W"], meta["R"]
    pos = meta["pos"]
    slv, olv = (1 << S_BITS) - 1, (1 << O_BITS) - 1
    x = np.full((H, W), 128.0) if x0 is None else x0.astype(np.float64)
    trace = [x.copy()]
    nr = W // R
    for _ in range(iters):
        small = x.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
        new = np.empty_like(x)
        for i, (di, qs, qo) in enumerate(codes):
            d, iso = divmod(int(di), 8)
            y, xx = pos[d]
            blk = _apply_iso(small[y // 2:y // 2 + R, xx // 2:xx // 2 + R], iso)
            s = qs / slv * 2 * S_MAX - S_MAX
            o = qo / olv * 510 - 255
            ry, rx = divmod(i, nr)
            new[ry * R:(ry + 1) * R, rx * R:(rx + 1) * R] = s * blk + o
        x = np.clip(new, 0, 255)
        trace.append(x.copy())
    return (x, trace) if return_trace else x
