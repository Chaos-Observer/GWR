"""GWR v3：在 v2 之上加一层“可逆预处理搜索”。

编码：对每个候选预处理 F，先变换、再用 v2 编码，按总字节数（含 F 的描述）选最小的。
      解码：读 kind 与负载，v2 解码后按 F 的逆还原。
码流：b"GWR3" + kind(1 字节) + 负载长度(<u2) + 负载 + v2 码流
"""
import struct

import numpy as np

from .. import v2
from . import preproc as P

MAGIC = b"GWR3"
V3HDR = "<BHHBH"          # kind, 原始高, 原始宽, 原始通道, 负载长度


def _encode(data, delta):
    """有损时在 v2 的像素域/小波域两条路径里取体积较小者。

    v2 的 J 准则会在 Δ 增大时切到体积更大的小波路径（ui、mandelbrot 实测），
    使体积随 Δ 非单调。这里按体积选路，保证给定数据的有损体积随 Δ 不增。
    """
    if delta <= 0:
        return v2.wither(data, delta)
    a = v2.wither(data, delta, mode="spatial")
    b = v2.wither(data, delta, mode="wavelet")
    return a if len(a) <= len(b) else b


def wither(img, delta=0.0, probe=True):
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., :3]
    cands = P.candidates(img, lossy=delta > 0) if probe else [(P.NONE, img, b"")]
    best = None
    base_psnr = None
    for kind, data, payload in cands:
        stream = _encode(data, delta)
        total = len(payload) + len(stream)
        gain = 0.0
        if delta > 0:
            gain = _psnr(P.inverse(kind, v2.grow(stream), payload, img.shape), img) - (base_psnr or 0)
        if best is None:
            base_psnr = _psnr(P.inverse(kind, v2.grow(stream), payload, img.shape), img) if delta > 0 else 99.0
            best = (total, kind, payload, stream)
            continue
        ok = delta <= 0 or gain >= -0.3
        if ok and total < best[0]:
            best = (total, kind, payload, stream)
    _, kind, payload, stream = best
    h, w = img.shape[:2]
    C = 1 if img.ndim == 2 else img.shape[2]
    return MAGIC + struct.pack(V3HDR, kind, h, w, C, len(payload)) + payload + stream


def grow(data):
    if data[:4] != MAGIC:
        return v2.grow(data)
    hs = struct.calcsize(V3HDR)
    kind, h, w, C, n = struct.unpack(V3HDR, data[4:4 + hs])
    payload = data[4 + hs:4 + hs + n]
    stream = data[4 + hs + n:]
    shape = (h, w) if C == 1 else (h, w, C)
    return P.inverse(kind, v2.grow(stream), payload, shape)


def _psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def bpp(data, img):
    return len(data) * 8 / (img.shape[0] * img.shape[1])
