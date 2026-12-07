"""GWR v3：在 v2 之上加一层“可逆预处理搜索”。

编码：对每个候选预处理 F，先变换、再用 v2 编码，按总字节数（含 F 的描述）选最小的。
      解码：读 kind 与负载，v2 解码后按 F 的逆还原。
码流：b"GWR3" + kind(1 字节) + 负载长度(<u2) + 负载 + v2 码流

16 位（uint16 / 0..65535 的整型）走位平面拆分：
      hi = (v >> 8) & 255、lo = v & 255，两个平面各用上面的 8 位编码器压，解码后拼回。
码流：b"GWRH" + 位深(u1) + dtype(u1) + 高(<u2) + 宽(<u2) + 通道(u1)
      + 各平面码流长度(<u4 × 2C) + 各平面码流（按通道交替 hi/lo）
"""
import struct

import numpy as np

from .. import v2
from . import preproc as P

MAGIC = b"GWR3"
MAGIC_H = b"GWRH"         # 高位深（位平面拆分）
V3HDR = "<BHHBH"          # kind, 原始高, 原始宽, 原始通道, 负载长度
HDRH = "<BBHHB"           # 位深, dtype(1=uint16), 高, 宽, 通道
DTYPE_U16 = 1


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
    """按 dtype 分派：uint8 走 8 位路径；uint16 及 0..65535 的整型走位平面拆分。"""
    img = np.asarray(img)
    if img.dtype == np.uint16:
        return _wither_u16(img, delta, probe)
    if (np.issubdtype(img.dtype, np.integer) and img.dtype.itemsize > 1
            and img.size and int(img.max()) > 255):
        return _wither_u16(img, delta, probe)
    return _wither8(img, delta, probe)


def _wither8(img, delta, probe):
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


def _wither_u16(img, delta, probe):
    """位平面拆分：hi/lo 两个 uint8 平面各用 8 位编码器压。"""
    if delta > 0:
        raise ValueError("16 位路径暂只支持无损（delta=0）")
    if img.ndim == 3:
        img = img[..., :3]
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"不支持的图像形状 {img.shape}")
    if img.size and (int(img.min()) < 0 or int(img.max()) > 65535):
        raise ValueError("高位深路径要求整数值在 0..65535")
    v = img.astype(np.uint32)
    planes = []
    if v.ndim == 2:
        h, w = v.shape
        C = 1
        planes = [(v >> 8).astype(np.uint8), (v & 255).astype(np.uint8)]
    else:
        h, w, C = v.shape
        for c in range(C):
            planes.append((v[..., c] >> 8).astype(np.uint8))
            planes.append((v[..., c] & 255).astype(np.uint8))
    bits = max(1, int(v.max()).bit_length()) if v.size else 1
    streams = [_wither8(p, 0.0, probe) for p in planes]
    head = MAGIC_H + struct.pack(HDRH, bits, DTYPE_U16, h, w, C)
    lens = b"".join(struct.pack("<I", len(s)) for s in streams)
    return head + lens + b"".join(streams)


def grow(data):
    if data[:4] == MAGIC_H:
        return _grow_u16(data)
    if data[:4] != MAGIC:
        return v2.grow(data)
    hs = struct.calcsize(V3HDR)
    kind, h, w, C, n = struct.unpack(V3HDR, data[4:4 + hs])
    payload = data[4 + hs:4 + hs + n]
    stream = data[4 + hs + n:]
    shape = (h, w) if C == 1 else (h, w, C)
    return P.inverse(kind, v2.grow(stream), payload, shape)


def _grow_u16(data):
    hs = struct.calcsize(HDRH)
    _bits, _dtype, h, w, C = struct.unpack(HDRH, data[4:4 + hs])
    off = 4 + hs
    n = 2 * C
    lens = struct.unpack(f"<{n}I", data[off:off + 4 * n])
    off += 4 * n
    planes = []
    for L in lens:
        planes.append(grow(data[off:off + L]))
        off += L
    if C == 1:
        return (planes[0].astype(np.uint16) << 8) | planes[1]
    out = np.empty((h, w, C), np.uint16)
    for c in range(C):
        out[..., c] = (planes[2 * c].astype(np.uint16) << 8) | planes[2 * c + 1]
    return out


def _psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def bpp(data, img):
    return len(data) * 8 / (img.shape[0] * img.shape[1])
