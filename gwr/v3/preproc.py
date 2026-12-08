"""可逆预处理层：把图像变换成更适合压缩的表示，解码时精确还原。

统一形式是可逆提升：
    压缩 r = x ⊖ P(已处理数据)
    解压 x = r ⊕ P(已还原数据)
P 可以是任意函数（MED 预测、XOR 规则、周期平铺、调色板），可逆性不依赖 P。

每个候选返回 (kind, 变换后数据, 头部负载字节)，解码端按 kind 逆转。
"""
import struct

import numpy as np
from numba import njit

NONE, PERIOD, PALETTE, REMAP, MEDLIFT, XORLIFT, CARULE, PREDBANK, PROCEDURAL = 0, 1, 2, 3, 4, 5, 6, 7, 8
NAMES = {NONE: "原始", PERIOD: "周期平铺", PALETTE: "调色板", REMAP: "值域压紧",
         MEDLIFT: "MED 提升", XORLIFT: "XOR 提升", CARULE: "元胞规则", PREDBANK: "预测器库",
         PROCEDURAL: "程序化生成"}


# ---------------------------------------------------------------- 周期
def find_period(img, max_p=128):
    h, w = img.shape[:2]
    for py in range(1, min(h, max_p) + 1):
        if h % py or not np.array_equal(img[py:], img[:-py]):
            continue
        for px in range(1, min(w, max_p) + 1):
            if w % px == 0 and np.array_equal(img[:, px:], img[:, :-px]):
                return py, px
    return None


# ---------------------------------------------------------------- 二值 XOR
@njit(cache=True)
def _xor_inv(res, out):
    h, w = res.shape
    for y in range(h):
        for x in range(w):
            v = res[y, x]
            if x:
                v ^= out[y, x - 1]
            if y:
                v ^= out[y - 1, x]
            out[y, x] = v


@njit(cache=True)
def _med_inv(res, out):
    h, w = res.shape
    for y in range(h):
        for x in range(w):
            if y == 0 and x == 0:
                pred = 0
            elif y == 0:
                pred = out[y, x - 1]
            elif x == 0:
                pred = out[y - 1, x]
            else:
                a = out[y, x - 1]
                b = out[y - 1, x]
                c = out[y - 1, x - 1]
                mx, mn = (a, b) if a > b else (b, a)
                pred = mn if c >= mx else (mx if c <= mn else a + b - c)
            out[y, x] = (res[y, x] + pred) & 255


def _med_fwd(a):
    a = a.astype(np.int64)
    p = np.pad(a, ((1, 0), (1, 1)))
    w, n, nw = p[1:, :-2], p[:-1, 1:-1], p[:-1, :-2]
    mx, mn = np.maximum(w, n), np.minimum(w, n)
    pred = np.where(nw >= mx, mn, np.where(nw <= mn, mx, w + n - nw))
    pred[0, 0] = 0
    pred[0, 1:] = a[0, :-1]
    pred[1:, 0] = a[:-1, 0]
    return ((a - pred) & 255).astype(np.uint8)


@njit(cache=True)
def _ca_build(b, table_op, out):
    """按 (左, 上) 查表重建整张二值图；out 先放首行首列。"""
    h, w = out.shape
    for y in range(1, h):
        for x in range(1, w):
            out[y, x] = table_op[out[y, x - 1] * 2 + out[y - 1, x]]


def _ca_detect(img):
    """若整张二值图满足“当前位 = f(左, 上)”，返回规则表与边界，否则 None。"""
    u = np.unique(img)
    if len(u) != 2:
        return None
    b = (img == u[1]).astype(np.uint8)
    left = np.zeros_like(b); left[:, 1:] = b[:, :-1]
    up = np.zeros_like(b); up[1:, :] = b[:-1, :]
    key = left * 2 + up
    k, v = key[1:, 1:].ravel(), b[1:, 1:].ravel()
    table = np.zeros(4, np.uint8)
    for kk in range(4):
        vals = v[k == kk]
        if len(vals) and vals.min() != vals.max():
            return None                       # 同一邻域出现两种输出，规则不存在
        if len(vals):
            table[kk] = vals[0]
    # 验证：按规则重建必须与原图逐像素一致
    out = np.zeros_like(b)
    out[0] = b[0]; out[:, 0] = b[:, 0]
    _ca_build(b, table, out)
    if not (out == b).all():
        return None
    tb = int(table[0]) | int(table[1]) << 1 | int(table[2]) << 2 | int(table[3]) << 3
    row, col = b[0], b[:, 0]
    if not row.any() and not col.any():
        bnd = b"\x00"
    elif row.all() and col.all():
        bnd = b"\x01"
    else:
        bnd = b"\x02" + np.packbits(row).tobytes() + np.packbits(col).tobytes()
    payload = bytes([int(u[0]), int(u[1]), tb]) + bnd
    return CARULE, np.zeros((2, 2), np.uint8), payload


# ---------------------------------------------------------------- 预测器库
PR_BS = 16          # 预测器选择块尺寸
PR_N = 8            # 预测器个数


@njit(cache=True)
def _pred_one(pid, w, n, nw, ne):
    """单个预测器：全部因果邻居，int32 计算后裁剪到 [0,255]。"""
    if pid == 0:                       # W
        p = w
    elif pid == 1:                     # N
        p = n
    elif pid == 2:                     # (W+N)//2
        p = (w + n) // 2
    elif pid == 3:                     # MED / LOCO-I
        if w > n:
            mx, mn = w, n
        else:
            mx, mn = n, w
        if nw >= mx:
            p = mn
        elif nw <= mn:
            p = mx
        else:
            p = w + n - nw
    elif pid == 4:                     # Paeth
        q = w + n - nw
        pa, pb, pc = abs(q - w), abs(q - n), abs(q - nw)
        if pa <= pb and pa <= pc:
            p = w
        elif pb <= pc:
            p = n
        else:
            p = q
    elif pid == 5:                     # W+N-NW
        p = w + n - nw
    elif pid == 6:                     # (2W+N+NW)//3
        p = (2 * w + n + nw) // 3
    else:                              # (W+2N+NE)//3
        p = (w + 2 * n + ne) // 3
    if p < 0:
        return 0
    if p > 255:
        return 255
    return p


@njit(cache=True)
def _predbank_inv_plane(res, ids, out, bs):
    """按块光栅、块内按列解码。只用 out 中已还原的像素，不碰原图。"""
    h, w = res.shape
    nby, nbx = ids.shape
    for by in range(nby):
        for bx in range(nbx):
            pid = ids[by, bx]
            y0 = by * bs
            y1 = min(y0 + bs, h)
            x0 = bx * bs
            x1 = min(x0 + bs, w)
            for x in range(x0, x1):
                for y in range(y0, y1):
                    wv = out[y, x - 1] if x > 0 else 0
                    nv = out[y - 1, x] if y > 0 else 0
                    nwv = out[y - 1, x - 1] if (x > 0 and y > 0) else 0
                    # 列优先时右上邻 (x+1,y-1) 尚未还原，因果回退为上方值
                    nev = nv
                    out[y, x] = (res[y, x] + _pred_one(pid, wv, nv, nwv, nev)) & 255


def _plane_preds(a):
    """一次算齐 8 个预测器（int32，裁剪到 [0,255]）。"""
    a = a.astype(np.int32)
    w = np.zeros_like(a); w[:, 1:] = a[:, :-1]
    n = np.zeros_like(a); n[1:, :] = a[:-1, :]
    nw = np.zeros_like(a); nw[1:, 1:] = a[:-1, :-1]
    ne = n                             # 与解码端一致：NE 因果回退为 N
    p = np.empty((PR_N,) + a.shape, np.int32)
    p[0] = w
    p[1] = n
    p[2] = (w + n) // 2
    mx, mn = np.maximum(w, n), np.minimum(w, n)
    p[3] = np.where(nw >= mx, mn, np.where(nw <= mn, mx, w + n - nw))
    q = w + n - nw
    pa, pb, pc = np.abs(q - w), np.abs(q - n), np.abs(q - nw)
    p[4] = np.where((pa <= pb) & (pa <= pc), w, np.where(pb <= pc, n, q))
    p[5] = q
    p[6] = (2 * w + n + nw) // 3
    p[7] = (w + 2 * n + ne) // 3
    np.clip(p, 0, 255, out=p)
    return p


def _predbank_fwd_plane(a):
    """逐 16x16 块选残差绝对值之和最小的预测器；返回 (残差 uint8, 块 id)。"""
    h, w = a.shape
    a32 = a.astype(np.int32)
    p = _plane_preds(a)
    nby, nbx = -(-h // PR_BS), -(-w // PR_BS)
    ids = np.zeros((nby, nbx), np.uint8)
    res = np.empty((h, w), np.uint8)
    for by in range(nby):
        y0 = by * PR_BS
        y1 = min(y0 + PR_BS, h)
        for bx in range(nbx):
            x0 = bx * PR_BS
            x1 = min(x0 + PR_BS, w)
            blk = a32[y0:y1, x0:x1]
            best_cost, best_k = None, 0
            for k in range(PR_N):
                cost = int(np.abs(blk - p[k, y0:y1, x0:x1]).sum())
                if best_cost is None or cost < best_cost:
                    best_cost, best_k = cost, k
            ids[by, bx] = best_k
            res[y0:y1, x0:x1] = ((blk - p[best_k, y0:y1, x0:x1]) & 255).astype(np.uint8)
    return res, ids


def _predbank_payload(ids_list, bs):
    nby, nbx = ids_list[0].shape
    head = struct.pack("<BHHB", bs, nby, nbx, len(ids_list))
    return head + b"".join(ids.tobytes() for ids in ids_list)


def _predbank_fwd(img):
    if img.ndim == 2:
        res, ids = _predbank_fwd_plane(img)
        return res, _predbank_payload([ids], PR_BS)
    planes = [_predbank_fwd_plane(img[..., c]) for c in range(img.shape[2])]
    data = np.stack([r for r, _ in planes], axis=-1)
    return data, _predbank_payload([ids for _, ids in planes], PR_BS)


def _predbank_inv(data, payload):
    bs, nby, nbx, C = struct.unpack("<BHHB", payload[:6])
    n = nby * nbx
    ids_all = np.frombuffer(payload[6:6 + C * n], np.uint8)
    if data.ndim == 2:
        out = np.zeros(data.shape, np.uint8)
        ids = ids_all[:n].reshape(nby, nbx)
        _predbank_inv_plane(np.ascontiguousarray(data), ids, out, bs)
        return out
    out = np.empty(data.shape, np.uint8)
    h, w = data.shape[:2]
    for c in range(C):
        ids = ids_all[c * n:(c + 1) * n].reshape(nby, nbx)
        plane = np.zeros((h, w), np.uint8)
        _predbank_inv_plane(np.ascontiguousarray(data[..., c]), ids, plane, bs)
        out[..., c] = plane
    return out


# ---------------------------------------------------------------- 候选
def candidates(img, lossy=False):
    """返回 [(kind, data, payload)]，payload 是解码所需的头部字节。"""
    out = [(NONE, img, b"")]
    h, w = img.shape[:2]

    per = find_period(img)
    if per:
        py, px = per
        out.append((PERIOD, np.ascontiguousarray(img[:py, :px]), np.array([py, px], "<u2").tobytes()))

    if img.ndim == 3:
        # 有损时不做索引域预处理：索引值随 delta 量化会让画质塌陷且体积反弹
        if not lossy:
            flat = img.reshape(-1, 3)
            cols = np.unique(flat, axis=0)
            if len(cols) <= 256:
                lut = np.zeros((256, 256, 256), np.int16)
                idx = np.zeros(flat.shape[0], np.int64)
                for i, c in enumerate(cols):
                    lut[c[0], c[1], c[2]] = i
                idx = lut[flat[:, 0], flat[:, 1], flat[:, 2]]
                out.append((PALETTE, idx.reshape(h, w).astype(np.uint8),
                            struct.pack("<HB", len(cols), 3) + cols.astype(np.uint8).tobytes()))
            out.append((PREDBANK,) + _predbank_fwd(img))
    else:
        u = np.unique(img)
        if not lossy:
            if len(u) <= 64:
                lut = np.zeros(256, np.uint8)
                lut[u] = np.arange(len(u), dtype=np.uint8)
                out.append((PALETTE, lut[img], struct.pack("<HB", len(u), 1) + u.astype(np.uint8).tobytes()))
            elif len(u) < 256:
                lut = np.zeros(256, np.uint8)
                lut[u] = np.arange(len(u), dtype=np.uint8)
                out.append((REMAP, lut[img], struct.pack("<HB", len(u), 1) + u.astype(np.uint8).tobytes()))
        if len(u) == 2:
            bit = (img == u[1]).astype(np.uint8)
            left = np.zeros_like(bit); left[:, 1:] = bit[:, :-1]
            up = np.zeros_like(bit); up[1:, :] = bit[:-1, :]
            out.append((XORLIFT, bit ^ left ^ up, u.astype(np.uint8).tobytes()))
        if not lossy:
            out.append((MEDLIFT, _med_fwd(img), b""))
            out.append((PREDBANK,) + _predbank_fwd(img))
        ca = _ca_detect(img)
        if ca is not None:
            out.append(ca)

    # 尝试程序化逆向合成（NS-GWR 程序化生成器）
    try:
        from ..procedural.synthesizer import synthesize_program
        synth_res = synthesize_program(img)
        if synth_res is not None:
            prog, is_exact, res = synth_res
            payload = prog.to_bytes()
            if is_exact:
                # 确定性完全精确生成：残差为微型 2x2 全零占位，体积基本仅由 payload 决定
                out.append((PROCEDURAL, np.zeros((2, 2), np.uint8), payload))
            elif res is not None:
                out.append((PROCEDURAL, res, payload))
    except Exception:
        pass

    return out


def inverse(kind, data, payload, shape):
    """把预处理后的数据还原成原图。shape 为原始 (h,w) 或 (h,w,3)。"""
    if kind == NONE:
        return data
    if kind == PERIOD:
        py, px = (int(v) for v in np.frombuffer(payload[:4], "<u2"))
        return np.tile(data, (-(-shape[0] // py), -(-shape[1] // px)) + ((1,) if data.ndim == 3 else ()))[:shape[0], :shape[1]]
    if kind in (PALETTE, REMAP):
        n, C = struct.unpack("<HB", payload[:3])
        pal = np.frombuffer(payload[3:3 + n * C], np.uint8)
        idx = np.clip(data, 0, n - 1)          # 有损模式下解码值可能越界
        if C > 1:
            return pal.reshape(-1, C)[idx]
        return pal[idx]
    if kind == MEDLIFT:
        out = np.zeros(data.shape, np.int64)
        _med_inv(np.ascontiguousarray(data), out)
        return out.astype(np.uint8)
    if kind == PREDBANK:
        return _predbank_inv(data, payload)
    if kind == XORLIFT:
        vals = np.frombuffer(payload[:2], np.uint8)
        bit = np.zeros(data.shape, np.uint8)
        _xor_inv(np.ascontiguousarray(data), bit)
        return np.where(bit == 1, vals[1], vals[0]).astype(np.uint8)
    if kind == CARULE:
        u0, u1, tb = payload[0], payload[1], payload[2]
        table = np.array([(tb >> i) & 1 for i in range(4)], np.uint8)
        h, w = shape[:2]
        mode = payload[3]
        b = np.zeros((h, w), np.uint8)
        if mode == 2:
            nr, nc = (w + 7) // 8, (h + 7) // 8
            b[0] = np.unpackbits(np.frombuffer(payload[4:4 + nr], np.uint8))[:w]
            b[:, 0] = np.unpackbits(np.frombuffer(payload[4 + nr:4 + nr + nc], np.uint8))[:h]
        elif mode == 1:
            b[0] = 1; b[:, 0] = 1
        _ca_build(b, table, b)
        return np.where(b == 1, u1, u0).astype(np.uint8)
    if kind == PROCEDURAL:
        from ..procedural.vm import execute_program
        base = execute_program(payload, shape)
        if data.shape == shape:
            return ((base.astype(np.int16) + data.astype(np.int16)) & 255).astype(np.uint8)
        return base
    raise ValueError(kind)
