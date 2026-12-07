"""集合压缩 API：把一批同尺寸图像压成一个自描述字节流。

    wither_set(images, delta=0) -> bytes
    grow_set(blob) -> list[np.ndarray]

编码：
    每帧同时计算两种候选体积并取小：
      mode=1（intra）：该帧直接用 v3 独立压缩，不存 MV；
      mode=0（inter）：在 BT.601 亮度平面上做 16×16 块匹配
                       （ZSAD 搜索 ±4，并始终保留 MV=(0,0) 候选，按实际残差
                       SAD 逐块取小），残差 r_i = (x_i − warp(x_{i-1}, MV)) mod 256
                       有两种表示，逐帧取 v3 体积较小者并写 resid_mode：
                         resid_mode=0：直接压 r
                         resid_mode=1：锯齿（zigzag）双射后压
                           d = r if r < 128 else r - 256（有符号差, [-128,127]）
                           u = 2d (d>=0) / -2d-1 (d<0)，双射到 [0,255]
                           解码按逆映射恢复 r = d mod 256
                       MV 每块 2 字节（int8 dy, int8 dx）如实计入。
    首帧无参考，必为 intra。因每帧取 min(inter, intra)，集合总体积绝不大于
    「全部帧独立压缩之和 + 固定头部」。

码流（全部小端）：
    b"GWRS" | version(u1=3) | block(u1) | h(u2) | w(u2) | C(u1) | n(u4)
    frame[i] : mode(u1)
        mode=1 intra : len(u4) + v3 码流(原图)
        mode=0 inter : resid_mode(u1) + MV 原始字节（nby·nbx·2）
                       + len(u4) + v3 码流(残差)
其中 nby = ceil(h/block)、nbx = ceil(w/block)，C=1 灰度 / C=3 彩色。
固定头部 = 15 B 集合头 + 每帧 5 B（mode 1 B + 长度 4 B）；inter 帧另加 1 B
resid_mode（该字节被逐帧取小吸收，不破坏「不劣于独立压缩」上界）。
"""
import struct

import numpy as np

from . import v3

MAGIC = b"GWRS"
VERSION = 3
BLOCK = 16
SEARCH = 4
MODE_INTER = 0
MODE_INTRA = 1
RESID_MOD256 = 0
RESID_ZIGZAG = 1
SET_HDR = "<4sBBHHBI"          # magic, version, block, h, w, C, n
FRAME_LEN = "<I"
MODE = "<B"


# ---------------------------------------------------------------- 基础运算
def _diff_u8(cur, prev):
    return ((cur.astype(np.int16) - prev.astype(np.int16)) % 256).astype(np.uint8)


def _add_u8(diff, prev):
    return ((diff.astype(np.int16) + prev.astype(np.int16)) % 256).astype(np.uint8)


def _zigzag_residual(resid):
    """mod 256 残差 → 锯齿（zigzag）uint8 双射。

    r ∈ [0,255] → d = r if r < 128 else r - 256（有符号差, [-128,127]）
                → u = 2d (d>=0) 或 -2d-1 (d<0)，双射到 [0,255]。
    小负差 −1 映射为 1（而非 255），不破坏后续空间预测。
    """
    d = resid.astype(np.int16)
    d = np.where(d < 128, d, d - 256)
    u = np.where(d >= 0, 2 * d, -2 * d - 1)
    return u.astype(np.uint8)


def _unzigzag_residual(u):
    """锯齿 uint8 逆映射回 mod 256 残差（_zigzag_residual 的逆）。"""
    u = u.astype(np.int16)
    d = np.where((u & 1) == 0, u >> 1, -((u + 1) >> 1))
    return (d % 256).astype(np.uint8)


def _luma(img):
    """亮度平面（int16）；彩色用 BT.601 权重。"""
    if img.ndim == 2:
        return img.astype(np.int16)
    a = img.astype(np.int32)
    return ((299 * a[..., 0] + 587 * a[..., 1] + 114 * a[..., 2] + 500) // 1000
            ).astype(np.int16)


def _padded_dims(shape):
    H, W = shape[:2]
    Hp = ((H + BLOCK - 1) // BLOCK) * BLOCK
    Wp = ((W + BLOCK - 1) // BLOCK) * BLOCK
    return H, W, Hp, Wp


# ---------------------------------------------------------------- 块匹配
def _gather_block_sad(windows, cur_blocks, dyv, dxv, Hp, Wp):
    """按每块运动矢量从搜索窗口取候选块，返回逐块普通 SAD。"""
    nby, nbx = cur_blocks.shape[:2]
    sad = np.empty((nby, nbx), dtype=np.int32)
    for dy in range(-SEARCH, SEARCH + 1):
        mrow = dyv == dy
        if not mrow.any():
            continue
        cand_rows = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK]
        for dx in range(-SEARCH, SEARCH + 1):
            mask = mrow & (dxv == dx)
            if not mask.any():
                continue
            cand = cand_rows[:, SEARCH + dx:SEARCH + dx + Wp:BLOCK]
            d = np.abs(cand[mask].astype(np.int32) - cur_blocks[mask])
            sad[mask] = d.sum(axis=(1, 2), dtype=np.int32)
    return sad


def block_match(cur, prev):
    """以 prev 为参考，对 cur 做 ZSAD 块匹配，返回 (nby, nbx, 2) 的 (dy, dx)。

    搜索准则为去均值 SAD（对亮度直流漂移不敏感）；搜索解再与 MV=(0,0)
    按实际残差绝对值和逐块取小，保证亮度漂移帧不会配上虚假大位移。
    """
    H, W, Hp, Wp = _padded_dims(cur.shape)
    cur_p = np.pad(_luma(cur), ((0, Hp - H), (0, Wp - W)), mode="edge")
    prev_p = np.pad(_luma(prev), ((0, Hp - H), (0, Wp - W)), mode="edge")
    prev_p = np.pad(prev_p, ((SEARCH, SEARCH), (SEARCH, SEARCH)), mode="edge")

    nby, nbx = Hp // BLOCK, Wp // BLOCK
    cur_blocks = (cur_p.reshape(nby, BLOCK, nbx, BLOCK)
                  .transpose(0, 2, 1, 3).astype(np.int32))
    windows = np.lib.stride_tricks.sliding_window_view(prev_p, (BLOCK, BLOCK))

    cur_z = cur_blocks - cur_blocks.mean(axis=(2, 3), keepdims=True)
    best_zsad = np.full((nby, nbx), np.inf, dtype=np.float64)
    best_dy = np.zeros((nby, nbx), dtype=np.int16)
    best_dx = np.zeros((nby, nbx), dtype=np.int16)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            cand = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK,
                           SEARCH + dx:SEARCH + dx + Wp:BLOCK].astype(np.int32)
            cand_z = cand - cand.mean(axis=(2, 3), keepdims=True)
            zsad = np.abs(cand_z - cur_z).sum(axis=(2, 3))
            better = zsad < best_zsad
            if better.any():
                best_zsad[better] = zsad[better]
                best_dy[better] = dy
                best_dx[better] = dx

    sad_zero = np.abs(
        windows[SEARCH:SEARCH + Hp:BLOCK, SEARCH:SEARCH + Wp:BLOCK].astype(np.int32)
        - cur_blocks).sum(axis=(2, 3), dtype=np.int32)
    sad_search = _gather_block_sad(windows, cur_blocks, best_dy, best_dx, Hp, Wp)
    use_zero = sad_zero <= sad_search
    best_dy[use_zero] = 0
    best_dx[use_zero] = 0
    return np.stack([best_dy, best_dx], axis=-1)


def warp_prediction(prev, mv):
    """按每块 (dy, dx) 从 prev 取像素，返回与 prev 同尺寸的预测图。"""
    H, W, Hp, Wp = _padded_dims(prev.shape)
    nby, nbx = mv.shape[:2]

    def _warp_plane(plane):
        p = np.pad(plane, ((0, Hp - H), (0, Wp - W)), mode="edge")
        p = np.pad(p, ((SEARCH, SEARCH), (SEARCH, SEARCH)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(p, (BLOCK, BLOCK))
        out = np.empty((nby, nbx, BLOCK, BLOCK), dtype=plane.dtype)
        dyv, dxv = mv[..., 0], mv[..., 1]
        for dy in range(-SEARCH, SEARCH + 1):
            mrow = dyv == dy
            if not mrow.any():
                continue
            cand_rows = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK]
            for dx in range(-SEARCH, SEARCH + 1):
                mask = mrow & (dxv == dx)
                if not mask.any():
                    continue
                cand = cand_rows[:, SEARCH + dx:SEARCH + dx + Wp:BLOCK]
                out[mask] = cand[mask]
        return out.transpose(0, 2, 1, 3).reshape(Hp, Wp)[:H, :W]

    if prev.ndim == 2:
        return np.ascontiguousarray(_warp_plane(prev))
    return np.ascontiguousarray(np.stack(
        [_warp_plane(prev[..., c]) for c in range(prev.shape[2])], axis=-1))


# ---------------------------------------------------------------- 码流封装
def _normalize(images):
    imgs = [np.asarray(a) for a in images]
    if not imgs:
        raise ValueError("wither_set 需要至少一张图像")
    out = []
    for a in imgs:
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        if a.ndim not in (2, 3):
            raise ValueError(f"仅支持灰度(H,W)或彩色(H,W,3)，收到 {a.shape}")
        if a.ndim == 3 and a.shape[2] != 3:
            raise ValueError(f"仅支持 1/3 通道，收到 {a.shape}")
        if a.dtype != np.uint8:
            a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
        out.append(np.ascontiguousarray(a))
    shape0 = out[0].shape
    if any(a.shape != shape0 for a in out):
        raise ValueError("集合内图像必须同尺寸同通道数")
    return out


def wither_set(images, delta=0) -> bytes:
    """把一批同尺寸图像压成一个自描述字节流（无损往返）。

    每帧在 intra（v3 独立）与 inter（块匹配 + 残差）之间按体积取小，
    保证总体积不大于逐帧独立压缩之和加固定头部。
    """
    imgs = _normalize(images)
    n = len(imgs)
    h, w = imgs[0].shape[:2]
    C = 1 if imgs[0].ndim == 2 else imgs[0].shape[2]
    _, _, Hp, Wp = _padded_dims(imgs[0].shape)
    nby, nbx = Hp // BLOCK, Wp // BLOCK

    parts = [struct.pack(SET_HDR, MAGIC, VERSION, BLOCK, h, w, C, n)]

    first = v3.wither(imgs[0], delta)
    parts.append(struct.pack(MODE, MODE_INTRA))
    parts.append(struct.pack(FRAME_LEN, len(first)))
    parts.append(first)

    prev = imgs[0]
    for cur in imgs[1:]:
        intra = v3.wither(cur, delta)

        mv = block_match(cur, prev)
        warped = warp_prediction(prev, mv)
        resid = _diff_u8(cur, warped)
        inter_mod = v3.wither(resid, delta)
        inter_zig = v3.wither(_zigzag_residual(resid), delta)
        if len(inter_zig) < len(inter_mod):
            resid_mode, inter = RESID_ZIGZAG, inter_zig
        else:
            resid_mode, inter = RESID_MOD256, inter_mod
        mv_raw = np.stack([mv[..., 0], mv[..., 1]], axis=-1).astype(np.int8).tobytes()

        # inter 帧比 intra 多 1 B resid_mode，一并计入比较，保证不劣于独立压缩。
        if len(intra) <= 1 + len(mv_raw) + len(inter):
            parts.append(struct.pack(MODE, MODE_INTRA))
            parts.append(struct.pack(FRAME_LEN, len(intra)))
            parts.append(intra)
        else:
            parts.append(struct.pack(MODE, MODE_INTER))
            parts.append(struct.pack(MODE, resid_mode))
            parts.append(mv_raw)
            parts.append(struct.pack(FRAME_LEN, len(inter)))
            parts.append(inter)
        prev = cur
    return b"".join(parts)


def grow_set(blob) -> list:
    """还原 wither_set 产生的图像列表，逐像素与输入一致。"""
    hs = struct.calcsize(SET_HDR)
    magic, version, block, h, w, C, n = struct.unpack(SET_HDR, blob[:hs])
    if magic != MAGIC:
        raise ValueError("不是 GWRS 集合码流")
    if version != VERSION or block != BLOCK:
        raise ValueError(f"不支持的集合码流版本/块大小: {version}/{block}")
    nby = (h + BLOCK - 1) // BLOCK
    nbx = (w + BLOCK - 1) // BLOCK
    mv_bytes = nby * nbx * 2

    pos = hs
    flen = struct.calcsize(FRAME_LEN)
    mlen = struct.calcsize(MODE)

    mode = struct.unpack(MODE, blob[pos:pos + mlen])[0]
    pos += mlen
    if mode != MODE_INTRA:
        raise ValueError("首帧必须为 intra")
    (n0,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
    pos += flen
    prev = v3.grow(blob[pos:pos + n0])
    pos += n0
    out = [prev]

    for _ in range(n - 1):
        mode = struct.unpack(MODE, blob[pos:pos + mlen])[0]
        pos += mlen
        if mode == MODE_INTRA:
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            prev = v3.grow(blob[pos:pos + m])
            pos += m
        elif mode == MODE_INTER:
            resid_mode = struct.unpack(MODE, blob[pos:pos + mlen])[0]
            pos += mlen
            mv = np.frombuffer(blob[pos:pos + mv_bytes], dtype=np.int8).reshape(
                nby, nbx, 2).astype(np.int16)
            pos += mv_bytes
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            resid = v3.grow(blob[pos:pos + m])
            pos += m
            if resid_mode == RESID_ZIGZAG:
                resid = _unzigzag_residual(resid)
            elif resid_mode != RESID_MOD256:
                raise ValueError(f"未知残差表示: {resid_mode}")
            warped = warp_prediction(prev, mv)
            prev = _add_u8(resid, warped)
        else:
            raise ValueError(f"未知帧模式: {mode}")
        out.append(prev)
    return out
