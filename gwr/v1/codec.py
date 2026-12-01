"""GWR 编解码器：凋零 = 压缩，生长 = 解压。

凋零 W：整数小波分解 -> 按子带步长量化 -> 量化为 0 的系数“凋零”，非 0 的“存活”，
        存活掩码 M 即凋零决策。
生长 G：从 LL 骨架开始，按由粗到细的子带顺序逐层长出细节，逆小波重建。

实验的核心变量是“凋零掩码 M 如何进入码流”（mask_mode）：
  explicit     显式存储掩码（只用每子带一个自适应概率，相当于直接存 M）
  conway_seed  固定种子 + Conway 生命游戏 B3/S23 生成掩码预测（与数据无关）
  parent_gol   在已解码的父子带掩码上跑 Conway B3/S23，作为当前子带的预测
  causal_ca    解码端可复现的元胞自动机：P(存活 | 因果邻居存活数, 父节点存活)
               由编解码两端同步自适应学习（相当于学出一张“诞生/存活规则表”）
  weighted_ca  causal_ca + 邻居幅值加权（DeepSeek 方案中的“加权生命游戏”，但在解码端复现）

编码器与解码器共用同一个 _run()，保证解码端逐比特复现编码端的全部决策。
"""
import math
import struct
import numpy as np

from .rangecoder import Encoder, Decoder, PROB_ONE
from .wavelet import dwt2, idwt2, band_list, synthesis_gains

MASK_MODES = ["explicit", "conway_seed", "parent_gol", "causal_ca", "weighted_ca"]

# 上下文区间分配
CTX_MASK = 0          # 掩码：0 .. 4095
CTX_MAG = 4096        # 幅值：4096 .. 6143
CTX_N = 8192


def conway_step(m):
    """Conway 生命游戏 B3/S23 一步（零边界）。"""
    p = np.pad(m, 1)
    n = sum(p[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    return ((n == 3) | ((m == 1) & (n == 2))).astype(np.uint8)


def _band_class(level, orient, levels):
    return min(level - 1, 3) * 4 + orient          # 0..15


class _Stats:
    """编码端的理想码长记账（-log2 p），按类别统计。"""

    def __init__(self):
        self.bits = {"mask": 0.0, "mag": 0.0, "sign": 0.0}

    def add(self, cat, coder, ctx, b):
        p0 = coder.p[ctx] / PROB_ONE
        self.bits[cat] += -math.log2(p0 if b == 0 else 1 - p0)


def _run(coder, q, shape, levels, mask_mode, k_gol, stats=None):
    """编码时 q 为量化系数（输入）；解码时 q 为全零数组（输出）。"""
    enc = coder.is_encoder
    H, W = shape
    rng = np.random.default_rng(12345)

    def bit(cat, ctx, b):
        if stats is not None:
            stats.add(cat, coder, ctx, b)
        return coder.bit(ctx, b)

    def code_mag(v, mctx):
        # v >= 1：截断一元码（自适应上下文） + Exp-Golomb 逃逸（旁路）
        base = CTX_MAG + mctx * 16
        n = 0
        while n < 14:
            b = bit("mag", base + n, 1 if (enc and v - 1 > n) else 0)
            if not b:
                return n + 1
            n += 1
        # 逃逸：r = v-15 >= 0，Exp-Golomb(旁路)
        r1 = (v - 14) if enc else 0          # r + 1
        nb = 0
        if enc:
            nb = r1.bit_length() - 1
            for _ in range(nb):
                coder.bypass(1)
            coder.bypass(0)
        else:
            while coder.bypass():
                nb += 1
        val = 1
        for i in range(nb - 1, -1, -1):
            val = (val << 1) | coder.bypass((r1 >> i) & 1 if enc else 0)
        if stats is not None:
            stats.bits["mag"] += 2 * nb + 1
        return val + 14

    prev_masks = {}
    for name, level, orient, (sy, sx) in band_list(shape, levels):
        bq = q[sy, sx]                      # 视图：解码时原地写入
        bh, bw = bq.shape
        bc = _band_class(level, orient, levels) if name != "LL" else 16
        # ---- 生成掩码预测（解码端可复现） ----
        pred = None
        if name != "LL":
            if mask_mode == "conway_seed":
                g = (rng.random((bh, bw)) < 0.35).astype(np.uint8)
                for _ in range(k_gol):
                    g = conway_step(g)
                pred = g
            elif mask_mode == "parent_gol":
                par = prev_masks.get((level + 1, orient))
                if par is not None:
                    g = par
                    for _ in range(k_gol):
                        g = conway_step(g)
                    pred = np.kron(g, np.ones((2, 2), dtype=np.uint8))[:bh, :bw]
                else:
                    pred = np.zeros((bh, bw), dtype=np.uint8)
        parent = prev_masks.get((level + 1, orient)) if name != "LL" else None
        mask = np.zeros((bh, bw), dtype=np.uint8)
        absq = np.zeros((bh + 1, bw + 2), dtype=np.int64)   # 已解码幅值（带边界）

        for y in range(bh):
            for x in range(bw):
                # ---------- 凋零掩码：存活与否 ----------
                if mask_mode == "explicit" or name == "LL":
                    ctx = CTX_MASK + bc
                elif mask_mode in ("conway_seed", "parent_gol"):
                    ctx = CTX_MASK + 32 + bc * 2 + int(pred[y, x])
                else:
                    # 因果邻居（已生长出来的）：W, N, NW, NE
                    w_ = absq[y + 1, x]
                    n_ = absq[y, x + 1]
                    nw = absq[y, x]
                    ne = absq[y, x + 2]
                    alive = int(w_ > 0) + int(n_ > 0) + int(nw > 0) + int(ne > 0)
                    par = int(parent[y >> 1, x >> 1]) if parent is not None else 0
                    if mask_mode == "causal_ca":
                        ctx = CTX_MASK + 128 + (bc * 5 + alive) * 2 + par
                    else:
                        s = 2 * (w_ + n_) + nw + ne
                        sc = 0 if s == 0 else 1 if s <= 2 else 2 if s <= 6 else 3 if s <= 14 else 4
                        ctx = CTX_MASK + 512 + ((bc * 5 + alive) * 5 + sc) * 2 + par
                v = int(abs(bq[y, x])) if enc else 0
                sig = bit("mask", ctx, 1 if v else 0)
                if not sig:
                    continue
                mask[y, x] = 1
                # ---------- 存活系数：幅值 + 符号 ----------
                m = absq[y + 1, x] + absq[y, x + 1]
                mc = 0 if m == 0 else 1 if m <= 2 else 2 if m <= 8 else 3 if m <= 32 else 4
                mctx = (min(bc, 16) // 4) * 5 + mc if bc < 16 else 25 + mc
                v = code_mag(v, mctx)
                if stats is not None:
                    stats.bits["sign"] += 1
                s = coder.bypass(1 if (enc and bq[y, x] < 0) else 0)
                absq[y + 1, x + 1] = v
                if not enc:
                    bq[y, x] = -v if s else v
        if name != "LL":
            prev_masks[(level, orient)] = mask
    return q


def wither(img, delta=0.0, levels=5, mask_mode="causal_ca", k_gol=1, return_stats=False):
    """凋零（压缩）。delta=0 表示无损。"""
    img = np.asarray(img, dtype=np.int64)
    H, W = img.shape
    coef = dwt2(img - 128, levels)
    q = np.zeros_like(coef)
    if delta > 0:
        gains = synthesis_gains(img.shape, levels)
        for name, _, _, sl in band_list(img.shape, levels):
            step = delta / gains[name]
            c = coef[sl]
            q[sl] = (np.sign(c) * np.floor(np.abs(c) / step)).astype(np.int64)
    else:
        q = coef
    stats = _Stats() if return_stats else None
    e = Encoder(CTX_N)
    _run(e, q, img.shape, levels, mask_mode, k_gol, stats)
    header = struct.pack("<HHBBfB", H, W, levels, MASK_MODES.index(mask_mode), delta, k_gol)
    data = header + e.finish()
    if return_stats:
        return data, stats.bits, q
    return data


def grow(data):
    """生长（解压）。"""
    hs = struct.calcsize("<HHBBfB")
    H, W, levels, mi, delta, k_gol = struct.unpack("<HHBBfB", data[:hs])
    q = np.zeros((H, W), dtype=np.int64)
    _run(Decoder(data[hs:], CTX_N), q, (H, W), levels, MASK_MODES[mi], k_gol)
    if delta > 0:
        gains = synthesis_gains((H, W), levels)
        coef = np.zeros((H, W), dtype=np.float64)
        for name, _, _, sl in band_list((H, W), levels):
            step = delta / gains[name]
            c = q[sl]
            coef[sl] = np.sign(c) * (np.abs(c) + 0.5) * step     # 中点重建
        # 浮点系数的逆小波：用线性的 5/3 近似（四舍五入到整数后走整数逆变换）
        coef = np.rint(coef).astype(np.int64)
    else:
        coef = q
    rec = idwt2(coef, levels) + 128
    return np.clip(rec, 0, 255).astype(np.uint8)
