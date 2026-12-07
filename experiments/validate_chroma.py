"""测量「色度专用上下文 + 跨通道（亮度）参考」能带来多少上限收益。

背景：v2 三个通道共用同一套上下文结构（子带类别 × 邻域活动度 × 父节点显著性）。
色度是否值得单独建模、跨通道参考亮度是否有效，是本脚本要回答的问题。

做法与 validate_mismatch.py 一致：在显著性位（|coef|>0）流上，用「按上下文分组
的二元直方图熵」估计理想静态码长；换更丰富的因果上下文，码长下降即该特征的上限。

只处理彩色图。对 U(Co)、V(Cg) 两个色度通道逐子带统计，把 U、V 合计作为该图色度代价。

上下文集合（A 为现状）：
  A   = (子带类别, 邻域活动度, 父节点显著性)                         ← 现行结构
  B   = A + 同位置亮度通道显著性          （跨通道参考）
  C   = A + 同位置亮度通道活动度分档      （跨通道活动度）
  D   = A + 色度专用活动度分档            （|du|+|dv| 梯度，来自已解码因果邻域）
  A2  = A + 色度自身二阶邻域活动度        （对照：单纯更多上下文）
  BCD = A + B 的亮度显著性 + C 的亮度活动度 + D 的色度梯度

所有特征均取自同位置或因果邻域（左/上及其二阶），统计口径一致。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import datasets
from gwr.v2 import transform as T
from gwr.v2.codec import _channels_fwd

NACT = 12


def q_act(v):
    """活动度量化到 12 档（与编码器/validate_mismatch 同量级）。"""
    return np.clip(np.floor(np.log2(1.0 + np.asarray(v)) * 2.0), 0, NACT - 1).astype(np.int64)


def _left(a, k=1):
    out = np.zeros_like(a)
    if a.shape[1] > k:
        out[:, k:] = a[:, :-k]
    return out


def _up(a, k=1):
    out = np.zeros_like(a)
    if a.shape[0] > k:
        out[k:, :] = a[:-k, :]
    return out


def chroma_bits(coef, luma_coef, levels, shape):
    """对单个色度通道，返回各上下文下的 (显著性位, [A, B, C, D, A2, BCD] 上下文数组)。"""
    sl_map = {(lv, ori): sl for nm, lv, ori, sl in T.bands(shape, levels)}
    ctx = {k: [] for k in ("A", "B", "C", "D", "A2", "BCD", "BC", "A2D")}
    bits = []
    sig_prev = {}
    for lv in range(levels, 0, -1):
        for ori in (1, 2, 3):
            sl = sl_map.get((lv, ori))
            if sl is None:
                continue
            band = np.abs(coef[sl])
            lband = np.abs(luma_coef[sl])
            S = (band > 0)
            # ---- 现状活动度：一阶因果邻域幅值 ----
            act = q_act(_left(band) + _up(band))
            # ---- 色度专用：|du|+|dv| 梯度（用已解码邻居的差分估计） ----
            grad = np.abs(_left(band) - _left(band, 2)) + np.abs(_up(band) - _up(band, 2))
            g_act = q_act(grad)
            # ---- 二阶邻域（对照项） ----
            act2 = q_act(_left(band, 2) + _up(band, 2))
            # ---- 亮度通道同位置特征（亮度已完整解码，因果有效） ----
            l_sig = (lband > 0).astype(np.int64)
            l_act = q_act(_left(lband) + _up(lband))
            # ---- 父节点显著性 ----
            yy, xx = np.indices(band.shape)
            par_band = sig_prev.get((lv + 1, ori))
            if par_band is not None and par_band.shape[0] * 2 >= band.shape[0] \
                    and par_band.shape[1] * 2 >= band.shape[1]:
                par = par_band[yy // 2, xx // 2].astype(np.int64)
            else:
                par = np.full(band.shape, 2, dtype=np.int64)

            cls = lv * 4 + ori
            A = (cls * NACT + act) * 3 + par
            B = A * 2 + l_sig
            C = A * NACT + l_act
            D = A * NACT + g_act
            A2 = A * NACT + act2
            BCD = ((A * 2 + l_sig) * NACT + l_act) * NACT + g_act
            BC = (A * 2 + l_sig) * NACT + l_act      # 两项跨通道特征
            A2D = (A * NACT + act2) * NACT + g_act    # 两项色度自身特征（对照）

            ctx["A"].append(A.ravel())
            ctx["B"].append(B.ravel())
            ctx["C"].append(C.ravel())
            ctx["D"].append(D.ravel())
            ctx["A2"].append(A2.ravel())
            ctx["BCD"].append(BCD.ravel())
            ctx["BC"].append(BC.ravel())
            ctx["A2D"].append(A2D.ravel())
            bits.append(S.ravel())
            sig_prev[(lv, ori)] = S
    if not bits:
        empty = np.zeros(0, np.int64)
        return empty, {k: empty for k in ctx}
    return np.concatenate(bits), {k: np.concatenate(v) for k, v in ctx.items()}


def static_bits(ctx, bits):
    """每个上下文用全图最优静态概率时的总比特数。"""
    uniq, inv = np.unique(ctx, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    n1 = np.bincount(inv, weights=bits.astype(np.float64))
    n0 = n - n1
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n0 > 0, n0 * np.log2(n0 / n), 0) + np.where(n1 > 0, n1 * np.log2(n1 / n), 0)
    return float(-h.sum())


KEYS = ("A", "B", "C", "D", "A2", "BCD", "BC", "A2D")


rows = []
for name, cat, img in datasets.load():
    if img.ndim != 3:
        continue
    chans = _channels_fwd(img, True)            # [Y, Co, Cg]
    levels = T.auto_levels(img.shape[0], img.shape[1])
    shape = T.pad_to(chans[0], levels).shape
    coefs = [T.dwt2(T.pad_to(ch - (128 if ci == 0 else 0), levels), levels, True)
             for ci, ch in enumerate(chans)]
    tot = {k: 0.0 for k in KEYS}
    nsig = 0
    for ci in (1, 2):                            # 只统计 U、V
        bits, ctxs = chroma_bits(coefs[ci], coefs[0], levels, shape)
        if bits.size == 0:
            continue
        nsig += int(bits.sum())
        for k in KEYS:
            tot[k] += static_bits(ctxs[k], bits)
    if tot["A"] == 0:
        continue
    rows.append({"img": name, "cat": cat, "nsig": nsig,
                 **{k: round(tot[k], 1) for k in KEYS}})


def pct(a, b):
    return (b / a - 1.0) * 100.0 if a else 0.0


base = sum(r["A"] for r in rows)
print(f"{'图':14s} {'A(b)':>9s} {'A→B':>8s} {'A→C':>8s} {'A→D':>8s} {'A→A2':>8s} "
      f"{'A→BCD':>8s} {'A→BC':>8s} {'A→A2D':>8s}")
for r in rows:
    print(f"{r['img'][:13]:14s} {r['A']:9.0f} "
          f"{pct(r['A'], r['B']):+7.2f}% {pct(r['A'], r['C']):+7.2f}% "
          f"{pct(r['A'], r['D']):+7.2f}% {pct(r['A'], r['A2']):+7.2f}% "
          f"{pct(r['A'], r['BCD']):+7.2f}% {pct(r['A'], r['BC']):+7.2f}% "
          f"{pct(r['A'], r['A2D']):+7.2f}%")

summary = {}
for k in ("B", "C", "D", "A2", "BCD", "BC", "A2D"):
    deltas = np.array([pct(r["A"], r[k]) for r in rows])
    summary[f"A→{k}"] = {"sum": round(pct(base, sum(r[k] for r in rows)), 3),
                         "median": round(float(np.median(deltas)), 3)}
    print(f"\nA→{k:4s}  合计 {pct(base, sum(r[k] for r in rows)):+.2f}%   "
          f"中位数 {np.median(deltas):+.2f}%")

# 跨通道增量是否超过「单纯更多上下文」的对照
cross = np.array([min(pct(r["A"], r["B"]), pct(r["A"], r["C"])) for r in rows])
ctrl = np.array([pct(r["A"], r["A2"]) for r in rows])
bc = np.array([pct(r["A"], r["BC"]) for r in rows])
a2d = np.array([pct(r["A"], r["A2D"]) for r in rows])
print(f"\n对照 A→A2(二阶邻域) 合计 {summary['A→A2']['sum']:+.2f}% 中位数 {summary['A→A2']['median']:+.2f}%")
print(f"逐图 min(A→B,A→C) 优于 A→A2 的图数：{int((cross < ctrl).sum())}/{len(rows)}")
print(f"等特征数对照：A→BC(两项跨通道) 中位数 {np.median(bc):+.2f}% vs "
      f"A→A2D(两项色度自身) 中位数 {np.median(a2d):+.2f}%；"
      f"BC 优于 A2D 的图数 {int((bc < a2d).sum())}/{len(rows)}")

out = {"rows": rows,
       "summary": summary,
       "note": "理想静态码长，显著性位流；色度=U(Co)+V(Cg)合计；"
               "BCD 叠加 B+C+D；BC=两项跨通道对照，A2D=两项色度自身对照。"}
os.makedirs(os.path.join(ROOT, "results", "v4"), exist_ok=True)
with open(os.path.join(ROOT, "results", "v4", "chroma.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
