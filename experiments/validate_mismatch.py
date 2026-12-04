"""测量冗余分解中的「不匹配项」①（上下文不足）。

理论：D(p*‖p̂) = ①不匹配 + ②估计误差，其中
      ① = I( b ; 未使用特征 | 已用上下文 )
本脚本在「显著性位」流上直接估计 ①：同一批比特，换更丰富的因果上下文，
理想静态码长下降多少，就是这些特征能带来的上限。

上下文集合：
  C1 = (频带, 邻域活动度)                       ← 现行编码器
  C2 = C1 + 父带显著性
  C3 = C2 + 二阶邻域活动度
  C4 = C3 + 同带左/上显著性与符号一致性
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


def q_act(v):
    """活动度量化到 12 档（与编码器同量级）。"""
    return np.clip(np.floor(np.log2(1.0 + v) * 2.0), 0, 11).astype(np.int32)


def band_bits(coef, levels, shape):
    """收集每个系数的显著性位和特征。返回 dict of context arrays。"""
    out = {1: [], 2: [], 3: [], 4: []}
    bits = []
    sl_map = {(lv, ori): sl for nm, lv, ori, sl in T.bands(shape, levels)}
    sig_prev = {}
    for lv in range(levels, 0, -1):
        for ori in range(3):
            sl = sl_map.get((lv, ori))
            if sl is None:
                continue
            band = np.abs(coef[sl])
            S = (band > 0).astype(np.int8)
            # 因果邻域：左、上
            L = np.zeros_like(band)
            U = np.zeros_like(band)
            L[:, 1:] = band[:, :-1]
            U[1:, :] = band[:-1, :]
            L2 = np.zeros_like(band)
            U2 = np.zeros_like(band)
            L2[:, 2:] = band[:, :-2]
            U2[2:, :] = band[:-2, :]
            act = q_act(L + U).ravel()
            act2 = q_act(L2 + U2).ravel()
            yy, xx = np.indices(band.shape)
            par_band = sig_prev.get((lv + 1, ori))
            if par_band is not None and par_band.shape[0] * 2 >= band.shape[0] \
                    and par_band.shape[1] * 2 >= band.shape[1]:
                par = par_band[yy // 2, xx // 2].ravel()
            else:
                par = np.full(band.size, 2, dtype=np.int32)   # 2 = 无父带
            sl_sig = S.ravel()
            lsig = np.zeros_like(S)
            usig = np.zeros_like(S)
            lsig[:, 1:] = S[:, :-1]
            usig[1:, :] = S[:-1, :]
            nb = (lsig + usig).ravel()
            cls = lv * 4 + ori
            out[1].append(cls * 12 + act)
            out[2].append((cls * 12 + act) * 3 + par)
            out[3].append(((cls * 12 + act) * 3 + par) * 12 + act2)
            out[4].append((((cls * 12 + act) * 3 + par) * 12 + act2) * 3 + nb)
            bits.append(sl_sig)
            sig_prev[(lv, ori)] = S
    return {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(bits)


def static_bits(ctx, bits):
    """每个上下文用全图最优静态概率时的总比特数。"""
    uniq, inv = np.unique(ctx, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    n1 = np.bincount(inv, weights=bits.astype(np.float64))
    n0 = n - n1
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n0 > 0, n0 * np.log2(n0 / n), 0) + np.where(n1 > 0, n1 * np.log2(n1 / n), 0)
    return float(-h.sum())    # 总比特 = −Σ [n0 log(n0/n) + n1 log(n1/n)]


rows = []
for name, cat, img in datasets.load():
    chans = _channels_fwd(img, True)
    levels = T.auto_levels(img.shape[0], img.shape[1])
    shape = T.pad_to(chans[0], levels).shape
    tot = {k: 0.0 for k in (1, 2, 3, 4)}
    npix = 0
    for ci, ch in enumerate(chans):
        coef = T.dwt2(T.pad_to(ch - (128 if ci == 0 else 0), levels), levels, True)
        ctxs, bits = band_bits(coef, levels, shape)
        if bits.size == 0:
            continue
        npix += ch.size
        for k in (1, 2, 3, 4):
            tot[k] += static_bits(ctxs[k], bits)
    if npix == 0:
        continue
    rows.append({"img": name, "cat": cat, "npix": npix, **{f"c{k}": round(tot[k], 1) for k in (1, 2, 3, 4)}})

base = sum(r["c1"] for r in rows)
print(f"{'图':14s} {'C1(b)':>9s} {'+父带':>8s} {'+二阶':>8s} {'+同带':>8s} {'①上限':>8s}")
for r in rows:
    print(f"{r['img'][:13]:14s} {r['c1']:9.0f} {(r['c2']/r['c1']-1)*100:+7.2f}% "
          f"{(r['c3']/r['c1']-1)*100:+7.2f}% {(r['c4']/r['c1']-1)*100:+7.2f}% "
          f"{(r['c4']/r['c1']-1)*100:+7.2f}%")
print(f"\n合计 C1={base:.0f} b  C4={sum(r['c4'] for r in rows):.0f} b  "
      f"①上限={(sum(r['c4'] for r in rows)/base-1)*100:+.2f}%")
json.dump(rows, open(os.path.join(ROOT, "results", "v4", "mismatch.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
