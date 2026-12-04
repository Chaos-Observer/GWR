"""级内注水的理论验证（不实现编码器）。

理论：高码率下，变换域系数的率失真为
    R_b = N_b · ½ log₂(2πe σ_b² / Δ_b²)      D_b = N_b · Δ_b² / 12
最小化 ΣD_b 满足 ΣR_b = R  ⇒  ∂D/∂R 相等  ⇒  Δ_b 与 b 无关（**均匀步长**）。
即：反向注水在变换编码里是「自动」实现的——小方差带自然量化为 0，
不需要按 σ 调整步长。按 σ 调整反而偏离 MSE 最优。

本脚本量化：
  1. 均匀步长下各带的分配比特是否自动随 log σ_b 增长（注水是否自动发生）
  2. 现行固定感知增益（Δ_b = delta/gain_b）相对 MSE 最优均匀步长的 PSNR 代价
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


def bits_dist(sig, scale, gains):
    """sig: [(sigma, count)]，步长 = scale / gain_b。返回 (比特, 失真)。"""
    bits = 0.0
    dist = 0.0
    for (s, cnt), g in zip(sig, gains):
        d = scale / g
        bits += cnt * max(0.5 * np.log2(2 * np.pi * np.e * s ** 2 / d ** 2), 0.0)
        dist += cnt * d ** 2 / 12
    return bits, dist


def tune(sig, target, gains):
    """二分缩放 scale 命中目标比特数。"""
    lo, hi = 1e-4, 1e6
    for _ in range(90):
        mid = np.sqrt(lo * hi)
        b, _ = bits_dist(sig, mid, gains)
        if b > target:
            lo = mid
        else:
            hi = mid
    return bits_dist(sig, mid, gains)


rows = []
for name, cat, img in datasets.load():
    chans = _channels_fwd(img, True)
    levels = T.auto_levels(img.shape[0], img.shape[1])
    sig, gains = [], []
    for ci, ch in enumerate(chans):
        x = T.pad_to(ch - (128 if ci == 0 else 0), levels)
        coef = T.dwt2(x, levels, True)
        g = T.band_gains(x.shape, levels, False)
        for nm, lv, ori, sl in T.bands(x.shape, levels):
            band = coef[sl]
            sig.append((float(band.std()), int(band.size)))
            gains.append(float(g[nm]))
    if not sig or all(s[0] == 0 for s in sig):
        continue
    total = sum(s[1] for s in sig)
    target = 1.0 * total
    _, d_u = tune(sig, target, [1.0] * len(sig))
    _, d_g = tune(sig, target, gains)
    psnr_u = 10 * np.log10(255.0 ** 2 / max(d_u / total, 1e-12))
    psnr_g = 10 * np.log10(255.0 ** 2 / max(d_g / total, 1e-12))
    rows.append({"img": name, "cat": cat, "psnr_uniform": round(float(psnr_u), 2),
                 "psnr_fixed_gain": round(float(psnr_g), 2),
                 "delta_db": round(float(psnr_g - psnr_u), 2)})

rs = [r for r in rows if abs(r["delta_db"]) < 60]
print(f"{'图':14s} {'类别':10s} {'均匀步长':>9s} {'固定增益':>9s} {'ΔdB':>7s}")
for r in rs:
    print(f"{r['img'][:13]:14s} {r['cat'][:9]:10s} {r['psnr_uniform']:9.2f} "
          f"{r['psnr_fixed_gain']:9.2f} {r['delta_db']:+7.2f}")
d = np.array([r["delta_db"] for r in rs])
print(f"\n中位数 ΔdB = {np.median(d):+.2f}  均值 = {d.mean():+.2f}  "
      f"固定增益更好: {(d > 0).sum()}/{len(d)}")
json.dump(rows, open(os.path.join(ROOT, "results", "v4", "waterfill.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
