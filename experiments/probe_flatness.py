"""命题 6 的数值探针：频带间均匀分配相对反向注水的超额码率。

ΔR = ½·log₂(AM/GM)   （单位 bit/系数，活跃频带）
这是「块级/频带级比特分配」能拿到的理论上限。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gwr.v2 import transform as T
from datasets import load

rows = []
for name, cat, img in load():
    x = img if img.ndim == 2 else (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    lv = 3
    coef = T.dwt2(T.pad_to(x.astype(np.float64), lv), lv, False)
    var = []
    for nm, l, o, sl in T.bands(coef.shape, lv):
        v = float(coef[sl].var())
        if v > 1e-6:
            var.append(v)
    var = np.array(var)
    am, gm = var.mean(), np.exp(np.mean(np.log(var)))
    dr = 0.5 * np.log2(am / gm)
    rows.append({"image": name, "cat": cat, "dR": float(dr), "bands": len(var)})
    print(f"{name:11s} {cat:10s} 频带={len(var):2d}  ΔR={dr:5.2f} bit/系数")

vals = np.array([r["dR"] for r in rows])
print(f"\nΔR: 中位数 {np.median(vals):.2f}  均值 {vals.mean():.2f}  范围 [{vals.min():.2f}, {vals.max():.2f}]")
print(f"提示：ΔR < 0.2 bit/系数时，频带级比特分配的收益大概率低于实现成本。")
out = os.path.join(ROOT, "results", "v4", "flatness.json")
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
