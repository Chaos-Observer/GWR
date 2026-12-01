"""块级平坦度：64×64 块之间的能量离散度，即「块级比特分配」的剩余空间。

与频带级不同，我们的编码器**没有**块级归一化，所以这个数比频带级的 ΔR 更接近真实余量。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from datasets import load

BS = 64
rows = []
for name, cat, img in load():
    x = img if img.ndim == 2 else (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    x = x.astype(np.float64)
    h, w = (x.shape[0] // BS) * BS, (x.shape[1] // BS) * BS
    if h < BS or w < BS:
        continue
    v = []
    for y in range(0, h, BS):
        for xx in range(0, w, BS):
            b = x[y:y + BS, xx:xx + BS]
            # 去掉块内均值后的能量：代表该块需要编码的“活动量”
            e = float(((b - b.mean()) ** 2).mean())
            if e > 1e-6:
                v.append(e)
    v = np.array(v)
    dr = 0.5 * np.log2(v.mean() / np.exp(np.mean(np.log(v))))
    rows.append({"image": name, "cat": cat, "dR_block": float(dr), "blocks": len(v)})
    print(f"{name:11s} {cat:10s} 块数={len(v):3d}  ΔR_block={dr:5.2f} bit/系数")

vals = np.array([r["dR_block"] for r in rows])
print(f"\n块级 ΔR: 中位数 {np.median(vals):.2f}  均值 {vals.mean():.2f}  "
      f"范围 [{vals.min():.2f}, {vals.max():.2f}]")
json.dump(rows, open(os.path.join(ROOT, "results", "v4", "flatness_block.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
