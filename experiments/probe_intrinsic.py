"""高维特征探针：8×8 patch 空间的有效维数 vs 实测无损码率。

两个指标：
  PR  参与率 (Σλ)²/Σλ² —— 协方差谱的“有效秩”，与数值稳定、计算便宜
  ID  Levina–Bickel 局部内在维数 MLE —— 流形维数的局部估计

若两者与 bpp 强相关，说明“数据的可压缩性”就是“它在高维空间的维数”。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from datasets import load

res = {r["image"]: r for r in json.load(open(os.path.join(ROOT, "results", "v3", "results.json"),
                                             encoding="utf-8"))}


def patches(img, p=8, step=4, cap=2000, rng=None):
    if img.ndim == 3:
        img = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    img = img.astype(np.float64)
    h, w = img.shape
    ps = []
    for y in range(0, h - p + 1, step):
        for x in range(0, w - p + 1, step):
            ps.append(img[y:y + p, x:x + p].ravel())
    A = np.array(ps)
    if len(A) > cap:
        A = A[np.random.default_rng(0).choice(len(A), cap, replace=False)]
    return A


def participation(A):
    A = A - A.mean(0)
    lam = np.linalg.eigvalsh(np.cov(A, rowvar=False))[::-1]
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-12))


def levina_bickel(A, k=10, sample=400):
    A = A - A.mean(0)
    idx = np.random.default_rng(1).choice(len(A), min(sample, len(A)), replace=False)
    X = A[idx]
    d2 = ((X[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    d2[np.arange(len(X)), idx] = np.inf          # 去掉自身
    d = np.sort(d2, 1)[:, :k]
    d = np.sqrt(np.maximum(d, 1e-12))
    logs = np.log(d[:, -1:] / d[:, :-1])
    m = 1.0 / np.maximum(logs.mean(1), 1e-3)
    m = np.clip(m, 0.5, 64.0)                    # 退化数据（大量重复块）会估出极端值
    return float(np.mean(m))


rows = []
for name, cat, img in load():
    A = patches(img)
    pr, idm = participation(A), levina_bickel(A)
    bpp = res[name]["v3"]
    rows.append({"image": name, "cat": cat, "bpp": bpp, "PR": pr, "ID": idm})
    print(f"{name:11s} {cat:10s} bpp={bpp:7.3f}  PR={pr:5.2f}  ID={idm:5.2f}")

b = np.array([r["bpp"] for r in rows]); pr = np.array([r["PR"] for r in rows])
idm = np.array([r["ID"] for r in rows])
lb = np.log(np.maximum(b, 1e-6))
print(f"\n相关系数（对数 bpp）：PR {np.corrcoef(lb, pr)[0,1]:+.3f}   ID {np.corrcoef(lb, idm)[0,1]:+.3f}")
print(f"线性拟合：log2(bpp) ≈ {np.polyfit(pr, lb, 1)[0]:.3f}·PR + {np.polyfit(pr, lb, 1)[1]:.3f}")
out = os.path.join(ROOT, "results", "v4", "intrinsic.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
