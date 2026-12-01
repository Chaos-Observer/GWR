"""R2 探针：二次曲面生成器能否让「模型叶」非零。

做法（不改动 v3 热路径，先做侧向验证）：
  1. 每通道拟合二次曲面 S(x,y) = c0 + c1x + c2y + c3x² + c4xy + c5y²
  2. 系数按 2^8 定点量化成 int32（解码端只用整数重算，保证严格可逆）
  3. 残差 = (原值 − S) mod 256，交给 v3 编码
  4. 总码长 = 系数(24 B/通道) + v3(残差)，与直接 v3(原图) 比较

运行：python experiments/validate_surface.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gwr import v3
from datasets import load

QP = 8          # 系数定点位数
SH = 16 + QP    # 基函数定点位数 + 系数定点位数


def basis(h, w):
    y, x = np.mgrid[0:h, 0:w]
    X = ((2 * x - (w - 1)) * 256) // max(w - 1, 1)
    Y = ((2 * y - (h - 1)) * 256) // max(h - 1, 1)
    return [np.full((h, w), 65536, np.int64), X * 256, Y * 256, X * X, X * Y, Y * Y]


def fit(ch, B):
    A = np.stack([b.ravel() / 65536.0 for b in B], 1)
    c, *_ = np.linalg.lstsq(A, ch.ravel().astype(np.float64), rcond=None)
    return np.round(c * (1 << QP)).astype(np.int64)


def surf(B, c):
    acc = np.zeros(B[0].shape, np.int64)
    for bi, ci in zip(B, c):
        acc += bi * ci
    return (acc + (1 << (SH - 1))) >> SH


def transform(img):
    h, w = img.shape[:2]
    B = basis(h, w)
    chans = [img] if img.ndim == 2 else [img[..., i] for i in range(img.shape[2])]
    coefs, res = [], []
    for ch in chans:
        c = fit(ch, B)
        coefs.append(c)
        res.append(((ch.astype(np.int64) - surf(B, c)) & 255).astype(np.uint8))
    data = res[0] if len(res) == 1 else np.stack(res, -1)
    payload = b"".join(c.astype("<i4").tobytes() for c in coefs)
    # 验证严格可逆
    back = []
    for ch, c in zip(res, coefs):
        back.append(((ch.astype(np.int64) + surf(B, c)) & 255).astype(np.uint8))
    rec = back[0] if len(back) == 1 else np.stack(back, -1)
    assert np.array_equal(rec, img), "曲面逆变换不一致"
    return len(payload) + len(v3.wither(data)), data


rows = []
imgs = {n: (c, a) for n, c, a in load()}
h, w = 256, 256
y, x = np.mgrid[0:h, 0:w]
imgs["quad_field"] = ("合成-曲面", (128 + 40 * x / h - 30 * y / w + 20 * (x / h) ** 2).astype(np.uint8))
imgs["quad_color"] = ("合成-曲面", np.stack([
    (128 + 50 * x / w).astype(np.uint8), (60 + 80 * y / h).astype(np.uint8),
    (200 - 40 * (x * y) / (h * w)).astype(np.uint8)], -1))

for name in ("quad_field", "quad_color", "grad_noise", "colorwheel", "cell", "moon",
             "camera", "astronaut", "mandelbrot", "noise"):
    cat, img = imgs[name]
    base = len(v3.wither(img))
    tot, res = transform(img)
    rows.append({"image": name, "cat": cat, "base": base, "surf": tot,
                 "gain": (base / tot - 1) * 100})
    print(f"{name:11s} {cat:10s} 直接={base:7d} 曲面+残差={tot:7d} {(base/tot-1)*100:+7.1f}% "
          f"残差bpp={len(v3.wither(res))*8/(img.shape[0]*img.shape[1]):.2f}")

OUT = os.path.join(ROOT, "results", "v4")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "surface.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
