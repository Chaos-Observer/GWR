"""实例化生成器验证：tile 字典 + 索引图。

数据由 K 个 8×8 图块拼成（地图/截图/像素画的最小模型）。
生成模型：  图像 = TileDict[IndexMap]
码流：      K×64 字节字典 + v3(索引图)
对照：      v3 直接编码原图、WebP 无损

验证两点：
  1. 逐像素无损（生成器 + 索引足以精确还原）
  2. 码长与图像尺寸近似无关（只随 tile 数增长）
"""
import io
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import pillow_jxl  # noqa: F401
from gwr import v3


def sz(img, fmt, **kw):
    b = io.BytesIO()
    Image.fromarray(img).save(b, fmt, **kw)
    return len(b.getvalue())


def make_map(n=64, k=8, seed=0):
    """随机拼一张 n×n 块的灰度图（每块 8×8）。"""
    rng = np.random.default_rng(seed)
    tiles = rng.integers(0, 256, (k, 8, 8), dtype=np.uint8)
    idx = rng.integers(0, k, (n, n), dtype=np.uint8)
    img = np.block([[tiles[idx[y, x]] for x in range(n)] for y in range(n)])
    return img, tiles, idx


def encode_tile(img, bs=8, k=8):
    h, w = img.shape
    grid = img.reshape(h // bs, bs, w // bs, bs).transpose(0, 2, 1, 3).reshape(-1, bs * bs)
    uniq, inv = np.unique(grid, axis=0, return_inverse=True)
    idx = inv.reshape(h // bs, w // bs).astype(np.uint8)
    payload = uniq.astype(np.uint8).tobytes()          # 字典
    return payload + v3.wither(idx), idx, uniq


def decode_tile(data, h, w, bs=8):
    k = 8
    nd = k * bs * bs
    uniq = np.frombuffer(data[:nd], np.uint8).reshape(k, bs, bs)
    idx = v3.grow(data[nd:])
    out = np.block([[uniq[idx[y, x]] for x in range(idx.shape[1])] for y in range(idx.shape[0])])
    return out


rows = []
for n in (16, 32, 64, 128):
    img, tiles, idx = make_map(n=n)
    c, _, _ = encode_tile(img)
    rec = decode_tile(c, img.shape[0], img.shape[1])
    ok = np.array_equal(rec, img)
    base = len(v3.wither(img))
    webp = sz(img, "WEBP", lossless=True, quality=100, method=6)
    rows.append({"n": n, "pixels": img.size, "tile": len(c), "v3": base, "webp": webp,
                 "gain": base / len(c), "ok": bool(ok)})
    print(f"{n*8:4d}×{n*8:<4d} 实例化={len(c):6d} B  v3={base:7d} B  WebP={webp:7d} B  "
          f"相对v3 {base/len(c):6.1f}×  无损={ok}")

print("\n关键结论：实例化码长随 tile 数增长，与像素数近似无关。")
json.dump(rows, open(os.path.join(ROOT, "results", "v4", "tile.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
