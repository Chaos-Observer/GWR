"""R1 验证：误差/代价驱动的分块仲裁（用现有 v3 编码器，按真实字节数决策）。

对照：
  A. 整图一个模型（现状 v3）
  B. 逐块竞争：先编码整块，再编码四个子块，代价更小才分裂

性质：B 的最坏情况只比 A 多每块 1 字节的分裂标记 + 4 字节长度前缀。
指标：总字节、逐像素还原、使用非恒等模型的叶子数（模型覆盖率代理）。

运行：python experiments/validate_blocks.py
"""
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gwr import v3
from gwr.v3 import preproc as P
from datasets import load

OUT = os.path.join(ROOT, "results", "v4")
os.makedirs(OUT, exist_ok=True)
MAXD = 2          # 512 -> 256 -> 128
MINB = 128


def encode(img, depth=0, stats=None):
    if stats is None:
        stats = {"leaves": 0, "model_leaves": 0}
    whole = v3.wither(img)
    if depth < MAXD and min(img.shape[:2]) >= 2 * MINB:
        h, w = img.shape[:2]
        hh, ww = h // 2, w // 2
        qs = [img[:hh, :ww], img[:hh, ww:], img[hh:, :ww], img[hh:, ww:]]
        parts = [encode(q, depth + 1, stats) for q in qs]
        split = 1 + sum(len(p) for p in parts)
        if split < 1 + 4 + len(whole):
            return b"\x01" + b"".join(parts)
    stats["leaves"] += 1
    if whole[4] != P.NONE:
        stats["model_leaves"] += 1
    return b"\x00" + struct.pack("<I", len(whole)) + whole


def decode(data, h, w, pos, C):
    flag = data[pos]; pos += 1
    if flag == 0:
        n = struct.unpack("<I", data[pos:pos + 4])[0]; pos += 4
        img = v3.grow(data[pos:pos + n]); pos += n
        return img, pos
    hh, ww = h // 2, w // 2
    a, pos = decode(data, hh, ww, pos, C)
    b, pos = decode(data, hh, w - ww, pos, C)
    c, pos = decode(data, h - hh, ww, pos, C)
    d, pos = decode(data, h - hh, w - ww, pos, C)
    top = np.concatenate([a, b], axis=1)
    bot = np.concatenate([c, d], axis=1)
    return np.concatenate([top, bot], axis=0), pos


rows = []
for name, cat, img in load():
    if name not in ("camera", "astronaut", "grass", "cell", "colorwheel", "ui",
                    "page", "text", "checker", "mandelbrot"):
        continue
    base = len(v3.wither(img))
    st = {"leaves": 0, "model_leaves": 0}
    blk = encode(img, 0, st)
    C = 1 if img.ndim == 2 else img.shape[2]
    rec, _ = decode(blk, img.shape[0], img.shape[1], 0, C)
    ok = rec.shape == img.shape and (rec == img).all()
    rows.append({"image": name, "cat": cat, "whole": base, "block": len(blk),
                 "gain": (base / len(blk) - 1) * 100, "leaves": st["leaves"],
                 "model_leaves": st["model_leaves"], "ok": bool(ok)})
    print(f"{name:11s} {cat:10s} 整图={base:7d} 分块={len(blk):7d} "
          f"{(base/len(blk)-1)*100:+6.1f}%  叶子={st['leaves']:2d} "
          f"模型叶={st['model_leaves']:2d} ok={ok}")

tot = sum(r["whole"] for r in rows); totb = sum(r["block"] for r in rows)
print(f"\n合计 {tot} → {totb}（{(tot/totb-1)*100:+.2f}%），往返全部通过={all(r['ok'] for r in rows)}")
with open(os.path.join(OUT, "blocks.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
