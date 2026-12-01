"""GWR v3 实验：可逆预处理搜索带来的收益。

运行：python experiments/run_v3.py    输出：results/v3/
"""
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "v3")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "results", ".mpl"))

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gwr import v2, v3
from gwr.v3 import preproc as P
from datasets import load

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def pil(img, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, **kw)
    return len(buf.getvalue())


def main():
    rows = []
    for name, cat, img in load():
        n = img.shape[0] * img.shape[1]
        c2, c3 = v2.wither(img), v3.wither(img)
        assert (v2.grow(c2) == img).all() and (v3.grow(c3) == img).all()
        r = {"image": name, "cat": cat, "pre": P.NAMES[c3[4]],
             "v2": v2.bpp(c2, img), "v3": v3.bpp(c3, img),
             "PNG": pil(img, "PNG", optimize=True) * 8 / n,
             "WebP": pil(img, "WEBP", lossless=True, quality=100, method=6) * 8 / n,
             "lossy": {}}
        for d in (8, 16):
            a, b = v2.wither(img, d), v3.wither(img, d)
            r["lossy"][d] = {"v2": [v2.bpp(a, img), psnr(v2.grow(a), img)],
                             "v3": [v3.bpp(b, img), psnr(v3.grow(b), img)]}
        rows.append(r)
        print(f"{name:11s} {r['pre']:8s} 无损 v2={r['v2']:7.3f} → v3={r['v3']:8.3f} bpp "
              f"({r['v2']/max(r['v3'],1e-6):5.1f}x 更小)  PNG={r['PNG']:.3f} WebP={r['WebP']:.3f}")

    # 图 1：无损 bpp 对比（对数轴，便于同时看清小值）
    names = [r["image"] for r in rows]
    fig, ax = plt.subplots(figsize=(15, 4.8))
    x = np.arange(len(rows)); wd = 0.27
    for i, (k, lab, col) in enumerate([("PNG", "PNG", "#7f8c8d"), ("WebP", "WebP 无损", "#337ab7"),
                                      ("v2", "GWR v2", "#e8a0a0"), ("v3", "GWR v3（预处理搜索）", "#d9534f")]):
        ax.bar(x + (i - 1.5) * wd, [r[k] for r in rows], wd, label=lab, color=col)
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels([f"{r['image']}\n{r['pre']}" for r in rows], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("bpp（对数轴，越低越好）"); ax.legend(); ax.grid(axis="y", alpha=.3, which="both")
    ax.set_title("无损：可逆预处理搜索（v3）vs v2 / PNG / WebP")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "lossless.png"), dpi=130); plt.close(fig)

    # 图 2：v3 相对 v2 的无损体积变化
    fig, ax = plt.subplots(figsize=(15, 4.3))
    red = [(r["v3"] / r["v2"] - 1) * 100 for r in rows]
    ax.bar(x, red, color=["#d9534f" if v < -1 else "#9aa5b1" for v in red])
    ax.axhline(0, color="k", lw=.8)
    for i, v in enumerate(red):
        if v < -1:
            ax.text(i, v - 3, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("相对 v2 的体积变化 %（负 = 更小）"); ax.grid(axis="y", alpha=.3)
    ax.set_title("v3 的收益集中在“有公式”的图上（其余不变，开销 <0.1%）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gain.png"), dpi=130); plt.close(fig)

    nz = [r for r in rows if r["cat"] != "随机噪声"]
    print(f"\n几何平均 bpp（不含噪声图）: v2={np.exp(np.mean([np.log(r['v2']) for r in nz])):.3f} "
          f"v3={np.exp(np.mean([np.log(r['v3']) for r in nz])):.3f}")
    print("胜出张数  v3<WebP:", sum(r["v3"] < r["WebP"] for r in rows), "/", len(rows),
          " v3<PNG:", sum(r["v3"] < r["PNG"] for r in rows), "/", len(rows))
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
