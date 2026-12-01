"""通用性验证矩阵：数据类别 × 编码器 × 指标。

目的不是刷分，而是把「通用」拆成可测的四问：
  1. 任意尺寸/通道能否无损往返（含 1×N、8×8）
  2. 每类数据相对 PNG/WebP/JPEG XL 的胜负
  3. 每类数据里「模型/生成器」解释了多少字节（模型占比）
  4. 哪些类别当前是空缺（lib 里没有对应生成器）

运行：python experiments/validate_general.py
输出：results/v4/general.json, results/v4/general.png
"""
import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "results", ".mpl"))

from PIL import Image
try:
    import pillow_jxl  # noqa: F401
    HAS_JXL = True
except Exception:
    HAS_JXL = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gwr import v2, v3
from gwr.v3 import preproc as P
from datasets import load

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(ROOT, "results", "v4")
os.makedirs(OUT, exist_ok=True)


def sz(img, fmt, **kw):
    b = io.BytesIO()
    Image.fromarray(img).save(b, fmt, **kw)
    return len(b.getvalue())


# ---------------------------------------------------------------- 补充数据
def extra():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:256, 0:256]
    out = [
        ("stripes", "合成-图案", np.where((x // 8 + y // 8) % 2 == 0, 240, 20).astype(np.uint8)),
        ("tile", "合成-图案", np.tile(rng.integers(0, 256, (16, 16), dtype=np.uint8), (16, 16))),
        ("lineart", "文本/线稿", np.where((x % 32 < 2) | (y % 32 < 2), 20, 250).astype(np.uint8)),
        ("tiny", "极端尺寸", (128 + 60 * np.sin(np.mgrid[0:8, 0:8][1] / 2)).astype(np.uint8)),
        ("strip1d", "极端尺寸", (128 + 100 * np.sin(np.arange(512) / 7)).astype(np.uint8).reshape(1, -1)),
    ]
    # 调色板图：把彩色图标量化到 8 色
    icon = np.zeros((128, 128, 3), np.uint8)
    icon[..., 0] = np.where((x[:128, :128] // 16 + y[:128, :128] // 16) % 2, 200, 40)
    icon[..., 1] = np.where(y[:128, :128] < 64, 230, 60)
    icon[..., 2] = np.where(x[:128, :128] < 64, 180, 50)
    out.append(("icon_palette", "UI/图标", icon))
    # 已压缩过的图（二次压缩）
    base = next(a for n, c, a in load() if n == "astronaut")
    buf = io.BytesIO()
    Image.fromarray(base).save(buf, "JPEG", quality=30)
    buf.seek(0)
    out.append(("jpeg_recompress", "二次压缩", np.array(Image.open(buf).convert("RGB"))))
    return out


rows = []
for name, cat, img in list(load()) + extra():
    n = img.shape[0] * img.shape[1]
    c = v3.wither(img)
    ok = v3.grow(c).shape == img.shape and (v3.grow(c) == img).all()
    # 模型侧字节：取总代价最小的候选
    best = min(((len(p) + len(v2.wither(d, 0)), len(p)) for k, d, p in P.candidates(img, lossy=False)),
               key=lambda t: t[0])
    r = {"image": name, "cat": cat, "n": n, "ok": bool(ok),
         "gwr": len(c) * 8 / n, "model_share": best[1] / best[0],
         "png": sz(img, "PNG", optimize=True) * 8 / n,
         "webp": sz(img, "WEBP", lossless=True, quality=100, method=6) * 8 / n,
         "jxl": sz(img, "JXL", lossless=True, effort=7) * 8 / n if HAS_JXL else float("nan")}
    rows.append(r)
    print(f"{name:14s} {cat:10s} GWR={r['gwr']:7.3f} WebP={r['webp']:7.3f} "
          f"JXL={r['jxl']:7.3f} 模型={r['model_share']*100:5.1f}% ok={ok}")

# ---------------------------------------------------------------- 分类汇总
cats = []
for r in rows:
    if r["cat"] not in cats:
        cats.append(r["cat"])
summary = []
for cat in cats:
    sub = [r for r in rows if r["cat"] == cat and r["n"] > 64]
    if not sub:
        continue
    gm = lambda k: float(np.exp(np.mean([np.log(max(r[k], 1e-6)) for r in sub])))
    summary.append({"cat": cat, "n": len(sub), "gwr": gm("gwr"), "webp": gm("webp"),
                    "jxl": gm("jxl"), "model": float(np.mean([r["model_share"] for r in sub]))})

print(f"\n{'类别':12s} {'张':>2s} {'GWR':>8s} {'WebP':>8s} {'JXL':>8s} {'模型占比':>8s} {'结论':>10s}")
for s in summary:
    ref = min(s["webp"], s["jxl"]) if HAS_JXL else s["webp"]
    verdict = "领先" if s["gwr"] < ref * 0.97 else ("持平" if s["gwr"] <= ref * 1.03 else "落后")
    print(f"{s['cat']:12s} {s['n']:2d} {s['gwr']:8.3f} {s['webp']:8.3f} {s['jxl']:8.3f} "
          f"{s['model']*100:7.1f}% {verdict:>10s}")

fig, ax = plt.subplots(figsize=(11, 4.4))
xs = np.arange(len(summary))
ax.bar(xs - 0.26, [s["gwr"] for s in summary], 0.26, label="GWR v3", color="#d9534f")
ax.bar(xs, [s["webp"] for s in summary], 0.26, label="WebP 无损", color="#337ab7")
if HAS_JXL:
    ax.bar(xs + 0.26, [s["jxl"] for s in summary], 0.26, label="JPEG XL", color="#5cb85c")
ax.set_yscale("log"); ax.set_xticks(xs)
ax.set_xticklabels([s["cat"] for s in summary], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("bpp（对数，越低越好）"); ax.legend(); ax.grid(axis="y", alpha=.3, which="both")
ax.set_title("通用性矩阵：各类数据的无损 bpp")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "general.png"), dpi=130); plt.close(fig)

with open(os.path.join(OUT, "general.json"), "w", encoding="utf-8") as f:
    json.dump({"rows": rows, "summary": summary}, f, ensure_ascii=False, indent=1)
print("\n往返全部通过:", all(r["ok"] for r in rows))
