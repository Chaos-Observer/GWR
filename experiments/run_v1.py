"""GWR v1（凋零-生长）概念验证实验。

E1 无损：5 种凋零掩码建模方式 vs PNG / WebP-lossless / JPEG2000-lossless
E2 率失真：GWR vs JPEG / JPEG2000 / WebP / 分形
E3 分形生长：解压 = 迭代求不动点（任意初值收敛到同一结果）
E4 渐进生长：只用前 k 个子带重建

运行：python experiments/run_v1.py   结果输出到 results/v1/
"""
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "results", ".mpl"))

import numpy as np
from PIL import Image
from skimage import data
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gwr.v1.codec import wither, grow, MASK_MODES
from gwr.v1.wavelet import band_list, idwt2, synthesis_gains
from gwr import fractal

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(ROOT, "results", "v1")
os.makedirs(OUT, exist_ok=True)

IMAGES = {
    "camera": data.camera(),
    "brick": data.brick(),
    "grass": data.grass(),
}

MODE_CN = {
    "explicit": "显式存掩码",
    "conway_seed": "固定种子 Conway",
    "parent_gol": "父带 Conway 预测",
    "causal_ca": "因果 CA（自学规则）",
    "weighted_ca": "加权因果 CA",
}


def psnr(a, b):
    mse = ((a.astype(np.float64) - b) ** 2).mean()
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def pil_size(img, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, **kw)
    b = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(b)).convert("L"))
    return len(b), rec


# ---------------------------------------------------------------- E1
def exp_lossless():
    rows = []
    for name, img in IMAGES.items():
        n = img.size
        r = {"image": name}
        r["PNG"] = pil_size(img, "PNG", optimize=True)[0] * 8 / n
        r["WebP-无损"] = pil_size(img, "WEBP", lossless=True, quality=100, method=6)[0] * 8 / n
        sz, rec = pil_size(img, "JPEG2000", irreversible=False)
        assert (rec == img).all()
        r["JPEG2000-无损"] = sz * 8 / n
        for m in MASK_MODES:
            t = time.time()
            c, st, _ = wither(img, 0, mask_mode=m, return_stats=True)
            te = time.time() - t
            ok = bool((grow(c) == img).all())
            r[m] = {"bpp": len(c) * 8 / n, "mask": st["mask"] / n, "mag": st["mag"] / n,
                    "sign": st["sign"] / n, "lossless": ok, "enc_s": round(te, 2)}
            print(f"[E1] {name:7s} {m:12s} {r[m]['bpp']:.3f} bpp  mask={r[m]['mask']:.3f}  ok={ok}")
        rows.append(r)

    fig, axes = plt.subplots(1, len(rows), figsize=(15, 4.6), sharey=False)
    for ax, r in zip(axes, rows):
        labels, mask, rest, colors = [], [], [], []
        for m in MASK_MODES:
            labels.append(MODE_CN[m]); mask.append(r[m]["mask"]); rest.append(r[m]["mag"] + r[m]["sign"])
            colors.append("#d9534f")
        y = np.arange(len(labels))
        ax.barh(y, rest, color="#9aa5b1", label="幅值+符号")
        ax.barh(y, mask, left=rest, color="#d9534f", label="凋零掩码")
        for k, b in enumerate(["PNG", "WebP-无损", "JPEG2000-无损"]):
            ax.axvline(r[b], ls="--", color=["#5cb85c", "#337ab7", "#f0ad4e"][k], label=b)
        ax.set_yticks(y); ax.set_yticklabels(labels if ax is axes[0] else [""] * len(labels))
        ax.set_title(f"{r['image']}（无损，越短越好）"); ax.set_xlabel("bpp")
        lo = min(min(rest), r["WebP-无损"]) * 0.85
        ax.set_xlim(lo, max(r["PNG"], max(a + b for a, b in zip(mask, rest))) * 1.03)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "e1_lossless.png"), dpi=130); plt.close(fig)
    return rows


# ---------------------------------------------------------------- E2
def exp_rd():
    res = {}
    for name, img in IMAGES.items():
        n = img.size
        cur = {}
        for m in ("explicit", "weighted_ca"):
            pts = []
            for d in (3, 5, 8, 12, 18, 28, 40):
                c = wither(img, d, mask_mode=m)
                pts.append((len(c) * 8 / n, psnr(grow(c), img)))
            cur["GWR-" + MODE_CN[m]] = pts
        cur["JPEG"] = [(lambda s, rec: (s * 8 / n, psnr(rec, img)))(*pil_size(img, "JPEG", quality=q, optimize=True))
                       for q in (10, 20, 35, 50, 70, 85, 95)]
        cur["WebP"] = [(lambda s, rec: (s * 8 / n, psnr(rec, img)))(*pil_size(img, "WEBP", quality=q, method=6))
                       for q in (5, 20, 40, 60, 80, 92)]
        cur["JPEG2000"] = [(lambda s, rec: (s * 8 / n, psnr(rec, img)))(
            *pil_size(img, "JPEG2000", quality_mode="rates", quality_layers=[r])) for r in (80, 40, 20, 12, 8, 5)]
        fr = []
        for R in (16, 8):
            codes, meta, bits = fractal.encode(img, R)
            fr.append((bits / n, psnr(fractal.decode(codes, meta, iters=15), img)))
        cur["分形 IFS"] = sorted(fr)
        res[name] = cur
        print(f"[E2] {name} done")

    fig, axes = plt.subplots(1, len(res), figsize=(16, 4.8))
    style = {"JPEG": ("#5cb85c", "s"), "WebP": ("#337ab7", "^"), "JPEG2000": ("#f0ad4e", "D"),
             "分形 IFS": ("#8e44ad", "*")}
    for ax, (name, cur) in zip(axes, res.items()):
        for k, pts in cur.items():
            pts = sorted(pts)
            col, mk = style.get(k, ("#d9534f" if "加权" in k else "#e8a0a0", "o"))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, label=k,
                    lw=2.2 if k.startswith("GWR") else 1.4)
        ax.set_xlim(0, 3.2); ax.set_title(f"{name} 率失真（越靠左上越好）")
        ax.set_xlabel("bpp"); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "e2_rate_distortion.png"), dpi=130); plt.close(fig)
    return res


# ---------------------------------------------------------------- E3
def exp_fractal_growth():
    img = IMAGES["camera"]
    codes, meta, bits = fractal.encode(img, 8)
    gray, tr_g = fractal.decode(codes, meta, iters=10, return_trace=True)
    noise0 = np.random.default_rng(0).uniform(0, 255, img.shape)
    lena0 = IMAGES["brick"].astype(np.float64)
    _, tr_n = fractal.decode(codes, meta, iters=10, x0=noise0, return_trace=True)
    _, tr_b = fractal.decode(codes, meta, iters=10, x0=lena0, return_trace=True)
    show = [0, 1, 2, 4, 6, 10]
    fig, axes = plt.subplots(3, len(show), figsize=(14, 7.4))
    for row, (tr, lab) in enumerate([(tr_g, "从灰色"), (tr_n, "从噪声"), (tr_b, "从砖墙图")]):
        for col, k in enumerate(show):
            ax = axes[row, col]; ax.imshow(tr[k], cmap="gray", vmin=0, vmax=255); ax.axis("off")
            ax.set_title(f"{lab} 第{k}次迭代\n{psnr(tr[k], img):.1f} dB", fontsize=9)
    fig.suptitle(f"分形解压 = 迭代求不动点（码流 {bits/8/1024:.1f} KB, {bits/img.size:.2f} bpp）", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "e3_fractal_fixed_point.png"), dpi=120); plt.close(fig)
    d_end = float(max(np.abs(tr_g[-1] - tr_n[-1]).max(), np.abs(tr_g[-1] - tr_b[-1]).max()))
    curve = {lab: [psnr(f, img) for f in tr] for tr, lab in [(tr_g, "gray"), (tr_n, "noise"), (tr_b, "brick")]}
    print(f"[E3] 三种初值最终最大差 {d_end:.4f}")
    return {"bpp": bits / img.size, "max_diff_between_starts": d_end, "psnr_curve": curve}


# ---------------------------------------------------------------- E4
def exp_progressive():
    img = IMAGES["camera"]
    levels = 5
    c, st, q = wither(img, 6, levels=levels, mask_mode="weighted_ca", return_stats=True)
    gains = synthesis_gains(img.shape, levels)
    bands = band_list(img.shape, levels)
    stages = [1, 4, 7, 10, 13, 16]
    fig, axes = plt.subplots(2, len(stages), figsize=(15, 5.6))
    alive_total = int((q != 0).sum())
    for col, k in enumerate(stages):
        coef = np.zeros(img.shape)
        alive = np.zeros(img.shape, dtype=np.uint8)
        for name, _, _, sl in bands[:k]:
            step = 6 / gains[name]
            cq = q[sl]
            coef[sl] = np.sign(cq) * (np.abs(cq) + 0.5) * step
            alive[sl] = cq != 0
        rec = np.clip(idwt2(np.rint(coef).astype(np.int64), levels) + 128, 0, 255)
        axes[0, col].imshow(rec, cmap="gray", vmin=0, vmax=255); axes[0, col].axis("off")
        axes[0, col].set_title(f"生长到第{k}个子带\n{psnr(rec, img):.1f} dB", fontsize=9)
        axes[1, col].imshow(alive, cmap="magma"); axes[1, col].axis("off")
        axes[1, col].set_title(f"存活系数 {alive.sum()}/{alive_total}", fontsize=9)
    fig.suptitle("渐进生长：先 LL 骨架，再逐层长出细节（下排：小波域中的存活/凋零掩码）", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "e4_progressive_growth.png"), dpi=120); plt.close(fig)
    dead = 1 - alive_total / img.size
    print(f"[E4] 凋零比例 {dead:.1%}")
    return {"dead_ratio": dead, "bpp": len(c) * 8 / img.size}


if __name__ == "__main__":
    Image.fromarray(np.hstack(list(IMAGES.values()))).save(os.path.join(OUT, "test_images.png"))
    out = {"E1_lossless": exp_lossless(), "E3_fractal": exp_fractal_growth(),
           "E4_progressive": exp_progressive(), "E2_rd": exp_rd()}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("done ->", OUT)
