"""GWR v2 实验：丰富图像集上的无损 / 率失真(BD-rate) / 累积消融 / 速度。

运行：python experiments/run_v2.py    输出：results/v2/
"""
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "v2")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "results", ".mpl"))

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gwr import v2
from gwr.v2 import kernel as K
from gwr.v1.codec import wither as v1_wither
from datasets import load

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DELTAS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
COL = {"GWR v2": "#d9534f", "JPEG": "#5cb85c", "WebP": "#337ab7", "JPEG2000": "#f0ad4e", "AVIF": "#8e44ad",
       "PNG": "#7f8c8d", "WebP-无损": "#337ab7", "JPEG2000-无损": "#f0ad4e", "GWR v1": "#e8a0a0"}


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def pil(img, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, **kw)
    b = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(b)).convert("L" if img.ndim == 2 else "RGB"))
    return len(b), rec


def npx(img):
    return img.shape[0] * img.shape[1]


def bd_rate(ref, test):
    """Bjontegaard delta rate：test 相对 ref 在相同 PSNR 下的平均码率变化（负 = 更省）。"""
    ref, test = sorted(ref, key=lambda p: p[1]), sorted(test, key=lambda p: p[1])
    lo = max(min(p[1] for p in ref), min(p[1] for p in test), 28.0)
    hi = min(max(p[1] for p in ref), max(p[1] for p in test), 46.0)
    if hi - lo < 1.0:
        return None
    def integ(pts):
        x = np.array([p[1] for p in pts]); y = np.log(np.array([p[0] for p in pts]))
        c = np.polyfit(x, y, min(3, len(pts) - 1))
        P = np.polyint(c)
        return (np.polyval(P, hi) - np.polyval(P, lo)) / (hi - lo)
    return float(np.exp(integ(test) - integ(ref)) - 1) * 100


# ---------------------------------------------------------------- 无损
def exp_lossless(imgs):
    rows = []
    for name, cat, img in imgs:
        n = npx(img)
        r = {"image": name, "cat": cat}
        r["PNG"] = pil(img, "PNG", optimize=True)[0] * 8 / n
        r["WebP-无损"] = pil(img, "WEBP", lossless=True, quality=100, method=6)[0] * 8 / n
        r["JPEG2000-无损"] = pil(img, "JPEG2000", irreversible=False)[0] * 8 / n
        t = time.time(); c = v2.wither(img); r["enc_s"] = time.time() - t
        t = time.time(); rec = v2.grow(c); r["dec_s"] = time.time() - t
        assert (rec == img).all(), name
        r["GWR v2"] = v2.bpp(c, img)
        r["GWR v2-仅小波"] = v2.bpp(v2.wither(img, 0, mode="wavelet"), img)
        if img.ndim == 2:
            r["GWR v1"] = len(v1_wither(img if img.shape[0] % 32 == 0 and img.shape[1] % 32 == 0 else
                                        np.pad(img, ((0, -img.shape[0] % 32), (0, -img.shape[1] % 32)), "symmetric"),
                                        0, mask_mode="weighted_ca")) * 8 / n
        rows.append(r)
        print(f"[无损] {name:11s} v2={r['GWR v2']:.3f} PNG={r['PNG']:.3f} WebP={r['WebP-无损']:.3f} J2K={r['JPEG2000-无损']:.3f}")

    fig, ax = plt.subplots(figsize=(15, 5))
    keys = ["GWR v1", "GWR v2-仅小波", "GWR v2", "WebP-无损", "JPEG2000-无损"]
    x = np.arange(len(rows)); wd = 0.16
    for i, k in enumerate(keys):
        vals = [(r[k] / r["PNG"] - 1) * 100 if k in r else np.nan for r in rows]
        ax.bar(x + (i - 2) * wd, vals, wd, label=k, color=COL.get(k, "#f2b8b5"))
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['image']}\n{r['cat']}" for r in rows], fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("相对 PNG 的体积变化 %（越低越好）"); ax.set_title("无损压缩：23 张图（相对 PNG）")
    ax.legend(); ax.grid(axis="y", alpha=.3); ax.set_ylim(-100, 60)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "lossless.png"), dpi=130); plt.close(fig)
    return rows


# ---------------------------------------------------------------- 率失真
def rd_curves(img):
    n = npx(img)
    cur = {}
    pts = []
    for d in DELTAS:
        c = v2.wither(img, d)
        pts.append((v2.bpp(c, img), psnr(v2.grow(c), img)))
    cur["GWR v2"] = pts
    cur["JPEG"] = [(s * 8 / n, psnr(r, img)) for s, r in
                   (pil(img, "JPEG", quality=q, optimize=True) for q in (8, 15, 25, 40, 55, 70, 82, 90, 95))]
    cur["WebP"] = [(s * 8 / n, psnr(r, img)) for s, r in
                   (pil(img, "WEBP", quality=q, method=6) for q in (5, 15, 30, 50, 70, 85, 95))]
    cur["JPEG2000"] = [(s * 8 / n, psnr(r, img)) for s, r in
                       (pil(img, "JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[k])
                        for k in (120, 60, 30, 16, 9, 5, 3))]
    cur["AVIF"] = [(s * 8 / n, psnr(r, img)) for s, r in
                   (pil(img, "AVIF", quality=q, speed=4) for q in (10, 25, 40, 55, 70, 82, 92))]
    return cur


def exp_rd(imgs):
    res, bd = {}, {}
    for name, cat, img in imgs:
        if cat == "随机噪声":
            continue
        cur = rd_curves(img)
        res[name] = cur
        bd[name] = {k: bd_rate(cur[k], cur["GWR v2"]) for k in ("JPEG", "WebP", "JPEG2000", "AVIF")}
        print(f"[率失真] {name:11s} BD-rate: " + " ".join(f"{k}={v:+.1f}%" if v is not None else f"{k}=NA"
                                                     for k, v in bd[name].items()))
    show = ["camera", "astronaut", "brick", "text", "retina", "ui", "mandelbrot", "hubble"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.4))
    for ax, nm in zip(axes.flat, show):
        for k, pts in res[nm].items():
            pts = sorted(pts)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, color=COL[k], label=k,
                    lw=2.4 if k == "GWR v2" else 1.3)
        ax.set_xlim(0, 3); ax.set_ylim(24, 50); ax.grid(alpha=.3)
        ax.set_title(nm); ax.set_xlabel("bpp"); ax.set_ylabel("PSNR dB")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("率失真曲线（越靠左上越好）", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "rd_curves.png"), dpi=120); plt.close(fig)

    names = list(bd)
    fig, ax = plt.subplots(figsize=(15, 5))
    x = np.arange(len(names)); wd = 0.2
    for i, k in enumerate(("JPEG", "WebP", "JPEG2000", "AVIF")):
        vals = [bd[n][k] if bd[n][k] is not None else np.nan for n in names]
        ax.bar(x + (i - 1.5) * wd, vals, wd, color=COL[k], label=f"相对 {k}")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("BD-rate %（负 = GWR 更省）"); ax.set_ylim(-80, 120); ax.grid(axis="y", alpha=.3); ax.legend()
    ax.set_title("GWR v2 在相同 PSNR 下的码率差（28–46 dB 区间）")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "bd_rate.png"), dpi=130); plt.close(fig)
    return res, bd


# ---------------------------------------------------------------- 累积消融
STEPS = [
    ("基线(v1式)", dict(flags=0, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+活动度上下文", dict(flags=K.F_ACT, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+父节点", dict(flags=K.F_ACT | K.F_PARENT, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+幅值上下文", dict(flags=K.F_ACT | K.F_PARENT | K.F_MAGCTX, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+符号上下文", dict(flags=K.F_ACT | K.F_PARENT | K.F_MAGCTX | K.F_SIGN, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+双速率概率", dict(flags=v2.ALL_FLAGS, rounding=0.5, adapt_offset=False, chroma=1.0)),
    ("+死区量化", dict(flags=v2.ALL_FLAGS, rounding=0.38, adapt_offset=False, chroma=1.0)),
    ("+自适应重建偏移", dict(flags=v2.ALL_FLAGS, rounding=0.38, adapt_offset=True, chroma=1.0)),
    ("+色度步长加权", dict(flags=v2.ALL_FLAGS, rounding=0.38, adapt_offset=True, chroma=1.6)),
]


def exp_ablation(imgs):
    sub = [(n, c, i) for n, c, i in imgs if c != "随机噪声"]
    out = []
    ref = {}
    for si, (label, opt) in enumerate(STEPS + [("+像素域路径(auto)", None)]):
        if opt is None:
            ll = [v2.bpp(v2.wither(img, 0), img) for _, _, img in sub]
            bds = []
            for name, cat, img in sub:
                pts = [(v2.bpp(c, img), psnr(v2.grow(c), img)) for c in (v2.wither(img, d) for d in (3, 6, 12, 24))]
                b = bd_rate(ref[name], pts)
                if b is not None:
                    bds.append(b)
            out.append({"step": label, "lossless_bpp": float(np.mean(ll)), "bd_vs_base": float(np.mean(bds))})
            print(f"[消融] {label:12s} 无损均值 {out[-1]['lossless_bpp']:.3f} bpp  有损 BD {out[-1]['bd_vs_base']:+.1f}%")
            continue
        ll, bds = [], []
        for name, cat, img in sub:
            ll.append(v2.bpp(v2.wither(img, 0, mode="wavelet", **opt), img))
            pts = []
            for d in (3, 6, 12, 24):
                c = v2.wither(img, d, mode="wavelet", **opt)
                pts.append((v2.bpp(c, img), psnr(v2.grow(c), img)))
            if si == 0:
                ref[name] = pts
            b = bd_rate(ref[name], pts)
            if b is not None:
                bds.append(b)
        out.append({"step": label, "lossless_bpp": float(np.mean(ll)), "bd_vs_base": float(np.mean(bds))})
        print(f"[消融] {label:12s} 无损均值 {out[-1]['lossless_bpp']:.3f} bpp  有损 BD {out[-1]['bd_vs_base']:+.1f}%")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
    lab = [o["step"] for o in out]
    a1.plot(lab, [o["lossless_bpp"] for o in out], "o-", color="#d9534f")
    a1.set_title("无损：平均 bpp（越低越好）"); a1.tick_params(axis="x", rotation=40)
    a2.bar(lab, [o["bd_vs_base"] for o in out], color="#d9534f")
    a2.set_title("有损：相对基线的 BD-rate %（越低越好）"); a2.tick_params(axis="x", rotation=40)
    for a in (a1, a2):
        a.grid(alpha=.3)
        for t in a.get_xticklabels():
            t.set_ha("right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ablation.png"), dpi=130); plt.close(fig)
    return out


def contact_sheet(imgs):
    fig, axes = plt.subplots(3, 8, figsize=(18, 7))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (n, c, img) in zip(axes.flat, imgs):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(f"{n}\n{c} {img.shape[1]}×{img.shape[0]}", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "dataset.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    imgs = load()
    contact_sheet(imgs)
    res = {"lossless": exp_lossless(imgs)}
    rd, bd = exp_rd(imgs)
    res["rd"], res["bd_rate"] = rd, bd
    res["ablation"] = exp_ablation(imgs)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("done ->", OUT)
