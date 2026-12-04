"""PREDBANK 验证：无损体积变化、被选中图、有损单调性。

运行：python experiments/validate_predbank.py    输出：results/v4/predbank.json
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets
from gwr import v2, v3
from gwr.v3 import preproc as P

OUT = os.path.join(ROOT, "results", "v4", "predbank.json")
BASELINE_GEOMEAN = 2.014          # docs/07-v3-report.md（不含噪声图）
TARGETS = ("ui", "mandelbrot", "camera")
DELTAS = (4, 8, 16, 24)


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def entropy(a):
    _, c = np.unique(a, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def parse_baseline():
    """从改前 run_v3 输出解析每图无损 v3 bpp；文件不在则返回空。"""
    path = os.path.join(ROOT, "results", "_baseline_run_v3.txt")
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8-sig"):
        m = re.match(r"(\S+)\s+\S+\s+无损 v2=\s*([\d.]+)\s*→\s*v3=\s*([\d.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return out


def main():
    with open(os.path.join(ROOT, "results", "v3", "results.json"), encoding="utf-8") as f:
        v3rows = {r["image"]: r for r in json.load(f)}
    base = parse_baseline()

    rows, imgs = [], {}
    for name, cat, img in datasets.load():
        imgs[name] = img
        n = img.shape[0] * img.shape[1]
        after, selected = float(v3rows[name]["v3"]), v3rows[name]["pre"]
        res, payload = P._predbank_fwd(img)
        pb_bpp = (len(payload) + len(v2.wither(res))) * 8 / n
        med_h = entropy(P._med_fwd(img)) if img.ndim == 2 else None
        before = base.get(name, after)
        rows.append({
            "image": name,
            "cat": cat,
            "before": before,
            "after": after,
            # 改前 bpp 从 3 位小数的日志解析，故用 1e-3 容差判“变差”
            "worse": after > before + 1e-3,
            "selected": selected,
            "predbank_candidate_bpp": pb_bpp,
            "predbank_residual_H": entropy(res),
            "med_residual_H": med_h,
        })
        print(f"{name:11s} 选中={selected:6s} v3={after:8.3f} "
              f"PREDBANK 候选={pb_bpp:8.3f} bpp")

    nz = [r for r in rows if r["cat"] != "随机噪声"]
    after_geo = float(np.exp(np.mean([np.log(r["after"]) for r in nz])))
    selected = [r["image"] for r in rows if r["selected"] == P.NAMES[P.PREDBANK]]

    lossy = {}
    for name in TARGETS:
        img = imgs[name]
        n = img.shape[0] * img.shape[1]
        bpp, ps = {}, {}
        for d in DELTAS:
            c = v3.wither(img, d)
            rec = v3.grow(c)
            bpp[str(d)] = len(c) * 8 / n
            ps[str(d)] = psnr(rec, img)
        mono = all(bpp[str(DELTAS[i + 1])] <= bpp[str(DELTAS[i])] + 1e-12
                   for i in range(len(DELTAS) - 1))
        lossy[name] = {"bpp": bpp, "psnr": ps, "monotone": mono}
        print(f"{name:11s} 有损 bpp " +
              " ".join(f"Δ{d}={bpp[str(d)]:.4f}" for d in DELTAS) +
              f"  单调={mono}")

    out = {
        "lossless": {
            "baseline_geomean": BASELINE_GEOMEAN,
            "after_geomean": after_geo,
            "predbank_selected": selected,
            "images": rows,
        },
        "lossy_monotonicity": lossy,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n无损几何平均 {BASELINE_GEOMEAN} → {after_geo:.3f}")
    print("PREDBANK 选中:", selected or "无")
    print("有损单调:", {k: v["monotone"] for k, v in lossy.items()})


if __name__ == "__main__":
    main()
