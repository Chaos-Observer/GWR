"""空间路径上下文表选择器验证：三模式体积、选中情况、耗时。

运行：
    python experiments/validate_spatial_ctxbank.py

前置：先运行 experiments/run_v3.py（改后结果在 results/v3/results.json）。
“改前”取 results/v4/spatial_bank.json（EMA 基线，v3_after 即为改前 v3 bpp）。
输出：results/v4/spatial_ctxbank.json
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets
from gwr import v2
from gwr.v2 import codec as C2

AFTER = os.path.join(ROOT, "results", "v3", "results.json")
BEFORE = os.path.join(ROOT, "results", "v4", "spatial_bank.json")
OUT = os.path.join(ROOT, "results", "v4", "spatial_ctxbank.json")
FOCUS = ["moon", "ui", "text", "checker", "sierpinski", "camera", "hubble", "cell"]


def geomean(v):
    return float(np.exp(np.mean(np.log(v))))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    before = {r["image"]: r for r in load_json(BEFORE)["lossless"]["images"]}
    after = {r["image"]: r for r in load_json(AFTER)}

    # 预热 numba
    C2._spatial(np.zeros((8, 8), np.int64), 0, 0)
    C2._spatial(np.zeros((8, 8), np.int64), 0, 1)
    C2._spatial(np.zeros((8, 8), np.int64), 0, 2)

    rows = []
    tot = {"enc_plain": 0.0, "enc_ema": 0.0, "enc_ctx": 0.0,
           "dec_plain": 0.0, "dec_ema": 0.0, "dec_ctx": 0.0}
    for name, cat, img in datasets.load():
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        n = h * w

        t0 = time.perf_counter()
        sp0, rec0 = C2._spatial(img, 0, 0)
        t1 = time.perf_counter()
        sp1, rec1 = C2._spatial(img, 0, 1)
        t2 = time.perf_counter()
        sp2, rec2 = C2._spatial(img, 0, 2)
        t3 = time.perf_counter()
        assert (rec0 == img).all() and (rec1 == img).all() and (rec2 == img).all(), name

        d0 = C2._spatial_dec(b"\x00" + sp0, h, w, C, 0)
        t4 = time.perf_counter()
        d1 = C2._spatial_dec(b"\x01" + sp1, h, w, C, 0)
        t5 = time.perf_counter()
        d2 = C2._spatial_dec(b"\x02" + sp2, h, w, C, 0)
        t6 = time.perf_counter()
        assert (d0 == img).all() and (d1 == img).all() and (d2 == img).all(), name

        sizes = [len(sp0), len(sp1), len(sp2)]
        mode = int(np.argmin(sizes))          # 平局保留更靠前的模式（0 > 1 > 2）
        best_before = min(sizes[0], sizes[1]) + 1
        best_after = sizes[mode] + 1
        wd = v2.wither(img, 0, mode="wavelet")
        spatial_win = best_after < len(wd)

        tot["enc_plain"] += t1 - t0
        tot["enc_ema"] += t2 - t1
        tot["enc_ctx"] += t3 - t2
        tot["dec_plain"] += t4 - t3
        tot["dec_ema"] += t5 - t4
        tot["dec_ctx"] += t6 - t5

        rows.append({
            "image": name,
            "cat": cat,
            "spatial_plain_bpp": sizes[0] * 8 / n,
            "spatial_ema_bpp": sizes[1] * 8 / n,
            "spatial_ctx_bpp": sizes[2] * 8 / n,
            "mode_selected": mode,
            "spatial_best_before_bpp": best_before * 8 / n,
            "spatial_best_after_bpp": best_after * 8 / n,
            "spatial_win": bool(spatial_win),
            "v3_before": before[name]["v3_after"],
            "v3_after": after[name]["v3"],
        })
        print(f"{name:11s} 空间 MED={sizes[0]*8/n:7.4f} EMA={sizes[1]*8/n:7.4f} "
              f"CTX={sizes[2]*8/n:7.4f} 选={mode} "
              f"v3 {before[name]['v3_after']:7.3f}→{after[name]['v3']:7.3f}")

    nz = [r for r in rows if r["cat"] != "随机噪声"]
    enc_base = tot["enc_plain"] + tot["enc_ema"]
    enc_new = enc_base + tot["enc_ctx"]
    mode_count = {str(m): sum(r["mode_selected"] == m for r in rows) for m in (0, 1, 2)}

    out = {
        "lossless": {
            "geomean_before": geomean([r["v3_before"] for r in nz]),
            "geomean_after": geomean([r["v3_after"] for r in nz]),
            "spatial_geomean": {
                "plain": geomean([r["spatial_plain_bpp"] for r in nz]),
                "ema_best": geomean([r["spatial_best_before_bpp"] for r in nz]),
                "ctx_best": geomean([r["spatial_best_after_bpp"] for r in nz]),
            },
            "spatial_path_images": [r["image"] for r in rows if r["spatial_win"]],
            "mode_selected_counts": mode_count,
            "mode_selected_images": {
                str(m): [r["image"] for r in rows if r["mode_selected"] == m] for m in (0, 1, 2)},
            "focus": {r["image"]: {
                "spatial_before_bpp": r["spatial_best_before_bpp"],
                "spatial_after_bpp": r["spatial_best_after_bpp"],
                "mode_selected": r["mode_selected"],
                "v3_before": r["v3_before"], "v3_after": r["v3_after"]}
                for r in rows if r["image"] in FOCUS},
            "images": rows,
        },
        "timing_seconds": {
            **{k: round(v, 3) for k, v in tot.items()},
            "encode_spatial_ratio_vs_before": round(enc_new / enc_base, 3),
            "decode_ctx_over_plain": round(tot["dec_ctx"] / max(tot["dec_plain"], 1e-9), 3),
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"\n无损几何平均 v3 {out['lossless']['geomean_before']:.4f} → "
          f"{out['lossless']['geomean_after']:.4f}")
    print("空间路径胜出的图:", out["lossless"]["spatial_path_images"])
    print("模式选择次数 0/1/2:", mode_count)
    print(f"空间编码耗时 x{out['timing_seconds']['encode_spatial_ratio_vs_before']:.2f}"
          f"（改前为 plain+EMA），CTX 解码 / plain = {out['timing_seconds']['decode_ctx_over_plain']:.3f}")
    print("焦点图（空间 bpp 改前→改后）:")
    for k, v in out["lossless"]["focus"].items():
        print(f"  {k:11s} {v['spatial_before_bpp']:8.4f} → {v['spatial_after_bpp']:8.4f} "
              f"(模式 {v['mode_selected']})  v3 {v['v3_before']:.4f}→{v['v3_after']:.4f}")


if __name__ == "__main__":
    main()
