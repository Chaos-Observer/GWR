"""空间路径预测器库验证：体积、选中情况、耗时。

运行：
    python experiments/validate_spatial_bank.py [改前 results/v3/results.json]
输出：results/v4/spatial_bank.json

若不提供改前结果，则“改前”取当前（即只报改后绝对值）。
"""
import json
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets
from gwr import v2
from gwr.v2 import codec as C2

OUT = os.path.join(ROOT, "results", "v4", "spatial_bank.json")
GEOMEAN_BEFORE = 2.014          # docs/07-v3-report.md（不含噪声图）


def geomean(v):
    return float(np.exp(np.mean(np.log(v))))


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return {r["image"]: r for r in json.load(f)}


def main():
    after_path = os.path.join(ROOT, "results", "v3", "results.json")
    before_path = sys.argv[1] if len(sys.argv) > 1 else after_path
    before, after = load_rows(before_path), load_rows(after_path)

    # 预热 numba
    C2._spatial(np.zeros((8, 8), np.int64), 0, True)

    rows = []
    tot = {"enc_plain": 0.0, "enc_bank": 0.0, "dec_plain": 0.0, "dec_bank": 0.0}
    for name, cat, img in datasets.load():
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        n = h * w

        t0 = time.perf_counter()
        sp_p, rec_p = C2._spatial(img, 0, False)
        t1 = time.perf_counter()
        sp_b, rec_b = C2._spatial(img, 0, True)
        t2 = time.perf_counter()
        assert (rec_p == img).all() and (rec_b == img).all(), name

        d1 = C2._spatial_dec(b"\x00" + sp_p, h, w, C, 0)
        t3 = time.perf_counter()
        d2 = C2._spatial_dec(b"\x01" + sp_b, h, w, C, 0)
        t4 = time.perf_counter()
        assert (d1 == img).all() and (d2 == img).all(), name

        hdr = struct.calcsize(C2.HDR)
        v2_data = v2.wither(img, 0)
        raw = struct.unpack(C2.HDR, v2_data[:hdr])[6]
        bank_chosen = len(sp_b) < len(sp_p)
        sp_bytes = (len(sp_b) if bank_chosen else len(sp_p)) + 1      # +1 标志字节

        tot["enc_plain"] += t1 - t0
        tot["enc_bank"] += t2 - t1
        tot["dec_plain"] += t3 - t2
        tot["dec_bank"] += t4 - t3

        rows.append({
            "image": name,
            "cat": cat,
            "spatial_plain_bpp": len(sp_p) * 8 / n,
            "spatial_bank_bpp": len(sp_b) * 8 / n,
            "bank_selected": bank_chosen,
            "spatial_stream_bytes": sp_bytes,
            "v2_spatial_win": raw == 2,
            "v2_before": before[name]["v2"],
            "v2_after": after[name]["v2"],
            "v3_before": before[name]["v3"],
            "v3_after": after[name]["v3"],
            "flag_cost_bpp": 8 / n,          # 空间流头部 1 字节标志的固定开销
        })
        print(f"{name:11s} 空间 MED={len(sp_p)*8/n:7.4f} 库={len(sp_b)*8/n:7.4f} "
              f"选库={str(bank_chosen):5s} v2 {before[name]['v2']:7.3f}→{after[name]['v2']:7.3f} "
              f"v3 {before[name]['v3']:7.3f}→{after[name]['v3']:7.3f}")

    nz = [r for r in rows if r["cat"] != "随机噪声"]
    geo_after = geomean([r["v3_after"] for r in nz])
    geo_before = geomean([r["v3_before"] for r in nz])
    win = [r["image"] for r in rows if r["v2_spatial_win"]]
    gained = [r["image"] for r in rows if r["v3_after"] < r["v3_before"] - r["flag_cost_bpp"]]
    # 仅多出 1 字节标志、无实质变差
    flag_only = [r["image"] for r in rows
                 if abs(r["v3_after"] - r["v3_before"]) <= 1.5 * r["flag_cost_bpp"]]
    worse = [r["image"] for r in rows
             if r["v3_after"] - r["v3_before"] > 1.5 * r["flag_cost_bpp"]]
    enc_ratio = (tot["enc_plain"] + tot["enc_bank"]) / max(tot["enc_plain"], 1e-9)
    dec_ratio = tot["dec_bank"] / max(tot["dec_plain"], 1e-9)

    out = {
        "lossless": {
            "geomean_before": GEOMEAN_BEFORE,
            "geomean_before_measured": geo_before,
            "geomean_after": geo_after,
            "v2_geomean_before": geomean([r["v2_before"] for r in nz]),
            "v2_geomean_after": geomean([r["v2_after"] for r in nz]),
            "spatial_path_images": win,
            "bank_selected_images": [r["image"] for r in rows if r["bank_selected"]],
            "improved": gained,
            "flag_only": flag_only,
            "worse": worse,
            "images": rows,
        },
        "timing_seconds": {
            **{k: round(v, 3) for k, v in tot.items()},
            "encode_spatial_ratio": round(enc_ratio, 3),
            "decode_bank_over_plain": round(dec_ratio, 3),
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"\n无损几何平均 v3 {geo_before:.3f} → {geo_after:.3f}（基线 {GEOMEAN_BEFORE}）")
    print("空间路径胜出的图:", win)
    print("库被选中:", out["lossless"]["bank_selected_images"])
    print("改善:", gained, " 仅标志开销:", flag_only, " 实质变差:", worse)
    print(f"耗时：空间编码 x{enc_ratio:.2f}（多编一次库），解码 x{dec_ratio:.2f}")


if __name__ == "__main__":
    main()
