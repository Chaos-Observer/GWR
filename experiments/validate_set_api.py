"""集合压缩 API（gwr.setcodec）验证：单帧集合开销 + 8 帧相关序列往返。

运行：python experiments/validate_set_api.py
输出：results/v4/set_api.json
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
from gwr import v3
from gwr.setcodec import BLOCK, SEARCH, grow_set, wither_set

OUT = os.path.join(ROOT, "results", "v4", "set_api.json")
ALIGNED = os.path.join(ROOT, "results", "v4", "aligned_set.json")
N_IMAGES = 8
MULTI_GROUPS = {"camera", "moon", "astronaut"}
SMALL_SYNTHETIC = ("ui", "sierpinski", "checker")

# 修复前（纯 SAD）实测，见 results/v4/aligned_set.json 的历史运行。
BASELINE_SAD = {
    "aligned_delta_bytes": 7973718,
    "ratio": 2.902431212139682,
    "geomean_ratio": 2.5958127807134725,
    "mv_bytes": 238308,
    "mv_share_of_aligned_pct": 2.98866852326606,
    "shift_residual_bytes": 131299,
    "brightness_plus1_residual_bytes": 486323,
    "brightness_minus2_residual_bytes": 1188700,
    "small_synthetic_ratios": {"ui": 0.887, "sierpinski": 0.942, "checker": 0.961},
}


def _zsad_fix_section():
    """从 ZSAD 修复后的 aligned_set.json 汇总修复前后对比。"""
    with open(ALIGNED, encoding="utf-8") as f:
        d = json.load(f)
    tr = {b["to"]: b for b in d["by_transition"]}
    imgs = {r["image"]: r for r in d["images"]}

    after = {
        "aligned_delta_bytes": d["totals"]["aligned_delta_bytes"],
        "ratio": d["totals"]["aligned_ratio"],
        "geomean_ratio": d["totals"]["geomean_ratio"],
        "mv_bytes": d["totals"]["mv_bytes"],
        "mv_share_of_aligned_pct": d["totals"]["mv_share_of_aligned_pct"],
        "shift_residual_bytes": d["shift_frames"]["aligned_residual_bytes"],
        "brightness_plus1_residual_bytes": tr["亮度+1"]["aligned_residual_bytes"],
        "brightness_minus2_residual_bytes": tr["亮度-2"]["aligned_residual_bytes"],
    }
    before = {k: v for k, v in BASELINE_SAD.items() if k != "small_synthetic_ratios"}
    return {
        "sequence": {"n_images": len(imgs), "n_frames_each": N_IMAGES,
                     "block_size": BLOCK, "search_range": SEARCH},
        "before_metric": "SAD on BT.601 luma",
        "after_metric": "ZSAD + MV=(0,0) fallback by actual residual SAD",
        "before": before,
        "after": after,
        "small_synthetic_ratios": [{
            "image": n,
            "before": BASELINE_SAD["small_synthetic_ratios"][n],
            "after": float(imgs[n]["ratio_independent_over_aligned"]),
        } for n in SMALL_SYNTHETIC],
        "decode_verification_passed": bool(d["decode_verification"]["passed"]),
    }



def _clip_u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def make_sequence(img, seed):
    """与 validate_aligned_set.py 一致的 8 帧相关序列。"""
    rng = np.random.default_rng(seed)
    seq = [
        img,
        np.roll(img, -1, axis=1),
        np.roll(img, 1, axis=1),
        np.roll(img, -1, axis=0),
        np.roll(img, 1, axis=0),
        _clip_u8(img.astype(np.int16) + 1),
        _clip_u8(img.astype(np.int16) - 2),
        _clip_u8(img.astype(np.float64) + rng.normal(0.0, 1.0, img.shape)),
    ]
    return [np.ascontiguousarray(a) for a in seq]


def main():
    t_start = time.perf_counter()
    images = datasets.load()

    # ---- 1) 23 张图各自单独作为 1 帧集合：与单图 wither 比体积 ----
    single = []
    for name, cat, img in images:
        w_bytes = len(v3.wither(img))
        blob = wither_set([img])
        rec = grow_set(blob)
        ok = len(rec) == 1 and rec[0].shape == img.shape and (rec[0] == img).all()
        single.append({
            "image": name,
            "cat": cat,
            "shape": list(img.shape),
            "wither_bytes": int(w_bytes),
            "set_bytes": int(len(blob)),
            "overhead_bytes": int(len(blob) - w_bytes),
            "overhead_pct": float((len(blob) / w_bytes - 1) * 100),
            "roundtrip": bool(ok),
        })
        print(f"{name:11s} wither {w_bytes:7d}  集合 {len(blob):7d}  "
              f"头部 +{len(blob) - w_bytes:3d} B  ({len(blob) / w_bytes - 1:+.3%})", flush=True)

    total_w = int(sum(r["wither_bytes"] for r in single))
    total_s = int(sum(r["set_bytes"] for r in single))
    single_summary = {
        "n_images": len(single),
        "total_wither_bytes": total_w,
        "total_set_bytes": total_s,
        "total_overhead_bytes": total_s - total_w,
        "overhead_pct": float((total_s / total_w - 1) * 100),
        "max_overhead_bytes": int(max(r["overhead_bytes"] for r in single)),
        "all_roundtrip": bool(all(r["roundtrip"] for r in single)),
        "images": single,
    }

    # ---- 2) 8 帧相关序列：集合 API 端到端 ----
    multi = []
    for idx, (name, cat, img) in enumerate(images):
        if name not in MULTI_GROUPS:
            continue
        seq = make_sequence(img, seed=1000 + idx)
        blob = wither_set(seq)
        rec = grow_set(blob)
        ok = (len(rec) == len(seq) and all(
            a.shape == b.shape and (a == b).all() for a, b in zip(rec, seq)))
        indep = int(sum(len(v3.wither(x)) for x in seq))
        h, w = img.shape[:2]
        nby, nbx = (h + BLOCK - 1) // BLOCK, (w + BLOCK - 1) // BLOCK
        mv_bytes = int(nby * nbx * 2 * (len(seq) - 1))
        multi.append({
            "image": name,
            "cat": cat,
            "shape": list(img.shape),
            "independent_bytes": indep,
            "set_bytes": int(len(blob)),
            "ratio": float(indep / len(blob)),
            "mv_bytes": mv_bytes,
            "mv_share_pct": float(mv_bytes / len(blob) * 100),
            "roundtrip": bool(ok),
        })
        print(f"{name:11s} 独立 {indep:7d} → 集合 {len(blob):7d}  "
              f"{indep / len(blob):5.2f}x  MV {mv_bytes / len(blob):5.1%}  "
              f"往返 {'通过' if ok else '失败'}", flush=True)

    multi_summary = {
        "n_groups": len(multi),
        "n_frames": N_IMAGES,
        "total_independent_bytes": int(sum(r["independent_bytes"] for r in multi)),
        "total_set_bytes": int(sum(r["set_bytes"] for r in multi)),
        "ratio": float(sum(r["independent_bytes"] for r in multi)
                       / sum(r["set_bytes"] for r in multi)),
        "all_roundtrip": bool(all(r["roundtrip"] for r in multi)),
        "groups": multi,
    }

    out = {
        "experiment": "集合压缩 API（gwr.setcodec）验证",
        "settings": {
            "magic": "GWRS",
            "version": 3,
            "block_size": BLOCK,
            "search_range": SEARCH,
            "metric": "ZSAD on BT.601 luma + MV=(0,0) fallback",
            "mv_bytes_per_block": 2,
            "header_bytes_single_frame_set": 15 + 4,
            "sequence_length": N_IMAGES,
        },
        "single_frame_sets": single_summary,
        "multi_frame_sets": multi_summary,
        "zsad_matching_fix": _zsad_fix_section(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("\n==== 汇总 ====")
    print(f"单帧集合（{len(single)} 张）：wither {total_w} B → 集合 {total_s} B，"
          f"头部 +{total_s - total_w} B（{single_summary['overhead_pct']:+.3f}%），"
          f"往返 {'全部通过' if single_summary['all_roundtrip'] else '存在失败'}")
    print(f"8 帧序列（{len(multi)} 组）：独立 {multi_summary['total_independent_bytes']} B → "
          f"集合 {multi_summary['total_set_bytes']} B，"
          f"{multi_summary['ratio']:.2f}x，"
          f"往返 {'全部通过' if multi_summary['all_roundtrip'] else '存在失败'}")
    print(f"结果已写入 {OUT}（耗时 {out['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
