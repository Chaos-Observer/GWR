"""真实 3D 体数据序列验证：逐层切片当作相关图像序列，对比独立压缩与 wither_set。

数据（scikit-image 自带真实体数据）：
    cells3d  (60, 2, 256, 256) uint16  取 1 个通道 → 60 层灰度
    brain    (10, 256, 256)    uint16  → 10 层灰度
    kidney   (16, 512, 512, 3) uint16  → 16 层彩色，2×2 均值下采样到 256×256
    lily     (922, 922, 4)     uint16  实为单幅 2D RGBA 图，非体数据 → 跳过

每层按整卷 min/max 归一化到 uint8（**仅测试用**，真实医学数据应保留原始位深）。

对每个体数据：
    独立 = Σ len(v3.wither(x_i))
    集合 = len(wither_set(x_0..x_{n-1}))
集合码流的 inter 残差先经锯齿（zigzag）双射再进 v3，小负差不再被表示成 255；
解码时逆映射恢复。解析集合码流得到每帧 mode（intra/inter）与实际 MV 字节，统计 MV 占比；
再用 grow_set 还原并逐像素比对。

cells3d 体量大，为控制时间只跑前 12 层子集（brain/kidney 全量）。

运行：python experiments/validate_set_real.py
输出：results/v4/set_zigzag.json
"""
import json
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gwr import v3                       # noqa: E402
from gwr.setcodec import (               # noqa: E402
    BLOCK, FRAME_LEN, MODE, MODE_INTRA, RESID_ZIGZAG, SET_HDR, grow_set, wither_set,
)

OUT = os.path.join(ROOT, "results", "v4", "set_zigzag.json")
SUBSET_LAYERS = 12


class Skip(Exception):
    pass


# ---------------------------------------------------------------- 数据装载
def load_cells3d():
    import skimage.data as d
    vol = d.cells3d()                    # (60, 2, 256, 256)
    ch = 1                               # 单通道即可；1 = 细胞核
    return {
        "name": "cells3d",
        "frames_raw": vol[:, ch],
        "channel": ch,
        "source_shape": list(vol.shape),
        "note": f"取通道 {ch}",
    }


def load_brain():
    import skimage.data as d
    vol = d.brain()                      # (10, 256, 256)
    return {"name": "brain", "frames_raw": vol, "source_shape": list(vol.shape)}


def load_kidney():
    import skimage.data as d
    vol = d.kidney()                     # (16, 512, 512, 3)
    z, hh, ww, c = vol.shape
    ds = vol.astype(np.float64).reshape(z, hh // 2, 2, ww // 2, 2, c).mean(axis=(2, 4))
    return {
        "name": "kidney",
        "frames_raw": ds,
        "source_shape": list(vol.shape),
        "downsample": "2×2 均值，512×512 → 256×256",
    }


def load_lily():
    import skimage.data as d
    x = d.lily()
    if x.ndim != 3 or x.shape[0] == x.shape[1]:
        raise Skip(f"lily() 返回 {tuple(x.shape)} 的单幅 2D RGBA 图，不是 3D 体数据")
    return {"name": "lily", "frames_raw": x, "source_shape": list(x.shape)}


def to_uint8_stack(vol):
    """整卷 min/max 归一化到 uint8（测试用途），返回帧列表与归一化参数。"""
    v = np.asarray(vol)
    lo, hi = float(v.min()), float(v.max())
    if hi > lo:
        u = np.clip(np.rint((v - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)
    else:
        u = np.zeros(v.shape, dtype=np.uint8)
    frames = [np.ascontiguousarray(a) for a in u]
    return frames, {"min": lo, "max": hi, "note": "整卷 min/max 线性归一化到 uint8，仅测试用"}


# ---------------------------------------------------------------- 码流解析
def parse_modes(blob, h, w, n):
    """返回 [(mode, mv_bytes, payload_bytes)]，用于统计帧模式与 MV 开销。"""
    hs = struct.calcsize(SET_HDR)
    flen = struct.calcsize(FRAME_LEN)
    nby = (h + BLOCK - 1) // BLOCK
    nbx = (w + BLOCK - 1) // BLOCK
    mv_bytes = nby * nbx * 2
    pos = hs
    out = []
    for _ in range(n):
        mode = blob[pos]
        pos += 1
        if mode == MODE_INTRA:
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            out.append({"mode": "intra", "mv_bytes": 0, "payload_bytes": m})
            pos += m
        else:
            resid_mode = blob[pos]
            pos += 1
            pos += mv_bytes
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            out.append({"mode": "inter",
                        "resid_mode": "zigzag" if resid_mode == RESID_ZIGZAG else "mod256",
                        "mv_bytes": mv_bytes, "payload_bytes": m})
            pos += m
    if pos != len(blob):
        raise ValueError(f"码流解析长度不符：{pos} != {len(blob)}")
    return out


def pair_diagnostic(frames):
    """前两帧的 MV=0 诊断：相关性 + 残差在不同表示下的 v3 体积。"""
    if len(frames) < 2:
        return None
    a = frames[1].astype(np.int16)
    b = frames[0].astype(np.int16)
    d = a - b
    mod = (d % 256).astype(np.uint8)          # mod 256 残差表示
    off = ((d + 128) % 256).astype(np.uint8)  # 对照：带符号偏移表示
    r = (d % 256).astype(np.int16)
    d8 = np.where(r < 128, r, r - 256)        # 有符号差 [-128,127]
    zig = np.where(d8 >= 0, 2 * d8, -2 * d8 - 1).astype(np.uint8)  # 锯齿映射
    return {
        "pair": [0, 1],
        "note": "MV=0 逐像素差；offset128/zigzag 为诊断对照，zigzag 用于现行码流",
        "mean_abs_diff": float(np.abs(d).mean()),
        "zero_diff_fraction": float((d == 0).mean()),
        "orig_bytes": int(len(v3.wither(frames[1]))),
        "residual_mod256_bytes": int(len(v3.wither(mod))),
        "residual_offset128_bytes": int(len(v3.wither(off))),
        "residual_zigzag_bytes": int(len(v3.wither(zig))),
    }


# ---------------------------------------------------------------- 单个体数据
def run_volume(name, frames, extra, subset=False):
    h, w = frames[0].shape[:2]
    C = 1 if frames[0].ndim == 2 else frames[0].shape[2]

    t0 = time.perf_counter()
    indep_each = [len(v3.wither(f)) for f in frames]
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    blob = wither_set(frames)
    t_set = time.perf_counter() - t0

    t0 = time.perf_counter()
    rec = grow_set(blob)
    t_dec = time.perf_counter() - t0

    roundtrip = (len(rec) == len(frames) and
                 all(r.shape == f.shape and (r == f).all()
                     for r, f in zip(rec, frames)))
    if not roundtrip:
        bad = [i for i, (r, f) in enumerate(zip(rec, frames)) if not np.array_equal(r, f)]
        raise AssertionError(f"{name} 往返不一致，帧 {bad}")

    modes = parse_modes(blob, h, w, len(frames))
    mv_total = int(sum(m["mv_bytes"] for m in modes))
    n_intra = sum(1 for m in modes if m["mode"] == "intra")
    n_inter = sum(1 for m in modes if m["mode"] == "inter")
    n_zigzag = sum(1 for m in modes if m.get("resid_mode") == "zigzag")
    n_mod256 = sum(1 for m in modes if m.get("resid_mode") == "mod256")
    indep_total = int(sum(indep_each))
    set_bytes = len(blob)

    row = {
        "name": name,
        "subset": subset,
        "n_layers": len(frames),
        "shape": [int(h), int(w)] + ([] if C == 1 else [int(C)]),
        "channels": C,
        "independent_bytes": indep_total,
        "set_bytes": set_bytes,
        "ratio": float(indep_total / set_bytes),
        "saving_pct": float((1 - set_bytes / indep_total) * 100),
        "mv_bytes": mv_total,
        "mv_share_pct": float(mv_total / set_bytes * 100),
        "intra_frames": n_intra,
        "inter_frames": n_inter,
        "inter_mod256_frames": n_mod256,
        "inter_zigzag_frames": n_zigzag,
        "mode_sequence": "".join("I" if m["mode"] == "intra" else "P" for m in modes),
        "roundtrip_identical": bool(roundtrip),
        "independent_each_bytes": [int(v) for v in indep_each],
        "pair_diagnostic": pair_diagnostic(frames),
        "encode_seconds": round(t_set, 1),
        "independent_seconds": round(t_enc, 1),
        "decode_seconds": round(t_dec, 1),
    }
    row.update(extra)
    return row


def report_line(r):
    return (f"{r['name']:9s}{'[subset]' if r['subset'] else '        '} "
            f"{r['n_layers']:3d} 层 独立 {r['independent_bytes']:8d} B → "
            f"集合 {r['set_bytes']:8d} B  {r['ratio']:5.2f}×  "
            f"MV {r['mv_share_pct']:5.2f}%  I/P {r['intra_frames']}/{r['inter_frames']}  "
            f"往返 {'OK' if r['roundtrip_identical'] else 'FAIL'}  ({r['encode_seconds']}s)")


def geomean(vals):
    return float(np.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def main():
    t_start = time.perf_counter()
    datasets = []
    skipped = []

    # cells3d：体量大，为控制时间只跑前 12 层子集
    spec = load_cells3d()
    frames, norm = to_uint8_stack(spec["frames_raw"])
    meta = {k: spec[k] for k in ("channel", "source_shape", "note")}
    meta["normalization"] = norm

    sub = run_volume("cells3d", frames[:SUBSET_LAYERS],
                     dict(meta, full_layers=len(frames)), subset=True)
    print(report_line(sub), flush=True)
    datasets.append(sub)

    for loader in (load_brain, load_kidney, load_lily):
        try:
            spec = loader()
        except Skip as e:
            skipped.append({"name": loader.__name__.replace("load_", ""), "reason": str(e)})
            print(f"跳过：{e}", flush=True)
            continue
        frames, norm = to_uint8_stack(spec["frames_raw"])
        meta = {k: v for k, v in spec.items() if k not in ("frames_raw", "name")}
        meta["normalization"] = norm
        row = run_volume(spec["name"], frames, meta)
        print(report_line(row), flush=True)
        datasets.append(row)

    # cells3d 只跑 12 层子集，故所有数据集（含 subset 行）都纳入汇总
    main_rows = datasets
    total_indep = int(sum(r["independent_bytes"] for r in main_rows))
    total_set = int(sum(r["set_bytes"] for r in main_rows))
    ratios = [r["ratio"] for r in main_rows]

    out = {
        "experiment": "真实 3D 体数据逐层序列：独立压缩 vs wither_set（inter 残差锯齿映射）",
        "settings": {
            "block": BLOCK,
            "search": 4,
            "delta": 0,
            "subset_layers_for_smoke_test": SUBSET_LAYERS,
            "cells3d_layers_used": SUBSET_LAYERS,
            "cells3d_note": "cells3d 体量大，仅跑前 12 层子集以控制时间；brain/kidney 全量",
            "residual_representation": "mod 256 残差经 zigzag 双射后进 v3，解码逆映射",
            "data_source": "scikit-image 自带体数据",
        },
        "datasets": datasets,
        "skipped": skipped,
        "summary": {
            "n_volumes": len(main_rows),
            "total_layers": int(sum(r["n_layers"] for r in main_rows)),
            "total_independent_bytes": total_indep,
            "total_set_bytes": total_set,
            "overall_ratio": float(total_indep / total_set),
            "overall_saving_pct": float((1 - total_set / total_indep) * 100),
            "geomean_ratio": geomean(ratios),
            "geomean_saving_pct": float((1 - 1 / geomean(ratios)) * 100),
            "all_roundtrip_identical": bool(all(r["roundtrip_identical"] for r in datasets)),
            "total_mv_bytes": int(sum(r["mv_bytes"] for r in main_rows)),
            "mv_share_pct": float(sum(r["mv_bytes"] for r in main_rows) / total_set * 100),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    s = out["summary"]
    print("\n==== 汇总 ====")
    print(f"{s['n_volumes']} 个体数据 / {s['total_layers']} 层：独立 {total_indep} B → "
          f"集合 {total_set} B，{s['overall_ratio']:.2f}×（省 {s['overall_saving_pct']:.1f}%）；"
          f"几何平均 {s['geomean_ratio']:.2f}×")
    print(f"MV 合计 {s['total_mv_bytes']} B，占 {s['mv_share_pct']:.2f}%；"
          f"往返全部一致：{s['all_roundtrip_identical']}")
    print(f"结果已写入 {OUT}（耗时 {out['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
