"""集合级压缩验证：机制二（帧间残差）主实验 + 机制一（共享模型）对照。

对 23 张测试图的每一张构造一个 8 张的「相关序列」：x_0 = 原图，x_1..x_7 = 平移/亮度/噪声扰动。
比较
    独立：Σ len(v3.wither(x_i))
    序列：len(v3.wither(x_0)) + Σ_{i>=1} len(v3.wither((x_i - x_{i-1}) mod 256))
并用 v3.grow 实际还原残差、链式重建，抽 3 组逐像素比对。

机制一：统计 23 张单图码流中「空间路径上下文表」（mode=2，C×68 B）字节占总字节的比例。

运行：python experiments/validate_set.py
输出：results/v4/set_compression.json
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
from gwr import v3

OUT = os.path.join(ROOT, "results", "v4", "set_compression.json")

N_IMAGES = 8                       # 序列长度（含原图）
V3HDR = "<BHHBH"                   # kind, h, w, C, payload_len
V2HDR = "<HHBBBBBff"               # h, w, C, levels, lossless, flags, raw, delta, chroma
VARIANT_NAMES = [
    "原图",
    "水平左移1",
    "水平右移1",
    "垂直上移1",
    "垂直下移1",
    "亮度+1",
    "亮度-2",
    "轻微噪声(σ=1)",
]


def _clip_u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def make_sequence(img, seed):
    """原图 + 7 个变体，共 8 张；覆盖水平/垂直 ±1 平移、亮度 ±1/±2、轻微噪声。"""
    rng = np.random.default_rng(seed)
    seq = [
        img,
        np.roll(img, -1, axis=1),                       # 左移
        np.roll(img, 1, axis=1),                        # 右移
        np.roll(img, -1, axis=0),                       # 上移
        np.roll(img, 1, axis=0),                        # 下移
        _clip_u8(img.astype(np.int16) + 1),             # 亮度 +1
        _clip_u8(img.astype(np.int16) - 2),             # 亮度 -2
        _clip_u8(img.astype(np.float64) + rng.normal(0.0, 1.0, img.shape)),  # 噪声
    ]
    return [np.ascontiguousarray(a) for a in seq]


def diff_u8(cur, prev):
    """模 256 残差 (cur - prev)，uint8。"""
    return ((cur.astype(np.int16) - prev.astype(np.int16)) % 256).astype(np.uint8)


def add_u8(diff, prev):
    """(diff + prev) mod 256，uint8。"""
    return ((diff.astype(np.int16) + prev.astype(np.int16)) % 256).astype(np.uint8)


def parse_stream(data):
    """解析 v3 码流，返回 total、preproc kind、上下文表字节、预处理器负载字节等。"""
    hs3 = struct.calcsize(V3HDR)
    assert data[:4] == b"GWR3", "不是 v3 码流"
    kind, h, w, c3, n_payload = struct.unpack(V3HDR, data[4:4 + hs3])
    payload = data[4 + hs3:4 + hs3 + n_payload]
    stream = data[4 + hs3 + n_payload:]
    hs2 = struct.calcsize(V2HDR)
    sh, sw, sc, levels, lossless, flags, raw, delta, chroma = struct.unpack(
        V2HDR, stream[:hs2])
    from gwr.v2 import spatial as S2
    spatial_mode = int(stream[hs2]) if raw == 2 else None
    # 上下文表字节 = C 个平面 × 68 字节（v2.spatial.CTX_BYTES）
    tab_bytes = sc * S2.CTX_BYTES if (raw == 2 and spatial_mode == 2) else 0
    v3_header = 4 + struct.calcsize(V3HDR)
    v2_header = struct.calcsize(V2HDR) + (1 if raw == 2 else 0)
    return {
        "total": len(data),
        "preproc_kind": int(kind),
        "preproc_payload": len(payload),
        "v2_raw": int(raw),
        "v2_spatial_mode": spatial_mode,
        "v2_channels": int(sc),
        "tab_bytes": int(tab_bytes),
        "header_bytes": int(v3_header + v2_header),
    }


def geomean(vals):
    return float(np.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def main():
    t_start = time.perf_counter()
    rows = []
    verify_groups = []
    verify_idx = {0, 1, 2}          # camera / moon / astronaut 三组做解码验证
    decoded_ok = True

    for idx, (name, cat, img) in enumerate(datasets.load()):
        seq = make_sequence(img, seed=1000 + idx)
        assert len(seq) == N_IMAGES
        diffs = [diff_u8(seq[i], seq[i - 1]) for i in range(1, N_IMAGES)]

        t0 = time.perf_counter()
        base_stream = v3.wither(seq[0])
        base_bytes = len(base_stream)
        indep_bytes = [base_bytes]
        for x in seq[1:]:
            indep_bytes.append(len(v3.wither(x)))
        diff_streams = [v3.wither(d) for d in diffs]
        diff_bytes = [len(s) for s in diff_streams]
        dt = time.perf_counter() - t0

        indep_total = int(sum(indep_bytes))
        seq_total = int(base_bytes + sum(diff_bytes))
        ratio = indep_total / seq_total
        saving = (1.0 - seq_total / indep_total) * 100.0

        # 机制一：只用原图码流统计模型/表字节
        info = parse_stream(base_stream)
        row = {
            "image": name,
            "cat": cat,
            "shape": list(img.shape),
            "independent_bytes": indep_total,
            "sequence_bytes": seq_total,
            "ratio": float(ratio),
            "saving_pct": float(saving),
            "base_bytes": int(base_bytes),
            "independent_each": [int(v) for v in indep_bytes],
            "diff_each": [int(v) for v in diff_bytes],
            "model": info,
            "encode_seconds": round(dt, 3),
        }
        rows.append(row)
        print(f"{name:11s} 独立 {indep_total:7d}  序列 {seq_total:7d}  "
              f"比值 {ratio:6.2f}x  省 {saving:5.1f}%  ({dt:5.1f}s)", flush=True)

        # 保存 3 组用于真实解码验证
        if idx in verify_idx:
            verify_groups.append({
                "image": name,
                "originals": seq,
                "base_stream": base_stream,
                "diff_streams": diff_streams,
            })

    # ---- 解码验证：grow 还原残差，再链式 (diff + x_{i-1}) mod 256 ----
    verify_rows = []
    for g in verify_groups:
        prev = v3.grow(g["base_stream"])
        ok = bool((prev == g["originals"][0]).all())
        diffs_ok = []
        for i, s in enumerate(g["diff_streams"], start=1):
            d = v3.grow(s)
            rec = add_u8(d, prev)
            eq = bool(rec.shape == g["originals"][i].shape and
                      (rec == g["originals"][i]).all())
            diffs_ok.append(eq)
            ok = ok and eq
            prev = rec
        decoded_ok = decoded_ok and ok
        verify_rows.append({"image": g["image"], "passed": ok, "diff_checks": diffs_ok})
        print(f"解码验证 {g['image']:11s} {'通过' if ok else '失败'}", flush=True)

    # ---- 汇总 ----
    total_indep = int(sum(r["independent_bytes"] for r in rows))
    total_seq = int(sum(r["sequence_bytes"] for r in rows))
    ratios = [r["ratio"] for r in rows]
    ranking = sorted(rows, key=lambda r: r["ratio"], reverse=True)

    tab_total = int(sum(r["model"]["tab_bytes"] for r in rows))
    payload_total = int(sum(r["model"]["preproc_payload"] for r in rows))
    total_bytes = int(sum(r["model"]["total"] for r in rows))
    headers_total = int(sum(r["model"]["header_bytes"] for r in rows))
    mode2_images = [r["image"] for r in rows if r["model"]["v2_spatial_mode"] == 2]

    # 按「变体类型」汇总残差代价，便于解释哪些相关性真正可被 delta 利用
    by_transition = []
    for i, nm in enumerate(VARIANT_NAMES[1:]):
        s = int(sum(r["diff_each"][i] for r in rows))
        by_transition.append({
            "to": nm,
            "diff_bytes": s,
            "vs_base_ratio": float(s / total_bytes),
        })

    out = {
        "experiment": "集合级压缩验证（机制二 帧间残差 / 机制一 共享模型）",
        "n_images_per_set": N_IMAGES,
        "variant_names": VARIANT_NAMES,
        "mechanism2": {
            "definition": "独立=Σlen(wither(x_i))；序列=len(wither(x_0))+Σlen(wither((x_i-x_{i-1}) mod 256))",
            "dataset_size": len(rows),
            "total_independent_bytes": total_indep,
            "total_sequence_bytes": total_seq,
            "total_ratio": float(total_indep / total_seq),
            "total_saving_pct": float((1 - total_seq / total_indep) * 100),
            "geomean_ratio": geomean(ratios),
            "geomean_saving_pct": float((1 - 1 / geomean(ratios)) * 100),
            "best3": [{"image": r["image"], "ratio": r["ratio"], "saving_pct": r["saving_pct"]}
                      for r in ranking[:3]],
            "worst3": [{"image": r["image"], "ratio": r["ratio"], "saving_pct": r["saving_pct"]}
                       for r in ranking[-3:]],
            "by_transition": by_transition,
            "verdict": ("负收益：未对齐帧的逐像素残差熵高于原图" if total_indep / total_seq < 1
                        else "正收益：残差可被无损编码有效压缩"),
            "images": rows,
        },
        "decode_verification": {
            "method": "v3.grow 还原 diff_i，再 (diff + x_{i-1}) mod 256 逐像素比对",
            "groups": verify_rows,
            "passed": decoded_ok,
        },
        "mechanism1": {
            "definition": "单图码流中空间路径上下文表字节（C×68 B）÷ 总字节",
            "total_bytes": total_bytes,
            "tab_bytes": tab_total,
            "tab_share_pct": float(tab_total / total_bytes * 100),
            "preproc_payload_bytes": payload_total,
            "preproc_payload_share_pct": float(payload_total / total_bytes * 100),
            "header_bytes": headers_total,
            "header_share_pct": float(headers_total / total_bytes * 100),
            "tab_plus_payload_share_pct": float((tab_total + payload_total) / total_bytes * 100),
            "spatial_mode2_images": mode2_images,
            "uniform_68_each": {
                "bytes": len(rows) * 68,
                "share_pct": float(len(rows) * 68 / total_bytes * 100),
            },
            "verdict": "不成立（占比 < 0.5%）" if tab_total / total_bytes < 0.005 else "需进一步评估",
            "per_image": [{
                "image": r["image"], "total": r["model"]["total"],
                "tab_bytes": r["model"]["tab_bytes"],
                "preproc_kind": r["model"]["preproc_kind"],
                "preproc_payload": r["model"]["preproc_payload"],
                "spatial_mode": r["model"]["v2_spatial_mode"],
                "share_pct": float(r["model"]["tab_bytes"] / r["model"]["total"] * 100),
            } for r in rows],
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("\n==== 汇总 ====")
    print(f"合计：独立 {total_indep} B → 序列 {total_seq} B，"
          f"比值 {out['mechanism2']['total_ratio']:.2f}x，省 {out['mechanism2']['total_saving_pct']:.1f}%")
    print(f"几何平均比值 {out['mechanism2']['geomean_ratio']:.2f}x，"
          f"省 {out['mechanism2']['geomean_saving_pct']:.1f}%")
    print("收益前三:", [(r["image"], round(r["ratio"], 1)) for r in ranking[:3]])
    print(f"解码验证: {'全部通过' if decoded_ok else '存在失败'}")
    print(f"机制一 上下文表占比: {out['mechanism1']['tab_share_pct']:.4f}% "
          f"（{tab_total}/{total_bytes} B）；预处理器负载占比 "
          f"{out['mechanism1']['preproc_payload_share_pct']:.4f}%")
    print(f"结果已写入 {OUT}（耗时 {out['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
