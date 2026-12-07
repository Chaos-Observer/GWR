"""每帧 inter/intra 回退（gwr.setcodec v3 格式）验证。

对同一批 8 帧相关序列（make_sequence 与 validate_set_api.py 一致）分别测量：
  - 集合总字节（含 15 B 集合头 + 每帧 1 B 模式 + 4 B 长度）；
  - 内容字节（去掉上述固定头部，仅 MV + v3 码流），与 8.13 的 aligned 口径可比；
  - 逐帧模式选择（mode=0 inter / mode=1 intra）。

重点：
  1) 8.13 仍负收益的 3 张小合成图（ui / sierpinski / checker）内容压缩比 ≥ 1.0×；
  2) 3 组 8 帧序列（camera / moon / astronaut）总倍数不因模式字节变差；
  3) 每帧取 min ⇒ 集合总字节 ≤ Σ 独立 + 固定头部。

运行：python experiments/validate_set_fallback.py
输出：results/v4/set_fallback.json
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
from gwr.setcodec import (BLOCK, FRAME_LEN, MAGIC, MODE_INTER, MODE_INTRA,
                          SET_HDR, SEARCH, grow_set, wither_set)
from validate_set_api import make_sequence

OUT = os.path.join(ROOT, "results", "v4", "set_fallback.json")
SET_API = os.path.join(ROOT, "results", "v4", "set_api.json")
ALIGNED = os.path.join(ROOT, "results", "v4", "aligned_set.json")
N_FRAMES = 8
LARGE_GROUPS = ("camera", "moon", "astronaut")
SMALL_GROUPS = ("ui", "sierpinski", "checker")


def parse_frames(blob):
    """按格式解析每帧模式与字节构成，验证自描述性。"""
    hs = struct.calcsize(SET_HDR)
    magic, version, block, h, w, C, n = struct.unpack(SET_HDR, blob[:hs])
    assert magic == MAGIC and block == BLOCK, (magic, block)
    nby = (h + block - 1) // block
    nbx = (w + block - 1) // block
    mv_len = nby * nbx * 2
    flen = struct.calcsize(FRAME_LEN)
    pos, rows = hs, []
    for i in range(n):
        mode = blob[pos]
        pos += 1
        if mode == MODE_INTRA:
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            rows.append({"frame": i, "mode": "intra", "stream_bytes": m,
                         "mv_bytes": 0, "total_bytes": 1 + flen + m})
            pos += m
        elif mode == MODE_INTER:
            resid_mode = blob[pos]
            pos += 1
            pos += mv_len
            (m,) = struct.unpack(FRAME_LEN, blob[pos:pos + flen])
            pos += flen
            rows.append({"frame": i, "mode": "inter", "resid_mode": resid_mode,
                         "stream_bytes": m, "mv_bytes": mv_len,
                         "total_bytes": 1 + 1 + flen + mv_len + m})
            pos += m
        else:
            raise ValueError(f"未知模式 {mode}")
    assert pos == len(blob), (pos, len(blob))
    return rows, version


def _measure(name, img, seed):
    seq = make_sequence(img, seed)
    t0 = time.perf_counter()
    blob = wither_set(seq)
    rec = grow_set(blob)
    ok = (len(rec) == len(seq) and all(
        a.shape == b.shape and (a == b).all() for a, b in zip(rec, seq)))
    rows, version = parse_frames(blob)

    independent = int(sum(len(v3.wither(x)) for x in seq))
    set_bytes = int(len(blob))
    fixed = int(struct.calcsize(SET_HDR) + (1 + struct.calcsize(FRAME_LEN)) * len(seq)
                + sum(1 for r in rows if r["mode"] == "inter"))   # inter 残差表示 1 B
    content = set_bytes - fixed
    return {
        "image": name,
        "shape": list(img.shape),
        "independent_bytes": independent,
        "set_bytes": set_bytes,
        "fixed_header_bytes": fixed,
        "content_bytes": content,
        "ratio_content": float(independent / content),
        "ratio_incl_header": float(independent / set_bytes),
        "overhead_bytes": int(set_bytes - independent),
        "overhead_pct": float((set_bytes / independent - 1) * 100),
        "n_intra": sum(1 for r in rows if r["mode"] == "intra"),
        "n_inter": sum(1 for r in rows if r["mode"] == "inter"),
        "frames": rows,
        "bound_independent_plus_header": independent + fixed,
        "within_bound": bool(set_bytes <= independent + fixed),
        "roundtrip": bool(ok),
        "encode_seconds": round(time.perf_counter() - t0, 1),
    }


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    t_start = time.perf_counter()
    images = datasets.load()
    index = {name: (i, cat, img) for i, (name, cat, img) in enumerate(images)}

    prior_api = _load_json(SET_API)
    prior_aligned = _load_json(ALIGNED)
    prior_small = {r["image"]: r["ratio_independent_over_aligned"]
                   for r in prior_aligned["images"] if r["image"] in SMALL_GROUPS}

    large = []
    for name in LARGE_GROUPS:
        i, cat, img = index[name]
        r = _measure(name, img, seed=1000 + i)
        r["cat"] = cat
        large.append(r)
        print(f"{name:11s} 独立 {r['independent_bytes']:7d} → 集合 {r['set_bytes']:7d}  "
              f"{r['ratio_incl_header']:5.2f}x  内容 {r['ratio_content']:5.2f}x  "
              f"intra {r['n_intra']}/inter {r['n_inter']}  "
              f"往返 {'通过' if r['roundtrip'] else '失败'}", flush=True)

    small = []
    for name in SMALL_GROUPS:
        i, cat, img = index[name]
        r = _measure(name, img, seed=1000 + i)
        r["cat"] = cat
        r["ratio_before_8_13"] = float(prior_small[name])
        r["turned_positive"] = bool(r["ratio_content"] >= 1.0)
        small.append(r)
        print(f"{name:11s} 8.13 {r['ratio_before_8_13']:5.3f}x → 内容 "
              f"{r['ratio_content']:5.3f}x（含头 {r['ratio_incl_header']:5.3f}x）  "
              f"intra {r['n_intra']}/inter {r['n_inter']}  "
              f"往返 {'通过' if r['roundtrip'] else '失败'}", flush=True)

    large_indep = int(sum(r["independent_bytes"] for r in large))
    large_set = int(sum(r["set_bytes"] for r in large))
    new_ratio = float(large_indep / large_set)
    before_ratio = float(prior_api["multi_frame_sets"]["ratio"])
    out = {
        "experiment": "每帧 inter/intra 回退（gwr.setcodec 格式 v3）",
        "settings": {
            "magic": "GWRS",
            "version": 3,
            "block_size": BLOCK,
            "search_range": SEARCH,
            "mv_bytes_per_block": 2,
            "mode_bytes_per_frame": 1,
            "frame_len_bytes": 4,
            "fixed_header": "15 B 集合头 + 每帧 5 B（mode 1 + 长度 4）",
            "sequence_length": N_FRAMES,
            "ratio_content_definition": "Σ独立 / (集合总体积 − 固定头部)，与 8.13 aligned 口径可比",
            "ratio_incl_header_definition": "Σ独立 / 集合总体积",
        },
        "eight_frame_sequences": {
            "groups": large,
            "n_groups": len(large),
            "total_independent_bytes": large_indep,
            "total_set_bytes": large_set,
            "ratio": new_ratio,
            "ratio_before_8_13_set_api": before_ratio,
            "ratio_delta": float(new_ratio - before_ratio),
            "ratio_delta_pct": float((new_ratio / before_ratio - 1) * 100),
            "all_roundtrip": bool(all(r["roundtrip"] for r in large)),
            "all_within_bound": bool(all(r["within_bound"] for r in large)),
        },
        "small_synthetic_fallback": {
            "groups": small,
            "all_turned_positive": bool(all(r["turned_positive"] for r in small)),
            "all_roundtrip": bool(all(r["roundtrip"] for r in small)),
            "all_within_bound": bool(all(r["within_bound"] for r in small)),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    e, s = out["eight_frame_sequences"], out["small_synthetic_fallback"]
    print("\n==== 汇总 ====")
    print(f"8 帧序列（{e['n_groups']} 组）：独立 {e['total_independent_bytes']} B → "
          f"集合 {e['total_set_bytes']} B，{e['ratio']:.4f}x"
          f"（此前 {e['ratio_before_8_13_set_api']:.4f}x，"
          f"{e['ratio_delta_pct']:+.4f}%），"
          f"往返 {'全部通过' if e['all_roundtrip'] else '存在失败'}")
    print(f"3 张小合成图内容比：" + "，".join(
        f"{r['image']} {r['ratio_before_8_13']:.3f}→{r['ratio_content']:.3f}x"
        for r in small))
    print(f"全部 ≥1.0×：{s['all_turned_positive']}；"
          f"全部 ≤ 独立+固定头：{s['all_within_bound'] and e['all_within_bound']}")
    print(f"结果已写入 {OUT}（耗时 {out['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
