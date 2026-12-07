"""集合级压缩验证（补对齐）：块匹配运动补偿 vs 朴素帧间 delta vs 逐帧独立。

对 23 张测试图的每一张构造与上一轮相同的 8 帧相关序列：
    x_0 原图，x_1..x_4 水平/垂直 ±1 平移，x_5 亮度 +1，x_6 亮度 -2，x_7 σ=1 噪声。
比较
    独立：Σ len(v3.wither(x_i))
    朴素：len(v3.wither(x_0)) + Σ len(v3.wither((x_i - x_{i-1}) mod 256))
    对齐：len(v3.wither(x_0)) + Σ [ len(v3.wither(r_i)) + MV 字节 ]
其中 r_i = (x_i - warp(x_{i-1}, MV)) mod 256，块 16×16、搜索 ±4，
搜索准则为去均值 SAD（ZSAD），并始终保留 MV=(0,0) 候选（按实际残差 SAD 逐块取小），
每个块的运动矢量 (dx, dy) 按 2 字节（int8 ×2）如实计入。

解码验证：camera / moon / astronaut 三组，把 MV 序列化成字节再解析回来，
用 v3.grow 还原每一帧残差，按 MV 反向 warp 后 (r + warped) mod 256 逐像素比对。

运行：python experiments/validate_aligned_set.py
输出：results/v4/aligned_set.json
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets
from gwr import v3

OUT = os.path.join(ROOT, "results", "v4", "aligned_set.json")
N_IMAGES = 8
BLOCK = 16
SEARCH = 4
MV_BYTES_PER_BLOCK = 2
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
SHIFT_IDX = [1, 2, 3, 4]
VERIFY_IDX = {0, 1, 2}          # camera / moon / astronaut


# ---------------------------------------------------------------- 序列与残差
def _clip_u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def make_sequence(img, seed):
    """与 validate_set.py 完全一致的 8 帧序列。"""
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
    return ((cur.astype(np.int16) - prev.astype(np.int16)) % 256).astype(np.uint8)


def add_u8(diff, prev):
    return ((diff.astype(np.int16) + prev.astype(np.int16)) % 256).astype(np.uint8)


# ---------------------------------------------------------------- 块匹配
def _luma(img):
    """亮度平面（int16）；彩色用 BT.601 权重。"""
    if img.ndim == 2:
        return img.astype(np.int16)
    a = img.astype(np.int32)
    return ((299 * a[..., 0] + 587 * a[..., 1] + 114 * a[..., 2] + 500) // 1000
            ).astype(np.int16)


def _padded_dims(shape):
    H, W = shape[:2]
    Hp = ((H + BLOCK - 1) // BLOCK) * BLOCK
    Wp = ((W + BLOCK - 1) // BLOCK) * BLOCK
    return H, W, Hp, Wp


def _gather_block_sad(windows, cur_blocks, dyv, dxv, Hp, Wp):
    """按每块的运动矢量从搜索窗口中取出候选块，返回逐块普通 SAD。"""
    nby, nbx = cur_blocks.shape[:2]
    sad = np.empty((nby, nbx), dtype=np.int32)
    for dy in range(-SEARCH, SEARCH + 1):
        mrow = dyv == dy
        if not mrow.any():
            continue
        cand_rows = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK]
        for dx in range(-SEARCH, SEARCH + 1):
            mask = mrow & (dxv == dx)
            if not mask.any():
                continue
            cand = cand_rows[:, SEARCH + dx:SEARCH + dx + Wp:BLOCK]
            d = np.abs(cand[mask].astype(np.int32) - cur_blocks[mask])
            sad[mask] = d.sum(axis=(1, 2), dtype=np.int32)
    return sad


def block_match(cur, prev):
    """以 prev 为参考，对 cur 做块匹配（ZSAD + MV=(0,0) 候选）。

    返回 mv: (nby, nbx, 2) int16，最后一维为 (dy, dx)，取值 [-SEARCH, SEARCH]。
    搜索准则为去均值 SAD（ZSAD）：每块当前值与候选值各自减块均值后再算绝对差，
    对亮度直流漂移不敏感；搜索得到 MV 后，再与 MV=(0,0) 按**实际残差**（不减均值）
    的绝对值和逐块取小，避免亮度漂移帧被配上虚假大位移。全图块网格上向量化。
    """
    H, W, Hp, Wp = _padded_dims(cur.shape)
    cur_l = _luma(cur)
    prev_l = _luma(prev)
    # 右/下边界用边缘像素补到块的整数倍；搜索区再向外补 SEARCH 圈。
    cur_p = np.pad(cur_l, ((0, Hp - H), (0, Wp - W)), mode="edge")
    prev_p = np.pad(prev_l, ((0, Hp - H), (0, Wp - W)), mode="edge")
    prev_p = np.pad(prev_p, ((SEARCH, SEARCH), (SEARCH, SEARCH)), mode="edge")

    nby, nbx = Hp // BLOCK, Wp // BLOCK
    cur_blocks = (cur_p.reshape(nby, BLOCK, nbx, BLOCK)
                  .transpose(0, 2, 1, 3).astype(np.int32))
    windows = np.lib.stride_tricks.sliding_window_view(
        prev_p, (BLOCK, BLOCK))                     # (Hp+2S-B+1, Wp+2S-B+1, B, B)

    cur_z = cur_blocks - cur_blocks.mean(axis=(2, 3), keepdims=True)
    best_zsad = np.full((nby, nbx), np.inf, dtype=np.float64)
    best_dy = np.zeros((nby, nbx), dtype=np.int16)
    best_dx = np.zeros((nby, nbx), dtype=np.int16)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            cand = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK,
                           SEARCH + dx:SEARCH + dx + Wp:BLOCK].astype(np.int32)
            cand_z = cand - cand.mean(axis=(2, 3), keepdims=True)
            zsad = np.abs(cand_z - cur_z).sum(axis=(2, 3))
            better = zsad < best_zsad
            if better.any():
                best_zsad[better] = zsad[better]
                best_dy[better] = dy
                best_dx[better] = dx

    # 始终把 MV=(0,0) 纳入候选：与搜索解按实际残差 SAD 逐块取小。
    sad_zero = np.abs(
        windows[SEARCH:SEARCH + Hp:BLOCK, SEARCH:SEARCH + Wp:BLOCK].astype(np.int32)
        - cur_blocks).sum(axis=(2, 3), dtype=np.int32)
    sad_search = _gather_block_sad(windows, cur_blocks, best_dy, best_dx, Hp, Wp)
    use_zero = sad_zero <= sad_search
    best_dy[use_zero] = 0
    best_dx[use_zero] = 0
    return np.stack([best_dy, best_dx], axis=-1)


def warp_prediction(prev, mv):
    """按每块 (dy, dx) 从 prev 取像素，返回与 prev 同尺寸的预测图。"""
    H, W, Hp, Wp = _padded_dims(prev.shape)
    nby, nbx = mv.shape[:2]

    def _warp_plane(plane):
        p = np.pad(plane, ((0, Hp - H), (0, Wp - W)), mode="edge")
        p = np.pad(p, ((SEARCH, SEARCH), (SEARCH, SEARCH)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(p, (BLOCK, BLOCK))
        out = np.empty((nby, nbx, BLOCK, BLOCK), dtype=plane.dtype)
        dyv, dxv = mv[..., 0], mv[..., 1]
        for dy in range(-SEARCH, SEARCH + 1):
            mrow = dyv == dy
            if not mrow.any():
                continue
            cand_rows = windows[SEARCH + dy:SEARCH + dy + Hp:BLOCK]
            for dx in range(-SEARCH, SEARCH + 1):
                mask = mrow & (dxv == dx)
                if not mask.any():
                    continue
                cand = cand_rows[:, SEARCH + dx:SEARCH + dx + Wp:BLOCK]
                out[mask] = cand[mask]
        return out.transpose(0, 2, 1, 3).reshape(Hp, Wp)[:H, :W]

    if prev.ndim == 2:
        return np.ascontiguousarray(_warp_plane(prev))
    return np.ascontiguousarray(np.stack(
        [_warp_plane(prev[..., c]) for c in range(prev.shape[2])], axis=-1))


def pack_mv(mv):
    return np.stack([mv[..., 0], mv[..., 1]], axis=-1).astype(np.int8).tobytes()


def unpack_mv(raw, nby, nbx):
    return np.frombuffer(raw, dtype=np.int8).reshape(nby, nbx, 2).astype(np.int16)


# ---------------------------------------------------------------- 单图实验
def _process_one(args):
    idx, name, cat, img = args
    t0 = time.perf_counter()
    seq = make_sequence(img, seed=1000 + idx)

    # 独立
    streams = [v3.wither(x) for x in seq]
    independent_each = [len(s) for s in streams]
    base_stream = streams[0]

    # 朴素 delta
    naive_each = []
    for i in range(1, N_IMAGES):
        d = diff_u8(seq[i], seq[i - 1])
        naive_each.append(len(v3.wither(d)))

    # 对齐 delta（块匹配 + 运动补偿）
    frames = []
    aligned_streams = []
    aligned_each = []
    mv_total = 0
    for i in range(1, N_IMAGES):
        cur, prev = seq[i], seq[i - 1]
        mv = block_match(cur, prev)
        warped = warp_prediction(prev, mv)
        resid = diff_u8(cur, warped)
        stream = v3.wither(resid)
        nby, nbx = mv.shape[:2]
        mv_bytes = MV_BYTES_PER_BLOCK * nby * nbx
        mv_total += mv_bytes
        aligned_streams.append(stream)
        aligned_each.append(len(stream) + mv_bytes)

        signed = ((cur.astype(np.int16) - warped.astype(np.int16) + 128) % 256) - 128
        frames.append({
            "to": VARIANT_NAMES[i],
            "independent_bytes": int(independent_each[i]),
            "naive_residual_bytes": int(naive_each[i - 1]),
            "aligned_residual_bytes": int(len(stream)),
            "mv_bytes": int(mv_bytes),
            "aligned_frame_total": int(len(stream) + mv_bytes),
            "zero_fraction": float((resid == 0).mean()),
            "mean_abs_signed_residual": float(np.abs(signed).mean()),
        })

    independent_total = int(sum(independent_each))
    naive_total = int(independent_each[0] + sum(naive_each))
    aligned_total = int(independent_each[0] + sum(aligned_each))

    # 解码验证：MV 走字节序列化，避免“免费 MV”的假验证
    verify = None
    if idx in VERIFY_IDX:
        rec = v3.grow(base_stream)
        checks = [bool(rec.shape == seq[0].shape and (rec == seq[0]).all())]
        prev = rec
        for i in range(1, N_IMAGES):
            mv = block_match(seq[i], seq[i - 1])
            nby, nbx = mv.shape[:2]
            mv_rec = unpack_mv(pack_mv(mv), nby, nbx)
            warped = warp_prediction(prev, mv_rec)
            resid = v3.grow(aligned_streams[i - 1])
            rec = add_u8(resid, warped)
            checks.append(bool(rec.shape == seq[i].shape and (rec == seq[i]).all()))
            prev = rec
        verify = {"image": name, "frame_checks": checks,
                  "passed": bool(all(checks))}

    return {
        "image": name,
        "cat": cat,
        "shape": list(img.shape),
        "blocks": [int(v) for v in block_match(seq[1], seq[0]).shape[:2]],
        "independent_bytes": independent_total,
        "naive_delta_bytes": naive_total,
        "aligned_delta_bytes": aligned_total,
        "ratio_independent_over_aligned": float(independent_total / aligned_total),
        "aligned_pct_of_independent": float(aligned_total / independent_total * 100),
        "mv_bytes": int(mv_total),
        "mv_share_pct": float(mv_total / aligned_total * 100),
        "frames": frames,
        "verify": verify,
        "encode_seconds": round(time.perf_counter() - t0, 2),
    }


def geomean(vals):
    return float(np.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def main():
    t_start = time.perf_counter()
    images = datasets.load()
    jobs = [(i, n, c, a) for i, (n, c, a) in enumerate(images)]
    workers = min(8, os.cpu_count() or 1)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_one, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(f"{r['image']:11s} 独立 {r['independent_bytes']:7d}  "
                  f"朴素 {r['naive_delta_bytes']:7d}  对齐 {r['aligned_delta_bytes']:7d}  "
                  f"比值 {r['ratio_independent_over_aligned']:5.2f}x  "
                  f"MV {r['mv_bytes']:6d} B ({r['mv_share_pct']:4.1f}%)  "
                  f"({r['encode_seconds']:5.1f}s)", flush=True)
    rows.sort(key=lambda r: -r["independent_bytes"])

    total_indep = int(sum(r["independent_bytes"] for r in rows))
    total_naive = int(sum(r["naive_delta_bytes"] for r in rows))
    total_aligned = int(sum(r["aligned_delta_bytes"] for r in rows))
    mv_total = int(sum(r["mv_bytes"] for r in rows))
    ratios = [r["ratio_independent_over_aligned"] for r in rows]
    n_frames = len(rows) * (N_IMAGES - 1)

    # 按变换类型汇总
    by_transition = []
    for k, nm in enumerate(VARIANT_NAMES[1:]):
        indep = int(sum(r["frames"][k]["independent_bytes"] for r in rows))
        naive = int(sum(r["frames"][k]["naive_residual_bytes"] for r in rows))
        alres = int(sum(r["frames"][k]["aligned_residual_bytes"] for r in rows))
        mv = int(sum(r["frames"][k]["mv_bytes"] for r in rows))
        zero = float(np.mean([r["frames"][k]["zero_fraction"] for r in rows]))
        mae = float(np.mean([r["frames"][k]["mean_abs_signed_residual"] for r in rows]))
        by_transition.append({
            "to": nm,
            "independent_bytes": indep,
            "naive_residual_bytes": naive,
            "aligned_residual_bytes": alres,
            "mv_bytes": mv,
            "aligned_frame_total": alres + mv,
            "aligned_vs_independent_ratio": float((alres + mv) / indep),
            "mean_zero_fraction": zero,
            "mean_abs_signed_residual": mae,
        })

    shift_frames = [r["frames"][k - 1] for r in rows for k in SHIFT_IDX]
    shift = {
        "n_frames": len(shift_frames),
        "independent_bytes": int(sum(f["independent_bytes"] for f in shift_frames)),
        "naive_residual_bytes": int(sum(f["naive_residual_bytes"] for f in shift_frames)),
        "aligned_residual_bytes": int(sum(f["aligned_residual_bytes"] for f in shift_frames)),
        "mv_bytes": int(sum(f["mv_bytes"] for f in shift_frames)),
        "zero_fraction": float(np.mean([f["zero_fraction"] for f in shift_frames])),
        "mean_abs_signed_residual": float(np.mean(
            [f["mean_abs_signed_residual"] for f in shift_frames])),
    }
    shift["aligned_frame_total"] = shift["aligned_residual_bytes"] + shift["mv_bytes"]
    shift["aligned_vs_independent_ratio"] = float(
        shift["aligned_frame_total"] / shift["independent_bytes"])
    shift["aligned_vs_naive_ratio"] = float(
        shift["aligned_frame_total"] / shift["naive_residual_bytes"])

    verify_rows = [r["verify"] for r in rows if r["verify"]]
    decoded_ok = bool(all(v["passed"] for v in verify_rows))

    out = {
        "experiment": "集合级压缩（块匹配对齐）验证",
        "settings": {
            "sequence_length": N_IMAGES,
            "variant_names": VARIANT_NAMES,
            "block_size": BLOCK,
            "search_range": SEARCH,
            "metric": "ZSAD on BT.601 luma + MV=(0,0) fallback by actual residual SAD",
            "mv_bytes_per_block": MV_BYTES_PER_BLOCK,
            "workers": workers,
        },
        "totals": {
            "independent_bytes": total_indep,
            "naive_delta_bytes": total_naive,
            "aligned_delta_bytes": total_aligned,
            "aligned_ratio": float(total_indep / total_aligned),
            "aligned_saving_pct": float((1 - total_aligned / total_indep) * 100),
            "naive_ratio": float(total_indep / total_naive),
            "naive_saving_pct": float((1 - total_naive / total_indep) * 100),
            "geomean_ratio": geomean(ratios),
            "geomean_saving_pct": float((1 - 1 / geomean(ratios)) * 100),
            "mv_bytes": mv_total,
            "mv_share_of_aligned_pct": float(mv_total / total_aligned * 100),
            "mv_bytes_per_frame_avg": float(mv_total / n_frames),
        },
        "shift_frames": shift,
        "by_transition": by_transition,
        "decode_verification": {
            "method": "MV 序列化为 int8 字节再解析；v3.grow(r_i) 后 warp(x_{i-1}) + r_i mod 256 逐像素比对",
            "groups": verify_rows,
            "passed": decoded_ok,
        },
        "images": rows,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    t = out["totals"]
    s = out["shift_frames"]
    print("\n==== 汇总 ====")
    print(f"合计：独立 {total_indep} B → 对齐 {total_aligned} B，"
          f"比值 {t['aligned_ratio']:.2f}x，省 {t['aligned_saving_pct']:.1f}%；"
          f"朴素 {total_naive} B（{t['naive_ratio']:.2f}x）")
    print(f"几何平均：{t['geomean_ratio']:.2f}x，省 {t['geomean_saving_pct']:.1f}%")
    print(f"MV 合计 {mv_total} B，占对齐总量 {t['mv_share_of_aligned_pct']:.2f}%，"
          f"平均每帧 {t['mv_bytes_per_frame_avg']:.0f} B")
    print(f"平移帧（{s['n_frames']} 帧）：独立 {s['independent_bytes']} B → "
          f"对齐 {s['aligned_residual_bytes']} B + MV {s['mv_bytes']} B，"
          f"零残差占比 {s['zero_fraction']*100:.2f}%，"
          f"平均|残差| {s['mean_abs_signed_residual']:.3f}")
    print(f"解码验证：{'全部通过' if decoded_ok else '存在失败'} "
          f"({len(verify_rows)} 组 × {N_IMAGES} 帧)")
    print(f"结果已写入 {OUT}（耗时 {out['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
