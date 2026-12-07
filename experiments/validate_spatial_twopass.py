"""空间路径模式 2 两遍迭代验证：无损是否变化、近无损（失配真实存在处）是否收敛、耗时。

运行：
    python experiments/run_v3.py                  # 改后 v3 结果 -> results/v3/results.json
    python experiments/validate_spatial_twopass.py

“改前”取 results/v4/spatial_ctxbank.json（上下文表基线，含逐图空间 bpp 与 v3 bpp）。
输出：results/v4/spatial_twopass.json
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
BEFORE = os.path.join(ROOT, "results", "v4", "spatial_ctxbank.json")
OUT = os.path.join(ROOT, "results", "v4", "spatial_twopass.json")
FOCUS = ["moon", "colorwheel", "cell", "hubble", "sierpinski", "camera", "text"]


def geomean(v):
    return float(np.exp(np.mean(np.log(v))))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def _two_tables(img, bound):
    """T0（原值）与 T1（用 T0 编码后的重建值）以及两次码流。"""
    chans = C2._channels_fwd(img, True)
    nbytes = img.size * 8 + 4096
    tabs0 = C2._train_tables(chans, bound)
    t0 = time.perf_counter()
    body0, out0, rec0 = C2._spatial_encode(chans, bound, 2, tabs0, nbytes)
    t1 = time.perf_counter()
    tabs1 = C2._train_tables(rec0, bound)
    body1, out1, _ = C2._spatial_encode(chans, bound, 2, tabs1, nbytes)
    t2 = time.perf_counter()
    return tabs0, body0, out0, tabs1, body1, out1, (t1 - t0, t2 - t1)


def main():
    before = {r["image"]: r for r in load_json(BEFORE)["lossless"]["images"]}
    after = {r["image"]: r for r in load_json(AFTER)}
    base_timing = load_json(BEFORE)["timing_seconds"]

    # 预热 numba
    for m in (0, 1, 2):
        C2._spatial(np.zeros((8, 8), np.int64), 0, m)
    C2._spatial(np.zeros((8, 8), np.int64), 2, 2)

    rows = []
    imgs = {name: img for name, _, img in datasets.load()}
    tot = {"enc_plain": 0.0, "enc_ema": 0.0, "enc_ctx": 0.0, "dec_ctx": 0.0}
    for name, cat, img in datasets.load():
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        n = h * w

        t0 = time.perf_counter()
        sp0, _ = C2._spatial(img, 0, 0)
        t1 = time.perf_counter()
        sp1, _ = C2._spatial(img, 0, 1)
        t2 = time.perf_counter()
        sp2, rec2 = C2._spatial(img, 0, 2)
        t3 = time.perf_counter()
        assert (rec2 == img).all(), name
        d2 = C2._spatial_dec(b"\x02" + sp2, h, w, C, 0)
        t4 = time.perf_counter()
        assert (d2 == img).all(), name

        sizes = [len(sp0), len(sp1), len(sp2)]
        mode = int(np.argmin(sizes))
        best = sizes[mode] + 1
        wd = v2.wither(img, 0, mode="wavelet")

        tot["enc_plain"] += t1 - t0
        tot["enc_ema"] += t2 - t1
        tot["enc_ctx"] += t3 - t2
        tot["dec_ctx"] += t4 - t3

        b = before[name]
        rows.append({
            "image": name,
            "cat": cat,
            "spatial_ctx_bpp_after": sizes[2] * 8 / n,
            "mode_selected": mode,
            "spatial_best_before_bpp": b["spatial_best_after_bpp"],
            "spatial_best_after_bpp": best * 8 / n,
            "spatial_win_before": b["spatial_win"],
            "spatial_win_after": bool(best < len(wd)),
            "v3_before": b["v3_after"],
            "v3_after": after[name]["v3"],
        })
        print(f"{name:11s} 空间 CTX={sizes[2]*8/n:7.4f} 选={mode} "
              f"best {b['spatial_best_after_bpp']:7.4f}→{best*8/n:7.4f} "
              f"v3 {b['v3_after']:7.3f}→{after[name]['v3']:7.3f}")

    nz = [r for r in rows if r["cat"] != "随机噪声"]

    # 近无损：只有 bound>0 时“表用原值、编码用重建值”的失配才真实存在。
    nl = {}
    nl_win = {8: 0, 16: 0}
    nl_tot = {"t0": 0.0, "t1": 0.0}
    for name in FOCUS:
        img = imgs[name]
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        n = h * w
        nl[name] = {}
        for delta in (8, 16):
            bound = max(0, int(round((delta - 1) / 2)))
            (_, body0, out0, _, body1, out1, (ta, tb)) = _two_tables(img, bound)
            pick1 = len(body1) < len(body0)
            body = body1 if pick1 else body0
            out = out1 if pick1 else out0
            # 与正式接口交叉核对
            ref, ref_out = C2._spatial(img, bound, 2)
            assert (ref_out == out).all()
            assert len(ref) == C * C2.S.CTX_BYTES + len(body)
            dec = C2._spatial_dec(b"\x02" + ref, h, w, C, bound)
            assert (dec == out).all(), (name, delta)
            bpp0 = (C * C2.S.CTX_BYTES + len(body0)) * 8 / n
            bpp1 = (C * C2.S.CTX_BYTES + len(body)) * 8 / n
            nl_win[delta] += int(pick1)
            nl_tot["t0"] += ta
            nl_tot["t1"] += tb
            nl[name][str(delta)] = {
                "bound": bound,
                "ctx_bpp_before": bpp0,
                "ctx_bpp_after": bpp1,
                "delta_pct": (bpp1 / bpp0 - 1) * 100,
                "table_switched": pick1,
                "psnr_before": psnr(out0, img),
                "psnr_after": psnr(out, img),
            }
            print(f"[近无损] {name:11s} Δ={delta:2d} bound={bound} "
                  f"CTX {bpp0:7.4f}→{bpp1:7.4f} ({(bpp1/bpp0-1)*100:+.3f}%) "
                  f"{'用 T1' if pick1 else '用 T0'}")

    # 无损：rec≡x ⇒ T1≡T0，直接核对表与码流，并测单遍/两遍耗时
    img = imgs["camera"]
    chans = C2._channels_fwd(img, True)
    nb = img.size * 8 + 4096
    t = time.perf_counter()
    tb0 = C2._train_tables(chans, 0)
    ta = time.perf_counter()
    body0, _, rec0 = C2._spatial_encode(chans, 0, 2, tb0, nb)
    tb = time.perf_counter()
    tb1 = C2._train_tables(rec0, 0)
    tc = time.perf_counter()
    body1, _, _ = C2._spatial_encode(chans, 0, 2, tb1, nb)
    td = time.perf_counter()
    assert body0 == body1
    lossless_2p = {
        "image": "camera",
        "rec_equals_input": bool(all((a == b).all() for a, b in zip(chans, rec0))),
        "table_identical": bool(all((a == b).all() for a, b in zip(tb0, tb1))),
        "stream_identical": bool(body0 == body1),
        "one_pass_seconds": round(tb - t, 3),
        "two_pass_seconds": round(td - t, 3),
        "two_pass_ratio": round((td - t) / max(tb - t, 1e-9), 2),
        "train_seconds": round(ta - t, 3),
        "enc_seconds": round(tb - ta, 3),
    }

    nl_sum_before = sum(v["ctx_bpp_before"] for r in nl.values() for v in r.values())
    nl_sum_after = sum(v["ctx_bpp_after"] for r in nl.values() for v in r.values())

    enc_base = base_timing["enc_plain"] + base_timing["enc_ema"]
    enc_after = tot["enc_plain"] + tot["enc_ema"] + tot["enc_ctx"]
    out = {
        "lossless": {
            "geomean_before": geomean([r["v3_before"] for r in nz]),
            "geomean_after": geomean([r["v3_after"] for r in nz]),
            "spatial_win_images_after": [r["image"] for r in rows if r["spatial_win_after"]],
            "mode_selected_counts": {str(m): sum(r["mode_selected"] == m for r in rows)
                                     for m in (0, 1, 2)},
            "focus": {r["image"]: {
                "spatial_before_bpp": r["spatial_best_before_bpp"],
                "spatial_after_bpp": r["spatial_best_after_bpp"],
                "mode_selected": r["mode_selected"],
                "v3_before": r["v3_before"], "v3_after": r["v3_after"]}
                for r in rows if r["image"] in FOCUS},
            "images": rows,
            "two_pass_check": lossless_2p,
        },
        "near_lossless": {
            "note": "仅 bound>0 时表训练值与原值不同；无损时 rec≡x，T1 与 T0 逐位相同。",
            "focus": nl,
            "table_switched_counts": {str(d): nl_win[d] for d in (8, 16)},
            "focus_bpp_sum_before": nl_sum_before,
            "focus_bpp_sum_after": nl_sum_after,
            "focus_bpp_sum_delta_pct": (nl_sum_after / nl_sum_before - 1) * 100,
        },
        "timing_seconds": {
            **{k: round(v, 3) for k, v in tot.items()},
            "baseline": {k: base_timing[k] for k in ("enc_plain", "enc_ema", "enc_ctx", "dec_ctx")},
            "encode_spatial_ratio_vs_before": round(enc_after / enc_base, 3),
            "encode_ctx_ratio": round(tot["enc_ctx"] / base_timing["enc_ctx"], 3),
            "near_lossless_t0_seconds": round(nl_tot["t0"], 3),
            "near_lossless_t1_seconds": round(nl_tot["t1"], 3),
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    L = out["lossless"]
    print(f"\n无损几何平均 v3 {L['geomean_before']:.4f} → {L['geomean_after']:.4f}")
    print("模式选择次数 0/1/2:", L["mode_selected_counts"])
    print(f"空间编码总耗时 x{out['timing_seconds']['encode_spatial_ratio_vs_before']:.2f}"
          f"（改前 plain+EMA），CTX 自身 x{out['timing_seconds']['encode_ctx_ratio']:.2f}")
    print(f"无损两遍核对: rec≡x={lossless_2p['rec_equals_input']} "
          f"表相同={lossless_2p['table_identical']} 码流相同={lossless_2p['stream_identical']} "
          f"单图耗时 x{lossless_2p['two_pass_ratio']:.2f}")
    print("近无损启用 T1 张数 Δ=8/16:", nl_win[8], "/", nl_win[16],
          f"；焦点图 bpp 总和 {nl_sum_before:.3f}→{nl_sum_after:.3f} "
          f"({(nl_sum_after/nl_sum_before-1)*100:+.2f}%)")


if __name__ == "__main__":
    main()
