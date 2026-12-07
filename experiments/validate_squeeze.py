"""测量：squeeze 式 2×2 可逆 Haar 相对 5/3 整数小波的理想码长收益上限。

不做编码器，只比较「变换本身」在统一熵模型下的理想静态码长：
  - 变换：T.dwt2（5/3 整数） vs 2×2 squeeze（模 256 可逆 Haar，递归 L 层）
  - 量化：固定步长 Δ=1（无损）与 Δ=8（有损），两路用相同 Δ
  - 熵模型（两路完全相同）：每个子带内，按「值域分档 × 邻域活动度分档」
    对预测残差做直方图，求条件熵之和 = 理想静态码长
  - 收益 = (5/3 比特 − squeeze 比特) / 5/3 比特，正值表示 squeeze 更省

为了隔离空间变换本身，两路都直接作用于相同的 uint8 RGB 通道（不做颜色变换）。
恒定偏移不改变 MED 残差与活动度，因此该口径不影响相对比较。

运行：python experiments/validate_squeeze.py
输出：results/v4/squeeze.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import datasets
from gwr.v2 import transform as T

OUT = os.path.join(ROOT, "results", "v4", "squeeze.json")
MASK = 255
GROUPS = {
    "自然-灰度": "自然", "自然-彩色": "自然",
    "纹理": "纹理",
    "科学/医学": "医学",
    "合成图形": "合成", "文档": "合成",
    "分形": "分形", "随机噪声": "噪声",
}


# ---------------------------------------------------------------- squeeze 变换
# 2×2 可逆 Haar（整数提升）。低频=向下取整平均；三个高频=差分（模 256 的
# 整数代表，取有符号值 ±255，符号选择不改变其模 256 残差类）。
# 提升式保证对任意整数严格可逆，且低通恰为 floor((a+b)/2)。
def _pair_f(a, b):
    d = b - a
    s = a + (d >> 1)            # 算术右移 = floor(d/2)
    return s, d


def _pair_i(s, d):
    a = s - (d >> 1)
    b = a + d
    return a, b


def _fwd_level(x):
    H, W = x.shape
    h, w = H // 2, W // 2
    a = x[0:2 * h:2, 0:2 * w:2]
    b = x[0:2 * h:2, 1:2 * w:2]
    c = x[1:2 * h:2, 0:2 * w:2]
    d = x[1:2 * h:2, 1:2 * w:2]
    st, dt = _pair_f(a, b)          # 行上对
    sb, db = _pair_f(c, d)          # 行下对
    lo, dv = _pair_f(st, sb)        # 列对，lo 为低频
    out = np.empty((H, W), np.int64)
    out[:h, :w], out[:h, w:], out[h:, :w], out[h:, w:] = lo, dt, db, dv
    return out


def _inv_level(y):
    H, W = y.shape
    h, w = H // 2, W // 2
    lo, dt, db, dv = y[:h, :w], y[:h, w:], y[h:, :w], y[h:, w:]
    st, sb = _pair_i(lo, dv)
    a, b = _pair_i(st, dt)
    c, d = _pair_i(sb, db)
    out = np.empty((H, W), np.int64)
    out[0::2, 0::2], out[0::2, 1::2] = a, b
    out[1::2, 0::2], out[1::2, 1::2] = c, d
    return out


def squeeze_fwd(x, levels):
    c = np.asarray(x, dtype=np.int64).copy()
    h, w = c.shape
    for _ in range(levels):
        c[:h, :w] = _fwd_level(c[:h, :w])
        h, w = h // 2, w // 2
    return c


def squeeze_inv(y, levels):
    c = np.asarray(y, dtype=np.int64).copy()
    H, W = c.shape
    for lv in range(levels, 0, -1):
        h, w = H >> (lv - 1), W >> (lv - 1)
        c[:h, :w] = _inv_level(c[:h, :w])
    return c


# ---------------------------------------------------------------- 统一熵模型
VB_BINS = 12      # 值域档（按预测幅度 log2）
AB_BINS = 8       # 活动度档（按邻域梯度 log2）


def _bucket(v, nbins):
    return np.minimum(np.floor(np.log2(np.abs(v) + 1.0)).astype(np.int64), nbins - 1)


def plane_bits(q):
    """单个子带/平面在统一上下文模型下的理想静态码长（比特）。"""
    q = np.asarray(q, dtype=np.int64)
    h, w = q.shape
    if q.size == 0:
        return 0.0
    if h < 2 or w < 2:
        _, cnt = np.unique(q, return_counts=True)
        p = cnt / cnt.sum()
        return float(-(cnt * np.log2(p)).sum())

    p = np.pad(q, ((1, 1), (1, 1)), mode="edge")
    L = p[1:-1, :-2]
    U = p[:-2, 1:-1]
    UL = p[:-2, :-2]
    UR = p[:-2, 2:]
    mx, mn = np.maximum(L, U), np.minimum(L, U)
    pred = np.where(UL >= mx, mn, np.where(UL <= mn, mx, L + U - UL))
    r = q - pred

    act = np.abs(L - UL) + np.abs(U - UL) + np.abs(U - UR)
    ctx = _bucket(pred, VB_BINS) * AB_BINS + _bucket(act, AB_BINS)
    ctx = ctx.ravel()
    r = r.ravel()

    rmin = r.min()
    R = int(r.max() - rmin) + 1
    nctx = VB_BINS * AB_BINS
    joint = np.bincount(ctx * R + (r - rmin), minlength=nctx * R).reshape(nctx, R)
    cnt = joint.sum(1)
    nz = cnt > 0
    prob = joint[nz] / cnt[nz, None]
    ent = -np.where(prob > 0, prob * np.log2(np.where(prob > 0, prob, 1.0)), 0.0).sum(1)
    return float((ent * cnt[nz]).sum())


def quantize(c, delta):
    if delta <= 1:
        return c.astype(np.int64)
    return np.rint(c / float(delta)).astype(np.int64)


# ---------------------------------------------------------------- 单图测量
def measure(img, delta):
    levels = T.auto_levels(img.shape[0], img.shape[1])
    chans = [img] if img.ndim == 2 else [img[..., i] for i in range(img.shape[2])]
    shape = T.pad_to(np.asarray(chans[0], np.int64), levels).shape
    b53 = bsq = 0.0
    for ch in chans:
        x = T.pad_to(np.asarray(ch, np.int64) & MASK, levels)
        c53 = T.dwt2(x, levels, True)
        csq = squeeze_fwd(x, levels)
        for _, _, _, sl in T.bands(shape, levels):
            b53 += plane_bits(quantize(c53[sl], delta))
            bsq += plane_bits(quantize(csq[sl], delta))
    return b53, bsq


# ---------------------------------------------------------------- 自检
def selfcheck():
    rng = np.random.default_rng(0)
    worst = 0
    for shape in [(16, 16), (24, 32), (37, 53), (64, 48)]:
        for levels in range(1, 4):
            m = 1 << levels
            H = -(-shape[0] // m) * m
            W = -(-shape[1] // m) * m
            for _ in range(4):
                x = rng.integers(0, 256, (H, W), dtype=np.uint8)
                y = squeeze_fwd(x, levels)
                z = squeeze_inv(y, levels)
                worst = max(worst, int(np.abs(z - x.astype(np.int64)).max()))
                assert z.shape == x.shape
                assert np.array_equal(z, x.astype(np.int64)), (shape, levels)
    # 真实图像
    for name, _, img in datasets.load():
        lv = T.auto_levels(img.shape[0], img.shape[1])
        plane = img if img.ndim == 2 else img[..., 0]
        x = T.pad_to(np.asarray(plane, np.int64), lv)
        z = squeeze_inv(squeeze_fwd(x, lv), lv)
        worst = max(worst, int(np.abs(z - x).max()))
        assert np.array_equal(z, x), name
    return worst


# ---------------------------------------------------------------- 汇总
def _agg(sub):
    b53 = sum(r["f53_bits"] for r in sub)
    bsq = sum(r["sq_bits"] for r in sub)
    n = sum(r["npix"] for r in sub)
    gm_f = float(np.exp(np.mean([np.log(r["f53_bpp"]) for r in sub])))
    gm_s = float(np.exp(np.mean([np.log(r["sq_bpp"]) for r in sub])))
    return {
        "n": len(sub),
        "f53_bpp": b53 / n, "sq_bpp": bsq / n,
        "benefit_pct_sum": (1 - bsq / b53) * 100,
        "benefit_pct_median": float(np.median([r["benefit_pct"] for r in sub])),
        "gm_f53_bpp": gm_f, "gm_sq_bpp": gm_s,
        "benefit_pct_gm": (1 - gm_s / gm_f) * 100,
    }


def summarize(rows):
    n = len(rows)
    base = _agg(rows)
    cats = [{"cat": cat, **_agg([r for r in rows if r["cat"] == cat])}
            for cat in sorted({r["cat"] for r in rows})]
    groups = [{"group": g, **_agg([r for r in rows if r["group"] == g])}
              for g in sorted({r["group"] for r in rows},
                              key=lambda x: ["自然", "纹理", "医学", "合成", "分形", "噪声"].index(x))]
    return {
        "n": n,
        "f53_bits": sum(r["f53_bits"] for r in rows),
        "sq_bits": sum(r["sq_bits"] for r in rows),
        "npix": sum(r["npix"] for r in rows),
        **{k: v for k, v in base.items() if k != "n"},
        "categories": cats, "groups": groups,
    }


def run_delta(delta):
    rows = []
    for name, cat, img in datasets.load():
        b53, bsq = measure(img, delta)
        npix = int(img.shape[0] * img.shape[1])
        rows.append({
            "img": name, "cat": cat, "group": GROUPS[cat], "npix": npix,
            "f53_bits": round(b53, 1), "sq_bits": round(bsq, 1),
            "f53_bpp": b53 / npix, "sq_bpp": bsq / npix,
            "benefit_pct": (1 - bsq / b53) * 100,
        })
    return {"delta": delta, "rows": rows, **summarize(rows)}


def main():
    worst = selfcheck()
    print(f"squeeze 往返自检通过（最大绝对误差={worst}）\n")
    res = {"meta": {
        "transform_53": "gwr.v2.transform.dwt2 (5/3 int)",
        "transform_sq": "2x2 reversible Haar (lifting); low=floor mean, 3 highs=mod-256 differences stored as signed representatives; recursive auto_levels",
        "input": "per-channel uint8 RGB (no color transform), identical input to both transforms",
        "entropy_model": f"MED residual, value-bucket x activity-bucket ({VB_BINS}x{AB_BINS}) per subband, same for both",
        "selfcheck_max_abs_err": worst,
    }}
    for key, delta in (("lossless", 1), ("lossy8", 8)):
        r = run_delta(delta)
        res[key] = r
        print(f"=== Δ={delta} ===")
        print(f"{'图':12s} {'类别':10s} {'5/3 bpp':>9s} {'squeeze':>9s} {'收益%':>8s}")
        for row in r["rows"]:
            print(f"{row['img'][:11]:12s} {row['cat'][:9]:10s} {row['f53_bpp']:9.3f} "
                  f"{row['sq_bpp']:9.3f} {row['benefit_pct']:+8.2f}")
        print(f"合计 bpp: 5/3={r['f53_bpp']:.4f}  sq={r['sq_bpp']:.4f} "
              f"收益={r['benefit_pct_sum']:+.2f}%  中位数={r['benefit_pct_median']:+.2f}%")
        print(f"几何平均 bpp: 5/3={r['gm_f53_bpp']:.4f}  sq={r['gm_sq_bpp']:.4f} "
              f"收益={r['benefit_pct_gm']:+.2f}%")
        print(f"{'大类':8s} {'张':>2s} {'5/3 bpp':>9s} {'sq bpp':>9s} {'合计收益':>9s} {'中位':>8s}")
        for g in r["groups"]:
            print(f"{g['group']:8s} {g['n']:2d} {g['f53_bpp']:9.3f} {g['sq_bpp']:9.3f} "
                  f"{g['benefit_pct_sum']:+8.2f}% {g['benefit_pct_median']:+7.2f}%")
        print()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("已写出", OUT)


if __name__ == "__main__":
    main()
