"""预测器库的上限测量（不改编码器）。

问题：把单一 MED 换成「多个预测器 + 选择」，空间域残差熵最多能降多少？
方法：
  L_single = 对每个预测器单独算「残差在活动度上下文下的理想静态码长」，取最小
  L_bank   = 允许逐像素选使 |残差| 最小的预测器（神谕选择，忽略选择器代价 → 乐观上界）
比值 L_bank / L_single 即预测器库的收益上限。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import datasets


def preds(g):
    """返回 (预测值数组 dict, 有效掩码)。全部因果：只用左、上、左上、右上。"""
    a = g.astype(np.int32)
    W = np.zeros_like(a); N = np.zeros_like(a); NW = np.zeros_like(a); NE = np.zeros_like(a)
    W[:, 1:] = a[:, :-1]
    N[1:, :] = a[:-1, :]
    NW[1:, 1:] = a[:-1, :-1]
    NE[1:, :-1] = a[:-1, 1:]
    p = {
        0: W,
        1: N,
        2: (W + N) // 2,
        3: np.where(NW >= np.maximum(W, N), np.minimum(W, N),
                    np.where(NW <= np.minimum(W, N), np.maximum(W, N), W + N - NW)),  # MED
        4: np.where(np.abs(N - NW) <= np.abs(W - NW),
                    np.where(np.abs(N - NW) <= np.abs(W + N - 2 * NW), N, W + N - NW),
                    np.where(np.abs(W - NW) <= np.abs(W + N - 2 * NW), W, W + N - NW)),  # Paeth
        5: W + N - NW,
        6: (2 * W + N + NW) // 3,
        7: (W + 2 * N + NE) // 3,
    }
    valid = np.zeros_like(a, dtype=bool)
    valid[1:, 1:] = True
    return p, valid


def act_bucket(a, W, N, NW):
    gx = np.abs(a - W)
    gy = np.abs(a - N)
    return np.clip((np.log2(1 + gx + gy) * 2).astype(np.int32), 0, 11)


def cond_bits(res, ctx):
    """理想静态码长：按 ctx 分组的残差直方图熵之和。"""
    key = (ctx.astype(np.int64) - ctx.min()) * 1024 + (res + 512)
    uniq, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    return float(np.sum(n * np.log2(n.sum() / n)))


rows = []
for name, cat, img in datasets.load():
    g = img if img.ndim == 2 else (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    g = np.ascontiguousarray(np.round(g).astype(np.int32))
    P, valid = preds(g)
    a = g
    W = P[0]; N = P[1]; NW = P[3] * 0 + 0
    W2 = np.zeros_like(a); N2 = np.zeros_like(a)
    W2[:, 1:] = a[:, :-1]; N2[1:, :] = a[:-1, :]
    NW2 = np.zeros_like(a); NW2[1:, 1:] = a[:-1, :-1]
    ctx = act_bucket(a, W2, N2, NW2)[valid]
    best = None
    for k, pr in P.items():
        r = (a - pr)[valid]
        b = cond_bits(r, ctx)
        best = b if best is None or b < best else best
    # 神谕选择：逐像素取 |残差| 最小
    stack = np.stack([np.abs(a - pr) for pr in P.values()], 0)
    sel = np.argmin(stack, 0)
    r_sel = (a - np.stack(list(P.values()), 0)[sel, np.arange(a.shape[0])[:, None],
                                             np.arange(a.shape[1])[None, :]])[valid]
    bank = cond_bits(r_sel, ctx)
    rows.append({"img": name, "cat": cat, "single": round(best, 1), "bank": round(bank, 1),
                 "gain": round((bank / best - 1) * 100, 2)})

base = sum(r["single"] for r in rows)
print(f"{'图':14s} {'单预测器':>10s} {'预测器库':>10s} {'收益':>8s}")
for r in rows:
    print(f"{r['img'][:13]:14s} {r['single']:10.0f} {r['bank']:10.0f} {r['gain']:+7.2f}%")
print(f"\n合计 {base:.0f} → {sum(r['bank'] for r in rows):.0f}  "
      f"上限 {(sum(r['bank'] for r in rows)/base-1)*100:+.2f}%")
json.dump(rows, open(os.path.join(ROOT, "results", "v4", "predictor_bank.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
