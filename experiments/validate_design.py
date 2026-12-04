"""v5 设计验证：描述子路由纯度、候选覆盖率、有损码率单调性。

三个问题：
  1. 路由纯度 —— 同一 (d, ε, δ) 桶内的块，最优候选是否一致？
     纯度 = Σ_bucket max_count / 总块数；纯度高才说明"测→选"能替代"逐个试"。
  2. 候选覆盖率 —— 现有生成器库在块级别赢了多少块（对应"模型占比 0.01%"的根因）。
  3. 码率单调性 —— delta 增大时体积是否单调不增（当前已知会反弹）。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import datasets
from gwr import v2
from gwr.v3 import preproc as P

NAMES = {P.NONE: "原始", P.PERIOD: "周期", P.PALETTE: "调色板", P.REMAP: "值域压紧",
         P.MEDLIFT: "MED提升", P.XORLIFT: "XOR提升", P.CARULE: "元胞规则",
         P.PREDBANK: "预测器库"}


def luma(a):
    if a.ndim == 2:
        return a.astype(np.float64)
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])


def descriptors(block):
    """(d, ε, δ)：二阶有效维数、最佳预测残差的 MAD、离散度。"""
    g = luma(block)
    h, w = g.shape
    bh, bw = h // 8, w // 8
    if bh < 2 or bw < 2:
        return 1.0, 0.0, 1.0
    patches = g[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    patches = patches - patches.mean(1, keepdims=True)
    cov = patches.T @ patches / max(len(patches) - 1, 1)
    lam = np.linalg.eigvalsh(cov)[::-1]
    lam = np.clip(lam, 0, None)
    s = lam.sum()
    d = float(s ** 2 / (np.sum(lam ** 2) + 1e-12) / 64) if s > 0 else 0.0   # 归一化到 [0,1]
    # MED 残差
    p = g.copy()
    pred = np.zeros_like(p)
    pred[1:, 1:] = np.clip(p[:-1, 1:].astype(int) + p[1:, :-1].astype(int) - p[:-1, :-1].astype(int), 0, 255)
    pred[0, 1:] = p[0, :-1]
    pred[1:, 0] = p[:-1, 0]
    res = p - pred
    eps = float(np.median(np.abs(res[1:, 1:]))) if min(h, w) > 1 else 0.0
    vals = np.unique(block.reshape(-1, block.shape[2]) if block.ndim == 3 else block)
    nuniq = len(vals) if vals.ndim == 1 else len(vals)
    delta = float(min(nuniq / block.shape[0] / block.shape[1], 1.0))
    return d, eps, delta


def bucket(d, eps, dl):
    bd = 0 if d < 0.02 else (1 if d < 0.10 else 2)
    be = 0 if eps < 1 else (1 if eps < 4 else 2)
    bd2 = 0 if dl < 0.02 else (1 if dl < 0.30 else 2)
    return bd * 9 + be * 3 + bd2


def best_of(block):
    """返回 (最优 kind, 每个候选的总字节)。"""
    costs = {}
    for kind, data, payload in P.candidates(block):
        costs[int(kind)] = len(payload) + len(v2.wither(data))
    kind = min(costs, key=costs.get)
    return kind, costs


def run_blocks(bs=64):
    imgs = datasets.load()
    rows = []
    for name, cat, img in imgs:
        h, w = img.shape[:2]
        if min(h, w) < bs:
            bs_i = min(h, w)
        else:
            bs_i = bs
        for y in range(0, h - bs_i + 1, bs_i):
            for x in range(0, w - bs_i + 1, bs_i):
                blk = np.ascontiguousarray(img[y:y + bs_i, x:x + bs_i])
                d, eps, dl = descriptors(blk)
                kind, costs = best_of(blk)
                rows.append({"img": name, "cat": cat, "d": d, "eps": eps, "delta": dl,
                             "kind": int(kind), "bytes": int(costs[kind]),
                             "costs": {str(k): int(v) for k, v in costs.items()}})
    return rows


def purity(rows):
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in rows:
        buckets[bucket(r["d"], r["eps"], r["delta"])].append(r["kind"])
    hit = sum(max(__import__("collections").Counter(v).values()) for v in buckets.values())
    top = []
    for b, v in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        c = __import__("collections").Counter(v)
        k, n = c.most_common(1)[0]
        top.append({"bucket": b, "n": len(v), "main": NAMES[k], "share": round(n / len(v), 3)})
    return hit / len(rows), top


def run_mono():
    out = []
    for name, cat, img in datasets.load():
        sizes = []
        for dl in (4, 8, 16, 24):
            sizes.append(len(__import__("gwr").v3.wither(img, delta=dl)))
        mono = all(sizes[i + 1] <= sizes[i] for i in range(len(sizes) - 1))
        out.append({"img": name, "cat": cat, "sizes": sizes, "monotone": mono})
    return out


if __name__ == "__main__":
    print("== 1. 块级路由 ==")
    rows = run_blocks()
    p, top = purity(rows)
    from collections import Counter
    cov = Counter(r["kind"] for r in rows)
    print(f"块数 {len(rows)}  路由纯度 {p:.3f}")
    print("候选覆盖：" + "  ".join(f"{NAMES[k]}={v}" for k, v in cov.most_common()))
    print("前 5 个桶：")
    for t in top[:5]:
        print(f"  bucket {t['bucket']:2d}  n={t['n']:4d}  主类={t['main']}  {t['share']:.0%}")

    # 路由损失：用「桶内主类」替代「逐个试」的字节增量
    from collections import defaultdict, Counter
    buck = defaultdict(list)
    for r in rows:
        buck[bucket(r["d"], r["eps"], r["delta"])].append(r)
    oracle = routed = 0
    for b, rs in buck.items():
        main = Counter(r["kind"] for r in rs).most_common(1)[0][0]
        oracle += sum(r["bytes"] for r in rs)
        routed += sum(r["costs"].get(str(main), r["costs"]["0"]) for r in rs)
    print(f"路由损失 {(routed/oracle-1)*100:+.2f}%（oracle {oracle} B → 查表 {routed} B）")
    print("\n== 2. 有损码率单调性 ==")
    mono = run_mono()
    bad = [m for m in mono if not m["monotone"]]
    print(f"非单调图像 {len(bad)}/{len(mono)}")
    for m in bad:
        print(f"  {m['img']:12s} Δ=4,8,16,24 → {m['sizes']}")
    json.dump({"rows": rows, "purity": p, "buckets": top, "mono": mono},
              open(os.path.join(ROOT, "results", "v4", "design_validation.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
