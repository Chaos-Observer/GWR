"""v4 设计验证：生成器辨识 vs 残差编码。

命题：
  1. 数据由库内生成器产生时，可从数据反解参数/种子，只存参数即可逐像素还原。
  2. 数据由库外生成器（非线性 PCG64）产生时，任何求解器都失败，必须退回残差编码。
  3. 回退不劣：候选集包含基线时，最坏只多几个字节。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gwr import v3

OUT = os.path.join(ROOT, "results", "v4")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- 工具
def bm_bits(s, max_l=64):
    """GF(2) Berlekamp–Massey，返回 (复杂度 L, 多项式整数 C)。"""
    C, B, L, m, W = 1, 1, 0, 1, 0
    mask = (1 << (max_l + 2)) - 1
    for i in range(len(s)):
        W = ((W << 1) | int(s[i])) & mask
        d = bin(C & W).count("1") & 1
        if d == 0:
            m += 1
            continue
        T = C
        C ^= B << m
        C &= (1 << (max_l + 1)) - 1
        if 2 * L <= i:
            L, B, m = i + 1 - L, T, 1
        else:
            m += 1
    return L, C


def lfsr_bits(seed, taps, n):
    x = seed & 0xFFFFFFFF
    out = np.zeros(n, np.uint8)
    for i in range(n):
        out[i] = x & 1
        fb = bin(x & taps).count("1") & 1
        x = (x >> 1) | (fb << 31)
    return out


# ---------------------------------------------------------------- 三个数据集
N = 256 * 256 * 8                      # 524288 位
TAPS, SEED = 0xB4BCD35C, 0x12345678
bits = lfsr_bits(SEED, TAPS, N)
img_lfsr = np.packbits(bits).reshape(256, 256)

P = 65521
A, C0, X0 = 40009, 12345, 9876
xs = np.zeros(N // 16, np.int64)
x = X0
for i in range(len(xs)):
    xs[i] = x
    x = (A * x + C0) % P
img_lcg = xs.astype("<u2").tobytes()
img_lcg = np.frombuffer(img_lcg, np.uint8)[:256 * 256].reshape(256, 256)

rng = np.random.default_rng(7)
img_pcg = rng.integers(0, 256, (256, 256), dtype=np.uint8)


# ---------------------------------------------------------------- 求解器
def solve_lfsr(img):
    bits = np.unpackbits(img.ravel())
    L, poly = bm_bits(bits[:2048])
    if L == 0 or L > 32:
        return None
    # 递推：s[i] = ⊕_{j≥1} c_j · s[i-j]；poly 的第 j 位就是 c_j
    poly_low = poly >> 1
    mask = (1 << L) - 1
    full = np.zeros(N, np.uint8)
    full[:L] = bits[:L]
    W = 0
    for b in bits[:L]:
        W = ((W << 1) | int(b)) & mask
    for i in range(L, N):
        b = bin(poly_low & W).count("1") & 1
        full[i] = b
        W = ((W << 1) | b) & mask
    rec = np.packbits(full).reshape(img.shape)
    if not np.array_equal(rec, img):
        return None
    payload = np.array([L], "<u2").tobytes() + poly.to_bytes(4, "little") \
        + np.packbits(bits[:L]).tobytes()
    return True, payload


def solve_lcg(img):
    u = np.frombuffer(img.tobytes(), "<u2").astype(np.int64)
    if len(u) < 4:
        return None
    dx = (int(u[1]) - int(u[0])) % P
    if dx == 0:
        return None
    a = (int(u[2]) - int(u[1])) % P * pow(dx, -1, P) % P
    c = (int(u[1]) - a * int(u[0])) % P
    # 用第三项验证递推
    if (a * int(u[1]) + c) % P != int(u[2]) % P:
        return None
    x = int(u[0])
    ok = True
    for i in range(1, min(len(u), 4096)):
        x = (a * x + c) % P
        if x != int(u[i]):
            ok = False
            break
    if not ok:
        return None
    payload = np.array([P, a, c, int(u[0])], "<u4").tobytes()
    return True, payload


rows = []
for name, img, solver, fam in [("LFSR-32", img_lfsr, solve_lfsr, "库内"),
                               ("LCG-prime16", img_lcg, solve_lcg, "库内"),
                               ("PCG64", img_pcg, None, "库外")]:
    raw = img.nbytes
    res = solver(img) if solver else None
    c = v3.wither(img)
    assert (v3.grow(c) == img).all()
    if res and res[0]:
        pbytes = 2 + len(res[1])   # 生成器编号 2 字节 + 参数
        rows.append({"gen": name, "fam": fam, "ok": True, "params": len(res[1]),
                     "total": pbytes, "raw": raw, "ratio": raw / pbytes,
                     "v3": len(c), "v3_ratio": raw / len(c)})
        print(f"{name:12s} 求解成功  参数 {len(res[1]):3d} B → 总 {pbytes:3d} B  "
              f"种子级 {raw/pbytes:7.0f}×   v3 回退 {raw/len(c):5.2f}×")
    else:
        rows.append({"gen": name, "fam": fam, "ok": False, "params": 0, "total": len(c),
                     "raw": raw, "ratio": 1.0, "v3": len(c), "v3_ratio": raw / len(c)})
        print(f"{name:12s} 求解失败  回退 v3 {len(c)} B  ({raw/len(c):.2f}×)")

with open(os.path.join(OUT, "validation.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print("\n已写入 results/v4/validation.json")
