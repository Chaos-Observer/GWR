"""逆向程序合成器与模式发现引擎（NS-GWR Synthesizer）。

针对输入图像数据，进行程序化生成原语的自动逆解、符号提取与模式挖掘。
遵循 MDL（最小描述长度）准则：
    L_total = L(Program) + L(Residual)

支持的生成器逆解器：
1. 常量场（OP_CONST）：O(1) 识别
2. 棋盘格与网格晶格（OP_CHECKER）：周期振荡场检测
3. 二值位运算与分形/CA（OP_BIT_RULE）：Sierpinski、XOR 场、AND 晶格
4. 图块字典与索引拓扑拼贴（OP_TILE_MAP）：Tile Instantiation 实例化模式挖掘
5. 仿射渐变场（OP_LINEAR_GRAD）：一阶差分与最小二乘拟合
6. 伪随机数发生器反演（OP_PRNG_LFSR & OP_PRNG_LCG）：
   - LFSR：GF(2) Berlekamp–Massey 多项式与状态反解
   - LCG：模乘同余逆元求解
"""
import struct
import numpy as np
from .vm import (
    OP_CONST, OP_LINEAR_GRAD, OP_RADIAL_GRAD,
    OP_TILE_MAP, OP_BIT_RULE, OP_CHECKER,
    OP_PRNG_LFSR, OP_PRNG_LCG,
    ProceduralProgram, execute_program
)


# ---------------------------------------------------------------- GF(2) Berlekamp-Massey
def bm_bits(s, max_l=64):
    """GF(2) Berlekamp–Massey 算法，返回 (线性复杂度 L, 反馈多项式整数 C)。"""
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


# ---------------------------------------------------------------- 各原语逆求解器
def solve_const(img):
    """常量场检验"""
    if img.min() == img.max():
        val = int(img.flat[0])
        return ProceduralProgram(OP_CONST, {"val": val})
    return None


def solve_checker(img):
    """棋盘格与网格晶格检验"""
    h, w = img.shape[:2]
    if h < 2 or w < 2:
        return None
    u = np.unique(img)
    if len(u) != 2:
        return None
    c0, c1 = int(u[0]), int(u[1])

    # 尝试常见的方块晶格步长
    candidates = [1, 2, 4, 8, 16, 32, 64]
    y, x = np.mgrid[0:h, 0:w]
    for py in candidates:
        if py > h:
            break
        for px in candidates:
            if px > w:
                break
            mask = (((y // py) + (x // px)) % 2) == 0
            pred0 = np.where(mask, c0, c1)
            if np.array_equal(pred0, img):
                return ProceduralProgram(OP_CHECKER, {
                    "period_y": py, "period_x": px,
                    "c0": c0, "c1": c1
                })
            pred1 = np.where(mask, c1, c0)
            if np.array_equal(pred1, img):
                return ProceduralProgram(OP_CHECKER, {
                    "period_y": py, "period_x": px,
                    "c0": c1, "c1": c0
                })
    return None


def solve_bit_rule(img):
    """二值位运算与分形/CA 规则检验"""
    h, w = img.shape[:2]
    u = np.unique(img)
    if len(u) != 2:
        return None
    c0, c1 = int(u[0]), int(u[1])
    y, x = np.mgrid[0:h, 0:w]

    # 1. Sierpinski / XOR: (x & y) == 0
    mask_sierp = ((x & y) == 0)
    for ca, cb in [(c0, c1), (c1, c0)]:
        if np.array_equal(np.where(mask_sierp, cb, ca), img):
            return ProceduralProgram(OP_BIT_RULE, {
                "rule_type": 0, "p1": 0, "p2": 0, "c0": ca, "c1": cb
            })

    # 2. 奇偶 XOR: (x ^ y) & 1 == 0
    mask_xor = (((x ^ y) & 1) == 0)
    for ca, cb in [(c0, c1), (c1, c0)]:
        if np.array_equal(np.where(mask_xor, cb, ca), img):
            return ProceduralProgram(OP_BIT_RULE, {
                "rule_type": 3, "p1": 0, "p2": 0, "c0": ca, "c1": cb
            })

    # 3. 模运算规律: (x ^ y) % p1 < p2
    for p1 in [2, 3, 4, 5, 8]:
        for p2 in range(1, p1):
            mask_mod = (((x ^ y) % p1) < p2)
            for ca, cb in [(c0, c1), (c1, c0)]:
                if np.array_equal(np.where(mask_mod, cb, ca), img):
                    return ProceduralProgram(OP_BIT_RULE, {
                        "rule_type": 1, "p1": p1, "p2": p2, "c0": ca, "c1": cb
                    })
    return None


def solve_linear_grad(img):
    """仿射线性渐变检验：(ax*x + by*y + c) // d"""
    h, w = img.shape[:2]
    if h < 2 or w < 2:
        return None
    # 检验第一行与第一列的平滑差分
    diff_x = img[0, 1:].astype(int) - img[0, :-1].astype(int)
    diff_y = img[1:, 0].astype(int) - img[:-1, 0].astype(int)
    if diff_x.min() == diff_x.max() and diff_y.min() == diff_y.max():
        ax = int(diff_x[0])
        by = int(diff_y[0])
        c_val = int(img[0, 0])
        y, x = np.mgrid[0:h, 0:w]
        pred = np.clip(ax * x + by * y + c_val, 0, 255).astype(np.uint8)
        if np.array_equal(pred, img):
            return ProceduralProgram(OP_LINEAR_GRAD, {
                "ax": ax, "by": by, "c": c_val, "d": 1
            })
    return None


def solve_tile_map(img, max_tiles=256):
    """图块字典与索引拓扑拼贴检验（Tile Instantiation）"""
    h, w = img.shape[:2]
    if img.ndim == 3:
        return None  # 暂优先支持单通道/单平面 tile 挖掘
    
    best_prog = None
    best_cost = img.size * 0.75  # 必须显著优于原图尺寸

    for bs in (16, 8, 4):
        if h % bs != 0 or w % bs != 0:
            continue
        nh, nw = h // bs, w // bs
        if nh * nw <= 1:
            continue
        grid = img.reshape(nh, bs, nw, bs).transpose(0, 2, 1, 3).reshape(-1, bs * bs)
        uniq, inv = np.unique(grid, axis=0, return_inverse=True)
        k = len(uniq)
        if k > max_tiles:
            continue
        
        # 估计程序体积：头(9B) + 字典(k * bs * bs) + 索引(nh * nw)
        dict_size = k * bs * bs
        idx_size = nh * nw
        total_cost = 9 + dict_size + idx_size
        if total_cost < best_cost:
            best_cost = total_cost
            tiles = uniq.reshape(k, bs, bs).astype(np.uint8)
            indices = inv.reshape(nh, nw).astype(np.uint8)
            best_prog = ProceduralProgram(OP_TILE_MAP, {
                "tile_h": bs, "tile_w": bs,
                "tiles": tiles, "indices": indices
            })
            
    return best_prog


def solve_lfsr(img):
    """LFSR-32 线性反馈移位寄存器反演"""
    h, w = img.shape[:2]
    n_bits = img.size * 8
    if n_bits < 512:
        return None
    bits = np.unpackbits(img.ravel())
    # 取前 1024 位求解反馈多项式
    sample_len = min(len(bits), 2048)
    L, poly = bm_bits(bits[:sample_len], max_l=32)
    if L == 0 or L > 32:
        return None
    
    # 递推验证全图
    poly_low = poly >> 1
    mask = (1 << L) - 1
    W = 0
    for b in bits[:L]:
        W = ((W << 1) | int(b)) & mask
    
    # 快速检验前 8192 位
    test_len = min(n_bits, 16384)
    for i in range(L, test_len):
        fb = bin(poly_low & W).count("1") & 1
        if bits[i] != fb:
            return None
        W = ((W << 1) | fb) & mask
        
    # 全尺寸重放验证
    full = np.zeros(n_bits, dtype=np.uint8)
    full[:L] = bits[:L]
    W = 0
    for b in bits[:L]:
        W = ((W << 1) | int(b)) & mask
    for i in range(L, n_bits):
        fb = bin(poly_low & W).count("1") & 1
        full[i] = fb
        W = ((W << 1) | fb) & mask
        
    rec = np.packbits(full)[:h * w].reshape(h, w)
    if not np.array_equal(rec, img):
        return None
    
    seed_bytes = np.packbits(bits[:L]).tobytes()
    return ProceduralProgram(OP_PRNG_LFSR, {
        "L": L, "taps": poly, "seed_bytes": seed_bytes
    })


def solve_lcg(img):
    """线性同余发生器（LCG）状态与参数反解"""
    h, w = img.shape[:2]
    raw = img.tobytes()
    if len(raw) < 16:
        return None
    u = np.frombuffer(raw[:len(raw) - (len(raw) % 2)], "<u2").astype(np.int64)
    if len(u) < 4:
        return None
    
    # 测试标准素数模数 P = 65521
    P = 65521
    dx = (int(u[1]) - int(u[0])) % P
    if dx != 0:
        try:
            inv_dx = pow(dx, -1, P)
            a = (int(u[2]) - int(u[1])) % P * inv_dx % P
            c = (int(u[1]) - a * int(u[0])) % P
            if (a * int(u[1]) + c) % P == int(u[2]) % P:
                x = int(u[0])
                ok = True
                for i in range(1, len(u)):
                    x = (a * x + c) % P
                    if x != int(u[i]):
                        ok = False
                        break
                if ok:
                    # 验证完整图像匹配
                    prog = ProceduralProgram(OP_PRNG_LCG, {
                        "P": P, "A": a, "C": c, "X0": int(u[0])
                    })
                    rec = execute_program(prog.to_bytes(), (h, w))
                    if np.array_equal(rec, img):
                        return prog
        except ValueError:
            pass

    return None


# ---------------------------------------------------------------- 主合成接口
def synthesize_program(img, allow_approx=False):
    """逆向程序合成核心接口
    
    Args:
        img: np.ndarray 目标图像 (H, W) 或 (H, W, C)
        allow_approx: 是否允许近似拟合（有损/残差模式）
    Returns:
        tuple: (ProceduralProgram, is_exact, residual) 或 None
    """
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]

    # 1. 尝试常量
    prog = solve_const(img)
    if prog:
        return prog, True, None

    # 2. 尝试棋盘格
    prog = solve_checker(img)
    if prog:
        return prog, True, None

    # 3. 尝试二值规则 / Sierpinski / CA
    prog = solve_bit_rule(img)
    if prog:
        return prog, True, None

    # 4. 尝试线性渐变
    prog = solve_linear_grad(img)
    if prog:
        return prog, True, None

    # 5. 尝试 PRNG 发生器（LFSR / LCG）
    if img.ndim == 2:
        prog = solve_lfsr(img)
        if prog:
            return prog, True, None
        
        prog = solve_lcg(img)
        if prog:
            return prog, True, None

    # 6. 尝试 Tile 实例化拓扑字典
    prog = solve_tile_map(img)
    if prog:
        return prog, True, None

    return None
