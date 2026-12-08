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
    OP_PRNG_LFSR, OP_PRNG_LCG, OP_CA_1D, OP_BILINEAR,
    OP_CHAOS, OP_IFS, OP_COMPOSE,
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


def solve_radial_grad(img):
    """纯整数定点化径向二次场反解检验：
    dist_sq = (x - x0)**2 + (y - y0)**2
    ratio_scaled = min(65536, (dist_sq * 65536) // r0_sq)
    val = c0 + ((c1 - c0) * ratio_scaled + 32768) // 65536
    """
    h, w = img.shape[:2]
    if h < 3 or w < 3 or img.ndim == 3:
        return None

    min_val, max_val = int(img.min()), int(img.max())
    if min_val == max_val:
        return None

    # 寻找极值点作为候选圆心 (x0, y0)
    # 中心点通常对应全局极小值或极大值
    centers = []
    # 1. 最小值处
    min_pts = np.argwhere(img == min_val)
    if len(min_pts) > 0:
        cy, cx = np.round(min_pts.mean(axis=0)).astype(int)
        centers.append((cx, cy, min_val, max_val))
    # 2. 最大值处
    max_pts = np.argwhere(img == max_val)
    if len(max_pts) > 0:
        cy, cx = np.round(max_pts.mean(axis=0)).astype(int)
        centers.append((cx, cy, max_val, min_val))
    # 3. 几何中心
    centers.append((w // 2, h // 2, int(img[h // 2, w // 2]), max_val if img[h // 2, w // 2] == min_val else min_val))

    y, x = np.mgrid[0:h, 0:w]

    for x0, y0, c0, c1 in centers:
        if not (0 <= x0 < w and 0 <= y0 < h):
            continue
        c0 = int(img[y0, x0])
        dist_sq = (x - x0) ** 2 + (y - y0) ** 2
        # 寻找边界或者离圆心最远的点对应的 r0
        max_dist = int(np.sqrt(dist_sq.max())) + 1
        # 在边缘点或根据已知像素推算 r0
        # 选取几个特征距离点估算 r0
        # 如果 val = c0 + (c1 - c0) * dist_sq / r0^2
        # (val - c0) / (c1 - c0) = dist_sq / r0_sq  => r0_sq = dist_sq * (c1 - c0) / (val - c0)
        r0_candidates = set()
        r0_candidates.add(max(1, max_dist))
        r0_candidates.add(max(1, max(w, h)))
        r0_candidates.add(max(1, min(w, h) // 2))

        # 从非中心非饱和点估计 r0
        diff = img.astype(int) - c0
        denom = c1 - c0
        if denom != 0:
            valid_mask = (diff != 0) & (img != c1)
            if np.any(valid_mask):
                sample_d2 = dist_sq[valid_mask]
                sample_diff = diff[valid_mask]
                # 取前 10 个样本推算 r0
                for s_d2, s_df in zip(sample_d2[:10], sample_diff[:10]):
                    if s_df * denom > 0:
                        est_r0_sq = (s_d2 * 65536 * denom) / (s_df * 65536)
                        if est_r0_sq > 0:
                            est_r0 = int(np.round(np.sqrt(est_r0_sq)))
                            for delta in (-2, -1, 0, 1, 2):
                                if est_r0 + delta > 0:
                                    r0_candidates.add(est_r0 + delta)

        for r0 in r0_candidates:
            if r0 <= 0 or r0 > 65535:
                continue
            r0_sq = r0 ** 2
            ratio_scaled = np.minimum(65536, (dist_sq.astype(np.int64) * 65536) // r0_sq)
            val = c0 + ((c1 - c0) * ratio_scaled + 32768) // 65536
            pred = np.clip(val, 0, 255).astype(np.uint8)
            if np.array_equal(pred, img):
                return ProceduralProgram(OP_RADIAL_GRAD, {
                    "x0": int(x0), "y0": int(y0), "r0": int(r0),
                    "c0": int(c0), "c1": int(c1)
                })

    return None


def solve_ca_1d(img):
    """一维初等元胞自动机 (Wolfram 1D CA) 逆向反解与规则推导"""
    h, w = img.shape[:2]
    if h < 2 or w < 3 or img.ndim == 3:
        return None
    u = np.unique(img)
    if len(u) != 2:
        return None
    c0, c1 = int(u[0]), int(u[1])

    # 转化为 0/1 状态矩阵 (img == c1 为 1)
    grid = (img == c1).astype(np.uint8)

    # 从前两行的演化反推规则
    # 对每种 (left, center, right) 3-bit 模式 (0..7)，检查第 t 行是否有一致的演化输出
    prev = grid[:-1]  # shape (h-1, w)
    next_row = grid[1:]  # shape (h-1, w)

    left = np.pad(prev[:, :-1], ((0, 0), (1, 0)), mode="constant", constant_values=0)
    right = np.pad(prev[:, 1:], ((0, 0), (0, 1)), mode="constant", constant_values=0)
    idx = (left << 2) | (prev << 1) | right

    # 统计每个模式 (0..7) 对应的转移状态
    rule_bits = {}
    for pattern in range(8):
        mask = (idx == pattern)
        if np.any(mask):
            outputs = next_row[mask]
            if np.all(outputs == outputs[0]):
                rule_bits[pattern] = int(outputs[0])
            else:
                # 存在转移不一致，说明并非标准一维元胞自动机
                return None

    # 未出现的 pattern 可以设为 0 或者从已知规则推断，构造候选规则列表
    unseen = [p for p in range(8) if p not in rule_bits]
    if len(unseen) > 3:
        # 模式覆盖太少，可能误判
        return None

    # 尝试补全并验证
    base_rule = sum(rule_bits[p] << p for p in rule_bits)
    # 对于未观察到的 pattern，穷举所有 2^(len(unseen)) 种可能
    candidate_rules = []
    n_unseen = len(unseen)
    for mask_val in range(1 << n_unseen):
        r = base_rule
        for i, p in enumerate(unseen):
            if (mask_val >> i) & 1:
                r |= (1 << p)
        candidate_rules.append(r)

    # 打包首行二进制位
    init_bits = grid[0]
    init_bytes = np.packbits(init_bits).tobytes()

    for cand_rule in candidate_rules:
        prog = ProceduralProgram(OP_CA_1D, {
            "rule": cand_rule,
            "init_len": w,
            "init_bytes": init_bytes,
            "c0": c0,
            "c1": c1
        })
        rec = execute_program(prog.to_bytes(), (h, w))
        if np.array_equal(rec, img):
            return prog

    return None


def solve_bilinear(img):
    """双线性曲面反解拟合：(a*x*y + b*x + c*y + d) // div"""
    h, w = img.shape[:2]
    if h < 2 or w < 2 or img.ndim == 3:
        return None

    # 二阶混合差分检验：D_xy = img[y+1, x+1] - img[y+1, x] - img[y, x+1] + img[y, x]
    # 如果完全由整数除法 (a*x*y + b*x + c*y + d) // div 产生
    # 当 div=1 时，D_xy 恒为常数 a
    d_xy = (img[1:, 1:].astype(int) - img[1:, :-1].astype(int) -
            img[:-1, 1:].astype(int) + img[:-1, :-1].astype(int))

    y, x = np.mgrid[0:h, 0:w]

    # 情况 1: div = 1 直接精确解
    if d_xy.min() == d_xy.max():
        a = int(d_xy[0, 0])
        # 若 a 确定，则 img[y, x] - a*x*y = b*x + c*y + d
        rem = img.astype(int) - a * x * y
        diff_x = rem[0, 1:] - rem[0, :-1]
        diff_y = rem[1:, 0] - rem[:-1, 0]
        if diff_x.min() == diff_x.max() and diff_y.min() == diff_y.max():
            b = int(diff_x[0])
            c_coeff = int(diff_y[0])
            d_coeff = int(rem[0, 0])
            prog = ProceduralProgram(OP_BILINEAR, {
                "a": a, "b": b, "c": c_coeff, "d": d_coeff, "div": 1
            })
            pred = execute_program(prog.to_bytes(), (h, w))
            if np.array_equal(pred, img):
                return prog

    # 情况 2: div 缩放求解（如插值平面）
    # 采用四个角点精确拟合求解
    # f(0,0)=d/div, f(w-1,0)=(b*(w-1)+d)/div, f(0,h-1)=(c*(h-1)+d)/div, f(w-1,h-1)=(a*(w-1)*(h-1)+...)/div
    for div_val in [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]:
        d_val = int(img[0, 0]) * div_val
        b_val = ((int(img[0, -1]) * div_val) - d_val) // (w - 1)
        c_val = ((int(img[-1, 0]) * div_val) - d_val) // (h - 1)
        a_val = (((int(img[-1, -1]) * div_val) - d_val - b_val * (w - 1) - c_val * (h - 1)) //
                 ((w - 1) * (h - 1)))

        prog = ProceduralProgram(OP_BILINEAR, {
            "a": a_val, "b": b_val, "c": c_val, "d": d_val, "div": div_val
        })
        pred = execute_program(prog.to_bytes(), (h, w))
        if np.array_equal(pred, img):
            return prog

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


def solve_chaos(img):
    """确定性定点混沌动力学映射反解。
    针对常用定点 Logistic / Chebyshev / Tent 映射，检验是否存在由种子生成的混沌纹理。
    """
    h, w = img.shape[:2]
    total_px = h * w
    if total_px < 16:
        return None
    flat = img.ravel()
    
    # 常用混沌定点参数库 (model, r_param, iters)
    # model 0 (Logistic): r=262144 (4.0), r=255590 (3.9), r=249036 (3.8)
    # model 1 (Chebyshev): r=65536
    # model 2 (Tent): r=65536
    candidates = [
        (0, 262144, 0), (0, 262144, 10), (0, 262144, 50),
        (0, 255590, 0), (0, 255590, 10),
        (1, 65536, 0), (1, 65536, 10),
        (2, 65536, 0), (2, 65536, 10),
    ]
    
    # 从前几个像素推测候选 x0
    # 由于 seq[0] = (x0 ^ (x0 >> 8)) & 0xFF，高 8 位 x0_hi 遍历 0..255 即可推导出精确的 x0
    p0 = int(flat[0])
    x0_candidates = set()
    for hi in range(256):
        lo = p0 ^ hi
        x0_val = (hi << 8) | lo
        x0_candidates.add(x0_val)
        
    M = 65536
    test_len = min(total_px, 64)
    for model, r_param, iters in candidates:
        for x0 in x0_candidates:
            # 试跑前 test_len 个像素验证
            x = x0
            for _ in range(iters):
                if model == 0:
                    x = ((r_param * x) // M * (M - x)) // M
                elif model == 1:
                    x = (2 * x * x - M * M) // M
                elif model == 2:
                    x = (r_param * (M // 2 - abs(x - M // 2))) // (M // 2)
            
            matched = True
            for i in range(test_len):
                if model == 0:
                    x = ((r_param * x) // M * (M - x)) // M
                elif model == 1:
                    x = (2 * x * x - M * M) // M
                elif model == 2:
                    x = (r_param * (M // 2 - abs(x - M // 2))) // (M // 2)
                if ((x ^ (x >> 8)) & 0xFF) != flat[i]:
                    matched = False
                    break
            
            if matched:
                # 全尺寸验证
                prog = ProceduralProgram(OP_CHAOS, {
                    "model": model, "r_param": r_param, "x0": x0,
                    "iters": iters, "post_scale": 1
                })
                rec = execute_program(prog.to_bytes(), (h, w))
                if np.array_equal(rec, img):
                    return prog

    return None


def solve_ifs(img):
    """自相似仿射迭代函数系统 (IFS) 逆解检验。"""
    h, w = img.shape[:2]
    if img.ndim == 3 or img.size < 64:
        return None
    u = np.unique(img)
    if len(u) != 2:
        return None
    
    # 常用经典 IFS 拓扑库
    # 1. Sierpinski Gasket:
    # T1: (w//2 * x, h//2 * y) // w
    # 仿射变换格式: (a, b, c, d, e, f, div)
    classic_ifs = [
        # Sierpinski Triangle 仿射组
        [
            (1, 0, 0, 1, 0, 0, 2),
            (1, 0, 0, 1, w // 2, 0, 2),
            (1, 0, 0, 1, w // 4, h // 2, 2)
        ]
    ]
    
    for transforms in classic_ifs:
        for iters in (10000, 25000, 50000):
            prog = ProceduralProgram(OP_IFS, {
                "transforms": transforms,
                "iters": iters,
                "seed": 42
            })
            rec = execute_program(prog.to_bytes(), (h, w))
            if np.array_equal(rec, img):
                return prog

    return None


def solve_composite(img):
    """残差剥离复合逆向合成器（Formula ⊕ Rule ⊕ Seed）。
    
    遵循 MDL 原则，将复杂复合场剥离分解为：
    - 宏观低频连续公式（Bilinear 或 LinearGrad）
    - 离散中尺度规则结构（CA, BitRule, Checker, TileMap）
    - 微观动力学种子（Chaos, PRNG）
    通过模 256 复合 (mode 0/2) 或按位异或 (mode 1) 达到 100% 逐位精确还原。
    """
    h, w = img.shape[:2]
    if h < 4 or w < 4 or img.ndim == 3:
        return None

    # 1. 尝试从拟合的平滑背景中剥离
    # 构造候选平滑公式场 (LinearGrad / Bilinear)
    bg_candidates = []

    # 候选 A: 四角双线性插值连续场 (Bilinear)
    p00 = int(img[0, 0])
    p01 = int(img[0, -1])
    p10 = int(img[-1, 0])
    p11 = int(img[-1, -1])
    y, x = np.mgrid[0:h, 0:w]
    denom = max(1, (h - 1) * (w - 1))
    # 双线性展开: f(x, y) = p00 + (p01 - p00)*x/(w-1) + (p10 - p00)*y/(h-1) + (p11 - p10 - p01 + p00)*x*y/denom
    a = p11 - p10 - p01 + p00
    b = (p01 - p00) * (h - 1)
    c_coeff = (p10 - p00) * (w - 1)
    d = p00 * denom
    bg_bilinear = np.clip((a * x * y + b * x + c_coeff * y + d) // denom, 0, 255).astype(np.uint8)
    
    prog_bilinear = ProceduralProgram(OP_BILINEAR, {
        "a": a, "b": b, "c": c_coeff, "d": d, "div": denom
    })
    bg_candidates.append((prog_bilinear, bg_bilinear))

    # 候选 B: 一阶仿射梯度场 (LinearGrad)
    diff_x = (int(img[0, -1]) - int(img[0, 0])) // max(1, w - 1)
    diff_y = (int(img[-1, 0]) - int(img[0, 0])) // max(1, h - 1)
    bg_linear = np.clip(diff_x * x + diff_y * y + int(img[0, 0]), 0, 255).astype(np.uint8)
    prog_linear = ProceduralProgram(OP_LINEAR_GRAD, {
        "ax": diff_x, "by": diff_y, "c": int(img[0, 0]), "d": 1
    })
    bg_candidates.append((prog_linear, bg_linear))

    # 对候选背景进行剥离检验
    # mode 0: img = (bg + rule) % 256  =>  rule = (img - bg) % 256
    # mode 1: img = bg ^ rule          =>  rule = img ^ bg
    # mode 2: img = (bg - rule) % 256  =>  rule = (bg - img) % 256
    rule_solvers = [
        solve_bit_rule,
        solve_checker,
        solve_ca_1d,
        solve_tile_map,
        solve_chaos,
        solve_lfsr,
        solve_lcg
    ]

    for prog_bg, bg_field in bg_candidates:
        bg_bytes = prog_bg.to_bytes()

        # 检验 Mode 0: 模 256 相加
        res_m0 = ((img.astype(np.int32) - bg_field.astype(np.int32)) & 255).astype(np.uint8)
        for solver in rule_solvers:
            rule_prog = solver(res_m0)
            if rule_prog is not None:
                rule_bytes = rule_prog.to_bytes()
                comp_prog = ProceduralProgram(OP_COMPOSE, {
                    "mode": 0,
                    "code1": bg_bytes,
                    "code2": rule_bytes
                })
                # 校验往返
                rec = execute_program(comp_prog.to_bytes(), (h, w))
                if np.array_equal(rec, img):
                    return comp_prog

        # 检验 Mode 1: 按位异或
        res_m1 = (img ^ bg_field).astype(np.uint8)
        for solver in rule_solvers:
            rule_prog = solver(res_m1)
            if rule_prog is not None:
                rule_bytes = rule_prog.to_bytes()
                comp_prog = ProceduralProgram(OP_COMPOSE, {
                    "mode": 1,
                    "code1": bg_bytes,
                    "code2": rule_bytes
                })
                rec = execute_program(comp_prog.to_bytes(), (h, w))
                if np.array_equal(rec, img):
                    return comp_prog

        # 检验 Mode 2: 模 256 相减
        res_m2 = ((bg_field.astype(np.int32) - img.astype(np.int32)) & 255).astype(np.uint8)
        for solver in rule_solvers:
            rule_prog = solver(res_m2)
            if rule_prog is not None:
                rule_bytes = rule_prog.to_bytes()
                comp_prog = ProceduralProgram(OP_COMPOSE, {
                    "mode": 2,
                    "code1": bg_bytes,
                    "code2": rule_bytes
                })
                rec = execute_program(comp_prog.to_bytes(), (h, w))
                if np.array_equal(rec, img):
                    return comp_prog

    return None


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

    # 5. 尝试双线性曲面
    prog = solve_bilinear(img)
    if prog:
        return prog, True, None

    # 6. 尝试径向二次渐变场
    prog = solve_radial_grad(img)
    if prog:
        return prog, True, None

    # 7. 尝试一维元胞自动机 (Wolfram 1D CA)
    prog = solve_ca_1d(img)
    if prog:
        return prog, True, None

    # 8. 尝试 PRNG 发生器（LFSR / LCG）
    if img.ndim == 2:
        prog = solve_lfsr(img)
        if prog:
            return prog, True, None
        
        prog = solve_lcg(img)
        if prog:
            return prog, True, None

    # 9. 尝试 Tile 实例化拓扑字典
    prog = solve_tile_map(img)
    if prog:
        return prog, True, None

    # 10. 尝试混沌映射动力学种子 (Chaos Map)
    prog = solve_chaos(img)
    if prog:
        return prog, True, None

    # 11. 尝试自相似迭代函数系统 (IFS)
    prog = solve_ifs(img)
    if prog:
        return prog, True, None

    # 12. 尝试多层公式-规则-种子复合逆向分解 (Peeling Compose)
    prog = solve_composite(img)
    if prog:
        return prog, True, None

    return None
