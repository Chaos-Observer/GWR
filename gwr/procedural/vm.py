"""确定性程序化生长虚拟机（GWR Procedural VM）。

实现微型确定性执行环境与领域特定语言（DSL）：
1. 保证跨平台逐位确定性（全部基于整数运算、固定种子 PRNG、固定光栅顺序）。
2. 提供程序化生成原语：
   - CONST: 常量填充
   - LINEAR_GRADIENT: 仿射渐变 (ax + by + c) // d
   - RADIAL_GRADIENT: 径向二次场 ((x-x0)^2 + (y-y0)^2) // d
   - TILE_MAP: 图块字典 + 紧凑索引拓扑拼贴 (Tile Instantiation)
   - BIT_RULE: 位运算与元胞自动机规则 (Rule30/90/110/Sierpinski: (x op y) & mask)
   - CHECKERBOARD: 棋盘格/正交晶格振荡场
3. 字节码（Bytecode）紧凑二进制编码，支持直接序列化为几字节到几十字节的超紧凑载荷。
"""
import struct
import numpy as np

# 指令操作码定义
OP_CONST = 0x01             # [OP(1), val(1)]
OP_LINEAR_GRAD = 0x02        # [OP(1), ax(i2), by(i2), c(i4), d(u2)]
OP_RADIAL_GRAD = 0x03        # [OP(1), x0(u2), y0(u2), r0(u2), c0(u1), c1(u1)]
OP_TILE_MAP = 0x04           # [OP(1), tile_h(u1), tile_w(u1), n_tiles(u2), tiles_bytes, rle_indices]
OP_BIT_RULE = 0x05           # [OP(1), rule_type(u1), p1(u2), p2(u2), c0(u1), c1(u1)]
OP_CHECKER = 0x06            # [OP(1), period_y(u2), period_x(u2), c0(u1), c1(u1)]
OP_PRNG_LFSR = 0x07          # [OP(1), L(u1), taps(u4), seed(u4)]
OP_PRNG_LCG = 0x08           # [OP(1), P(u4), A(u4), C(u4), X0(u4)]
OP_CA_1D = 0x09              # [OP(1), rule(u1), init_mode(u1), init_len(u2), init_bits]
OP_BILINEAR = 0x0A           # [OP(1), a(i4), b(i4), c(i4), d(i4), div(u4)]  (a*x*y + b*x + c*y + d) // div
OP_CHAOS = 0x0B              # [OP(1), model(u1), r_param(u4), x0(u4), iters(u2), post_scale(u2)]
OP_IFS = 0x0C                # [OP(1), n_transforms(u1), iters(u4), seed(u4), transforms[a,b,c,d,e,f(i2*6)]]
OP_COMPOSE = 0x0D            # [OP(1), mode(u1), len1(u2), code1, len2(u2), code2]

class ProceduralProgram:
    def __init__(self, op, params=None, payload=b""):
        self.op = op
        self.params = params or {}
        self.payload = payload

    def to_bytes(self):
        """序列化为字节码"""
        if self.op == OP_CONST:
            return bytes([OP_CONST, self.params["val"] & 0xFF])
        
        elif self.op == OP_LINEAR_GRAD:
            # ax, by: int16, c: int32, d: uint16
            return struct.pack("<BhhiH", OP_LINEAR_GRAD, 
                               self.params["ax"], self.params["by"], 
                               self.params["c"], max(1, self.params["d"]))
        
        elif self.op == OP_RADIAL_GRAD:
            return struct.pack("<BHHHBB", OP_RADIAL_GRAD,
                               self.params["x0"], self.params["y0"],
                               self.params["r0"], self.params["c0"], self.params["c1"])
        
        elif self.op == OP_CA_1D:
            # rule: uint8 (Wolfram rule 0..255)
            # init_bits: bytes packed from first row
            rule = self.params["rule"] & 0xFF
            init_bytes = self.params["init_bytes"]
            init_len = self.params["init_len"]
            c0 = self.params.get("c0", 0) & 0xFF
            c1 = self.params.get("c1", 255) & 0xFF
            head = struct.pack("<BBHHBB", OP_CA_1D, rule, 0, init_len, c0, c1)
            return head + init_bytes

        elif self.op == OP_BILINEAR:
            # a: int32, b: int32, c: int32, d: int32, div: uint32
            return struct.pack("<BiiiiI", OP_BILINEAR,
                               self.params["a"], self.params["b"],
                               self.params["c"], self.params["d"],
                               max(1, self.params.get("div", 1)))
        
        elif self.op == OP_TILE_MAP:
            # tiles: (K, th, tw) uint8, indices: (nh, nw) uint16
            th, tw = self.params["tile_h"], self.params["tile_w"]
            tiles = self.params["tiles"]  # K * th * tw
            indices = self.params["indices"]  # uint8 or uint16
            k = len(tiles)
            head = struct.pack("<BBBH", OP_TILE_MAP, th, tw, k)
            tiles_blob = tiles.tobytes()
            # 索引图使用紧凑的packbits或普通字节
            idx_blob = indices.astype(np.uint8).tobytes()
            return head + struct.pack("<I", len(tiles_blob)) + tiles_blob + idx_blob

        elif self.op == OP_BIT_RULE:
            # 0: XOR (x ^ y), 1: AND (x & y), 2: CA Rule
            return struct.pack("<BBHHBB", OP_BIT_RULE,
                               self.params["rule_type"],
                               self.params.get("p1", 0),
                               self.params.get("p2", 0),
                               self.params.get("c0", 0),
                               self.params.get("c1", 255))
        
        elif self.op == OP_CHECKER:
            return struct.pack("<BHHBB", OP_CHECKER,
                               self.params["period_y"], self.params["period_x"],
                               self.params["c0"], self.params["c1"])
        
        elif self.op == OP_PRNG_LFSR:
            return struct.pack("<BBI4s", OP_PRNG_LFSR,
                               self.params["L"], self.params["taps"],
                               self.params["seed_bytes"])
            
        elif self.op == OP_PRNG_LCG:
            return struct.pack("<BIIII", OP_PRNG_LCG,
                               self.params["P"], self.params["A"],
                               self.params["C"], self.params["X0"])
        
        elif self.op == OP_CHAOS:
            # [OP(1), model(u1), r_param(u4), x0(u4), iters(u2), post_scale(u2)]
            return struct.pack("<BBIIHH", OP_CHAOS,
                               self.params["model"],
                               self.params["r_param"],
                               self.params["x0"],
                               self.params.get("iters", 0),
                               self.params.get("post_scale", 1))

        elif self.op == OP_IFS:
            # [OP(1), n_transforms(u1), iters(u4), seed(u4), transforms[a,b,c,d,e,f,div(i2*7)]]
            transforms = self.params["transforms"]  # list of tuples (a, b, c, d, e, f, div)
            n_trans = len(transforms)
            head = struct.pack("<BBII", OP_IFS, n_trans,
                               self.params["iters"],
                               self.params["seed"])
            t_bytes = bytearray()
            for t in transforms:
                t_bytes.extend(struct.pack("<hhhhhhi", t[0], t[1], t[2], t[3], t[4], t[5], t[6]))
            return head + bytes(t_bytes)

        elif self.op == OP_COMPOSE:
            # [OP(1), mode(u1), len1(u2), code1, len2(u2), code2]
            code1 = self.params["code1"]
            code2 = self.params["code2"]
            mode = self.params.get("mode", 0)
            return struct.pack("<BBH", OP_COMPOSE, mode, len(code1)) + code1 + struct.pack("<H", len(code2)) + code2
        
        return self.payload


def execute_program(code_bytes, shape):
    """在虚拟机中执行程序生成确定性图像

    Args:
        code_bytes: 二进制字节码
        shape: 目标输出形状 (H, W) 或 (H, W, C)
    Returns:
        np.ndarray: 生成的图像 (uint8)
    """
    if len(shape) == 3:
        h, w, c = shape
    else:
        h, w = shape
        c = 1

    op = code_bytes[0]
    out = np.zeros((h, w), dtype=np.uint8)

    if op == OP_CONST:
        val = code_bytes[1]
        out.fill(val)

    elif op == OP_LINEAR_GRAD:
        _, ax, by, c_val, d = struct.unpack("<BhhiH", code_bytes[:11])
        d = max(1, d)
        y, x = np.mgrid[0:h, 0:w]
        val = (ax * x + by * y + c_val) // d
        out = np.clip(val, 0, 255).astype(np.uint8)

    elif op == OP_RADIAL_GRAD:
        _, x0, y0, r0, c0, c1 = struct.unpack("<BHHHBB", code_bytes[:9])
        y, x = np.mgrid[0:h, 0:w]
        dist_sq = (x - x0) ** 2 + (y - y0) ** 2
        r0_sq = max(1, r0 ** 2)
        # 纯整数二次衰减：ratio_scaled = min(65536, (dist_sq << 16) // r0_sq)
        ratio_scaled = np.minimum(65536, (dist_sq.astype(np.int64) * 65536) // r0_sq)
        val = int(c0) + ((int(c1) - int(c0)) * ratio_scaled + 32768) // 65536
        out = np.clip(val, 0, 255).astype(np.uint8)

    elif op == OP_TILE_MAP:
        _, th, tw, k = struct.unpack("<BBBH", code_bytes[:5])
        t_len = struct.unpack("<I", code_bytes[5:9])[0]
        tiles_bytes = code_bytes[9:9 + t_len]
        idx_bytes = code_bytes[9 + t_len:]
        tiles = np.frombuffer(tiles_bytes, dtype=np.uint8).reshape(k, th, tw)
        nh = -(-h // th)
        nw = -(-w // tw)
        indices = np.frombuffer(idx_bytes[:nh * nw], dtype=np.uint8).reshape(nh, nw)
        
        # 拼接图块
        full_grid = np.block([[tiles[indices[i, j]] for j in range(nw)] for i in range(nh)])
        out = full_grid[:h, :w]

    elif op == OP_BIT_RULE:
        _, rule_type, p1, p2, c0, c1 = struct.unpack("<BBHHBB", code_bytes[:9])
        y, x = np.mgrid[0:h, 0:w]
        if rule_type == 0:    # Sierpinski / XOR: (x & y) == 0
            mask = ((x & y) == 0)
        elif rule_type == 1:  # Mod rule: (x ^ y) % p1 < p2
            mod_val = max(1, p1)
            mask = (((x ^ y) % mod_val) < p2)
        elif rule_type == 2:  # AND grid
            mask = ((x & p1) == (y & p2))
        else:
            mask = ((x ^ y) & 1) == 0
        out = np.where(mask, c1, c0).astype(np.uint8)

    elif op == OP_CHECKER:
        _, py, px, c0, c1 = struct.unpack("<BHHBB", code_bytes[:7])
        py = max(1, py)
        px = max(1, px)
        y, x = np.mgrid[0:h, 0:w]
        mask = (((y // py) + (x // px)) % 2) == 0
        out = np.where(mask, c0, c1).astype(np.uint8)

    elif op == OP_PRNG_LFSR:
        _, L, taps = struct.unpack("<BBI", code_bytes[:6])
        seed_bytes = code_bytes[6:6 + ((L + 7) // 8)]
        # 重放 LFSR 生成位流
        n_bits = h * w * 8
        bits = np.zeros(n_bits, dtype=np.uint8)
        init_bits = np.unpackbits(np.frombuffer(seed_bytes, dtype=np.uint8))[:L]
        bits[:L] = init_bits
        mask = (1 << L) - 1
        poly_low = taps >> 1
        W = 0
        for b in init_bits:
            W = ((W << 1) | int(b)) & mask
        for i in range(L, n_bits):
            fb = bin(poly_low & W).count("1") & 1
            bits[i] = fb
            W = ((W << 1) | fb) & mask
        out = np.packbits(bits)[:h * w].reshape(h, w)

    elif op == OP_PRNG_LCG:
        _, P, A, C_val, X0 = struct.unpack("<BIIII", code_bytes[:17])
        n_items = (h * w + 1) // 2
        xs = np.zeros(n_items, dtype=np.uint16)
        x = X0
        for i in range(n_items):
            xs[i] = x & 0xFFFF
            x = (A * x + C_val) % P
        raw_b = xs.astype("<u2").tobytes()
        out = np.frombuffer(raw_b, dtype=np.uint8)[:h * w].reshape(h, w)

    elif op == OP_CA_1D:
        # [OP(1), rule(u1), 0(u1), init_len(u2), c0(u1), c1(u1)] + init_bytes
        _, rule, _, init_len, c0, c1 = struct.unpack("<BBHHBB", code_bytes[:8])
        init_bytes = code_bytes[8:8 + ((init_len + 7) // 8)]
        first_row_bits = np.unpackbits(np.frombuffer(init_bytes, dtype=np.uint8))[:init_len]
        
        # 构建一维 CA 演化表 (8态查找表: bit 7..0 对应 111..000)
        lut = np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)
        
        ca_grid = np.zeros((h, w), dtype=np.uint8)
        # 初始化第 0 行
        copy_len = min(w, len(first_row_bits))
        ca_grid[0, :copy_len] = first_row_bits[:copy_len]
        
        # 逐行根据周期/零边界演化
        for t in range(1, h):
            prev = ca_grid[t - 1]
            left = np.pad(prev[:-1], (1, 0), mode="constant", constant_values=0)
            right = np.pad(prev[1:], (0, 1), mode="constant", constant_values=0)
            idx = (left << 2) | (prev << 1) | right
            ca_grid[t] = lut[idx]
            
        out = np.where(ca_grid == 1, c1, c0).astype(np.uint8)

    elif op == OP_BILINEAR:
        # [OP(1), a(i4), b(i4), c(i4), d(i4), div(u4)]
        _, a, b, c_coeff, d_coeff, div_val = struct.unpack("<BiiiiI", code_bytes[:21])
        div_val = max(1, div_val)
        y, x = np.mgrid[0:h, 0:w]
        # (a*x*y + b*x + c*y + d) // div
        val = (a * x * y + b * x + c_coeff * y + d_coeff) // div_val
        out = np.clip(val, 0, 255).astype(np.uint8)

    elif op == OP_CHAOS:
        # [OP(1), model(u1), r_param(u4), x0(u4), iters(u2), post_scale(u2)]
        _, model, r_param, x0, iters, post_scale = struct.unpack("<BBIIHH", code_bytes[:14])
        # 确定性定点运算：M = 65536
        M = 65536
        x = x0
        # 预热迭代
        for _ in range(iters):
            if model == 0:  # Logistic: (r * x * (M - x)) // (M * 65536) 或定点形式
                # 定点 Logistic 映射: x_{n+1} = (r * x * (M - x)) >> 16, r in [0, 4*65536] (4.0=262144)
                x = ((r_param * x) // M * (M - x)) // M
            elif model == 1:  # Chebyshev: T2(x) = 2*x^2 - 1, 定点: (2 * x^2 - M^2) // M
                x = (2 * x * x - M * M) // M
            elif model == 2:  # Tent:
                x = (r_param * (M // 2 - abs(x - M // 2))) // (M // 2)

        # 连续生成 h * w 像素序列
        total_px = h * w
        seq = np.zeros(total_px, dtype=np.uint8)
        for i in range(total_px):
            if model == 0:
                x = ((r_param * x) // M * (M - x)) // M
            elif model == 1:
                x = (2 * x * x - M * M) // M
            elif model == 2:
                x = (r_param * (M // 2 - abs(x - M // 2))) // (M // 2)
            seq[i] = (x ^ (x >> 8)) & 0xFF
        out = seq.reshape(h, w)

    elif op == OP_IFS:
        # [OP(1), n_trans(u1), iters(u4), seed(u4)] + transforms
        _, n_trans, total_iters, seed = struct.unpack("<BBII", code_bytes[:10])
        transforms = []
        offset = 10
        for _ in range(n_trans):
            a, b, c_val, d, e, f, div = struct.unpack("<hhhhhhi", code_bytes[offset:offset + 16])
            transforms.append((a, b, c_val, d, e, f, max(1, div)))
            offset += 16
        
        # 纯定点坐标点追踪光栅化
        # 使用确定性简易 LCG 选择变换分支
        rng_state = seed
        # 初始点 (0, 0)
        px, py = 0, 0
        img_canvas = np.zeros((h, w), dtype=np.uint8)
        
        # 预热 20 步
        for _ in range(20):
            rng_state = (rng_state * 1103515245 + 12345) & 0xFFFFFFFF
            t_idx = (rng_state >> 16) % n_trans
            a, b, c_val, d, e, f, div = transforms[t_idx]
            npx = (a * px + b * py + e) // div
            npy = (c_val * px + d * py + f) // div
            px, py = npx, npy

        for _ in range(total_iters):
            rng_state = (rng_state * 1103515245 + 12345) & 0xFFFFFFFF
            t_idx = (rng_state >> 16) % n_trans
            a, b, c_val, d, e, f, div = transforms[t_idx]
            npx = (a * px + b * py + e) // div
            npy = (c_val * px + d * py + f) // div
            px, py = npx, npy
            # 投影到 [0, w-1] x [0, h-1]
            ix = int(px % w)
            iy = int(py % h)
            if 0 <= ix < w and 0 <= iy < h:
                img_canvas[iy, ix] = 255
        out = img_canvas

    elif op == OP_COMPOSE:
        # [OP(1), mode(u1), len1(u2), code1, len2(u2), code2]
        _, mode, len1 = struct.unpack("<BBH", code_bytes[:4])
        code1 = code_bytes[4:4 + len1]
        len2 = struct.unpack("<H", code_bytes[4 + len1:6 + len1])[0]
        code2 = code_bytes[6 + len1:6 + len1 + len2]
        
        img1 = execute_program(code1, (h, w))
        img2 = execute_program(code2, (h, w))
        
        if mode == 0:  # 模 256 相加
            out = ((img1.astype(np.int32) + img2.astype(np.int32)) & 255).astype(np.uint8)
        elif mode == 1:  # 按位异或
            out = (img1 ^ img2).astype(np.uint8)
        elif mode == 2:  # 模 256 相减
            out = ((img1.astype(np.int32) - img2.astype(np.int32)) & 255).astype(np.uint8)
        else:
            out = img1

    if c == 1:
        return out
    return np.stack([out] * c, axis=-1)
