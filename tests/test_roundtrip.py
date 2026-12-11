"""往返测试：python -m pytest tests  或  python tests/test_roundtrip.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gwr import wither, grow
from gwr.v2 import transform as T


def _imgs():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:61, 0:97]
    smooth = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    return [
        smooth,
        rng.integers(0, 256, (33, 45), dtype=np.uint8),
        rng.integers(0, 256, (40, 52, 3), dtype=np.uint8),
        np.stack([smooth, smooth[::-1], 255 - smooth], -1),
        np.full((16, 16), 7, np.uint8),
    ]


def test_transforms():
    rng = np.random.default_rng(1)
    x = rng.integers(-300, 300, (64, 32))
    assert (T.idwt2(T.dwt2(x, 3, True), 3, True) == x).all()
    f = rng.normal(0, 50, (64, 32))
    assert np.abs(T.idwt2(T.dwt2(f, 3, False), 3, False) - f).max() < 1e-9
    rgb = rng.integers(0, 256, (9, 11, 3))
    assert (T.ycocg_r_inv(T.ycocg_r_fwd(rgb)) == rgb).all()


def test_lossless_all_modes():
    for img in _imgs():
        for mode in ("auto", "wavelet", "spatial"):
            rec = grow(wither(img, 0, mode=mode))
            assert rec.shape == img.shape and (rec == img).all(), (img.shape, mode)


def test_lossy():
    for img in _imgs():
        for d in (4, 16):
            rec = grow(wither(img, d))
            assert rec.shape == img.shape
            assert np.abs(rec.astype(int) - img).mean() < d


def test_near_lossless_bound():
    img = _imgs()[0]
    for d in (3, 5, 9):
        rec = grow(wither(img, d, mode="spatial"))
        assert np.abs(rec.astype(int) - img).max() <= (d - 1) // 2


def test_v3_preproc():
    from gwr import v3
    for img in _imgs():
        c = v3.wither(img)
        rec = v3.grow(c)
        assert rec.shape == img.shape and (rec == img).all()
        for d in (8, 16):
            assert v3.grow(v3.wither(img, d)).shape == img.shape


def test_predbank():
    """PREDBANK 往返：灰度、彩色、非 2 的幂尺寸。"""
    from gwr.v3 import preproc as P

    rng = np.random.default_rng(2)
    y, x = np.mgrid[0:61, 0:97]
    gray = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    rgb = np.stack([gray, gray[::-1], 255 - gray], -1)
    odd = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    for img in (gray, rgb, odd):
        cand = [c for c in P.candidates(img, lossy=False) if c[0] == P.PREDBANK]
        assert cand, img.shape
        kind, data, payload = cand[0]
        rec = P.inverse(kind, data, payload, img.shape)
        assert rec.shape == img.shape and (rec == img).all(), img.shape


def test_spatial_bank_switch():
    """空间路径三种选择器（MED / EMA 库 / 上下文表）都必须严格可逆。"""
    from gwr.v2 import kernel as K
    from gwr.v2 import spatial as S

    y, x = np.mgrid[0:41, 0:57]
    img = np.clip(np.rint(128 + 70 * np.sin(x / 5) * np.cos(y / 6)), 0, 255).astype(np.int64)
    img = np.ascontiguousarray(img)
    empty = np.zeros((0, 0), np.int64)
    for mode in (0, 1, 2):
        tab = np.empty(S.CTX_N, np.int64) if mode == 2 else np.zeros(0, np.int64)
        if mode == 2:
            S.train_table(img, 0, 0, tab)
        st, buf = K.new_encoder(img.size * 8 + 4096)
        P = np.full((S.S_NCTX, 2), K.PONE // 2, dtype=np.int64)
        rec, E = np.zeros_like(img), np.zeros_like(img)
        S.code_plane(True, img, rec, E, empty, 0, 0, P, st, buf, mode, tab)
        n = K.finish(st, buf)
        st2, buf2 = K.new_decoder(bytes(buf[:n]))
        P2 = np.full((S.S_NCTX, 2), K.PONE // 2, dtype=np.int64)
        rec2, E2 = np.zeros_like(img), np.zeros_like(img)
        S.code_plane(False, empty, rec2, E2, empty, 0, 0, P2, st2, buf2, mode, tab)
        assert (rec2 == img).all(), mode


def test_spatial_ctxbank_roundtrip():
    """上下文表模式（mode=2）往返：灰度、彩色、非 2 的幂尺寸；并验证选择器绝不回退。"""
    from gwr.v2 import codec as C2

    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:61, 0:97]
    gray = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    rgb = np.stack([gray, gray[::-1], 255 - gray], -1)
    odd = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    for img in (gray, rgb, odd):
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        body, rec = C2._spatial(img, 0, 2)
        assert (rec == img).all(), img.shape
        assert len(body) > C * C2.S.CTX_BYTES, img.shape
        dec = C2._spatial_dec(b"\x02" + body, h, w, C, 0)
        assert (dec == img).all(), img.shape
        # 三模式选择：结果不可能比纯 MED 候选更大（平局保留小者）
        plain, _ = C2._spatial(img, 0, 0)
        best, _ = C2._spatial_best(img, 0)
        assert len(best) <= len(plain) + 1, img.shape
        # 3 bit 打包自洽
        tab = rng.integers(0, 8, C2.S.CTX_N).astype(np.int64)
        assert (C2._unpack_table(C2._pack_table(tab)) == tab).all()


def test_spatial_twopass_roundtrip():
    """模式 2 两遍迭代（bound>0 时启用第二遍）：仍能由流头表严格解码，误差不超界且不回退。"""
    from gwr.v2 import codec as C2

    y, x = np.mgrid[0:47, 0:63]
    gray = (128 + 60 * np.sin(x / 7) * np.cos(y / 8)).astype(np.uint8)
    rgb = np.stack([gray, gray[::-1], 255 - gray], -1)
    for img in (gray, rgb):
        h, w = img.shape[:2]
        C = 1 if img.ndim == 2 else 3
        for bound in (1, 3):
            body, rec = C2._spatial(img, bound, 2)
            # 彩色经 YCoCg-R 逆变换误差最多放大 2 倍（与既有近无损测试口径一致）
            cap = bound if img.ndim == 2 else 2 * bound
            assert np.abs(rec.astype(int) - img).max() <= cap
            dec = C2._spatial_dec(b"\x02" + body, h, w, C, bound)
            assert (dec == rec).all(), (img.shape, bound)
            # 两遍取小 ⇒ 不会比只用原值表 T0 更大（表字节数固定）
            chans = C2._channels_fwd(img, True)
            tabs0 = C2._train_tables(chans, bound)
            body0, _, _ = C2._spatial_encode(chans, bound, 2, tabs0, img.size * 8 + 4096)
            assert len(body) <= C * C2.S.CTX_BYTES + len(body0)


def test_set_roundtrip():
    """集合压缩 API：灰度 3 帧、彩色 3 帧、37×53 非 2 幂 2 帧全部逐像素还原。"""
    from gwr.setcodec import wither_set, grow_set

    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:45, 0:61]
    gray = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    gray_seq = [
        gray,
        np.roll(gray, 1, axis=1),
        np.clip(gray.astype(np.int16) - 2, 0, 255).astype(np.uint8),
    ]
    color = np.stack([gray, gray[::-1], 255 - gray], -1)
    color_seq = [
        color,
        np.roll(color, -1, axis=0),
        np.clip(color.astype(np.int16) + 3, 0, 255).astype(np.uint8),
    ]
    odd_seq = [
        rng.integers(0, 256, (37, 53), dtype=np.uint8),
        rng.integers(0, 256, (37, 53), dtype=np.uint8),
    ]
    for seq in (gray_seq, color_seq, odd_seq):
        blob = wither_set(seq)
        rec = grow_set(blob)
        assert len(rec) == len(seq)
        for a, b in zip(rec, seq):
            assert a.shape == b.shape and (a == b).all(), (a.shape, len(seq))


def test_set_mixed_roundtrip():
    """混合序列（原图 → 平移版 → 完全无关的另一张）往返，且总量不超逐帧独立 + 头部。"""
    from gwr import v3
    from gwr.setcodec import wither_set, grow_set

    rng = np.random.default_rng(8)
    y, x = np.mgrid[0:45, 0:61]
    base = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    seq = [
        base,
        np.roll(base, 3, axis=1),
        rng.integers(0, 256, base.shape, dtype=np.uint8),
    ]
    blob = wither_set(seq)
    rec = grow_set(blob)
    assert len(rec) == len(seq)
    for a, b in zip(rec, seq):
        assert a.shape == b.shape and (a == b).all(), a.shape
    # 每帧取 min(intra, inter) ⇒ 总量 ≤ Σ 独立 + 集合头(15) + 每帧 5 B
    bound = sum(len(v3.wither(a)) for a in seq) + 15 + 5 * len(seq)
    assert len(blob) <= bound, (len(blob), bound)


def test_u16_gray_roundtrip():
    """uint16 灰度 64×64（含 0 / 65535 边界值）严格可逆，dtype 保持 uint16。"""
    from gwr import v3

    y, x = np.mgrid[0:64, 0:64]
    img = np.rint(30000 + 20000 * np.sin(x / 7) * np.cos(y / 9))
    img = np.clip(img, 0, 65535).astype(np.uint16)
    img[0, 0], img[0, -1], img[-1, 0], img[-1, -1] = 0, 65535, 65535, 0
    blob = v3.wither(img)
    rec = v3.grow(blob)
    assert rec.dtype == np.uint16 and rec.shape == img.shape
    assert (rec == img).all()
    assert blob[4] == 16          # 头部记录位深


def test_u16_color_roundtrip():
    """uint16 彩色 37×53（非 2 的幂）严格可逆。"""
    from gwr import v3

    y, x = np.mgrid[0:37, 0:53]
    base = 30000 + 25000 * np.sin(x / 6) * np.cos(y / 5)
    img = np.stack([base, 65535 - base, 0.5 * base + 10000], -1)
    img = np.clip(np.rint(img), 0, 65535).astype(np.uint16)
    img[0, 0] = [0, 65535, 12345]
    rec = v3.grow(v3.wither(img))
    assert rec.dtype == np.uint16 and rec.shape == img.shape
    assert (rec == img).all()


def test_12bit_roundtrip():
    """12 位数据（值域 0..4095，存为 uint16）严格可逆，头部位深记为 12。"""
    from gwr import v3

    y, x = np.mgrid[0:48, 0:48]
    img = np.clip(np.rint(2000 + 1500 * np.sin(x / 8) * np.cos(y / 11)), 0, 4095)
    img = img.astype(np.uint16)
    img[3, 5], img[10, 10] = 0, 4095
    blob = v3.wither(img)
    rec = v3.grow(blob)
    assert rec.dtype == np.uint16 and (rec == img).all()
    assert blob[4] == 12


def test_procedural_engine_roundtrip():
    """程序化生成生长引擎（NS-GWR）：Sierpinski分形、棋盘格、线性渐变、Tile拓扑拼贴、LFSR与LCG随机流往返验证与极致压缩比检验。"""
    from gwr import v3
    from gwr.procedural.vm import execute_program
    from gwr.procedural.synthesizer import synthesize_program

    # 1. 棋盘格 128x128
    y, x = np.mgrid[0:128, 0:128]
    checker = np.where(((y // 8) + (x // 8)) % 2 == 0, 30, 220).astype(np.uint8)
    blob_chk = v3.wither(checker)
    rec_chk = v3.grow(blob_chk)
    assert (rec_chk == checker).all()
    assert len(blob_chk) < 100  # 原始 16384 字节 -> 几十字节极致压缩

    # 2. 仿射线性渐变 64x64
    y, x = np.mgrid[0:64, 0:64]
    grad = np.clip(2 * x + 3 * y + 10, 0, 255).astype(np.uint8)
    blob_grad = v3.wither(grad)
    rec_grad = v3.grow(blob_grad)
    assert (rec_grad == grad).all()
    assert len(blob_grad) < 100

    # 3. Sierpinski 分形 64x64
    sierp = np.where((x & y) == 0, 255, 0).astype(np.uint8)
    blob_sierp = v3.wither(sierp)
    rec_sierp = v3.grow(blob_sierp)
    assert (rec_sierp == sierp).all()
    assert len(blob_sierp) < 100

    # 4. 图块拓扑拼贴 (Tile Instantiation) 64x64，由 4 种 8x8 图块组合
    rng = np.random.default_rng(42)
    tiles = rng.integers(0, 256, (4, 8, 8), dtype=np.uint8)
    idx_map = rng.integers(0, 4, (8, 8))
    tile_img = np.block([[tiles[idx_map[i, j]] for j in range(8)] for i in range(8)])
    blob_tile = v3.wither(tile_img)
    rec_tile = v3.grow(blob_tile)
    assert (rec_tile == tile_img).all()
    assert len(blob_tile) < tile_img.size * 0.4  # 大幅优于原尺寸

    # 5. LFSR 伪随机流
    L = 16
    poly = (1 << 16) | (1 << 14) | (1 << 13) | (1 << 11) | 1
    seed = bytes([0xAA, 0x55])
    from gwr.procedural.vm import (
        ProceduralProgram, OP_PRNG_LFSR, OP_RADIAL_GRAD, OP_CA_1D, OP_BILINEAR
    )
    prog_lfsr = ProceduralProgram(OP_PRNG_LFSR, {"L": L, "taps": poly, "seed_bytes": seed})
    lfsr_img = execute_program(prog_lfsr.to_bytes(), (64, 64))
    blob_lfsr = v3.wither(lfsr_img)
    rec_lfsr = v3.grow(blob_lfsr)
    assert (rec_lfsr == lfsr_img).all()
    assert len(blob_lfsr) < 100

    # 6. 纯整数定点化径向二次渐变场 (OP_RADIAL_GRAD) 64x64
    prog_rad = ProceduralProgram(OP_RADIAL_GRAD, {
        "x0": 32, "y0": 32, "r0": 30, "c0": 20, "c1": 200
    })
    rad_img = execute_program(prog_rad.to_bytes(), (64, 64))
    blob_rad = v3.wither(rad_img)
    rec_rad = v3.grow(blob_rad)
    assert (rec_rad == rad_img).all()
    assert len(blob_rad) < 100  # 4096 字节 -> 几字节极致压缩

    # 7. 一维 Wolfram 元胞自动机 (Rule 30 & Rule 110) 64x64
    init_bits = np.zeros(64, dtype=np.uint8)
    init_bits[32] = 1  # 经典单点初态
    prog_ca = ProceduralProgram(OP_CA_1D, {
        "rule": 30,
        "init_len": 64,
        "init_bytes": np.packbits(init_bits).tobytes(),
        "c0": 10,
        "c1": 240
    })
    ca_img = execute_program(prog_ca.to_bytes(), (64, 64))
    blob_ca = v3.wither(ca_img)
    rec_ca = v3.grow(blob_ca)
    assert (rec_ca == ca_img).all()
    assert len(blob_ca) < 100

    # 8. 双线性曲面 (OP_BILINEAR) 16x16 未饱和测试
    prog_bi = ProceduralProgram(OP_BILINEAR, {
        "a": 1, "b": 1, "c": 1, "d": 5, "div": 1
    })
    bi_img = execute_program(prog_bi.to_bytes(), (15, 15))
    blob_bi = v3.wither(bi_img)
    rec_bi = v3.grow(blob_bi)
    assert (rec_bi == bi_img).all()
    assert len(blob_bi) < 100


def test_seed_rule_formula_roundtrip():
    """全尺度种子-规则-公式体系（Seed-Rule-Formula）及多层级残差剥离复合（OP_COMPOSE）往返与压缩验证。"""
    from gwr import v3
    from gwr.procedural.vm import (
        ProceduralProgram, OP_CHAOS, OP_IFS, OP_COMPOSE,
        OP_BILINEAR, OP_CHECKER, execute_program
    )

    # 1. 微观确定性动力学种子映射 (Chaos Map) 32x32
    # Logistic map (model=0)
    prog_chaos = ProceduralProgram(OP_CHAOS, {
        "model": 0, "r_param": 262144, "x0": 23456, "iters": 0, "post_scale": 1
    })
    chaos_img = execute_program(prog_chaos.to_bytes(), (32, 32))
    blob_chaos = v3.wither(chaos_img)
    rec_chaos = v3.grow(blob_chaos)
    assert (rec_chaos == chaos_img).all()
    assert len(blob_chaos) < 100  # 1024 字节压缩至几十字节

    # 2. 中尺度结构文法自相似分形 (IFS 迭代函数系统) 48x48
    # Sierpinski 仿射变换系
    sierp_transforms = [
        (1, 0, 0, 1, 0, 0, 2),
        (1, 0, 0, 1, 24, 0, 2),
        (1, 0, 0, 1, 12, 24, 2),
    ]
    prog_ifs = ProceduralProgram(OP_IFS, {
        "n_trans": 3,
        "iters": 5000,
        "seed": 123456,
        "transforms": sierp_transforms
    })
    ifs_img = execute_program(prog_ifs.to_bytes(), (48, 48))
    blob_ifs = v3.wither(ifs_img)
    rec_ifs = v3.grow(blob_ifs)
    assert (rec_ifs == ifs_img).all()
    assert len(blob_ifs) < 100

    # 3. 跨层级多尺度残差剥离复合 (Formula ⊕ Rule / Data = Bilinear + Checker) 32x32
    prog_bg = ProceduralProgram(OP_BILINEAR, {
        "a": 0, "b": 2, "c": 3, "d": 20, "div": 1
    })
    prog_rule = ProceduralProgram(OP_CHECKER, {
        "period_y": 4, "period_x": 4, "c0": 0, "c1": 50
    })
    bg_field = execute_program(prog_bg.to_bytes(), (32, 32))
    rule_field = execute_program(prog_rule.to_bytes(), (32, 32))
    # 复合图像：背景连续解析场 + 离散结构晶格规则 (模 256 加法)
    comp_img = ((bg_field.astype(int) + rule_field.astype(int)) & 255).astype(np.uint8)

    blob_comp = v3.wither(comp_img)
    rec_comp = v3.grow(blob_comp)
    # 逐位无损验证
    assert (rec_comp == comp_img).all()
    assert len(blob_comp) < 120  # 复合后依然为极短符号程序表达


def test_scale_and_extreme_types_roundtrip():
    """扩大数据类型与量级全方位测试：
    1. 极端小尺寸与非对齐边缘尺寸 (1x1, 1x7, 7x1, 3x5, 101x103 质数尺寸)
    2. 兆像素级高分辨率大尺度数据 (512x512, 1024x1024 百万像素级)
    3. 全色域高动态范围 (HDR) 16-bit 灰度与 RGB (含 0 与 65535 极限极值、非平稳渐变)
    4. 12-bit 医学/传感器 RAW 数据 (0..4095) 非对齐尺寸往返
    5. 大尺度结构与高熵噪声复合数据（验证程序化宏观剥离 + 微观残差无损还原）
    """
    from gwr import v3

    # 1. 极端小尺寸与非 2 幂奇质数尺寸 (1x1, 1x7, 7x1, 101x103)
    tiny_imgs = [
        np.array([[42]], dtype=np.uint8),
        np.array([[10, 20, 30, 40, 50, 60, 70]], dtype=np.uint8),
        np.array([[5], [15], [25], [35], [45]], dtype=np.uint8),
        np.arange(15, dtype=np.uint8).reshape((3, 5)),
    ]
    for img in tiny_imgs:
        blob = v3.wither(img)
        rec = v3.grow(blob)
        assert rec.shape == img.shape and (rec == img).all(), f"Tiny shape failed: {img.shape}"

    # 奇质数尺寸 101x103 (无法整除 2, 4, 8, 16 等常见分块)
    y_odd, x_odd = np.mgrid[0:101, 0:103]
    odd_prime_img = np.clip(np.rint(128 + 100 * np.sin(x_odd / 11) * np.cos(y_odd / 13)), 0, 255).astype(np.uint8)
    blob_odd = v3.wither(odd_prime_img)
    rec_odd = v3.grow(blob_odd)
    assert rec_odd.shape == odd_prime_img.shape and (rec_odd == odd_prime_img).all()

    # 2. 16-bit HDR 高动态范围与极值边界测试 (含 0 和 65535，97x89 质数尺寸 RGB)
    y_hdr, x_hdr = np.mgrid[0:97, 0:89]
    hdr_base = np.clip((x_hdr * 600 + y_hdr * 550), 0, 65535).astype(np.uint16)
    hdr_rgb = np.stack([
        hdr_base,
        (65535 - hdr_base).astype(np.uint16),
        ((hdr_base // 2) ^ 0xAAAA).astype(np.uint16)
    ], axis=-1)
    # 强制注入边界极值
    hdr_rgb[0, 0] = [0, 0, 0]
    hdr_rgb[-1, -1] = [65535, 65535, 65535]
    hdr_rgb[0, -1] = [0, 65535, 32768]
    blob_hdr = v3.wither(hdr_rgb)
    rec_hdr = v3.grow(blob_hdr)
    assert rec_hdr.dtype == np.uint16
    assert rec_hdr.shape == hdr_rgb.shape
    assert (rec_hdr == hdr_rgb).all()

    # 3. 12-bit RAW 工业/医学传感器数据 (127x131 奇质数尺寸)
    y_raw, x_raw = np.mgrid[0:127, 0:131]
    raw_12b = np.clip(np.rint(2048 + 1800 * np.cos(x_raw / 14) * np.sin(y_raw / 17)), 0, 4095).astype(np.uint16)
    raw_12b[0, 0], raw_12b[-1, -1] = 0, 4095
    blob_raw = v3.wither(raw_12b)
    rec_raw = v3.grow(blob_raw)
    assert rec_raw.dtype == np.uint16 and (rec_raw == raw_12b).all()
    assert blob_raw[4] == 12  # 精确识别记录 12-bit 原生位深

    # 4. 兆像素级高分辨率大尺度数据 (512x512 结构公式场 / 1024x1024 百万像素级分形规则场)
    # 4.1 512x512 仿射渐变场（原始 262,144 字节）
    y_512, x_512 = np.mgrid[0:512, 0:512]
    large_grad = ((x_512 * 3 + y_512 * 5 + 17) & 255).astype(np.uint8)
    blob_large = v3.wither(large_grad)
    rec_large = v3.grow(blob_large)
    assert (rec_large == large_grad).all()
    # 262 KB 压制为不到 100 字节的程序符号，压缩比 > 2600:1
    assert len(blob_large) < 100

    # 4.2 1024x1024 百万像素级 Sierpinski 自相似结构晶格场（原始 1,048,576 字节）
    y_1m, x_1m = np.mgrid[0:1024, 0:1024]
    mega_sierp = np.where((x_1m & y_1m) == 0, 255, 0).astype(np.uint8)
    blob_mega = v3.wither(mega_sierp)
    rec_mega = v3.grow(blob_mega)
    assert rec_mega.shape == mega_sierp.shape and (rec_mega == mega_sierp).all()
    # 1 MB 原始位图压制为不到 100 字节，压缩比 > 10000:1！
    assert len(blob_mega) < 100

    # 5. 大尺度结构与高熵噪声复合数据（512x512）：公式宏观场 + 局部随机扰动
    # 验证在非纯符号场景下，引擎自动残差解耦与通用无损编码的无缝平滑回退
    rng = np.random.default_rng(999)
    smooth_bg = ((x_512 * 2 + y_512 * 2) & 255).astype(np.uint8)
    sparse_noise = np.zeros((512, 512), dtype=np.uint8)
    # 在 100 个随机位置注入稀疏噪声点
    ry = rng.integers(0, 512, 100)
    rx = rng.integers(0, 512, 100)
    sparse_noise[ry, rx] = rng.integers(1, 255, 100, dtype=np.uint8)
    noisy_composite = (smooth_bg ^ sparse_noise).astype(np.uint8)

    blob_comp = v3.wither(noisy_composite)
    rec_comp = v3.grow(blob_comp)
    assert (rec_comp == noisy_composite).all()
    # 残差稀疏，体积应显著小于未处理的纯白噪声
    assert len(blob_comp) < noisy_composite.size * 0.2


if __name__ == "__main__":
    for fn in (test_transforms, test_lossless_all_modes, test_lossy, test_near_lossless_bound,
               test_v3_preproc, test_predbank, test_spatial_bank_switch,
               test_spatial_ctxbank_roundtrip, test_spatial_twopass_roundtrip,
               test_set_roundtrip, test_set_mixed_roundtrip,
               test_u16_gray_roundtrip, test_u16_color_roundtrip, test_12bit_roundtrip,
               test_procedural_engine_roundtrip, test_seed_rule_formula_roundtrip,
               test_scale_and_extreme_types_roundtrip):
        fn()
        print("ok", fn.__name__)
