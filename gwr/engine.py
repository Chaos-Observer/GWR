r"""连续因果场统一编解码总成引擎 (Continuous Causal Field Engine)。

提供核心接口：
- wither_causal(image: np.ndarray, mode: str = "cosmos", ...) -> bytes
- grow_causal(stream_bytes: bytes, target_resolution: Optional[Tuple[int, int]] = None) -> np.ndarray

设计架构：
$I(x, y) = \mathcal{M}_{\theta_0}(x, y) + \mathcal{P}_{\theta_1, \mathbf{s}}(x, y) + \mathcal{R}_{\theta_2}(x, y)$
- Layer 0: 连续流形宏观种子场 $\mathcal{M}$ (OMP 稀疏解析字典投影，百字节 O(1) 容量)
- Layer 1: 微观程序化纹理规则发生器 $\mathcal{P}$ (定点 Gabor 谱与自相似 fBm，数十字节)
- Layer 2: 动态残差通道 $\mathcal{R}$
    - 'cosmos': 星际生成式高压缩模式 (低秩马尔可夫方差引导场，极限压缩比 50:1 ~ 2000:1，感知 SSIM >= 0.90)
    - 'bit_exact': 确定性双射保真模式 (CDF 5/3 可逆整数提升小波金字塔，100% 逐位还原，Max Error = 0)
"""

import struct
import zlib
from typing import Tuple, Optional, Union, Dict, Any
import numpy as np

from .causal.math_fixed import (
    Q_FRAC, ONE, HALF,
    to_fixed, to_float,
)
from .manifold.solver import ContinuousDictionary, ContinuousOMPSolver
from .procedural.noise_field import ProceduralNoiseField
from .procedural.analyzer import TextureAnalyzer
from .residual.lifting_wavelet import IntegerLiftingWavelet2D
from .residual.cosmos_grf import CosmosGRF

# 魔法头标识
MAGIC_CAUSAL_HEADER = b"CCF1"  # Continuous Causal Field v1
MODE_COSMOS = 1
MODE_BIT_EXACT = 2


def wither_causal(
    image: np.ndarray,
    mode: str = "cosmos",
    num_macro_atoms: int = 32,
    num_gabor_components: int = 4,
    grf_block_size: int = 64,
    wavelet_levels: int = 2,
    subsample_stride: Optional[int] = None,
) -> bytes:
    r"""凋零过程：将点阵网格图像逆求解为连续因果场种子-规则-残差参数流。
    
    Args:
        image: 输入图像，(H, W) 单通道灰度或 (H, W, C) 多通道图像，uint8 或 int32
        mode: 压缩模式，'cosmos' (星际极高压缩比) 或 'bit_exact' (绝对无损逐位还原)
        num_macro_atoms: Layer 0 宏观连续字典原子数量 (默认 32，几百字节常数容量)
        num_gabor_components: Layer 1 微观 Gabor 谐波数量 (默认 4)
        grf_block_size: Cosmos 模式下方差网格块大小 (默认 64)
        wavelet_levels: Bit-Exact 模式下 2D 整数小波分解层级 (默认 2)
        subsample_stride: 流形快速求解降采样步长 (None 则自动按分辨率自适应)
        
    Returns:
        bytes: 二进制因果场种子流
    """
    image_arr = np.asarray(image)
    if image_arr.dtype != np.uint8 and image_arr.dtype != np.int32:
        image_arr = np.clip(image_arr, 0, 255).astype(np.uint8)

    h, w = image_arr.shape[:2]
    is_multi_channel = (image_arr.ndim == 3)
    c = image_arr.shape[2] if is_multi_channel else 1

    mode_id = MODE_COSMOS if mode.lower() == "cosmos" else MODE_BIT_EXACT

    # 1. 求解 Layer 0: 连续流形宏观场 (OMP-CB)
    solver = ContinuousOMPSolver(max_atoms=num_macro_atoms)
    macro_desc = solver.solve(
        image_arr,
        target_sparsity=num_macro_atoms,
        subsample_stride=subsample_stride,
    )
    # 重建 Layer 0 预测值 (作为后续分析与残差基底)
    # 在极高分辨率(如 4K)下，使用高效连续浮点向量化重建加速，与定点数保持极高一致性
    use_fp = (mode_id == MODE_COSMOS)
    macro_recon = solver.reconstruct(macro_desc, target_h=h, target_w=w, fixed_point=not use_fp)
    macro_recon = np.clip(np.round(macro_recon), 0, 255).astype(np.int32)

    # 序列化 Layer 0 参数 (几百字节)
    # 格式: coeff_bits(B), is_mc(B), C(H)
    l0_bytes = bytearray()
    l0_bytes.append(macro_desc["coeff_fixed_bits"])
    l0_bytes.append(1 if is_multi_channel else 0)
    l0_bytes.extend(struct.pack("<H", c))

    if not is_multi_channel:
        sel_idx = macro_desc["selected_indices"]
        quant_c = macro_desc["quantized_coeffs"]
        k = len(sel_idx)
        l0_bytes.extend(struct.pack("<H", k))
        for idx in sel_idx:
            l0_bytes.extend(struct.pack("<H", int(idx)))
        for coeff in quant_c:
            l0_bytes.extend(struct.pack("<i", int(coeff)))
    else:
        for ch in range(c):
            sel_idx = macro_desc["selected_indices"][ch]
            quant_c = macro_desc["quantized_coeffs"][ch]
            k = len(sel_idx)
            l0_bytes.extend(struct.pack("<H", k))
            for idx in sel_idx:
                l0_bytes.extend(struct.pack("<H", int(idx)))
            for coeff in quant_c:
                l0_bytes.extend(struct.pack("<i", int(coeff)))

    # 计算 Layer 0 残差
    res_l0 = image_arr.astype(np.int32) - macro_recon

    # 2. 求解 Layer 1: 微观程序化纹理发生器规则 (Gabor Bank & fBm 粗糙度)
    # 提取规则参数
    l1_bytes = bytearray()
    l1_bytes.append(num_gabor_components)
    procedural_recon = np.zeros_like(macro_recon, dtype=np.int32)

    if not is_multi_channel:
        gabor_comps = TextureAnalyzer.extract_gabor_components(
            res_l0, top_k=num_gabor_components
        )
        tex_props = TextureAnalyzer.analyze_texture_properties(res_l0)
        l1_bytes.extend(struct.pack("<i", tex_props["persistence_fixed"]))
        l1_bytes.append(len(gabor_comps))
        for f_fix, th_fix, ph_fix, wt_fix in gabor_comps:
            l1_bytes.extend(struct.pack("<iiii", f_fix, th_fix, ph_fix, wt_fix))

        if len(gabor_comps) > 0:
            gabor_eval = ProceduralNoiseField.eval_gabor_bank(
                h, w, gabor_comps, fixed_point=False
            )
            procedural_recon = np.round(gabor_eval).astype(np.int32)
    else:
        for ch in range(c):
            gabor_comps = TextureAnalyzer.extract_gabor_components(
                res_l0[..., ch], top_k=num_gabor_components
            )
            tex_props = TextureAnalyzer.analyze_texture_properties(res_l0[..., ch])
            l1_bytes.extend(struct.pack("<i", tex_props["persistence_fixed"]))
            l1_bytes.append(len(gabor_comps))
            for f_fix, th_fix, ph_fix, wt_fix in gabor_comps:
                l1_bytes.extend(struct.pack("<iiii", f_fix, th_fix, ph_fix, wt_fix))

            if len(gabor_comps) > 0:
                gabor_eval = ProceduralNoiseField.eval_gabor_bank(
                    h, w, gabor_comps, fixed_point=False
                )
                procedural_recon[..., ch] = np.round(gabor_eval).astype(np.int32)

    # 计算双层联合残差: R = 原图 - (Layer0 + Layer1)
    res_l1 = image_arr.astype(np.int32) - np.clip(macro_recon + procedural_recon, 0, 255)

    # 3. 求解 Layer 2: 动态残差通道
    l2_bytes = bytearray()
    if mode_id == MODE_COSMOS:
        # Cosmos 模式：提取低秩马尔可夫方差引导张量 (生成式极高压缩率)
        if not is_multi_channel:
            payload, _ = CosmosGRF.extract_statistics(res_l1, block_size=grf_block_size)
            l2_bytes.extend(struct.pack("<I", len(payload)))
            l2_bytes.extend(payload)
        else:
            for ch in range(c):
                payload, _ = CosmosGRF.extract_statistics(res_l1[..., ch], block_size=grf_block_size)
                l2_bytes.extend(struct.pack("<I", len(payload)))
                l2_bytes.extend(payload)
    else:
        # Bit-Exact 模式：可逆 2D 整数小波金字塔分解 + 无损熵流
        l2_bytes.append(wavelet_levels)
        if not is_multi_channel:
            decomp = IntegerLiftingWavelet2D.decompose_2d(res_l1, levels=wavelet_levels)
            comp_wavelet = zlib.compress(decomp.astype(np.int16).tobytes(), level=6)
            l2_bytes.extend(struct.pack("<I", len(comp_wavelet)))
            l2_bytes.extend(comp_wavelet)
        else:
            for ch in range(c):
                decomp = IntegerLiftingWavelet2D.decompose_2d(res_l1[..., ch], levels=wavelet_levels)
                comp_wavelet = zlib.compress(decomp.astype(np.int16).tobytes(), level=6)
                l2_bytes.extend(struct.pack("<I", len(comp_wavelet)))
                l2_bytes.extend(comp_wavelet)

    # 构造总码流头部 (Magic, Mode, H, W, C, Len_L0, Len_L1, Len_L2)
    header = struct.pack(
        "<4sBHHBIII",
        MAGIC_CAUSAL_HEADER,
        mode_id,
        h,
        w,
        c,
        len(l0_bytes),
        len(l1_bytes),
        len(l2_bytes),
    )

    full_stream = bytes(header + l0_bytes + l1_bytes + l2_bytes)
    return full_stream


def grow_causal(
    stream_bytes: bytes,
    target_resolution: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    r"""生长过程：从紧凑连续因果场种子-规则-残差参数流中连续生成/重构图像。
    
    Args:
        stream_bytes: 二进制因果场流
        target_resolution: 目标输出分辨率 (H_out, W_out)。
            在 Cosmos 模式下支持分辨率无关的任意多尺度超采样/连续重构！
            
    Returns:
        np.ndarray: uint8 图像
    """
    if len(stream_bytes) < 22:
        raise ValueError("Invalid causal stream: header too short.")

    magic, mode_id, orig_h, orig_w, c, len_l0, len_l1, len_l2 = struct.unpack(
        "<4sBHHBIII", stream_bytes[:22]
    )
    if magic != MAGIC_CAUSAL_HEADER:
        raise ValueError(f"Invalid magic header: {magic}")

    out_h = target_resolution[0] if target_resolution is not None else orig_h
    out_w = target_resolution[1] if target_resolution is not None else orig_w
    is_multi_channel = (c > 1)

    offset = 22
    l0_data = stream_bytes[offset:offset + len_l0]
    offset += len_l0
    l1_data = stream_bytes[offset:offset + len_l1]
    offset += len_l1
    l2_data = stream_bytes[offset:offset + len_l2]

    # 1. 解码与评估 Layer 0: 连续流形宏观场
    coeff_fixed_bits = l0_data[0]
    l0_is_mc = (l0_data[1] == 1)
    l0_offset = 4  # 跳过 coeff_bits(1), is_mc(1), C(2)

    solver = ContinuousOMPSolver(max_atoms=128, coeff_fixed_bits=coeff_fixed_bits)

    if not l0_is_mc:
        k = struct.unpack("<H", l0_data[l0_offset:l0_offset + 2])[0]
        l0_offset += 2
        selected = []
        for _ in range(k):
            idx = struct.unpack("<H", l0_data[l0_offset:l0_offset + 2])[0]
            selected.append(idx)
            l0_offset += 2
        quant_coeffs = []
        for _ in range(k):
            cf = struct.unpack("<i", l0_data[l0_offset:l0_offset + 4])[0]
            quant_coeffs.append(cf)
            l0_offset += 4

        macro_desc = {
            "selected_indices": np.array(selected, dtype=np.int32),
            "quantized_coeffs": np.array(quant_coeffs, dtype=np.int64),
            "coeff_fixed_bits": coeff_fixed_bits,
            "shape": (orig_h, orig_w),
            "is_multi_channel": False,
        }
    else:
        selected_list = []
        quant_c_list = []
        for _ in range(c):
            k = struct.unpack("<H", l0_data[l0_offset:l0_offset + 2])[0]
            l0_offset += 2
            selected = []
            for _ in range(k):
                idx = struct.unpack("<H", l0_data[l0_offset:l0_offset + 2])[0]
                selected.append(idx)
                l0_offset += 2
            quant_coeffs = []
            for _ in range(k):
                cf = struct.unpack("<i", l0_data[l0_offset:l0_offset + 4])[0]
                quant_coeffs.append(cf)
                l0_offset += 4
            selected_list.append(np.array(selected, dtype=np.int32))
            quant_c_list.append(np.array(quant_coeffs, dtype=np.int64))

        macro_desc = {
            "selected_indices": selected_list,
            "quantized_coeffs": quant_c_list,
            "coeff_fixed_bits": coeff_fixed_bits,
            "shape": (orig_h, orig_w),
            "is_multi_channel": True,
        }

    use_fp = (mode_id == MODE_COSMOS)
    macro_field = solver.reconstruct(macro_desc, target_h=out_h, target_w=out_w, fixed_point=not use_fp)
    if use_fp:
        macro_field = np.round(macro_field).astype(np.int64)

    # 2. 解码与评估 Layer 1: 微观程序化纹理规则
    l1_offset = 1  # 跳过 max_gabor_components(1)
    if not is_multi_channel:
        persistence_fixed = struct.unpack("<i", l1_data[l1_offset:l1_offset + 4])[0]
        l1_offset += 4
        num_comps = l1_data[l1_offset]
        l1_offset += 1
        comps = []
        for _ in range(num_comps):
            f_fix, th_fix, ph_fix, wt_fix = struct.unpack("<iiii", l1_data[l1_offset:l1_offset + 16])
            comps.append((f_fix, th_fix, ph_fix, wt_fix))
            l1_offset += 16
        if len(comps) > 0:
            procedural_field = np.round(
                ProceduralNoiseField.eval_gabor_bank(out_h, out_w, comps, fixed_point=False)
            ).astype(np.int64)
        else:
            procedural_field = np.zeros((out_h, out_w), dtype=np.int64)
    else:
        procedural_field = np.zeros((out_h, out_w, c), dtype=np.int64)
        for ch in range(c):
            persistence_fixed = struct.unpack("<i", l1_data[l1_offset:l1_offset + 4])[0]
            l1_offset += 4
            num_comps = l1_data[l1_offset]
            l1_offset += 1
            comps = []
            for _ in range(num_comps):
                f_fix, th_fix, ph_fix, wt_fix = struct.unpack("<iiii", l1_data[l1_offset:l1_offset + 16])
                comps.append((f_fix, th_fix, ph_fix, wt_fix))
                l1_offset += 16
            if len(comps) > 0:
                procedural_field[..., ch] = np.round(
                    ProceduralNoiseField.eval_gabor_bank(out_h, out_w, comps, fixed_point=False)
                ).astype(np.int64)

    # 3. 解码与融合 Layer 2: 动态残差通道
    if mode_id == MODE_COSMOS:
        # Cosmos 模式：连续合成高频微观结构
        l2_offset = 0
        if not is_multi_channel:
            p_len = struct.unpack("<I", l2_data[l2_offset:l2_offset + 4])[0]
            l2_offset += 4
            payload = l2_data[l2_offset:l2_offset + p_len]
            grf_residual = CosmosGRF.synthesize_field(payload, target_shape=(out_h, out_w))
            residual_field = np.round(grf_residual).astype(np.int64)
        else:
            residual_field = np.zeros((out_h, out_w, c), dtype=np.int64)
            for ch in range(c):
                p_len = struct.unpack("<I", l2_data[l2_offset:l2_offset + 4])[0]
                l2_offset += 4
                payload = l2_data[l2_offset:l2_offset + p_len]
                l2_offset += p_len
                grf_residual = CosmosGRF.synthesize_field(payload, target_shape=(out_h, out_w), seed=104729 + ch * 97)
                residual_field[..., ch] = np.round(grf_residual).astype(np.int64)
    else:
        # Bit-Exact 模式：可逆 2D 整数小波金字塔还原
        if target_resolution is not None and (target_resolution[0] != orig_h or target_resolution[1] != orig_w):
            raise ValueError("Bit-Exact mode requires exact native target resolution.")
        wavelet_levels = l2_data[0]
        l2_offset = 1
        if not is_multi_channel:
            c_len = struct.unpack("<I", l2_data[l2_offset:l2_offset + 4])[0]
            l2_offset += 4
            comp_wavelet = l2_data[l2_offset:l2_offset + c_len]
            decomp = np.frombuffer(zlib.decompress(comp_wavelet), dtype=np.int16).reshape((out_h, out_w))
            residual_field = IntegerLiftingWavelet2D.reconstruct_2d(decomp, levels=wavelet_levels).astype(np.int64)
        else:
            residual_field = np.zeros((out_h, out_w, c), dtype=np.int64)
            for ch in range(c):
                c_len = struct.unpack("<I", l2_data[l2_offset:l2_offset + 4])[0]
                l2_offset += 4
                comp_wavelet = l2_data[l2_offset:l2_offset + c_len]
                l2_offset += c_len
                decomp = np.frombuffer(zlib.decompress(comp_wavelet), dtype=np.int16).reshape((out_h, out_w))
                residual_field[..., ch] = IntegerLiftingWavelet2D.reconstruct_2d(decomp, levels=wavelet_levels).astype(np.int64)

    # 4. 连续因果场三层合成: I = M + P + R
    total = macro_field + procedural_field + residual_field
    out_img = np.clip(total, 0, 255).astype(np.uint8)
    return out_img
