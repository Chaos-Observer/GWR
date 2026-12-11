r"""定点化程序化微观噪声发生器 (Deterministic Procedural Noise Field)。

在连续因果场（CCF）架构中充当 Layer 1（微观程序化纹理与微观规则发生器 $\mathcal{P}_{\theta_1, \mathbf{s}}(x, y)$）：
1. 确定性定点数体系 (Q16.16)：
   - 基于 `gwr.causal.math_fixed` 的定点数运算、查找表正余弦函数 `fixed_sin`/`fixed_cos`。
   - 杜绝跨平台浮点漂移。
2. 程序化连续噪声生成原语：
   - 连续 Gabor 谱噪声（定点各向异性谐波叠加）：通过调制频率、方向角、空间衰减包络生成自然纹理（如布料、木纹、波浪、岩石微结构）。
   - 定点 Perlin / Gradient 噪声：基于整数哈希梯度格点的连续双三次多项式插值 ($6t^5 - 15t^4 + 10t^3$)。
   - 多倍频分形布朗运动 (fBm)：多尺度自相似纹理叠加。
"""

import struct
from typing import Tuple, Union, Optional
import numpy as np

from ..causal.math_fixed import (
    Q_FRAC, ONE, HALF,
    to_fixed, to_float,
    fixed_mul, fixed_div,
    fixed_sin, fixed_cos,
    PI_FIXED, TWO_PI_FIXED,
)

# 确定性 256 元素置换表 (Permutation Table)，由固定常数混淆产生
_PERM_SEED = 0x9E3779B9
def _build_perm_table():
    perm = list(range(256))
    state = _PERM_SEED
    for i in range(255, 0, -1):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        j = state % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return np.array(perm + perm, dtype=np.int32)

PERM = _build_perm_table()

# 8 个 2D 标准单位梯度方向向量 (Q16.16 定点数)
# 对应 cos/sin 为 0, ±1, ±sqrt(2)/2
SQRT2_INV = 46341  # round(1 / sqrt(2) * 65536)
GRADIENTS_2D_X = np.array([ONE, -ONE, 0, 0, SQRT2_INV, -SQRT2_INV, SQRT2_INV, -SQRT2_INV], dtype=np.int32)
GRADIENTS_2D_Y = np.array([0, 0, ONE, -ONE, SQRT2_INV, SQRT2_INV, -SQRT2_INV, -SQRT2_INV], dtype=np.int32)


class ProceduralNoiseField:
    """连续程序化微观噪声场生成器 (纯定点数/向量化实现)。"""

    @staticmethod
    def eval_gabor_harmonic(
        h: int,
        w: int,
        freq: int,        # Q16.16: 空间基频 (周期数)
        theta: int,       # Q16.16: 主方向角度 (弧度)
        phase: int = 0,   # Q16.16: 相位
        envelope: int = 0,# Q16.16: 高斯/径向衰减强度 (0 为无衰减平稳谐波)
        fixed_point: bool = True
    ) -> np.ndarray:
        r"""评估单分量连续 Gabor / 谐波纹理基元。
        
        形式:
            s(x, y) = cos(2\pi f (x \cos\theta + y \sin\theta) + \phi)
        坐标归一化到 [-1.0, 1.0] (Q16.16: [-ONE, ONE])。
        """
        denom_x = max(w - 1, 1)
        denom_y = max(h - 1, 1)

        # 优化：采用 1D 独立轴向坐标向量配合 numpy 广播机制，消除 4K 分辨率下的超大网格内存与时间开销
        x_1d = np.arange(w, dtype=np.int64)
        y_1d = np.arange(h, dtype=np.int64)
        X = (((2 * x_1d - (w - 1)) << Q_FRAC) // denom_x)[np.newaxis, :]
        Y = (((2 * y_1d - (h - 1)) << Q_FRAC) // denom_y)[:, np.newaxis]

        cos_th = fixed_cos(theta)
        sin_th = fixed_sin(theta)

        # 投影坐标: proj = x * cos(theta) + y * sin(theta) (Q16.16)
        proj = ((X * cos_th + Y * sin_th + HALF) >> Q_FRAC).astype(np.int64)

        # 角度: ang = 2 * pi * freq * proj + phase
        # 注意: freq 为 Q16.16, proj 为 Q16.16
        # freq * proj 缩放后乘以 TWO_PI_FIXED
        f_p = (freq * proj + HALF) >> Q_FRAC
        ang = ((f_p * TWO_PI_FIXED + HALF) >> Q_FRAC) + phase

        # 正弦/余弦求值
        cos_val = fixed_cos(ang)

        if envelope > 0:
            # 衰减: exp(-envelope * (x^2 + y^2))
            # 定点近似: max(0, ONE - envelope * (x^2 + y^2))
            r2 = ((X * X + Y * Y + HALF) >> Q_FRAC).astype(np.int64)
            env_factor = np.clip(ONE - ((r2 * envelope + HALF) >> Q_FRAC), 0, ONE)
            cos_val = ((cos_val * env_factor + HALF) >> Q_FRAC).astype(np.int64)

        if fixed_point:
            return cos_val
        return to_float(cos_val)

    @staticmethod
    def eval_gabor_bank(
        h: int,
        w: int,
        components: list,  # list of tuples: (freq_fixed, theta_fixed, phase_fixed, weight_fixed)
        fixed_point: bool = True
    ) -> np.ndarray:
        """评估多通道/多分量 Gabor 谐波纹理谱之和。"""
        accum = np.zeros((h, w), dtype=np.int64)
        for freq, theta, phase, weight in components:
            comp = ProceduralNoiseField.eval_gabor_harmonic(
                h, w, freq, theta, phase, envelope=0, fixed_point=True
            )
            # 加权求和
            weighted = (comp * weight + HALF) >> Q_FRAC
            accum += weighted

        if fixed_point:
            return accum
        return to_float(accum)

    @staticmethod
    def eval_perlin_2d(
        h: int,
        w: int,
        grid_scale: int = 4,   # 格点密度 (每轴网格数)
        seed: int = 0,         # 确定性种子
        fixed_point: bool = True
    ) -> np.ndarray:
        r"""确定性定点 2D Perlin 梯度噪声。
        
        基于定点多项式缓和曲线 $s(t) = 3t^2 - 2t^3$ (或 $6t^5 - 15t^4 + 10t^3$)，
        并在网格顶点计算梯度点乘，完全避开浮点不一致。
        """
        grid_scale = max(1, grid_scale)
        y_idx, x_idx = np.mgrid[0:h, 0:w]

        # 映射到 [0, grid_scale * ONE]
        denom_x = max(w, 1)
        denom_y = max(h, 1)

        gx_fixed = (x_idx.astype(np.int64) * grid_scale * ONE) // denom_x
        gy_fixed = (y_idx.astype(np.int64) * grid_scale * ONE) // denom_y

        # 格点坐标与局部小数坐标
        x0 = (gx_fixed >> Q_FRAC).astype(np.int32)
        y0 = (gy_fixed >> Q_FRAC).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        # 局部小数 t \in [0, ONE)
        tx = (gx_fixed & (ONE - 1)).astype(np.int64)
        ty = (gy_fixed & (ONE - 1)).astype(np.int64)

        # 缓和曲线: s(t) = t * t * (3*ONE - 2*t) >> 16
        # 先算 3*ONE - 2*t
        poly_x = (3 * ONE) - (2 * tx)
        poly_y = (3 * ONE) - (2 * ty)
        # t * (3 - 2t)
        t_px = (tx * poly_x + HALF) >> Q_FRAC
        t_py = (ty * poly_y + HALF) >> Q_FRAC
        # wx = t * (t * (3 - 2t))
        wx = (tx * t_px + HALF) >> Q_FRAC
        wy = (ty * t_py + HALF) >> Q_FRAC

        # 哈希获取 4 个角点的梯度索引 (0..7)
        # 用种子扰动置换表
        s = seed & 0xFF
        h00 = (PERM[(PERM[(x0 + s) & 0xFF] + y0) & 0xFF]) & 7
        h10 = (PERM[(PERM[(x1 + s) & 0xFF] + y0) & 0xFF]) & 7
        h01 = (PERM[(PERM[(x0 + s) & 0xFF] + y1) & 0xFF]) & 7
        h11 = (PERM[(PERM[(x1 + s) & 0xFF] + y1) & 0xFF]) & 7

        # 计算梯度向量与相对位移点乘
        # 位移向量: (tx, ty), (tx - ONE, ty), (tx, ty - ONE), (tx - ONE, ty - ONE)
        dx0 = tx
        dy0 = ty
        dx1 = tx - ONE
        dy1 = ty - ONE

        dot00 = (GRADIENTS_2D_X[h00] * dx0 + GRADIENTS_2D_Y[h00] * dy0 + HALF) >> Q_FRAC
        dot10 = (GRADIENTS_2D_X[h10] * dx1 + GRADIENTS_2D_Y[h10] * dy0 + HALF) >> Q_FRAC
        dot01 = (GRADIENTS_2D_X[h01] * dx0 + GRADIENTS_2D_Y[h01] * dy1 + HALF) >> Q_FRAC
        dot11 = (GRADIENTS_2D_X[h11] * dx1 + GRADIENTS_2D_Y[h11] * dy1 + HALF) >> Q_FRAC

        # 双线性插值与缓和加权:
        # v0 = dot00 + wx * (dot10 - dot00)
        # v1 = dot01 + wx * (dot11 - dot01)
        # val = v0 + wy * (v1 - v0)
        v0 = dot00 + (((dot10 - dot00) * wx + HALF) >> Q_FRAC)
        v1 = dot01 + (((dot11 - dot01) * wx + HALF) >> Q_FRAC)
        noise = v0 + (((v1 - v0) * wy + HALF) >> Q_FRAC)

        if fixed_point:
            return noise
        return to_float(noise)

    @staticmethod
    def eval_fbm(
        h: int,
        w: int,
        octaves: int = 3,
        base_grid: int = 4,
        persistence: int = 32768,  # Q16.16: 0.5 (振幅衰减)
        seed: int = 42,
        fixed_point: bool = True
    ) -> np.ndarray:
        """多倍频分形布朗运动 (Fractal Brownian Motion, fBm)。"""
        accum = np.zeros((h, w), dtype=np.int64)
        amp = ONE
        scale = base_grid

        for i in range(octaves):
            octave_noise = ProceduralNoiseField.eval_perlin_2d(
                h, w, grid_scale=scale, seed=(seed + i * 17) & 0xFFFF, fixed_point=True
            )
            weighted = (octave_noise * amp + HALF) >> Q_FRAC
            accum += weighted
            amp = (amp * persistence + HALF) >> Q_FRAC
            scale *= 2

        if fixed_point:
            return accum
        return to_float(accum)
