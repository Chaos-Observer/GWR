r"""轻量级正弦隐式坐标场流形 (Fast SIREN Coordinate Field Manifold)。

SIREN (Sinusoidal Representation Networks) 将图像视为连续 2D 坐标场流形：
I(x, y) = W_out \cdot \sin(W_1 [x, y]^T + b_1)
在传统神经隐式场中，多层 MLP 训练极慢（需数千次梯度反向传播迭代）。
本模块实现 Fast SIREN 流形架构：
1. 确定性固定正弦多尺度流形基底 (Harmonic Coordinate Basis) 或紧凑 1~2 层解析结构。
2. 线性化投影闭式求解（Closed-Form Least-Squares / Fast Ridge Regression）：
   - 无需漫长梯度反向传播，对特征矩阵 H 直接解正规方程或截断 SVD / CG。
   - 降采样特征抽取：在 4K 降采样网格上以毫秒级求出解析权重。
3. 纯定点 Q16.16 推理兼容：
   - 隐式场评估利用 `gwr.causal.math_fixed` 的定点数乘加与 LUT sin，实现完全确定性的连续渲染。
4. 连续多尺度超分辨率采样（Continuous Super-Resolution）：
   - 支持从低维宏观隐式场在任意 (h, w) 分辨率连续采样生成图像。
"""

from typing import Tuple, Optional, Union
import numpy as np

from gwr.causal.math_fixed import (
    Q_FRAC, ONE, HALF,
    to_fixed, to_float,
    fixed_sin, fixed_cos,
    BasisEvaluator2D,
)


class FastSirenManifold:
    r"""轻量级正弦隐式坐标场流形。
    
    数学模型：
    坐标向量 p = [x, y]^T \in [-1, 1]^2
    基底特征 \phi_k(p) = \sin(\omega_k \cdot (k_{x,k} x + k_{y,k} y) + \phi_k)
    流形值 f(p) = \sum_{k=1}^M w_k \phi_k(p) + w_0
    
    参数结构：
    - frequencies: (M, 2) 空间频率矩阵
    - phases: (M,) 初始相位
    - weights: (M + 1,) 或 (c, M + 1) 线性组合权重（含偏置 w_0）
    """

    def __init__(
        self,
        num_frequencies: int = 64,
        omega_0: float = 30.0,
        max_freq: float = 16.0,
        random_seed: int = 42,
        coeff_fixed_bits: int = 16
    ):
        r"""初始化正弦隐式流形基底配置。
        
        参数:
            num_frequencies: 隐式场正弦基底特征数 (如 32, 64, 128)
            omega_0: SIREN 基础频率调制因子
            max_freq: 最高空间几何频率
            random_seed: 确定性随机数种子，保证编解码两端完全一致生成隐式流形基底
            coeff_fixed_bits: 权重定点量化位数 (默认 16 位即 Q16.16)
        """
        self.num_frequencies = num_frequencies
        self.omega_0 = omega_0
        self.max_freq = max_freq
        self.random_seed = random_seed
        self.coeff_fixed_bits = coeff_fixed_bits
        self.coeff_scale = 1 << coeff_fixed_bits

        # 确定性生成流形基底的频率与相位分布
        self.frequencies, self.phases = self._build_basis_config(
            num_frequencies, max_freq, random_seed
        )

    @staticmethod
    def _build_basis_config(
        num_frequencies: int,
        max_freq: float,
        seed: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""确定性生成对数/高斯多尺度各向同性空间频率。"""
        rng = np.random.RandomState(seed)
        
        # 混合低频、中频与结构化高频基底
        # 1. 低频基础几何网格基底 (约 1/4)
        n_low = max(4, num_frequencies // 4)
        low_kx = np.linspace(-4.0, 4.0, int(np.ceil(np.sqrt(n_low))))
        low_ky = np.linspace(-4.0, 4.0, int(np.ceil(np.sqrt(n_low))))
        low_grid = np.array(np.meshgrid(low_kx, low_ky)).reshape(2, -1).T[:n_low]
        low_phases = np.zeros(len(low_grid), dtype=np.float64)

        # 2. 中高频各向同性分布 (其余特征)
        n_rem = num_frequencies - len(low_grid)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n_rem)
        radii = np.exp(rng.uniform(np.log(1.0), np.log(max_freq), size=n_rem))
        rem_freq = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        rem_phases = rng.uniform(-np.pi, np.pi, size=n_rem)

        freqs = np.vstack([low_grid, rem_freq])
        phases = np.concatenate([low_phases, rem_phases])
        return freqs.astype(np.float64), phases.astype(np.float64)

    def _eval_basis_matrix(
        self,
        h: int,
        w: int,
        fixed_point: bool = False
    ) -> np.ndarray:
        r"""生成 (M + 1, h, w) 的隐式场基矩阵。第 0 维第 0 项为常数偏置 1.0。"""
        denom_x = max(w - 1, 1)
        denom_y = max(h - 1, 1)
        y_idx, x_idx = np.mgrid[0:h, 0:w]

        # 归一化坐标 [-1.0, 1.0]
        X = (2.0 * x_idx - (w - 1)) / denom_x
        Y = (2.0 * y_idx - (h - 1)) / denom_y

        M = self.num_frequencies
        if not fixed_point:
            # 浮点高效基矩阵生成
            bases = np.empty((M + 1, h, w), dtype=np.float64)
            bases[0] = 1.0  # 偏置项
            # 向量化批量正弦投影: theta = (kx * X + ky * Y) * pi + phi
            for k in range(M):
                kx, ky = self.frequencies[k]
                theta = (kx * X + ky * Y) * (np.pi / 2.0) + self.phases[k]
                bases[k + 1] = np.sin(theta)
            return bases
        else:
            # 确定性 Q16.16 定点基矩阵生成
            X_fixed = (((2 * x_idx - (w - 1)) << Q_FRAC) // denom_x).astype(np.int64)
            Y_fixed = (((2 * y_idx - (h - 1)) << Q_FRAC) // denom_y).astype(np.int64)

            bases = np.empty((M + 1, h, w), dtype=np.int64)
            bases[0] = ONE  # 1.0 in Q16.16

            half_pi_fixed = to_fixed(np.pi / 2.0)
            for k in range(M):
                kx_fix = to_fixed(self.frequencies[k, 0])
                ky_fix = to_fixed(self.frequencies[k, 1])
                phi_fix = to_fixed(self.phases[k])
                
                # (kx * X + ky * Y) >> 16
                proj = ((kx_fix * X_fixed + ky_fix * Y_fixed) >> Q_FRAC)
                # theta = (proj * half_pi_fixed >> 16) + phi_fix
                theta = ((proj * half_pi_fixed) >> Q_FRAC) + phi_fix
                bases[k + 1] = fixed_sin(theta)
            return bases

    def fit_from_image(
        self,
        image: np.ndarray,
        subsample_stride: Optional[int] = None,
        ridge_lambda: float = 1e-4
    ) -> np.ndarray:
        r"""在降采样网格上闭式拟合 SIREN 隐式坐标场权重。
        
        参数:
            image: (h, w) 或 (h, w, c) 图像
            subsample_stride: 降采样步长。4K 下自适应步长确保在几十毫秒内解出权重
            ridge_lambda: 岭回归正则化系数，保证数值稳定性
        返回:
            weights: 定点整数格式的权重矩阵，shape (M+1,) 或 (c, M+1)
        """
        is_multi_channel = (image.ndim == 3)
        h, w = image.shape[:2]

        if subsample_stride is None:
            max_dim = max(h, w)
            subsample_stride = max(1, max_dim // 64)

        sub_h = (h + subsample_stride - 1) // subsample_stride
        sub_w = (w + subsample_stride - 1) // subsample_stride
        sub_img = image[::subsample_stride, ::subsample_stride]

        # 计算子采样网格上的连续基矩阵 A: (N, M + 1)
        B_sub = self._eval_basis_matrix(sub_h, sub_w, fixed_point=False)
        N_pts = sub_h * sub_w
        A = B_sub.reshape(self.num_frequencies + 1, N_pts).T  # (N_pts, M + 1)

        # 闭式求解正规方程 (A^T A + \lambda I) W = A^T b
        # A 的列数通常为 65~129，(M+1, M+1) 矩阵求逆仅耗时 < 1ms
        AtA = A.T @ A
        if ridge_lambda > 0.0:
            AtA += np.eye(AtA.shape[0]) * (ridge_lambda * N_pts)

        if not is_multi_channel:
            b = sub_img.reshape(-1).astype(np.float64)
            Atb = A.T @ b
            w_float = np.linalg.solve(AtA, Atb)
            return np.round(w_float * self.coeff_scale).astype(np.int64)
        else:
            C = image.shape[2]
            b = sub_img.reshape(N_pts, C).astype(np.float64)
            Atb = A.T @ b  # (M + 1, C)
            w_float = np.linalg.solve(AtA, Atb)  # (M + 1, C)
            return np.round(w_float.T * self.coeff_scale).astype(np.int64)

    def evaluate(
        self,
        weights: np.ndarray,
        target_h: int,
        target_w: int,
        fixed_point: bool = True
    ) -> np.ndarray:
        r"""在任意连续目标分辨率 (target_h, target_w) 上评估/重构隐式场。
        
        参数:
            weights: 定点整数或浮点权重
            target_h, target_w: 目标分辨率
            fixed_point: 是否以 Q16.16 定点整数计算保证跨硬件 bit-exact 一致性
        返回:
            重建图像 (target_h, target_w) 或 (target_h, target_w, c)
        """
        is_multi_channel = (weights.ndim == 2)
        
        if fixed_point:
            B = self._eval_basis_matrix(target_h, target_w, fixed_point=True)
            shift = Q_FRAC + self.coeff_fixed_bits
            half_val = 1 << (shift - 1)
            K = self.num_frequencies + 1

            if not is_multi_channel:
                acc = np.zeros((target_h, target_w), dtype=np.int64)
                for k in range(K):
                    acc += B[k] * int(weights[k])
                return (acc + half_val) >> shift
            else:
                C, K = weights.shape
                out = np.empty((target_h, target_w, C), dtype=np.int64)
                for ch in range(C):
                    acc = np.zeros((target_h, target_w), dtype=np.int64)
                    for k in range(K):
                        acc += B[k] * int(weights[ch, k])
                    out[..., ch] = (acc + half_val) >> shift
                return out
        else:
            w_f = weights.astype(np.float64) / self.coeff_scale
            B_f = self._eval_basis_matrix(target_h, target_w, fixed_point=False)
            if not is_multi_channel:
                return np.tensordot(w_f, B_f, axes=(0, 0))
            else:
                out = np.tensordot(w_f, B_f, axes=(1, 0))
                return np.transpose(out, (1, 2, 0))
