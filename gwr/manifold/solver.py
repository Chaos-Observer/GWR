r"""连续字典投影求解器 (Continuous Dictionary Projection Solver / OMP-CB)。

OMP-CB: Orthogonal Matching Pursuit on Continuous Basis
将全分辨率图像投影分解到极少量（如 16 ~ 512 个）连续解析流形基底下：
1. 连续过完备字典库构建 (Continuous Overcomplete Dictionary)：
   - 多项式低阶宏观曲面基底（常量偏置、线性坡度、二次鞍面/抛物面）。
   - 各向异性谐波基底（水平条纹、垂直纹理、斜向纹理、径向同心环波）。
   - 连续高斯/样条局域原子（局域光斑、边缘阶跃过渡）。
2. 高速降采样相关度探测与正交投影 (Fast Subsampled Matching Pursuit)：
   - 在 4K 图像输入下，计算降采样内积字典探测主导流形基（耗时数毫秒）。
   - 借助修正 Gram-Schmidt 或正规方程正交化更新残差。
3. O(1) 宏观描述子与定点量化输出：
   - 输出连续参数（所选基底索引、连续频率/空间中心、量化定点权重）。
   - 支持定点数解码端严格精确重构。
"""

from typing import Tuple, List, Dict, Any, Optional, Union
import numpy as np

from gwr.causal.math_fixed import (
    Q_FRAC, ONE, HALF, PI_FIXED,
    to_fixed, to_float,
    fixed_sin, fixed_cos,
    BasisEvaluator2D,
)


class ContinuousDictionary:
    r"""连续过完备解析流形字典 (Continuous Overcomplete Manifold Dictionary)。
    
    包含：
    1. 多项式宏观基 (阶数 0..2，共 6 项)
    2. 多尺度离散余弦/正弦谐波基 (多尺度方向频率)
    3. 局部高斯光斑/径向基 (RBF)
    """

    def __init__(self, num_atoms: int = 256, max_freq: float = 8.0, seed: int = 42):
        self.num_atoms = num_atoms
        self.max_freq = max_freq
        self.seed = seed
        self.atoms_meta: List[Dict[str, Any]] = []
        self._build_dictionary_meta()

    def _build_dictionary_meta(self):
        r"""生成字典中各原子的解析元信息 (type, parameters)。"""
        self.atoms_meta = []
        rng = np.random.RandomState(self.seed)

        # 1. 基础多项式宏观原子 (6 个)
        poly_names = ["const", "x", "y", "x2", "xy", "y2"]
        for p in poly_names:
            self.atoms_meta.append({"type": "poly", "term": p})

        # 2. 结构化谐波原子 (水平、垂直、双对角、以及各向同性频率)
        # 例如频率 (kx, ky) \in {0, 1, 2, 3, 4, 6, 8} 的正交网格
        freq_list = []
        for fx in [0, 1, 2, 4, 8]:
            for fy in [0, 1, 2, 4, 8]:
                if fx == 0 and fy == 0:
                    continue
                freq_list.append((float(fx), float(fy)))

        for fx, fy in freq_list:
            if len(self.atoms_meta) >= self.num_atoms:
                break
            self.atoms_meta.append({"type": "harmonic_cos", "kx": fx, "ky": fy, "phase": 0.0})
            if len(self.atoms_meta) < self.num_atoms:
                self.atoms_meta.append({"type": "harmonic_sin", "kx": fx, "ky": fy, "phase": 0.0})

        # 3. 填充多尺度随机方向波与局部 RBF 原子直至 num_atoms
        while len(self.atoms_meta) < self.num_atoms:
            choice = rng.rand()
            if choice < 0.6:
                # 随机各向同性波
                angle = rng.uniform(0, np.pi)
                r = rng.uniform(0.5, self.max_freq)
                kx = r * np.cos(angle)
                ky = r * np.sin(angle)
                phase = rng.uniform(-np.pi, np.pi)
                self.atoms_meta.append({"type": "harmonic_cos", "kx": float(kx), "ky": float(ky), "phase": float(phase)})
            else:
                # 局部高斯径向基原子 exp(-((x-x0)^2 + (y-y0)^2) / (2 sigma^2))
                x0 = rng.uniform(-0.8, 0.8)
                y0 = rng.uniform(-0.8, 0.8)
                sigma = rng.uniform(0.1, 0.5)
                self.atoms_meta.append({"type": "rbf", "x0": float(x0), "y0": float(y0), "sigma": float(sigma)})

    def evaluate_atom(
        self,
        atom_idx: int,
        h: int,
        w: int,
        fixed_point: bool = False,
        grid_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> np.ndarray:
        r"""评估单个原子在 (h, w) 网格上的连续响应。"""
        meta = self.atoms_meta[atom_idx]
        denom_x = max(w - 1, 1)
        denom_y = max(h - 1, 1)

        if grid_cache is None:
            if fixed_point:
                X = (((2 * np.arange(w, dtype=np.int64) - (w - 1)) << Q_FRAC) // denom_x)
                Y = (((2 * np.arange(h, dtype=np.int64) - (h - 1)) << Q_FRAC) // denom_y)
                grid_cache = (X, Y)
            else:
                X_f = (2.0 * np.arange(w, dtype=np.float32) - (w - 1)) / denom_x
                Y_f = (2.0 * np.arange(h, dtype=np.float32) - (h - 1)) / denom_y
                grid_cache = (X_f, Y_f)

        if not fixed_point:
            X_f, Y_f = grid_cache
            atype = meta["type"]
            if atype == "poly":
                term = meta["term"]
                if term == "const":
                    return np.ones((h, w), dtype=np.float32)
                elif term == "x":
                    return np.broadcast_to(X_f[np.newaxis, :], (h, w)).copy()
                elif term == "y":
                    return np.broadcast_to(Y_f[:, np.newaxis], (h, w)).copy()
                elif term == "x2":
                    return np.broadcast_to((X_f * X_f)[np.newaxis, :], (h, w)).copy()
                elif term == "xy":
                    return Y_f[:, np.newaxis] * X_f[np.newaxis, :]
                elif term == "y2":
                    return np.broadcast_to((Y_f * Y_f)[:, np.newaxis], (h, w)).copy()
            elif atype == "harmonic_cos":
                theta = (meta["kx"] * X_f[np.newaxis, :] + meta["ky"] * Y_f[:, np.newaxis]) * np.float32(np.pi) + np.float32(meta["phase"])
                return np.cos(theta)
            elif atype == "harmonic_sin":
                theta = (meta["kx"] * X_f[np.newaxis, :] + meta["ky"] * Y_f[:, np.newaxis]) * np.float32(np.pi) + np.float32(meta["phase"])
                return np.sin(theta)
            elif atype == "rbf":
                dx2 = (X_f[np.newaxis, :] - meta["x0"]) ** 2
                dy2 = (Y_f[:, np.newaxis] - meta["y0"]) ** 2
                inv_2s2 = np.float32(1.0 / (2.0 * meta["sigma"] ** 2))
                return np.exp(-(dx2 + dy2) * inv_2s2)
            return np.zeros((h, w), dtype=np.float32)
        else:
            # Q16.16 定点评估
            if grid_cache is not None:
                X, Y = grid_cache
            else:
                X = (((2 * np.arange(w, dtype=np.int64) - (w - 1)) << Q_FRAC) // denom_x)
                Y = (((2 * np.arange(h, dtype=np.int64) - (h - 1)) << Q_FRAC) // denom_y)
            atype = meta["type"]
            if atype == "poly":
                term = meta["term"]
                if term == "const":
                    return np.full((h, w), ONE, dtype=np.int64)
                elif term == "x":
                    return np.broadcast_to(X[np.newaxis, :], (h, w)).copy()
                elif term == "y":
                    return np.broadcast_to(Y[:, np.newaxis], (h, w)).copy()
                elif term == "x2":
                    x2_1d = (X * X + HALF) >> Q_FRAC
                    return np.broadcast_to(x2_1d[np.newaxis, :], (h, w)).copy()
                elif term == "xy":
                    return (Y[:, np.newaxis] * X[np.newaxis, :] + HALF) >> Q_FRAC
                elif term == "y2":
                    y2_1d = (Y * Y + HALF) >> Q_FRAC
                    return np.broadcast_to(y2_1d[:, np.newaxis], (h, w)).copy()
            elif atype in ("harmonic_cos", "harmonic_sin"):
                kx_fix = to_fixed(meta["kx"])
                ky_fix = to_fixed(meta["ky"])
                phi_fix = to_fixed(meta["phase"])
                proj = (kx_fix * X[np.newaxis, :] + ky_fix * Y[:, np.newaxis]) >> Q_FRAC
                theta = ((proj * PI_FIXED) >> Q_FRAC) + phi_fix
                if atype == "harmonic_cos":
                    return fixed_cos(theta)
                else:
                    return fixed_sin(theta)
            elif atype == "rbf":
                if grid_cache is not None and isinstance(grid_cache[0], np.ndarray) and grid_cache[0].dtype == np.float32:
                    X_f, Y_f = grid_cache
                else:
                    X_f = (2.0 * np.arange(w, dtype=np.float32) - (w - 1)) / denom_x
                    Y_f = (2.0 * np.arange(h, dtype=np.float32) - (h - 1)) / denom_y
                dx2 = (X_f[np.newaxis, :] - meta["x0"]) ** 2
                dy2 = (Y_f[:, np.newaxis] - meta["y0"]) ** 2
                inv_2s2 = np.float32(1.0 / (2.0 * meta["sigma"] ** 2))
                val = np.exp(-(dx2 + dy2) * inv_2s2)
                return to_fixed(val)
            return np.zeros((h, w), dtype=np.int64)

    def evaluate_matrix(self, h: int, w: int, fixed_point: bool = False) -> np.ndarray:
        r"""生成完整字典在 (h, w) 上的基矩阵，shape (num_atoms, h, w)。"""
        D = np.empty((self.num_atoms, h, w), dtype=np.int64 if fixed_point else np.float64)
        for i in range(self.num_atoms):
            D[i] = self.evaluate_atom(i, h, w, fixed_point=fixed_point)
        return D


class ContinuousOMPSolver:
    r"""连续字典投影求解器 (Continuous OMP Solver)。
    
    利用降采样代理空间高效选取字典中最优相关原子，并在子空间上执行正交化投影（OMP）。
    将图像压缩为仅 K 项的 O(1) 连续宏观流形描述子与定点量化系数。
    """

    def __init__(
        self,
        dictionary: Optional[ContinuousDictionary] = None,
        max_atoms: int = 128,
        coeff_fixed_bits: int = 16
    ):
        self.dict = dictionary if dictionary is not None else ContinuousDictionary(num_atoms=256)
        self.max_atoms = min(max_atoms, self.dict.num_atoms)
        self.coeff_fixed_bits = coeff_fixed_bits
        self.coeff_scale = 1 << coeff_fixed_bits

    def solve(
        self,
        image: np.ndarray,
        target_sparsity: int = 64,
        subsample_stride: Optional[int] = None,
        tolerance: float = 1e-4
    ) -> Dict[str, Any]:
        r"""对图像执行连续字典投影分解。
        
        参数:
            image: (h, w) 或 (h, w, c) 图像
            target_sparsity: 选取原子的最大数量 (如 32, 64, 128)
            subsample_stride: 降采样步长。4K 图像自动加速到毫秒级
            tolerance: 残差能量终止阈值
        返回:
            descriptor: 包含 'selected_indices', 'quantized_coeffs', 'scale', 'meta' 的紧凑字典
        """
        is_multi_channel = (image.ndim == 3)
        h, w = image.shape[:2]

        if subsample_stride is None:
            max_dim = max(h, w)
            subsample_stride = max(1, max_dim // 64)

        sub_h = (h + subsample_stride - 1) // subsample_stride
        sub_w = (w + subsample_stride - 1) // subsample_stride
        sub_img = image[::subsample_stride, ::subsample_stride]
        N_sub = sub_h * sub_w

        # 在降采样网格上评估字典矩阵: (D_size, N_sub)
        D_sub = self.dict.evaluate_matrix(sub_h, sub_w, fixed_point=False)
        D_mat = D_sub.reshape(self.dict.num_atoms, N_sub)  # (M, N)
        
        # 归一化原子列便于内积最大化匹配
        norms = np.linalg.norm(D_mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        D_normed = D_mat / norms

        K_target = min(target_sparsity, self.max_atoms, self.dict.num_atoms)

        if not is_multi_channel:
            y = sub_img.reshape(-1).astype(np.float64)
            selected_indices, coeffs_float = self._omp_core(D_mat, D_normed, y, K_target, tolerance)
            # 定点量化系数
            quantized_coeffs = np.round(coeffs_float * self.coeff_scale).astype(np.int64)
            return {
                "selected_indices": np.array(selected_indices, dtype=np.int32),
                "quantized_coeffs": quantized_coeffs,
                "coeff_fixed_bits": self.coeff_fixed_bits,
                "shape": (h, w),
                "is_multi_channel": False
            }
        else:
            C = image.shape[2]
            # 对各通道同时运行或基于联合稀疏度 (Simultaneous OMP)
            # 为保持最大灵活性与最佳拟合，各通道独立求解或通道共享支持集
            # 这里对各通道独立解出最精简的表征
            selected_list = []
            coeffs_list = []
            for ch in range(C):
                y = sub_img[..., ch].reshape(-1).astype(np.float64)
                sel_idx, c_flt = self._omp_core(D_mat, D_normed, y, K_target, tolerance)
                selected_list.append(np.array(sel_idx, dtype=np.int32))
                coeffs_list.append(np.round(c_flt * self.coeff_scale).astype(np.int64))

            return {
                "selected_indices": selected_list,
                "quantized_coeffs": coeffs_list,
                "coeff_fixed_bits": self.coeff_fixed_bits,
                "shape": (h, w),
                "is_multi_channel": True
            }

    @staticmethod
    def _omp_core(
        D_mat: np.ndarray,
        D_normed: np.ndarray,
        y: np.ndarray,
        K_target: int,
        tolerance: float
    ) -> Tuple[List[int], np.ndarray]:
        r"""OMP 核心贪婪追踪与子空间投影。"""
        residual = y.copy()
        selected: List[int] = []
        init_energy = np.sum(y ** 2)
        if init_energy == 0:
            return [0], np.array([0.0])

        for _ in range(K_target):
            # 1. 计算相关度 (M,)
            correlations = np.abs(D_normed @ residual)
            
            # 屏蔽已经选择的原子
            for s in selected:
                correlations[s] = -1.0

            best_atom = int(np.argmax(correlations))
            if correlations[best_atom] < 1e-9:
                break

            selected.append(best_atom)

            # 2. 最小二乘投影到所选原子子空间: A = D_mat[selected].T (N, k)
            A = D_mat[selected].T
            # (A^T A) c = A^T y
            c, *_ = np.linalg.lstsq(A, y, rcond=None)

            # 3. 更新残差
            residual = y - A @ c
            energy = np.sum(residual ** 2)
            if energy / init_energy < tolerance:
                break

        # 最终投影系数
        A = D_mat[selected].T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return selected, c

    def reconstruct(
        self,
        descriptor: Dict[str, Any],
        target_h: Optional[int] = None,
        target_w: Optional[int] = None,
        fixed_point: bool = True
    ) -> np.ndarray:
        r"""从宏观 O(1) 连续描述子在目标分辨率连续重建图像。
        
        参数:
            descriptor: solve 返回的连续宏观描述子
            target_h, target_w: 目标分辨率 (若 None 则使用原图像分辨率)
            fixed_point: 是否以定点 Q16.16 一致性评估
        返回:
            重建图像，shape (target_h, target_w) 或 (target_h, target_w, c)
        """
        orig_h, orig_w = descriptor["shape"]
        h = target_h if target_h is not None else orig_h
        w = target_w if target_w is not None else orig_w
        is_multi_channel = descriptor["is_multi_channel"]
        shift = Q_FRAC + descriptor["coeff_fixed_bits"]
        half_val = 1 << (shift - 1)

        if not is_multi_channel:
            selected = descriptor["selected_indices"]
            quant_c = descriptor["quantized_coeffs"]
            K = len(selected)

            if fixed_point:
                denom_x = max(w - 1, 1)
                denom_y = max(h - 1, 1)
                X = (((2 * np.arange(w, dtype=np.int64) - (w - 1)) << Q_FRAC) // denom_x)
                Y = (((2 * np.arange(h, dtype=np.int64) - (h - 1)) << Q_FRAC) // denom_y)
                grid_cache = (X, Y)

                acc = np.zeros((h, w), dtype=np.int64)
                for i in range(K):
                    atom_b = self.dict.evaluate_atom(int(selected[i]), h, w, fixed_point=True, grid_cache=grid_cache)
                    acc += atom_b * int(quant_c[i])
                return (acc + half_val) >> shift
            else:
                denom_x = max(w - 1, 1)
                denom_y = max(h - 1, 1)
                X_f = (2.0 * np.arange(w, dtype=np.float32) - (w - 1)) / denom_x
                Y_f = (2.0 * np.arange(h, dtype=np.float32) - (h - 1)) / denom_y
                grid_cache = (X_f, Y_f)

                acc_f = np.zeros((h, w), dtype=np.float64)
                for i in range(K):
                    atom_b = self.dict.evaluate_atom(int(selected[i]), h, w, fixed_point=False, grid_cache=grid_cache)
                    acc_f += atom_b * (float(quant_c[i]) / self.coeff_scale)
                return acc_f
        else:
            selected_list = descriptor["selected_indices"]
            quant_c_list = descriptor["quantized_coeffs"]
            C = len(selected_list)

            if fixed_point:
                denom_x = max(w - 1, 1)
                denom_y = max(h - 1, 1)
                X = (((2 * np.arange(w, dtype=np.int64) - (w - 1)) << Q_FRAC) // denom_x)
                Y = (((2 * np.arange(h, dtype=np.int64) - (h - 1)) << Q_FRAC) // denom_y)
                grid_cache = (X, Y)

                out = np.empty((h, w, C), dtype=np.int64)
                for ch in range(C):
                    selected = selected_list[ch]
                    quant_c = quant_c_list[ch]
                    K = len(selected)
                    acc = np.zeros((h, w), dtype=np.int64)
                    for i in range(K):
                        atom_b = self.dict.evaluate_atom(int(selected[i]), h, w, fixed_point=True, grid_cache=grid_cache)
                        acc += atom_b * int(quant_c[i])
                    out[..., ch] = (acc + half_val) >> shift
                return out
            else:
                denom_x = max(w - 1, 1)
                denom_y = max(h - 1, 1)
                X_f = (2.0 * np.arange(w, dtype=np.float32) - (w - 1)) / denom_x
                Y_f = (2.0 * np.arange(h, dtype=np.float32) - (h - 1)) / denom_y
                grid_cache = (X_f, Y_f)

                out_f = np.empty((h, w, C), dtype=np.float64)
                for ch in range(C):
                    selected = selected_list[ch]
                    quant_c = quant_c_list[ch]
                    K = len(selected)
                    acc_f = np.zeros((h, w), dtype=np.float64)
                    for i in range(K):
                        atom_b = self.dict.evaluate_atom(int(selected[i]), h, w, fixed_point=False, grid_cache=grid_cache)
                        acc_f += atom_b * (float(quant_c[i]) / self.coeff_scale)
                    out_f[..., ch] = acc_f
                return out_f
