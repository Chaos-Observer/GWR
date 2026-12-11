"""微观程序化纹理与微观规则逆向分析器 (Procedural Texture Analyzer)。

在连续因果场（CCF）架构中充当 Layer 1 的参数逆求解器：
从输入信号或宏观流形残差中提取微观统计特征与生成式规则参数：
1. 极坐标 2D 频域功率谱密度 (PSD) 积分分析：
   - 提取主导纹理方向角 theta (转 Q16.16 定点数)
   - 提取主导空间频率 freq (转 Q16.16 定点数)
   - 提取纹理能量比重与粗糙度 / 衰减率
2. 稀疏 Gabor 谐波分量分解：
   - 抽取 Top-K 能量主谐波基元 (freq, theta, phase, weight)
3. 分形自相似参数拟合：
   - 估计分形布朗运动 (fBm) 的谱斜率与粗糙度持久度 (persistence)
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from ..causal.math_fixed import (
    Q_FRAC, ONE, HALF,
    to_fixed, to_float,
    fixed_mul, fixed_div,
    PI_FIXED, TWO_PI_FIXED,
)


class TextureAnalyzer:
    """微观纹理逆向分析与参数提取器。"""

    @staticmethod
    def extract_gabor_components(
        residual: np.ndarray,
        top_k: int = 4,
        max_freq: float = 32.0,
    ) -> List[Tuple[int, int, int, int]]:
        """从残差图像中逆向提取 Top-K 能量最强的 Gabor 谐波分量。
        
        Args:
            residual: (H, W) 浮点或整数残差图像 (均值通常接近 0)
            top_k: 提取的主谐波数量
            max_freq: 考虑的最大空间频率 (归一化周期数)
            
        Returns:
            List[Tuple[int, int, int, int]]:
                每个分量包含 (freq_fixed, theta_fixed, phase_fixed, weight_fixed)
        """
        h, w = residual.shape[:2]
        # 降采样或截取中心区域加速 FFT 分析 (最大 512x512 足以准确捕获宏观频带)
        step_y = max(1, h // 256)
        step_x = max(1, w // 256)
        res_sample = residual[::step_y, ::step_x].astype(np.float32)
        sh, sw = res_sample.shape
        res_sample -= np.mean(res_sample)

        # 2D 快速傅里叶变换
        F = np.fft.fft2(res_sample)
        F_shift = np.fft.fftshift(F)
        power_spectrum = np.abs(F_shift) ** 2

        cy, cx = sh // 2, sw // 2
        # 抹除 DC 分量
        power_spectrum[cy, cx] = 0

        components = []
        # 寻找能量峰值
        # 为防止相邻像素重复选取，每次选出最大值后将其局部邻域置零
        psd_copy = power_spectrum.copy()
        total_energy = np.sum(psd_copy) + 1e-8

        for _ in range(top_k):
            max_idx = np.unravel_index(np.argmax(psd_copy), psd_copy.shape)
            peak_energy = psd_copy[max_idx]
            if peak_energy <= 0:
                break

            py, px = max_idx
            # 计算对应的归一化频率 (以原图归一化网格为基准)
            # 原始网格范围是 [-1, 1]，周期数 freq = sqrt(kx^2 + ky^2)
            ky = (py - cy) / float(sh) * 2.0
            kx = (px - cx) / float(sw) * 2.0
            freq_flt = np.sqrt(kx**2 + ky**2) * 16.0  # 缩放到图像视口周期基频
            freq_flt = float(np.clip(freq_flt, 0.5, max_freq))

            theta_flt = float(np.arctan2(ky, kx))
            if theta_flt < 0:
                theta_flt += np.pi  # 对称性归一化到 [0, pi)

            # 相位估计
            phase_flt = float(np.angle(F_shift[py, px]))

            # 振幅权重: 基于其在时域中的投影方差贡献，标准 2D 离散傅里叶逆变换振幅除以时域尺寸 (sh * sw)
            # 同时由于是对称实信号单峰，乘以 2.0，上限以残差局部扰动标准差为界（避免过大波纹破坏宏观流形）
            fft_amplitude = float(np.sqrt(peak_energy)) / float(sh * sw) * 2.0
            weight_flt = float(np.clip(fft_amplitude, 0.0, 15.0))

            # 转换为定点数
            f_fix = to_fixed(freq_flt)
            th_fix = to_fixed(theta_flt)
            ph_fix = to_fixed(phase_flt)
            wt_fix = to_fixed(weight_flt)

            components.append((f_fix, th_fix, ph_fix, wt_fix))

            # 抑制该峰值周围邻域 (避免同频点冗余采样)
            rad = max(2, min(sh, sw) // 32)
            y_min, y_max = max(0, py - rad), min(sh, py + rad + 1)
            x_min, x_max = max(0, px - rad), min(sw, px + rad + 1)
            psd_copy[y_min:y_max, x_min:x_max] = 0

            # 对称点同样抑制
            sym_py = 2 * cy - py
            sym_px = 2 * cx - px
            if 0 <= sym_py < sh and 0 <= sym_px < sw:
                sy_min, sy_max = max(0, sym_py - rad), min(sh, sym_py + rad + 1)
                sx_min, sx_max = max(0, sym_px - rad), min(sw, sym_px + rad + 1)
                psd_copy[sy_min:sy_max, sx_min:sx_max] = 0

        return components

    @staticmethod
    def analyze_texture_properties(
        residual: np.ndarray
    ) -> Dict[str, Any]:
        """分析残差场的全局宏观纹理统计属性。
        
        Returns:
            dict 包含:
                - dominant_angle: 主导纹理方向角 (rad, 浮点与定点)
                - roughness: 粗糙度指标 (0.0~1.0)
                - persistence_fixed: fBm 振幅持久度 (Q16.16)
                - energy_variance: 高频残差方差
        """
        h, w = residual.shape[:2]
        step_y = max(1, h // 256)
        step_x = max(1, w // 256)
        res_sample = residual[::step_y, ::step_x].astype(np.float32)
        sh, sw = res_sample.shape
        res_sample -= np.mean(res_sample)

        var_total = float(np.var(res_sample))

        # 梯度结构张量分析主方向
        gy, gx = np.gradient(res_sample)
        j11 = np.sum(gx * gx)
        j22 = np.sum(gy * gy)
        j12 = np.sum(gx * gy)

        # 协方差主特征向量角度
        theta = 0.5 * np.arctan2(2.0 * j12, (j11 - j22) + 1e-12)
        if theta < 0:
            theta += np.pi

        # 粗糙度分析 (基于高频分量与总能量之比)
        # 尺度 1 差分能量 vs 尺度 2 差分能量估计自相似斜率
        d1 = np.mean((res_sample[:, 1:] - res_sample[:, :-1]) ** 2)
        d2 = np.mean((res_sample[:, 2:] - res_sample[:, :-2]) ** 2) + 1e-8

        # 幂律衰减系数: d2 / d1 \approx 2^{2H}
        ratio = max(1e-4, d2 / d1)
        hurst = np.clip(np.log2(ratio) / 2.0, 0.1, 0.9)
        persistence = 2.0 ** (-hurst)  # fBm 振幅递减系数

        return {
            "dominant_angle": float(theta),
            "dominant_angle_fixed": to_fixed(float(theta)),
            "roughness": float(1.0 - hurst),
            "persistence": float(persistence),
            "persistence_fixed": to_fixed(float(persistence)),
            "energy_variance": var_total,
        }
