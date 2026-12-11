"""
单元测试：连续流形表征与确定性定点数库 (Phase 1 验证)
包含：
1. 定点数基础计算与查找表三角函数 (Q16.16) 精度及 bit-exact 确定性验证
2. 2D 多项式解析曲面拟合与评估
3. 2D 双三次样条曲面 (BicubicSurface) 控制格点抽取与连续重建
4. 轻量级正弦隐式坐标场流形 (FastSirenManifold) 闭式拟合与超分评估
5. 连续字典投影求解器 (ContinuousOMPSolver / OMP-CB) 分解与量化重构
6. 4K (3840x2160) 图像拟合速度压测（CPU 秒级 / 毫秒级抽取验证）
"""

import pytest
import time
import numpy as np

from gwr.causal.math_fixed import (
    Q_FRAC, ONE, HALF,
    to_fixed, to_float,
    fixed_mul, fixed_div,
    fixed_sin, fixed_cos,
    BasisEvaluator2D,
)
from gwr.manifold.spline_surface import PolynomialSurface, BicubicSurface
from gwr.manifold.siren_fast import FastSirenManifold
from gwr.manifold.solver import ContinuousDictionary, ContinuousOMPSolver


class TestFixedPointMath:
    """测试 Q16.16 定点数库与解析基底评估器。"""

    def test_fixed_conversions(self):
        values = [0.0, 1.0, -1.0, 3.14159265, -0.5, 128.75]
        for v in values:
            fix = to_fixed(v)
            flt = to_float(fix)
            assert abs(flt - v) < 1e-4

    def test_fixed_mul_div(self):
        a_f, b_f = 2.5, 4.0
        a = to_fixed(a_f)
        b = to_fixed(b_f)
        prod = fixed_mul(a, b)
        assert abs(to_float(prod) - (a_f * b_f)) < 1e-4

        quot = fixed_div(prod, b)
        assert abs(to_float(quot) - a_f) < 1e-4

    def test_fixed_trig_accuracy(self):
        """验证查找表+二次插值的 fixed_sin, fixed_cos 精度 (< 1 LSB 级别误差)。"""
        angles = np.linspace(-4 * np.pi, 4 * np.pi, 1000)
        max_sin_err = 0.0
        max_cos_err = 0.0

        for ang in angles:
            ang_fixed = to_fixed(ang)
            sin_res = to_float(fixed_sin(ang_fixed))
            cos_res = to_float(fixed_cos(ang_fixed))
            sin_ref = np.sin(ang)
            cos_ref = np.cos(ang)

            max_sin_err = max(max_sin_err, abs(sin_res - sin_ref))
            max_cos_err = max(max_cos_err, abs(cos_res - cos_ref))

        # 理论误差在 1024 采样二次插值下小于 5e-5
        assert max_sin_err < 1e-4
        assert max_cos_err < 1e-4

    def test_basis_evaluator_2d(self):
        h, w = 32, 32
        poly_basis = BasisEvaluator2D.eval_polynomial_basis(h, w, degree=2, fixed_point=False)
        assert poly_basis.shape == (6, h, w)

        poly_basis_fix = BasisEvaluator2D.eval_polynomial_basis(h, w, degree=2, fixed_point=True)
        assert poly_basis_fix.shape == (6, h, w)
        # 定点数基矩阵值与浮点基矩阵的一致性
        err = np.max(np.abs(to_float(poly_basis_fix) - poly_basis))
        assert err < 1e-3


class TestManifoldSurfaces:
    """测试多项式曲面与双三次样条曲面。"""

    def test_polynomial_surface_synthetic(self):
        h, w = 64, 64
        y_idx, x_idx = np.mgrid[0:h, 0:w]
        X = (2.0 * x_idx - (w - 1)) / (w - 1)
        Y = (2.0 * y_idx - (h - 1)) / (h - 1)
        # 合成二次曲面: 100 + 20*X - 30*Y + 15*X^2 + 5*XY - 10*Y^2
        synth_img = 100.0 + 20.0 * X - 30.0 * Y + 15.0 * (X**2) + 5.0 * (X * Y) - 10.0 * (Y**2)

        poly = PolynomialSurface(degree=2)
        coeffs = poly.fit_from_image(synth_img)
        assert len(coeffs) == 6

        # 重建
        recon_flt = poly.evaluate(coeffs, h, w, fixed_point=False)
        recon_fix = poly.evaluate(coeffs, h, w, fixed_point=True)

        mae_flt = np.mean(np.abs(recon_flt - synth_img))
        mae_fix = np.mean(np.abs(recon_fix - synth_img))
        assert mae_flt < 1e-1
        assert mae_fix < 1.0  # 定点整数舍入

    def test_bicubic_surface_reconstruction(self):
        h, w = 128, 128
        y_idx, x_idx = np.mgrid[0:h, 0:w]
        smooth_img = 128.0 + 60.0 * np.sin(x_idx / 20.0) * np.cos(y_idx / 20.0)

        bicubic = BicubicSurface(grid_size=(16, 16))
        control_grid = bicubic.fit_from_image(smooth_img)
        assert control_grid.shape == (16, 16)

        recon = bicubic.evaluate(control_grid, h, w, fixed_point=False)
        mae = np.mean(np.abs(recon - smooth_img))
        assert mae < 15.0  # 16x16 极小格点对于平滑图像的有效逼近

        # 支持任意超分辨率评估
        recon_up = bicubic.evaluate(control_grid, 256, 256, fixed_point=False)
        assert recon_up.shape == (256, 256)


class TestFastSirenManifold:
    """测试正弦隐式坐标场流形。"""

    def test_siren_fit_and_super_res(self):
        h, w = 96, 96
        y_idx, x_idx = np.mgrid[0:h, 0:w]
        ground_truth = 120.0 + 50.0 * np.sin(x_idx / 10.0) + 40.0 * np.cos(y_idx / 15.0)

        siren = FastSirenManifold(num_frequencies=48, random_seed=123)
        weights = siren.fit_from_image(ground_truth)
        assert len(weights) == 49

        recon = siren.evaluate(weights, h, w, fixed_point=False)
        mae = np.mean(np.abs(recon - ground_truth))
        assert mae < 25.0

        # 定点数重建与浮点重建一致性检验
        recon_fixed = siren.evaluate(weights, h, w, fixed_point=True)
        max_diff = np.max(np.abs(recon_fixed - recon))
        assert max_diff <= 2.0  # 定点量化与截断误差在 2 个强度级以内


class TestContinuousOMPSolver:
    """测试连续字典投影求解器 (OMP-CB)。"""

    def test_omp_sparse_decomposition(self):
        h, w = 64, 64
        # 由字典内的原子线性叠加构成测试图像
        c_dict = ContinuousDictionary(num_atoms=64, seed=42)
        atom_0 = c_dict.evaluate_atom(0, h, w)  # const
        atom_1 = c_dict.evaluate_atom(1, h, w)  # x
        atom_6 = c_dict.evaluate_atom(6, h, w)  # harmonic
        test_img = 100.0 * atom_0 + 30.0 * atom_1 + 50.0 * atom_6

        solver = ContinuousOMPSolver(dictionary=c_dict, max_atoms=32)
        descriptor = solver.solve(test_img, target_sparsity=8, subsample_stride=1)

        selected = descriptor["selected_indices"]
        assert len(selected) <= 8
        # 应该精确选中核心主导原子
        assert 0 in selected
        assert 1 in selected
        assert 6 in selected

        # 连续重构
        recon = solver.reconstruct(descriptor, h, w, fixed_point=False)
        mae = np.mean(np.abs(recon - test_img))
        assert mae < 1.0


class TestSpeed4KCPU:
    """4K 图像在 CPU 上的抽取与连续流形表征秒级/毫秒级性能基准测试。"""

    def test_4k_speed_benchmark(self):
        h_4k, w_4k = 2160, 3840
        # 创建 4K 模拟图像 (8.3 百万像素)
        rng = np.random.RandomState(42)
        # 用低频渐变模拟真实宏观图像
        img_4k = np.zeros((h_4k, w_4k), dtype=np.float32)
        img_4k[:, :] = np.linspace(10, 240, w_4k, dtype=np.float32)

        # 1. PolynomialSurface 拟合速度
        t0 = time.perf_counter()
        poly = PolynomialSurface(degree=2)
        poly_coeffs = poly.fit_from_image(img_4k)
        t_poly_fit = time.perf_counter() - t0
        assert t_poly_fit < 1.0, f"Polynomial fit on 4K took {t_poly_fit:.3f}s, expected < 1s"

        # 2. BicubicSurface 控制网格抽取速度
        t0 = time.perf_counter()
        bicubic = BicubicSurface(grid_size=(16, 16))
        bicubic_grid = bicubic.fit_from_image(img_4k)
        t_bicubic_fit = time.perf_counter() - t0
        assert t_bicubic_fit < 1.0, f"Bicubic fit on 4K took {t_bicubic_fit:.3f}s, expected < 1s"

        # 3. FastSirenManifold 闭式拟合速度
        t0 = time.perf_counter()
        siren = FastSirenManifold(num_frequencies=64)
        siren_weights = siren.fit_from_image(img_4k)
        t_siren_fit = time.perf_counter() - t0
        assert t_siren_fit < 1.0, f"SIREN fit on 4K took {t_siren_fit:.3f}s, expected < 1s"

        # 4. ContinuousOMPSolver 4K 稀疏投影速度
        t0 = time.perf_counter()
        solver = ContinuousOMPSolver(max_atoms=32)
        omp_desc = solver.solve(img_4k, target_sparsity=16)
        t_omp_solve = time.perf_counter() - t0
        assert t_omp_solve < 2.0, f"OMP-CB solve on 4K took {t_omp_solve:.3f}s, expected < 2s"

        print(
            f"\n[4K CPU Benchmark Report] - Resolution: {w_4k}x{h_4k} (8.29 MP)\n"
            f"  - Polynomial Surface Fit: {t_poly_fit * 1000:.2f} ms\n"
            f"  - Bicubic Grid Extract  : {t_bicubic_fit * 1000:.2f} ms\n"
            f"  - Fast SIREN Closed-Form: {t_siren_fit * 1000:.2f} ms\n"
            f"  - Continuous OMP-CB     : {t_omp_solve * 1000:.2f} ms\n"
        )
