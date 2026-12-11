"""Phase 2 单元测试：微观程序化纹理与微观规则发生器 (Layer 1)。"""

import pytest
import numpy as np

from gwr.causal.math_fixed import to_fixed, to_float, ONE
from gwr.procedural.noise_field import ProceduralNoiseField
from gwr.procedural.analyzer import TextureAnalyzer


def test_gabor_harmonic_generation():
    """测试 Gabor 谐波生成及其确定性定点输出。"""
    h, w = 128, 128
    freq = to_fixed(4.0)
    theta = to_fixed(0.785398)  # pi/4
    phase = 0

    field_fixed = ProceduralNoiseField.eval_gabor_harmonic(h, w, freq, theta, phase, fixed_point=True)
    assert field_fixed.shape == (h, w)
    assert field_fixed.dtype in (np.int64, np.int32)
    # 振幅在 [-ONE, ONE] 范围内
    assert np.all(field_fixed >= -ONE)
    assert np.all(field_fixed <= ONE)

    field_float = ProceduralNoiseField.eval_gabor_harmonic(h, w, freq, theta, phase, fixed_point=False)
    assert field_float.shape == (h, w)
    assert np.all(field_float >= -1.0)
    assert np.all(field_float <= 1.0)


def test_perlin_noise_and_fbm():
    """测试定点 Perlin 噪声与 fBm 发生器的连续性与确定性。"""
    h, w = 64, 64
    noise1 = ProceduralNoiseField.eval_perlin_2d(h, w, grid_scale=4, seed=12345, fixed_point=True)
    noise2 = ProceduralNoiseField.eval_perlin_2d(h, w, grid_scale=4, seed=12345, fixed_point=True)
    # 严格逐位确定性
    assert np.array_equal(noise1, noise2)

    # 验证 fBm 叠层生成
    fbm = ProceduralNoiseField.eval_fbm(h, w, octaves=4, base_grid=2, seed=999, fixed_point=False)
    assert fbm.shape == (h, w)
    assert not np.isnan(fbm).any()


def test_texture_analyzer_extraction():
    """测试从合成周期纹理中逆向提取主谐波分量。"""
    h, w = 256, 256
    # 构造含主频 8.0, 角度 pi/4 的纹理
    true_freq = 8.0
    true_theta = np.pi / 4.0
    synth = ProceduralNoiseField.eval_gabor_harmonic(
        h, w, to_fixed(true_freq), to_fixed(true_theta), 0, fixed_point=False
    )

    components = TextureAnalyzer.extract_gabor_components(synth, top_k=2)
    assert len(components) >= 1
    f_est, th_est, ph_est, wt_est = components[0]
    freq_est_flt = to_float(f_est)
    theta_est_flt = to_float(th_est)

    # 检验提取的频率和方向是否与真值高度吻合
    assert abs(freq_est_flt - true_freq) < 2.0
    assert abs(theta_est_flt - true_theta) < 0.2

    # 检验统计属性提取
    props = TextureAnalyzer.analyze_texture_properties(synth)
    assert "dominant_angle" in props
    assert "roughness" in props
    assert "persistence_fixed" in props
    assert 0.0 <= props["roughness"] <= 1.0
