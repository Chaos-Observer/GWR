"""GWR 连续几何流形分析与连续算子表征模块 (GWR Manifold Module)。

包含：
- PolynomialSurface: 连续 2D 多项式曲面拟合器与定点评估器
- BicubicSurface: 连续双三次样条曲面重构器
- FastSirenManifold: 轻量级正弦隐式坐标场流形 (闭式解与连续超分辨率重构)
- ContinuousDictionary: 连续过完备解析流形字典
- ContinuousOMPSolver: 连续字典投影求解器 (OMP-CB)
"""

from .spline_surface import PolynomialSurface, BicubicSurface
from .siren_fast import FastSirenManifold
from .solver import ContinuousDictionary, ContinuousOMPSolver

__all__ = [
    "PolynomialSurface",
    "BicubicSurface",
    "FastSirenManifold",
    "ContinuousDictionary",
    "ContinuousOMPSolver",
]
