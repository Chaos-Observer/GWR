"""连续因果场残差收敛与保真模块 (Causal Residual Module)。

包含：
- IntegerLiftingWavelet2D: CDF 5/3 可逆整数提升小波金字塔 (Bit-Exact 确定性通道)
- CosmosGRF: 低秩空间马尔可夫方差张量与非平稳噪声发生器 (Cosmos 星际极高压缩通道)
"""

from .lifting_wavelet import IntegerLiftingWavelet2D
from .cosmos_grf import CosmosGRF

__all__ = [
    "IntegerLiftingWavelet2D",
    "CosmosGRF",
]
