"""GWR：Grow–Wither–Residual（凋零 = 压缩，生长 = 解压）图像压缩实验框架。

推荐入口：
    from gwr import wither, grow     # 即 gwr.v2
"""
from .v2 import wither, grow, bpp
from .setcodec import wither_set, grow_set

__version__ = "0.2.0"
