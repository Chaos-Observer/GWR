"""GWR：Grow–Wither–Residual（凋零 = 压缩，生长 = 解压）图像压缩实验框架。

推荐入口：
    from gwr import wither, grow     # 即 gwr.v2
"""
from .v2 import wither, grow, bpp
from .setcodec import wither_set, grow_set
from .archive import (
    wither_bytes,
    grow_bytes,
    wither_file,
    grow_file,
    wither_dir,
    grow_dir,
)
from .engine import wither_causal, grow_causal

__version__ = "0.4.0"

__all__ = [
    "wither",
    "grow",
    "bpp",
    "wither_set",
    "grow_set",
    "wither_bytes",
    "grow_bytes",
    "wither_file",
    "grow_file",
    "wither_dir",
    "grow_dir",
    "wither_causal",
    "grow_causal",
]

