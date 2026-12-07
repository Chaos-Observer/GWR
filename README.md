# GWR：Grow–Wither–Residual

**凋零 = 压缩，生长 = 解压。** 一个从“能不能把信息压缩成公式，解压就是求解”出发的图像压缩实验框架。

核心原则：**设计时先定义“生长”（解码端能复现什么），再定义“凋零”（编码端可以丢什么）。**
凋零规则只依赖已经生长出来的数据，所以解码端能自己复现，不用存掩码。

## 当前结果

### v3：可逆预处理搜索（无损，23 张）

| 编码器 | 几何平均 bpp | 相对 v3 |
|---|---|---|
| PNG | 3.097 | 我们小 35% |
| WebP 无损 | 2.154 | 我们小 6.5% |
| **GWR v3** | **1.992** | — |
| JPEG XL 无损 | 1.951 | 我们大 2.1% |

- sierpinski：37 字节还原 256 KB（**7085×**，元胞规则被自动识别）
- 23 张全部逐像素还原；有损码率随 delta 单调，无反弹
- 生成器/种子级验证：LFSR 5461×、LCG 3641×；tile 实例化 1024² **136×**

### v2：率失真对比（23 张）

| 对比对象 | 有损：相同 PSNR 下的码率差（中位数） | 无损：GWR 更小的张数 |
|---|---|---|
| JPEG | **−47.5%** | — |
| JPEG2000 | **−16.0%** | 22/23 |
| WebP | **−12.2%** | 11/23 |
| AVIF | +9.9% | — |
| PNG | — | 21/23 |

- 有损对比只用 PSNR，区间 28–46 dB；负数表示 GWR 更省。
- 平均编码 0.26 秒、解码 0.11 秒（512 级别尺寸，numba）。

![率失真曲线](results/v2/rd_curves.png)

## 快速开始

```bash
pip install -r requirements.txt
```

```python
import numpy as np
from PIL import Image
from gwr import wither, grow

img = np.array(Image.open("photo.png").convert("RGB"))

data = wither(img)            # 无损
assert (grow(data) == img).all()

data = wither(img, delta=8)   # 有损，delta 是像素域量化步长，越大越小越糊
rec = grow(data)
```

`mode` 参数：`"auto"`（默认，按率失真代价自动选）、`"wavelet"`、`"spatial"`。

### 集合 API（相关序列）

```python
from gwr.setcodec import wither_set, grow_set

blob = wither_set([img0, img1, img2])   # 一组同尺寸图像 → 单一字节流
frames = grow_set(blob)                 # 逐像素还原
```

输入一组同尺寸图像，输出单一字节流；相关序列（医学切片、连拍）收益最大。
每帧自动在帧间/帧内编码间取小，总量保证不劣于逐张压缩（仅多固定头部）。

## 复现实验

```bash
python tests/test_roundtrip.py      # 往返测试
python experiments/run_v1.py        # v1：凋零掩码建模对比、分形不动点 → results/v1/
python experiments/run_v2.py        # v2：无损、率失真、BD-rate、消融 → results/v2/
python experiments/run_v3.py        # v3：可逆预处理搜索 → results/v3/
python experiments/validate_general.py     # 13 类通用性矩阵
python experiments/validate_design.py      # 路由纯度、候选覆盖、码率单调性
python experiments/validate_waterfill.py   # 级内注水的理论上界
python experiments/validate_mismatch.py    # 上下文不匹配项
python experiments/validate_predictor_bank.py  # 预测器库上界
python experiments/validate_squeeze.py     # squeeze 变换上限
python experiments/validate_chroma.py      # 色度跨通道上下文
python experiments/validate_set_real.py    # 真实体数据集合压缩
```

## 文档

| 文档 | 内容 |
|---|---|
| [01 缘起与理论](docs/01-origin-and-theory.md) | 原始讨论梳理、理论边界、对原讨论的纠错 |
| [02 架构说明](docs/02-architecture.md) | 编解码流程、码流格式、熵编码内核、目录结构 |
| [03 v1 实验报告](docs/03-v1-report.md) | 5 种凋零掩码建模、分形不动点、渐进生长 |
| [04 v2 实验报告](docs/04-v2-report.md) | 23 张图、对比 5 种编码器、逐项消融 |
| [05 路线图](docs/05-roadmap.md) | 已完成与下一步 |
| [06 公式级压缩理论](docs/06-formula-level-theory.md) | v3 设计稿：数学形式化、工具箱、公式搜索编解码器架构 |
| [07 v3 实验报告](docs/07-v3-report.md) | 可逆预处理搜索 + 元胞规则求解：sierpinski 无损 7085 倍，几何平均 bpp 2.96 → 2.02 |
| [08 v4 设计规格](docs/08-v4-design.md) | 通用结构压缩架构（v4.1：误差驱动分裂、生成器作用域化、条件熵编码、优先级生长） |
| [09 v4 设计验证](docs/09-validation.md) | 生成器辨识：LFSR 5461×、LCG 3641×、库外生成器安全回退（开销 0.04%） |
| [10 通用性验证矩阵](docs/10-generality-matrix.md) | 13 类数据实测：3 类领先、2 类持平、8 类落后，逐类列出缺口 |
| [11 理论论证与相关工作](docs/11-theory-and-prior-art.md) | 路由架构的信息论证明、可证伪预测、与 WaveLLM/LUMI/扩散压缩的对比 |
| [12 生长理论、程序化生成与可编程压缩](docs/12-growth-and-procedural.md) | 顺序无关性、渐进无损失条件、游戏生成技术清单、`x = G(θ; C) ⊕ r` 形式化 |
| [13 架构总览 v5](docs/13-architecture-v5.md) | 可编程压缩系统：分层结构、理论依据、全部验证结果汇总、实施顺序 |

## 主要发现

1. **固定种子的生命游戏没有压缩价值**，规则必须由数据驱动，且只能依赖已解码数据。
2. **凋零掩码不是瓶颈**：码流大头在保留下来的系数的数值上。
3. **收益最大的是“多种生长模型 + 自动选择”**：无损小 8%、有损省 10%，比所有上下文优化加起来还多。
4. **分形适合演示“解压就是求不动点”**，但压缩效率不如小波。

## 局限
- 有损只用 PSNR 评测；测试图来自 scikit-image，长边缩到 512。
- 调色板/大色块类图像（UI、棋盘格、分形）明显输给 WebP，因为还没有调色板和块复制模式。
- 研究原型，码流格式不稳定，不适合生产使用。
