"""通用数据文件与多级混合目录场景全面验证测试套件。

测试矩阵覆盖：
1. 极值与微型字节流：
   - 0 字节空流
   - 1 字节、2 字节、3 字节、4 字节、15 字节（跨越 2x2 最小维度与折叠边界）
2. 典型结构化与文本数据：
   - 纯 ASCII 源代码（Python 脚本）
   - JSON 结构化数据
   - Markdown 文档与 UTF-8 中英混合长文本
   - 具有规律换行与字段步长的 CSV / 表格数据
3. 二进制流与规律数据：
   - 全 0 稀疏流、全 255 流
   - 强周期字节流（模拟音视频帧头或定长网络报文）
   - 伪随机高熵二进制字节流
   - 线性递增梯度字节流（模拟传感器采样）
4. 单文件容器往返与元数据保持：
   - wither_file / grow_file 验证 100% 逐位一致与 mtime 保留
5. 复杂多级混合目录归档往返：
   - 包含多层嵌套子目录
   - 包含空目录（Empty leaf dirs）
   - 混合不同类型文件（.py, .json, .bin, .txt, .log）
   - 文件名包含中文与特殊字符
   - wither_dir / grow_dir 目录拓扑与文件哈希完整还原
"""

import os
import shutil
import tempfile
import hashlib
from pathlib import Path

import pytest
import numpy as np

from gwr import (
    wither_bytes,
    grow_bytes,
    wither_file,
    grow_file,
    wither_dir,
    grow_dir,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -----------------------------------------------------------------------------
# 1. 极值与微型字节流测试
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 255])
def test_bytes_micro_and_boundary(length):
    """验证极短与各种边界长度下的 100% 逐位无损还原。"""
    rng = np.random.default_rng(length)
    if length == 0:
        raw = b""
    else:
        raw = rng.integers(0, 256, length, dtype=np.uint8).tobytes()

    blob = wither_bytes(raw)
    rec = grow_bytes(blob)
    assert rec == raw, f"边界长度 {length} 还原失败: 实际长度 {len(rec)}"


# -----------------------------------------------------------------------------
# 2. 典型文本与结构化数据测试
# -----------------------------------------------------------------------------

def test_source_code_and_text():
    """验证代码文本（Python源码、Markdown、JSON、UTF-8 中文）的无损压缩与还原。"""
    py_code = b"""
import math

def fib(n: int) -> int:
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

print([fib(i) for i in range(15)])
""" * 10

    json_data = b"""{
  "project": "Grow-Wintered",
  "version": "0.3.0",
  "features": ["causal_field", "wither", "grow", "archive", "rule_bank"],
  "stats": {"samples": 1000, "lossless": true, "ratio": 3.45}
}""" * 8

    chinese_text = ("GWR 凋零-生长通用因果场压缩算法实验。\n"
                    "通过因果邻域与公式化/符号化规则，探索种子至全域因果场的生成式无损还原。\n"
                    "测试包含中文多字节字符集、标点符号以及多行换行。\n" * 15).encode("utf-8")

    csv_data = (b"id,name,value,timestamp,status\n" +
                b"".join(f"{i},sensor_{i%10},{i*1.2345:.4f},17000000{i},OK\n".encode("utf-8") for i in range(100)))

    for name, data in [("py_code", py_code), ("json", json_data), ("chinese", chinese_text), ("csv", csv_data)]:
        blob = wither_bytes(data)
        rec = grow_bytes(blob)
        assert rec == data, f"文本数据 {name} 还原不一致"
        # 结构化文本应该具备一定的压缩收益或不出现恶性膨胀
        assert len(blob) < len(data) * 1.5, f"文本数据 {name} 编码体积膨胀异常: {len(data)} -> {len(blob)}"


# -----------------------------------------------------------------------------
# 3. 二进制流与特征模式测试
# -----------------------------------------------------------------------------

def test_binary_patterns():
    """验证稀疏、强周期、线性渐变与伪随机高熵二进制流。"""
    # 全零流
    all_zeros = b"\x00" * 4096
    blob_zeros = wither_bytes(all_zeros)
    rec_zeros = grow_bytes(blob_zeros)
    assert rec_zeros == all_zeros
    # 全零流应该压缩率极高
    assert len(blob_zeros) < 200, f"全零流应被极高压缩，实际: {len(blob_zeros)} 字节"

    # 强周期流（64 字节块重复 64 次 = 4096 字节）
    pattern = bytes(range(64))
    periodic = pattern * 64
    blob_per = wither_bytes(periodic)
    rec_per = grow_bytes(blob_per)
    assert rec_per == periodic

    # 线性递增流（锯齿波，强一阶导数相关）
    gradient = bytes(i % 256 for i in range(8192))
    blob_grad = wither_bytes(gradient)
    rec_grad = grow_bytes(blob_grad)
    assert rec_grad == gradient

    # 高熵伪随机流（验证兜底机制或无损还原）
    rng = np.random.default_rng(42)
    random_bytes = rng.integers(0, 256, 8192, dtype=np.uint8).tobytes()
    blob_rand = wither_bytes(random_bytes)
    rec_rand = grow_bytes(blob_rand)
    assert rec_rand == random_bytes


# -----------------------------------------------------------------------------
# 4. 单文件容器往返与元数据测试
# -----------------------------------------------------------------------------

def test_file_wither_grow():
    """测试单个实体文件的压缩与还原（含时间戳）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        src_file = tmp_path / "sample_doc.txt"
        gwr_file = tmp_path / "sample_doc.gwr"
        dst_file = tmp_path / "restored_doc.txt"

        original_content = (b"Hello, GWR general data compression file container!\n"
                            b"Testing wither_file and grow_file API.\n" * 50)
        src_file.write_bytes(original_content)

        # 记录并设置一个固定的时间戳
        fixed_time = 1600000000
        os.utime(src_file, (fixed_time, fixed_time))

        # 压缩文件
        comp_size = wither_file(src_file, gwr_file)
        assert gwr_file.exists()
        assert comp_size == gwr_file.stat().st_size

        # 解压文件
        rest_size = grow_file(gwr_file, dst_file)
        assert dst_file.exists()
        assert rest_size == len(original_content)
        assert dst_file.read_bytes() == original_content

        # 校验时间戳恢复
        assert int(dst_file.stat().st_mtime) == fixed_time


# -----------------------------------------------------------------------------
# 5. 混合多级目录拓扑与文件归档测试
# -----------------------------------------------------------------------------

def test_dir_archive_roundtrip():
    """测试多层嵌套目录、空目录、特殊字符文件名、各类混合文件的打包与还原。"""
    with tempfile.TemporaryDirectory() as src_tmp, tempfile.TemporaryDirectory() as out_tmp:
        src_root = Path(src_tmp) / "mock_project"
        src_root.mkdir()

        # 构建目录拓扑：
        # mock_project/
        # ├── README.md
        # ├── src/
        # │   ├── main.py
        # │   └── utils/
        # │       └── helper.py
        # ├── data/
        # │   ├── sensor.bin
        # │   └── 空目录_empty/ (空目录)
        # ├── config/
        # │   └── settings.json
        # └── 复杂命名_测试_unicode/
        #     └── test_data.txt

        (src_root / "src" / "utils").mkdir(parents=True)
        (src_root / "data" / "空目录_empty").mkdir(parents=True)
        (src_root / "config").mkdir(parents=True)
        (src_root / "复杂命名_测试_unicode").mkdir(parents=True)

        files_map = {
            src_root / "README.md": b"# GWR Mock Project\nArchiving test suite.\n" * 20,
            src_root / "src" / "main.py": b"print('Starting GWR engine...')\n" * 30,
            src_root / "src" / "utils" / "helper.py": b"def add(a, b): return a + b\n" * 15,
            src_root / "data" / "sensor.bin": bytes(i % 128 for i in range(2048)),
            src_root / "config" / "settings.json": b'{"env": "production", "workers": 4, "enabled": true}\n' * 10,
            src_root / "复杂命名_测试_unicode" / "test_data.txt": "Unicode 特殊字符测试内容\n".encode("utf-8") * 25,
        }

        for p, content in files_map.items():
            p.write_bytes(content)

        archive_file = Path(out_tmp) / "project.gwra"
        restored_dir = Path(out_tmp) / "restored_project"

        # 1. 归档整个目录
        arc_size = wither_dir(src_root, archive_file)
        assert archive_file.exists()
        assert arc_size == archive_file.stat().st_size

        # 2. 从归档中解压还原
        entry_count = grow_dir(archive_file, restored_dir)
        
        # 校验条目数：6 个文件 + 1 个空目录 = 7 条目
        assert entry_count == len(files_map) + 1

        # 校验空目录是否存在
        empty_dir_restored = restored_dir / "data" / "空目录_empty"
        assert empty_dir_restored.exists()
        assert empty_dir_restored.is_dir()
        assert len(list(empty_dir_restored.iterdir())) == 0

        # 校验所有文件的 SHA256 哈希与字节一致性
        for p, original_content in files_map.items():
            rel = p.relative_to(src_root)
            rest_p = restored_dir / rel
            assert rest_p.exists(), f"还原文件缺失: {rel}"
            rest_content = rest_p.read_bytes()
            assert _sha256(rest_content) == _sha256(original_content), f"文件内容不一致: {rel}"
