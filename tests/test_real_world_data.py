"""真实物理数据测试套件（Real-World Physical Data Test Suite）

使用用户计算机上真实存在的物理大文件（真实高分辨率壁纸、Windows 真实 WAV 系统音频、真实项目源码与技术文档、真实混合嵌套目录），
验证 GWR（凋零-生长因果预测引擎与通用容器）的实战表现：
1. 真实大图像（RGB 1024x768 真实照片）：检验 GWR-v3 真实自然纹理下的无损压缩与还原，PSNR 与逐像素一致性；
2. 真实音频文件（PCM WAV 真实语音与铃声）：检验 1D 自适应折叠与因果预测，SHA-256 逐位一致性；
3. 真实大文本与文档（Markdown/Python 真实大型工程源码与技术规格书）：检验结构化文本折叠与无损还原；
4. 真实混合目录（多级嵌套、包含真实图片、真实音频、真实代码与配置）：检验跨平台归档容器与解包还原。
"""

import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
try:
    import pytest
except ImportError:
    class _MockPytest:
        @staticmethod
        def skip(reason):
            print(f"[SKIP] {reason}")
    pytest = _MockPytest()
from PIL import Image

import gwr
from gwr import v3


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# 真实物理文件样本候选路径
REAL_IMAGE_PATH = Path("c:/windows/web/4K/Wallpaper/Windows/img0_1024x768.jpg")
REAL_AUDIO_PATHS = [
    Path("c:/windows/media/Ring05.wav"),     # ~1.13 MB
    Path("c:/windows/media/Alarm01.wav"),    # ~140 KB
    Path("c:/windows/media/chimes.wav"),     # ~16 KB
]
REAL_TEXT_PATHS = [
    Path("docs/13-architecture-v5.md"),       # ~41 KB 架构技术文档
    Path("gwr/procedural/synthesizer.py"),    # ~26 KB Python 源码
    Path("tests/test_roundtrip.py"),          # ~20 KB 测试套件源码
]


def test_real_large_image():
    """实测 1：真实高清图像（Windows 1024x768 壁纸照片）GWR-v3 编解码"""
    if not REAL_IMAGE_PATH.exists():
        pytest.skip(f"系统图像不存在: {REAL_IMAGE_PATH}")

    # 读取真实图像为 RGB numpy 数组
    pil_img = Image.open(REAL_IMAGE_PATH).convert("RGB")
    raw_img = np.array(pil_img)
    h, w, c = raw_img.shape
    raw_bytes_len = raw_img.nbytes

    print(f"\n[真实大图像测试] 路径: {REAL_IMAGE_PATH}")
    print(f"  分辨率: {w}x{h} ({c} 通道 RGB), 原始未压缩大小: {raw_bytes_len:,} 字节 ({raw_bytes_len / 1024 / 1024:.2f} MB)")

    # 1. 凋零压缩 (Wither)
    t0 = time.perf_counter()
    compressed = v3.wither(raw_img, delta=0.0)
    t_wither = time.perf_counter() - t0
    comp_size = len(compressed)
    ratio = raw_bytes_len / comp_size
    bpp = comp_size * 8 / (w * h)

    print(f"  GWR 凋零后大小: {comp_size:,} 字节 ({comp_size / 1024:.1f} KB)")
    print(f"  压缩比 (相对于原始未压缩位图): {ratio:.2f}:1, 码率: {bpp:.2f} bpp, 压缩耗时: {t_wither:.3f}s")

    # 2. 生长解压 (Grow)
    t1 = time.perf_counter()
    reconstructed = v3.grow(compressed)
    t_grow = time.perf_counter() - t1

    print(f"  GWR 生长还原耗时: {t_grow:.3f}s")

    # 3. 严格无损校验
    assert reconstructed.shape == raw_img.shape, f"形状不一致: {reconstructed.shape} != {raw_img.shape}"
    assert reconstructed.dtype == raw_img.dtype, f"dtype 不一致: {reconstructed.dtype} != {raw_img.dtype}"
    is_exact = np.array_equal(raw_img, reconstructed)
    diff_count = np.sum(raw_img != reconstructed)
    max_err = np.max(np.abs(raw_img.astype(np.int32) - reconstructed.astype(np.int32)))

    print(f"  逐像素 100% 精确一致: {is_exact} (差异像素数: {diff_count}, 最大误差: {max_err})")
    assert is_exact, "真实图像无损还原失败，像素不一致！"


def test_real_audio_wav():
    """实测 2：真实系统音频（Windows 真实 PCM WAV 音频文件）通用容器编解码"""
    found_any = False
    for audio_path in REAL_AUDIO_PATHS:
        if not audio_path.exists():
            continue
        found_any = True
        with open(audio_path, "rb") as f:
            raw_audio = f.read()

        orig_size = len(raw_audio)
        orig_sha = sha256_of_bytes(raw_audio)
        print(f"\n[真实音频测试] 文件: {audio_path.name}")
        print(f"  原始大小: {orig_size:,} 字节 ({orig_size / 1024:.1f} KB), SHA-256: {orig_sha[:16]}...")

        # 凋零压缩
        t0 = time.perf_counter()
        blob = gwr.wither_bytes(raw_audio)
        t_wither = time.perf_counter() - t0
        comp_size = len(blob)
        ratio = orig_size / comp_size if comp_size > 0 else 0

        # 生长解压
        t1 = time.perf_counter()
        restored = gwr.grow_bytes(blob)
        t_grow = time.perf_counter() - t1
        restored_sha = sha256_of_bytes(restored)

        print(f"  压缩后大小: {comp_size:,} 字节, 压缩比: {ratio:.2f}:1, 压缩耗时: {t_wither:.3f}s, 解压耗时: {t_grow:.3f}s")
        print(f"  还原 SHA-256: {restored_sha[:16]}..., 逐字节完全一致: {orig_sha == restored_sha}")

        assert len(restored) == orig_size, f"音频长度不匹配: {len(restored)} != {orig_size}"
        assert orig_sha == restored_sha, "音频逐位还原失败，SHA-256 不一致！"

    if not found_any:
        pytest.skip("未在系统路径中找到真实 WAV 音频测试文件")


def test_real_source_and_markdown():
    """实测 3：真实大型文本/源码/规格书文件的凋零与生长"""
    for text_path in REAL_TEXT_PATHS:
        if not text_path.exists():
            continue
        with open(text_path, "rb") as f:
            raw_data = f.read()

        orig_size = len(raw_data)
        orig_sha = sha256_of_bytes(raw_data)
        print(f"\n[真实文本/源码测试] 文件: {text_path.name}")
        print(f"  原始大小: {orig_size:,} 字节 ({orig_size / 1024:.1f} KB)")

        # 压缩与还原
        t0 = time.perf_counter()
        blob = gwr.wither_bytes(raw_data)
        t_wither = time.perf_counter() - t0

        t1 = time.perf_counter()
        restored = gwr.grow_bytes(blob)
        t_grow = time.perf_counter() - t1

        restored_sha = sha256_of_bytes(restored)
        comp_size = len(blob)
        ratio = orig_size / comp_size

        print(f"  压缩后: {comp_size:,} 字节, 压缩比: {ratio:.2f}:1, 耗时 (压/解): {t_wither:.3f}s / {t_grow:.3f}s")
        print(f"  逐字节完全一致: {orig_sha == restored_sha}")

        assert orig_sha == restored_sha, f"文件 {text_path.name} 逐位还原失败！"


def test_real_mixed_directory_archive():
    """实测 4：真实多媒体与源码混合目录系统的归档与解包还原"""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        src_dir = temp_path / "real_mixed_src"
        dst_dir = temp_path / "real_mixed_extracted"
        archive_file = temp_path / "real_bundle.gwra"

        # 构建包含各类真实物理数据的混合目录
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "images").mkdir()
        (src_dir / "audio").mkdir()
        (src_dir / "code").mkdir()
        (src_dir / "empty_subfolder").mkdir()

        # 复制真实文件进测试目录
        if REAL_IMAGE_PATH.exists():
            shutil.copy(REAL_IMAGE_PATH, src_dir / "images" / REAL_IMAGE_PATH.name)
        if REAL_AUDIO_PATHS[1].exists():  # Alarm01.wav (~140KB)
            shutil.copy(REAL_AUDIO_PATHS[1], src_dir / "audio" / REAL_AUDIO_PATHS[1].name)
        for tp in REAL_TEXT_PATHS:
            if tp.exists():
                shutil.copy(tp, src_dir / "code" / tp.name)

        # 统计原始目录大小与各文件哈希
        src_hashes = {}
        total_raw_bytes = 0
        for root, dirs, files in os.walk(src_dir):
            for f in files:
                fp = Path(root) / f
                rel = os.path.relpath(fp, src_dir).replace("\\", "/")
                src_hashes[rel] = sha256_of_file(fp)
                total_raw_bytes += fp.stat().st_size

        print(f"\n[真实混合目录测试] 文件数: {len(src_hashes)}, 原始总大小: {total_raw_bytes:,} 字节 ({total_raw_bytes / 1024:.1f} KB)")

        # 归档压缩
        t0 = time.perf_counter()
        archive_size = gwr.wither_dir(src_dir, archive_file)
        t_wither = time.perf_counter() - t0
        print(f"  归档大小: {archive_size:,} 字节, 压缩比: {total_raw_bytes / archive_size:.2f}:1, 归档耗时: {t_wither:.3f}s")

        # 解包还原
        t1 = time.perf_counter()
        entry_count = gwr.grow_dir(archive_file, dst_dir)
        t_grow = time.perf_counter() - t1
        print(f"  解包条目数: {entry_count}, 解包耗时: {t_grow:.3f}s")

        # 验证空目录保留
        assert (dst_dir / "empty_subfolder").is_dir(), "空目录还原丢失！"

        # 逐文件 SHA-256 校验
        for rel, expected_hash in src_hashes.items():
            restored_file = dst_dir / Path(rel)
            assert restored_file.is_file(), f"还原文件缺失: {rel}"
            actual_hash = sha256_of_file(restored_file)
            assert actual_hash == expected_hash, f"文件 {rel} 哈希校验失败！"

        print("  所有混合文件逐位哈希校验 100% 通过！空子目录结构完整保留。")


if __name__ == "__main__":
    test_real_large_image()
    test_real_audio_wav()
    test_real_source_and_markdown()
    test_real_mixed_directory_archive()
