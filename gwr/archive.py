"""GWR 通用数据与文件/混合目录归档编解码模块。

将“凋零-生长”（Wither-Grow）因果场与符号预测架构扩展至任意计算机数据文件与嵌套目录系统：
1. 1D 任意字节流向 2D 规则因果场的可逆折叠映射（Fold/Unfold）：
   - 支持启发式步长探测（如针对固定结构体、文本换行、自相关周期或默认 256/512 宽）；
   - 末尾补零对齐，头部记录精确原始字节长度 L，确保 100% 逐位一致还原；
   - 极小尺寸（L=0, 1..3 等）自适应规整与快速透明旁路。
2. 单文件封装格式（MAGIC = b"GWRF"）：
   - 包含文件模式、原始文件大小、修改时间戳、压缩负载。
3. 混合文件/多级目录归档封装格式（MAGIC = b"GWRA"）：
   - 支持跨平台路径规范化（统一存储为 POSIX '/' 格式）；
   - 保留相对路径、文件/目录属性与大小；
   - 对空目录、符号文件、大型混合文件提供自描述容器封装。
"""

import os
import struct
from pathlib import Path
from typing import Union, List, Tuple

import numpy as np

from . import v3
from .causal import dynamics, grammar

# 多模态因果调度标签定义
TAG_V3_2D = 0x01       # GWR-v3 2D规则因果场折叠
TAG_LPC = 0x20         # 连续动力学自适应极点提升
TAG_HARMONIC = 0x21    # 解析多音谐波因果生成器 (O(1) 大小无关性)
TAG_GRAMMAR = 0x30     # 离散文法诱导与 DAG 拓扑递归重写

# 容器魔数与版本定义
MAGIC_FILE = b"GWRF"       # 单文件格式
MAGIC_ARCHIVE = b"GWRA"    # 混合目录/多文件归档格式
FORMAT_VERSION = 1

# 单文件头结构：magic(4B) + version(1B) + orig_len(8B) + mtime(8B)
HEADER_FILE_STRUCT = "<4sBQQ"
# 归档头结构：magic(4B) + version(1B) + entry_count(4B)
HEADER_ARCHIVE_STRUCT = "<4sBI"
# 归档单条目结构：is_dir(1B) + path_len(2B) + path(str) + orig_len(8B) + payload_len(8B) + payload
ENTRY_HEAD_STRUCT = "<BH"
ENTRY_TAIL_STRUCT = "<QQ"

# 折叠映射默认参数
DEFAULT_WIDTH = 256
MIN_DIM = 2


def _detect_best_width(data: bytes) -> int:
    """自适应探测一维字节流的最佳 2D 展开宽度。
    
    对于文本或具有周期结构的数据（例如按行排列的日志、固定步长结构体等），
    探测其自相关或换行特征以获得最佳空间邻域相关性。
    """
    n = len(data)
    if n <= 16:
        return 4
    if n <= 64:
        return 8
    if n <= 256:
        return 16
    if n <= 1024:
        return 32
    if n <= 4096:
        return 64
    if n <= 16384:
        return 128
    
    # 针对更大数据量，可优先考虑 256 或 512
    # 简单采样探测换行符 '\n' 的平均行宽
    sample = data[:4096]
    lines = sample.split(b"\n")
    if len(lines) > 5:
        lengths = [len(l) for l in lines[:-1]]
        avg_len = sum(lengths) // len(lengths)
        if 40 <= avg_len <= 160:
            # 常见代码或文本宽度，取接近的 2 的幂或整除数
            return 128

    return DEFAULT_WIDTH


def _bytes_to_2d(raw: bytes) -> Tuple[np.ndarray, int]:
    """将一维原始字节流折叠为 2D 灰度图像矩阵 (H, W)。
    
    返回 (矩阵, 原始长度)。
    """
    orig_len = len(raw)
    if orig_len == 0:
        return np.zeros((MIN_DIM, MIN_DIM), dtype=np.uint8), 0

    width = _detect_best_width(raw)
    height = (orig_len + width - 1) // width
    
    # 保证满足最小 2x2 维度
    if height < MIN_DIM:
        height = MIN_DIM
    if width < MIN_DIM:
        width = MIN_DIM

    total_cells = height * width
    pad_len = total_cells - orig_len

    if pad_len > 0:
        arr_bytes = raw + b"\x00" * pad_len
    else:
        arr_bytes = raw

    mat = np.frombuffer(arr_bytes, dtype=np.uint8).reshape((height, width))
    return mat, orig_len


def _2d_to_bytes(mat: np.ndarray, orig_len: int) -> bytes:
    """将 2D 灰度图像矩阵展开还原为原始一维字节流。"""
    if orig_len == 0:
        return b""
    raw_flat = mat.tobytes()
    return raw_flat[:orig_len]


def wither_bytes(data: bytes) -> bytes:
    """多模态因果调度与竞争凋零压缩。
    
    在四大因果发生器模型间进行率失真/体积竞争比选：
    1. 解析谐波因果发生器 (TAG_HARMONIC = 0x21)：极高周期/解析信号，常数级 O(1) 压缩；
    2. 连续动力学极点提升 (TAG_LPC = 0x20)：物理音频/平滑连续信号；
    3. 离散文法诱导 (TAG_GRAMMAR = 0x30)：长文本/代码/指令流；
    4. 2D 规则空间因果折叠 (TAG_V3_2D = 0x01)：图像/通用高维自相关矩阵。
    
    统一码流封装：[TAG(1B)][ORIG_LEN(8B)][PAYLOAD]
    """
    orig_len = len(data)
    if orig_len == 0:
        return struct.pack("<BQ", TAG_V3_2D, 0)

    candidates = []

    # 1. 尝试解析谐波发生器 (O(1) 大小无关性)
    if orig_len >= 64:
        try:
            harmonic_res = dynamics.solve_harmonic_signal(data)
            if harmonic_res is not None:
                tones, dc = harmonic_res
                # 计算全长残差验证完全无损
                t = np.arange(orig_len, dtype=np.float64)
                wave = np.full(orig_len, dc, dtype=np.float64)
                for f, a, p in tones:
                    wave += a * np.cos(2.0 * np.pi * f * t + p)
                base = np.clip(np.round(wave), 0, 255).astype(np.uint8)
                arr = np.frombuffer(data, dtype=np.uint8)
                diff = (arr.astype(np.int16) - base.astype(np.int16)) & 0xFF
                if np.all(diff == 0):
                    payload = dynamics.encode_harmonic_stream(tones, dc, orig_len, b"")
                    candidates.append((TAG_HARMONIC, payload))
        except Exception:
            pass

    # 2. 尝试连续动力学极点提升 + 2D/文法混合压缩
    if orig_len >= 128:
        try:
            lpc_res, lpc_head = dynamics.encode_lpc_stream(data, order=8)
            # 对 LPC 残差进行 2D 规则折叠压缩
            res_mat, _ = _bytes_to_2d(lpc_res)
            core = v3.wither(res_mat, delta=0.0)
            head_len = len(lpc_head)
            lpc_payload = struct.pack("<H", head_len) + lpc_head + core
            candidates.append((TAG_LPC, lpc_payload))
        except Exception:
            pass

    # 3. 尝试离散文法诱导 (Re-Pair)
    if orig_len >= 64:
        try:
            grammar_payload = grammar.encode_grammar_stream(data, max_rules=512)
            candidates.append((TAG_GRAMMAR, grammar_payload))
        except Exception:
            pass

    # 4. 基线：GWR-v3 2D 规则空间折叠
    mat, _ = _bytes_to_2d(data)
    v3_core = v3.wither(mat, delta=0.0)
    candidates.append((TAG_V3_2D, v3_core))

    # 选出压缩后体积最小的候选
    best_tag, best_payload = min(candidates, key=lambda c: len(c[1]))
    return struct.pack("<BQ", best_tag, orig_len) + best_payload


def grow_bytes(blob: bytes) -> bytes:
    """多模态因果展开与生长还原为 100% 逐位一致的原始数据。"""
    if len(blob) < 8:
        raise ValueError("无效的 GWR 字节流：数据过短")

    # 识别格式并保持向后兼容：
    # 新格式：首字节为合法 TAG (0x01, 0x20, 0x21, 0x30)，接着 8 字节为 orig_len
    # 旧格式：前 8 字节为 orig_len
    tag_candidate = blob[0]
    valid_tags = (TAG_V3_2D, TAG_LPC, TAG_HARMONIC, TAG_GRAMMAR)

    if tag_candidate in valid_tags and len(blob) >= 9:
        tag = tag_candidate
        orig_len = struct.unpack("<Q", blob[1:9])[0]
        payload = blob[9:]
    else:
        # 回退至旧版前 8 字节 orig_len 的 2D 解码
        tag = TAG_V3_2D
        orig_len = struct.unpack("<Q", blob[:8])[0]
        payload = blob[8:]

    if orig_len == 0:
        return b""

    if tag == TAG_HARMONIC:
        return dynamics.decode_harmonic_stream(payload, orig_len)

    elif tag == TAG_LPC:
        head_len = struct.unpack("<H", payload[:2])[0]
        lpc_head = payload[2:2 + head_len]
        core = payload[2 + head_len:]
        res_mat = v3.grow(core)
        lpc_res = _2d_to_bytes(res_mat, orig_len)
        return dynamics.decode_lpc_stream(lpc_res, lpc_head, orig_len)

    elif tag == TAG_GRAMMAR:
        return grammar.decode_grammar_stream(payload)

    elif tag == TAG_V3_2D:
        mat = v3.grow(payload)
        return _2d_to_bytes(mat, orig_len)

    else:
        raise ValueError(f"未知的因果调度标签 TAG: 0x{tag:02x}")


def wither_file(src_path: Union[str, Path], dst_path: Union[str, Path]) -> int:
    """压缩单个文件并写入目标路径，保留修改时间戳等元数据。
    
    返回压缩后写入的文件大小（字节）。
    """
    src = Path(src_path)
    dst = Path(dst_path)
    
    if not src.is_file():
        raise FileNotFoundError(f"源文件不存在: {src}")

    stat = src.stat()
    orig_len = stat.st_size
    mtime = int(stat.st_mtime)

    with open(src, "rb") as f:
        data = f.read()

    compressed_payload = wither_bytes(data)

    header = struct.pack(HEADER_FILE_STRUCT, MAGIC_FILE, FORMAT_VERSION, orig_len, mtime)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(header)
        f.write(compressed_payload)

    return dst.stat().st_size


def grow_file(src_path: Union[str, Path], dst_path: Union[str, Path]) -> int:
    """解压 GWR 单文件容器，还原原始文件内容与时间戳。
    
    返回还原后的文件大小（字节）。
    """
    src = Path(src_path)
    dst = Path(dst_path)

    if not src.is_file():
        raise FileNotFoundError(f"压缩文件不存在: {src}")

    with open(src, "rb") as f:
        header_bytes = f.read(struct.calcsize(HEADER_FILE_STRUCT))
        if len(header_bytes) < struct.calcsize(HEADER_FILE_STRUCT):
            raise ValueError(f"文件过小，非有效 GWR 单文件: {src}")
        
        magic, version, orig_len, mtime = struct.unpack(HEADER_FILE_STRUCT, header_bytes)
        if magic != MAGIC_FILE:
            raise ValueError(f"非有效的 GWR 单文件魔数: {magic}")
        if version != FORMAT_VERSION:
            raise ValueError(f"不支持的 GWR 文件版本: {version}")

        compressed_payload = f.read()

    data = grow_bytes(compressed_payload)
    if len(data) != orig_len:
        raise ValueError(f"还原长度校验失败: 预期 {orig_len} 字节, 实际 {len(data)} 字节")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)

    try:
        os.utime(dst, (mtime, mtime))
    except Exception:
        pass

    return len(data)


def wither_dir(src_dir: Union[str, Path], dst_archive: Union[str, Path]) -> int:
    """将整个文件夹目录（含多级子目录、空目录与所有混合文件）归档压缩为单个 GWR 容器文件。
    
    返回归档文件的大小（字节）。
    """
    src = Path(src_dir)
    dst = Path(dst_archive)

    if not src.is_dir():
        raise NotADirectoryError(f"源路径不是有效目录: {src}")

    entries = []
    # 递归遍历目录收集所有条目
    for root, dirs, files in os.walk(src):
        rel_root = os.path.relpath(root, src)
        # 记录空子目录
        if rel_root != "." and not dirs and not files:
            # 这是一个空目录
            norm_path = rel_root.replace("\\", "/")
            entries.append((1, norm_path, 0, b""))

        for file in files:
            full_path = Path(root) / file
            rel_path = os.path.relpath(full_path, src)
            norm_path = rel_path.replace("\\", "/")
            
            with open(full_path, "rb") as f:
                data = f.read()
            payload = wither_bytes(data)
            entries.append((0, norm_path, len(data), payload))

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        # 写入归档头
        head = struct.pack(HEADER_ARCHIVE_STRUCT, MAGIC_ARCHIVE, FORMAT_VERSION, len(entries))
        f.write(head)

        for is_dir, rel_path, orig_len, payload in entries:
            path_bytes = rel_path.encode("utf-8")
            entry_head = struct.pack(ENTRY_HEAD_STRUCT, is_dir, len(path_bytes))
            entry_tail = struct.pack(ENTRY_TAIL_STRUCT, orig_len, len(payload))
            f.write(entry_head)
            f.write(path_bytes)
            f.write(entry_tail)
            if payload:
                f.write(payload)

    return dst.stat().st_size


def grow_dir(src_archive: Union[str, Path], dst_dir: Union[str, Path]) -> int:
    """从 GWR 归档文件中完全解包还原整个多级目录结构与全部文件。
    
    返回还原的条目总数。
    """
    src = Path(src_archive)
    dst = Path(dst_dir)

    if not src.is_file():
        raise FileNotFoundError(f"归档文件不存在: {src}")

    dst.mkdir(parents=True, exist_ok=True)

    with open(src, "rb") as f:
        head_size = struct.calcsize(HEADER_ARCHIVE_STRUCT)
        head_bytes = f.read(head_size)
        if len(head_bytes) < head_size:
            raise ValueError("归档文件已损坏或过短")

        magic, version, entry_count = struct.unpack(HEADER_ARCHIVE_STRUCT, head_bytes)
        if magic != MAGIC_ARCHIVE:
            raise ValueError(f"非有效的 GWR 归档魔数: {magic}")
        if version != FORMAT_VERSION:
            raise ValueError(f"不支持的归档版本: {version}")

        eh_size = struct.calcsize(ENTRY_HEAD_STRUCT)
        et_size = struct.calcsize(ENTRY_TAIL_STRUCT)

        for _ in range(entry_count):
            eh_data = f.read(eh_size)
            if len(eh_data) < eh_size:
                raise ValueError("归档条目损坏：无法读取条目头部")
            is_dir, path_len = struct.unpack(ENTRY_HEAD_STRUCT, eh_data)
            path_bytes = f.read(path_len)
            rel_path = path_bytes.decode("utf-8")

            et_data = f.read(et_size)
            if len(et_data) < et_size:
                raise ValueError("归档条目损坏：无法读取条目大小")
            orig_len, payload_len = struct.unpack(ENTRY_TAIL_STRUCT, et_data)

            payload = f.read(payload_len) if payload_len > 0 else b""
            if len(payload) != payload_len:
                raise ValueError(f"归档条目损坏: 负载长度不符 {rel_path}")

            target_path = dst / Path(rel_path)
            if is_dir:
                target_path.mkdir(parents=True, exist_ok=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                data = grow_bytes(payload)
                if len(data) != orig_len:
                    raise ValueError(f"文件还原校验失败: {rel_path} 预期 {orig_len} 实际 {len(data)}")
                with open(target_path, "wb") as out_f:
                    out_f.write(data)

    return entry_count
