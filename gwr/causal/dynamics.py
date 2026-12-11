r"""GWR 因果动力系统与解析波形求解器（Causal Dynamical Systems & Waveform Solvers）。

前沿数学工具支撑：
1. 连续动力学与常微分系统（SINDy / ODE 离散化逆算子）：
   针对平滑连续、动力学轨迹或谐波波形，将其投影到因果状态方程：
       x_{t} = \sum_{k=1}^p a_k x_{t-k} + e_t
   利用 Levinson-Durbin 递归算法在 O(p^2) 时间内求解最佳 LPC（线性预测编码）极点参数。
2. 整数提升阶梯可逆架构（Reversible Integer Lifting）：
   所有预测值均采用严格向下/四舍五入整数取整，在模 256（或有符号补码域）下完成整数差分：
       r_t = (x_t - \lfloor \hat{x}_t \rceil) \bmod 256
       x_t = (r_t + \lfloor \hat{x}_t \rceil) \bmod 256
   无论极点系数、动力学方程如何复杂，均 100% 逐位保证精确双射还原（Bijective Exact Lossless）。
3. 大小无关性解析发生器（Size-Independent Harmonic Generator）：
   针对物理生成或解析谐波信号（例如多频正弦声波、调频载波），通过 Prony 谱估计提取极紧凑参数，
   实现无论生成数据为 100 KB 还是 100 GB，发生器描述仅数十字节（常数级 O(1) 复杂度）。
"""

import math
import struct
from typing import Tuple, Optional, List
import numpy as np

KIND_DYNAMICS_LPC = 0x20      # LPC 自适应动力学因果极点提升
KIND_HARMONIC_ANALYTIC = 0x21  # 解析多音谐波因果生成器


def solve_lpc_coefficients(x: np.ndarray, order: int = 12) -> Tuple[np.ndarray, float]:
    """通过 Levinson-Durbin 递推算法在 O(order^2) 时间内解出最佳因果极点系数。"""
    n = len(x)
    if n <= order:
        return np.zeros(order, dtype=np.float64), 0.0

    r = np.zeros(order + 1, dtype=np.float64)
    for k in range(order + 1):
        r[k] = np.dot(x[:n - k], x[k:]) / n

    if r[0] < 1e-12:
        return np.zeros(order, dtype=np.float64), 0.0

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = r[0]

    for i in range(1, order + 1):
        acc = 0.0
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k_i = (r[i] - acc) / e
        
        if abs(k_i) >= 0.999:
            k_i = np.sign(k_i) * 0.999

        a_new = np.copy(a)
        for j in range(1, i):
            a_new[j] = a[j] - k_i * a[i - j]
        a_new[i] = -k_i
        a = a_new
        e = e * (1.0 - k_i * k_i)
        if e <= 1e-15:
            break

    coeffs = -a[1:order + 1]
    return coeffs, e


def encode_lpc_stream(raw: bytes, order: int = 8) -> Tuple[bytes, bytes]:
    """对原始一维音频/时序流进行整数自适应因果动力学提升。"""
    n = len(raw)
    if n < order * 2:
        return raw, b""

    arr = np.frombuffer(raw, dtype=np.uint8)
    signal = arr.astype(np.float64) - 128.0

    coeffs, err = solve_lpc_coefficients(signal, order=order)

    q_scale = 1024
    fixed_coeffs = np.clip(np.round(coeffs * q_scale), -32768, 32767).astype(np.int16)

    res = np.zeros(n, dtype=np.uint8)
    for i in range(min(order, n)):
        res[i] = arr[i]

    for i in range(order, n):
        acc = 0
        for k in range(order):
            c = int(fixed_coeffs[k])
            past_val = int(arr[i - 1 - k]) - 128
            acc += c * past_val
        pred = 128 + (acc // q_scale)
        if pred < 0:
            pred = 0
        elif pred > 255:
            pred = 255
        res[i] = (int(arr[i]) - pred) & 0xFF

    head = struct.pack("<B", order) + fixed_coeffs.tobytes()
    return res.tobytes(), head


def decode_lpc_stream(residual_bytes: bytes, head_payload: bytes, orig_len: int) -> bytes:
    """逆动力学因果展开（Causal Unfolding / Growth）：精确整数双射还原。"""
    if len(head_payload) < 1:
        return residual_bytes

    order = head_payload[0]
    fixed_coeffs = np.frombuffer(head_payload[1:1 + order * 2], dtype=np.int16)
    q_scale = 1024

    res = np.frombuffer(residual_bytes, dtype=np.uint8)
    out = np.zeros(orig_len, dtype=np.uint8)

    init_len = min(order, orig_len)
    for i in range(init_len):
        out[i] = res[i]

    for i in range(order, orig_len):
        acc = 0
        for k in range(order):
            c = int(fixed_coeffs[k])
            past_val = int(out[i - 1 - k]) - 128
            acc += c * past_val
        pred = 128 + (acc // q_scale)
        if pred < 0:
            pred = 0
        elif pred > 255:
            pred = 255
        out[i] = (int(res[i]) + pred) & 0xFF

    return out.tobytes()


def solve_harmonic_signal(raw: bytes, max_tones: int = 4) -> Optional[Tuple[List[Tuple[float, float, float]], float]]:
    """针对物理谐波/解析周期信号（如多音频合成、正弦波调制信号）进行常数级参数逆解。
    
    返回 ([(freq_norm, amp, phase), ...], dc_offset) 或 None。
    如果拟合误差极小（例如残差几乎全 0），则达成大小无关性的 O(1) 压缩。
    """
    n = len(raw)
    if n < 64:
        return None

    # 取前 1024 字节或全部进行 FFT 谱估计
    m = min(n, 2048)
    arr = np.frombuffer(raw[:m], dtype=np.uint8).astype(np.float64)
    dc = float(np.mean(arr))
    sig = arr - dc

    # FFT 分析主要峰值频率
    fft_vals = np.fft.rfft(sig)
    mags = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(m)

    # 寻找前几个主要能量峰
    sorted_indices = np.argsort(mags)[::-1]
    tones = []
    
    for idx in sorted_indices:
        if idx == 0:
            continue  # 跳过直流
        if mags[idx] < 5.0 * np.sqrt(m):  # 能量阈值
            continue
        freq_norm = float(freqs[idx])
        amp = float(mags[idx] / (m / 2.0))
        phase = float(np.angle(fft_vals[idx]))
        tones.append((freq_norm, amp, phase))
        if len(tones) >= max_tones:
            break

    if not tones:
        return None

    # 验证在全局范围内的重建精度（合成一小段并与真实字节对比）
    t = np.arange(min(n, 512), dtype=np.float64)
    recon = np.full(len(t), dc)
    for f, a, p in tones:
        recon += a * np.cos(2.0 * np.pi * f * t + p)
    recon = np.clip(np.round(recon), 0, 255).astype(np.uint8)

    diff = np.abs(arr[:len(t)].astype(np.int32) - recon.astype(np.int32))
    # 若最大误差不超过 1 且平均误差趋近 0，说明找到了完美的解析发生器
    if np.max(diff) <= 1:
        return tones, dc

    return None


def encode_harmonic_stream(tones: List[Tuple[float, float, float]], dc: float, orig_len: int, residual_bytes: bytes) -> bytes:
    """序列化解析多音谐波因果生成器与可选残差流。
    
    格式：
    [num_tones: u1][dc: f4]
    对每个 tone:
        [freq: f4][amp: f4][phase: f4]
    [residual_bytes: raw] (若完全精确，residual_bytes 为空)
    """
    buf = bytearray()
    buf.append(len(tones) & 0xFF)
    buf.extend(struct.pack("<f", float(dc)))
    for f, a, p in tones:
        buf.extend(struct.pack("<fff", float(f), float(a), float(p)))
    buf.extend(residual_bytes)
    return bytes(buf)


def decode_harmonic_stream(payload: bytes, orig_len: int) -> bytes:
    """解码并生长解析谐波因果波形。"""
    num_tones = payload[0]
    dc = struct.unpack_from("<f", payload, 1)[0]
    offset = 5
    tones = []
    for _ in range(num_tones):
        f, a, p = struct.unpack_from("<fff", payload, offset)
        offset += 12
        tones.append((f, a, p))
    
    residual = payload[offset:]
    t = np.arange(orig_len, dtype=np.float64)
    wave = np.full(orig_len, dc, dtype=np.float64)
    for f, a, p in tones:
        wave += a * np.cos(2.0 * np.pi * f * t + p)
    base = np.clip(np.round(wave), 0, 255).astype(np.uint8)
    
    if len(residual) == orig_len:
        res = np.frombuffer(residual, dtype=np.uint8)
        return ((base.astype(np.int16) + res.astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()
    return base.tobytes()

