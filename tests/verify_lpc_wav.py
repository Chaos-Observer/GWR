import struct
import numpy as np
from pathlib import Path
from gwr.causal.dynamics import solve_lpc_coefficients, encode_lpc_stream, decode_lpc_stream

wav_path = Path("c:/windows/media/Ring05.wav")
if not wav_path.exists():
    print("WAV does not exist")
    exit(0)

with open(wav_path, "rb") as f:
    raw = f.read()

print("WAV total size:", len(raw))
# 检查 WAV 头部
if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
    # 提取 fmt 和 data chunk
    # PCM 通常是 16-bit little-endian
    channels = int.from_bytes(raw[22:24], "little")
    sample_rate = int.from_bytes(raw[24:28], "little")
    bits_per_sample = int.from_bytes(raw[34:36], "little")
    print(f"Channels: {channels}, Sample Rate: {sample_rate}, Bits: {bits_per_sample}")

# 测试 LPC 提升编码
residual, head = encode_lpc_stream(raw, order=8)
restored = decode_lpc_stream(residual, head, len(raw))

print("Exact roundtrip match:", raw == restored)
print("Residual size:", len(residual), "Head size:", len(head))
