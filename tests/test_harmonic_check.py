import struct
import numpy as np
from gwr.causal import dynamics

# 生成一个解析双音信号，长度 65536
orig_len = 65536
t = np.arange(orig_len, dtype=np.float64)
f1 = 7.0 / 256.0  # 周期是 256/7
f2 = 19.0 / 512.0
wave = 128.0 + 50.0 * np.cos(2.0 * np.pi * f1 * t + 0.3) + 30.0 * np.cos(2.0 * np.pi * f2 * t + 1.2)
data = np.clip(np.round(wave), 0, 255).astype(np.uint8).tobytes()

sol = dynamics.solve_harmonic_signal(data)
print("sol:", sol is not None)
if sol:
    tones, dc = sol
    print(f"tones: {tones}, dc: {dc}")
    # 生成波形对比
    t = np.arange(orig_len, dtype=np.float64)
    w = np.full(orig_len, dc, dtype=np.float64)
    for f, a, p in tones:
        w += a * np.cos(2.0 * np.pi * f * t + p)
    b = np.clip(np.round(w), 0, 255).astype(np.uint8)
    arr = np.frombuffer(data, dtype=np.uint8)
    diff = (arr.astype(np.int16) - b.astype(np.int16)) & 0xFF
    max_d = np.max(np.abs(arr.astype(np.int16) - b.astype(np.int16)))
    print("max_diff:", max_d, "exact match:", np.all(diff == 0))
