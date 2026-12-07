"""16 位支持验证：位平面拆分（hi=v>>8, lo=v&255）在真实/合成 uint16 数据上的表现。

数据：
    cells3d  (60, 2, 256, 256) uint16  真实显微图像，取若干切片（通道 0/1）
    合成平滑渐变 512×512 uint16（公式级，应接近极高压缩比）
    合成白噪声   512×512 uint16（应接近 1.0×）

对比：
    gwr16 / 原始字节（raw）
    gwr16 / zlib.compress(arr.tobytes(), 9)
    gwr16 / 16 位灰度 PNG（Pillow，mode I;16）
    8 位截断（arr >> 8）作为“丢数据”的参照：体积与误差（MAE/RMSE/PSNR）
    hi / lo 两个位平面各自的字节数与占比

运行：python experiments/validate_bitdepth16.py
输出：results/v4/bitdepth16.json
"""
import io
import json
import math
import os
import struct
import sys
import time
import zlib

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gwr import v3                       # noqa: E402

OUT = os.path.join(ROOT, "results", "v4", "bitdepth16.json")
HDRH = "<BBHHB"


def zlib_bytes(a):
    return len(zlib.compress(a.tobytes(), 9))


def png16_bytes(a):
    im = Image.fromarray(a)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return len(buf.getvalue()), im.mode


def split_sizes(blob):
    """解析 GWRH 头，返回位深、通道与 hi/lo 平面码流字节（含各平面 v3 头）。"""
    hs = struct.calcsize(HDRH)
    bits, dtype, h, w, C = struct.unpack(HDRH, blob[4:4 + hs])
    off = 4 + hs
    n = 2 * C
    lens = struct.unpack(f"<{n}I", blob[off:off + 4 * n])
    off += 4 * n
    return {
        "bits": bits, "channels": C,
        "hi_bytes": int(sum(lens[0::2])), "lo_bytes": int(sum(lens[1::2])),
        "header_bytes": off,
    }


def measure(name, a):
    a = np.ascontiguousarray(a)
    assert a.dtype == np.uint16
    h, w = a.shape[:2]
    raw = a.nbytes
    t0 = time.time()
    blob = v3.wither(a)
    enc_s = time.time() - t0
    t0 = time.time()
    rec = v3.grow(blob)
    dec_s = time.time() - t0
    ok = rec.dtype == np.uint16 and rec.shape == a.shape and bool((rec == a).all())

    z = zlib_bytes(a)
    png, png_mode = png16_bytes(a)

    trunc = (a >> 8).astype(np.uint8)
    tblob = v3.wither(trunc)
    trec = v3.grow(tblob)
    t_ok = bool((trec == trunc).all())
    err = a.astype(np.int64) - (trunc.astype(np.uint16) << 8).astype(np.int64)
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err.astype(np.float64) ** 2).mean()))
    psnr = 99.0 if rmse == 0 else 20 * math.log10(65535.0 / rmse)

    parts = split_sizes(blob)
    body = len(blob) - parts["header_bytes"]
    return {
        "name": name, "shape": list(a.shape), "dtype": "uint16",
        "raw_bytes": int(raw),
        "gwr16_bytes": int(len(blob)),
        "gwr16_bpp": round(len(blob) * 8 / (h * w), 4),
        "ratio_vs_raw": round(raw / len(blob), 4),
        "zlib_bytes": int(z),
        "ratio_zlib_over_gwr": round(z / len(blob), 4),
        "png16_bytes": int(png),
        "png_mode": png_mode,
        "ratio_png_over_gwr": round(png / len(blob), 4),
        "trunc8_gwr_bytes": int(len(tblob)),
        "trunc8_ratio_vs_raw": round(raw / len(tblob), 4),
        "trunc8_mae": round(mae, 3),
        "trunc8_rmse": round(rmse, 3),
        "trunc8_psnr_db": round(psnr, 3),
        "trunc8_roundtrip": t_ok,
        "bitdepth_header": parts["bits"],
        "channels": parts["channels"],
        "hi_bytes": parts["hi_bytes"],
        "lo_bytes": parts["lo_bytes"],
        "hi_share": round(parts["hi_bytes"] / body, 4),
        "lo_share": round(parts["lo_bytes"] / body, 4),
        "hi_ratio": round((h * w) / parts["hi_bytes"], 4),
        "lo_ratio": round((h * w) / parts["lo_bytes"], 4),
        "roundtrip": ok,
        "enc_s": round(enc_s, 3), "dec_s": round(dec_s, 3),
    }


def geo(vals):
    return float(np.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def main():
    from skimage.data import cells3d
    vol = cells3d()                                    # (60, 2, 256, 256) uint16
    slices = [(1, 10), (1, 30), (1, 50), (0, 30)]
    real = [measure(f"cells3d_ch{ch}_z{z}", vol[z, ch]) for ch, z in slices]

    n = 512
    y, x = np.mgrid[0:n, 0:n]
    smooth = np.rint((x + y) * 65535.0 / (2 * (n - 1))).clip(0, 65535).astype(np.uint16)
    noise = np.random.default_rng(2026).integers(0, 65536, (n, n), dtype=np.uint16)
    syn = [measure("synthetic_smooth", smooth), measure("synthetic_noise", noise)]

    real_ok = all(r["roundtrip"] for r in real)
    out = {
        "codec": "gwr.v3 位平面拆分（GWRH）",
        "format": {
            "magic": "GWRH",
            "header": "bits(u1) dtype(u1=uint16) h(u2) w(u2) C(u1) + 2C×len(u4) + 各平面 GWR3 码流",
            "planes": "hi=(v>>8)&255, lo=v&255；重建 v=(hi<<8)|lo",
        },
        "cells3d": real,
        "summary": {
            "slices": len(real),
            "all_roundtrip": real_ok,
            "total_raw": int(sum(r["raw_bytes"] for r in real)),
            "total_gwr16": int(sum(r["gwr16_bytes"] for r in real)),
            "total_zlib": int(sum(r["zlib_bytes"] for r in real)),
            "total_png16": int(sum(r["png16_bytes"] for r in real)),
            "geo_ratio_vs_raw": round(geo([r["ratio_vs_raw"] for r in real]), 4),
            "geo_zlib_over_gwr": round(geo([r["ratio_zlib_over_gwr"] for r in real]), 4),
            "geo_png_over_gwr": round(geo([r["ratio_png_over_gwr"] for r in real]), 4),
            "mean_hi_share": round(float(np.mean([r["hi_share"] for r in real])), 4),
            "mean_lo_share": round(float(np.mean([r["lo_share"] for r in real])), 4),
            "mean_trunc8_rmse": round(float(np.mean([r["trunc8_rmse"] for r in real])), 3),
            "mean_trunc8_psnr_db": round(float(np.mean([r["trunc8_psnr_db"] for r in real])), 3),
        },
        "synthetic": syn,
        "all_roundtrip": real_ok and all(s["roundtrip"] for s in syn),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"{'case':22s} {'raw':>8s} {'gwr16':>8s} {'ratio':>6s} {'zlib/g':>7s} "
          f"{'png/g':>7s} {'hi%':>5s} {'lo%':>5s} {'rt':>3s}")
    for r in real + syn:
        print(f"{r['name']:22s} {r['raw_bytes']:8d} {r['gwr16_bytes']:8d} "
              f"{r['ratio_vs_raw']:6.2f} {r['ratio_zlib_over_gwr']:7.2f} "
              f"{r['ratio_png_over_gwr']:7.2f} {100 * r['hi_share']:5.1f} "
              f"{100 * r['lo_share']:5.1f} {str(r['roundtrip']):>3s}")
    print("summary:", json.dumps(out["summary"], ensure_ascii=False))
    print("all_roundtrip:", out["all_roundtrip"], "->", OUT)


if __name__ == "__main__":
    main()
