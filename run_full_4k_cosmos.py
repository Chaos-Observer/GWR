"""测试真实完整 4K 壁纸 (3840x2160) 的 Cosmos 模式千倍极限压缩与重构。
整图测试，不做任何切片裁剪，并输出完整对比图像。
"""

import os
import sys
import time
import numpy as np
from PIL import Image

from gwr.engine import wither_causal, grow_causal

def compute_psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)

def compute_ssim(a, b):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = a.astype(np.float64)
    img2 = b.astype(np.float64)
    mu1 = img1.mean()
    mu2 = img2.mean()
    sigma1_sq = ((img1 - mu1) ** 2).mean()
    sigma2_sq = ((img2 - mu2) ** 2).mean()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim)

def run():
    img_path = r"C:\Windows\Web\Screen\img100.jpg"
    out_dir = r"e:\other\Grow-Wintered\output_comparisons"
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("  完整 4K 风景图 (3840x2160) 极限压缩测试 (Cosmos 模式)")
    print("=" * 70)

    t0 = time.time()
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    h, w, c = arr.shape
    raw_size = arr.nbytes
    print(f"1. 成功加载完整原图: {w}x{h}x{c}, 原始未经压缩大小 = {raw_size:,} 字节 ({raw_size / 1024 / 1024:.2f} MB)")

    # 运行 Cosmos 模式 (Layer 0 连续流形宏观场 + Layer 1 微观 Gabor 发生器 + Layer 2 GRF 方差引导场)
    # 块尺寸设为 128x128，方差网格为 30x17，整体码流极度紧凑
    print("\n2. 开始全图因果场凋零编码 (Wither Causal)...")
    t_enc_start = time.time()
    stream = wither_causal(
        arr,
        mode="cosmos",
        num_macro_atoms=64,
        num_gabor_components=4,
        grf_block_size=128,
        subsample_stride=32
    )
    t_enc = time.time() - t_enc_start
    stream_size = len(stream)
    cr = raw_size / stream_size
    bpp = stream_size * 8 / (w * h)
    print(f"   - 编码完成! 耗时: {t_enc:.2f} 秒")
    print(f"   - 原始大小: {raw_size:,} 字节 ({raw_size / 1024 / 1024:.2f} MB)")
    print(f"   - 压缩码流大小: {stream_size:,} 字节 ({stream_size / 1024:.2f} KB)")
    print(f"   - 极限压缩比: {cr:.2f} : 1")
    print(f"   - 码率: {bpp:.4f} bpp")

    # 解码生长重构
    print("\n3. 开始全图因果场解码生长 (Grow Causal)...")
    t_dec_start = time.time()
    recon = grow_causal(stream)
    t_dec = time.time() - t_dec_start
    print(f"   - 解码完成! 耗时: {t_dec:.2f} 秒, 还原尺寸: {recon.shape}")

    # 计算全局指标
    print("\n4. 评估还原质量指标...")
    psnr_val = compute_psnr(arr, recon)
    ssim_val = compute_ssim(arr, recon)
    print(f"   - 全局 PSNR: {psnr_val:.2f} dB")
    print(f"   - 全局 SSIM: {ssim_val:.4f}")

    # 保存全分辨率重构图和原图以及差值图
    print("\n5. 保存生成图像结果...")
    recon_path = os.path.join(out_dir, "scenery_4k_cosmos_recon_3840x2160.jpg")
    diff_path = os.path.join(out_dir, "scenery_4k_diff_amplified_3840x2160.jpg")
    orig_copy_path = os.path.join(out_dir, "scenery_4k_original_3840x2160.jpg")

    # 保存原始参考图
    img.save(orig_copy_path, quality=95)
    # 保存重构图
    Image.fromarray(recon).save(recon_path, quality=95)
    # 保存差值放大图 (x3)
    diff = np.clip(np.abs(arr.astype(np.int32) - recon.astype(np.int32)) * 3, 0, 255).astype(np.uint8)
    Image.fromarray(diff).save(diff_path, quality=95)

    print(f"   - 原始全图保存至: {orig_copy_path}")
    print(f"   - 重构全图保存至: {recon_path}")
    print(f"   - 差异全图保存至: {diff_path}")
    print("\n测试全流程圆满完成!")

if __name__ == "__main__":
    run()
