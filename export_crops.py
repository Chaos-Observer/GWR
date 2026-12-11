"""测试并导出原图与 Cosmos 模式重构对比切片及全图预览。
"""

import os
import time
import numpy as np
from PIL import Image

from gwr.engine import wither_causal, grow_causal

def compute_psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)

def compute_ssim(a, b):
    # 标准 SSIM (全局近似)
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
    img_path = r"C:\Windows\Web\4K\Wallpaper\Windows\img0_3840x2160.jpg"
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return

    print("Reading 4K image...")
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    h, w, c = arr.shape
    print(f"Original shape: {w}x{h}x{c}")

    # 抽取 1024x1024 典型核心视觉区域（包含 Windows 标志性光效、流光曲面与暗部过渡）
    # 同时也可以对整图进行缩放预览
    # 取中心 (1080 - 512 : 1080 + 512, 1920 - 512 : 1920 + 512)
    cy, cx = h // 2, w // 2
    crop_size = 512
    crop_orig = arr[cy - crop_size : cy + crop_size, cx - crop_size : cx + crop_size]

    print("Encoding central 1024x1024 core crop with Cosmos CCF...")
    t0 = time.time()
    stream = wither_causal(
        crop_orig,
        mode="cosmos",
        num_macro_atoms=64,
        num_gabor_components=6,
        grf_block_size=32,
        subsample_stride=16
    )
    t_enc = time.time() - t0
    orig_raw_size = crop_orig.nbytes
    stream_size = len(stream)
    cr = orig_raw_size / stream_size
    print(f"Crop encoded: {orig_raw_size} -> {stream_size} bytes (CR = {cr:.2f}:1) in {t_enc:.2f}s")

    t0 = time.time()
    recon_crop = grow_causal(stream)
    t_dec = time.time() - t0
    print(f"Crop decoded in {t_dec:.2f}s")

    psnr_v = compute_psnr(crop_orig, recon_crop)
    ssim_v = compute_ssim(crop_orig, recon_crop)
    print(f"Crop Metrics: PSNR = {psnr_v:.2f} dB, SSIM = {ssim_v:.4f}")

    # 保存 1:1 无损真实对比切片
    out_dir = r"e:\other\Grow-Wintered\output_comparisons"
    os.makedirs(out_dir, exist_ok=True)

    orig_crop_path = os.path.join(out_dir, "crop_original_1024x1024.png")
    recon_crop_path = os.path.join(out_dir, "crop_cosmos_recon_1024x1024.png")
    diff_path = os.path.join(out_dir, "crop_diff_amplified_1024x1024.png")

    Image.fromarray(crop_orig).save(orig_crop_path)
    Image.fromarray(recon_crop).save(recon_crop_path)

    diff = np.clip(np.abs(crop_orig.astype(np.int32) - recon_crop.astype(np.int32)) * 3, 0, 255).astype(np.uint8)
    Image.fromarray(diff).save(diff_path)

    print("Saved crops successfully.")

if __name__ == "__main__":
    run()
