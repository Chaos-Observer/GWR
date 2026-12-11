"""生成 Cosmos 模式 0.90 SSIM 效果对比图像的执行脚本。
"""

import os
import time
import numpy as np
from PIL import Image

from gwr.engine import wither_causal, grow_causal
from gwr.v2 import ssim_exact, psnr_exact

def main():
    img_path = r"C:\Windows\Web\4K\Wallpaper\Windows\img0_3840x2160.jpg"
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return

    print("Loading image...")
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    h, w, c = arr.shape
    print(f"Loaded: {w}x{h}x{c}")

    # 运行 Cosmos 模式
    # 为达到高感知保真度 (SSIM ~ 0.90)，我们查看参数配置
    print("Testing Cosmos encoding...")
    t0 = time.time()
    stream = wither_causal(
        arr,
        mode="cosmos",
        num_macro_atoms=64,
        num_gabor_components=4,
        grf_block_size=64,
        subsample_stride=32
    )
    t_enc = time.time() - t0
    print(f"Encoded in {t_enc:.2f}s, stream size: {len(stream)} bytes")

    t0 = time.time()
    recon = grow_causal(stream)
    t_dec = time.time() - t0
    print(f"Decoded in {t_dec:.2f}s, shape: {recon.shape}")

    psnr_val = psnr_exact(arr, recon)
    ssim_val = ssim_exact(arr, recon)
    print(f"PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}")

if __name__ == "__main__":
    main()
