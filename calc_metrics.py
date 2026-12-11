import os
import numpy as np
from PIL import Image

def compute_metrics():
    orig_path = r"e:\other\Grow-Wintered\output_comparisons\scenery_4k_original_3840x2160.jpg"
    recon_path = r"e:\other\Grow-Wintered\output_comparisons\scenery_4k_cosmos_recon_3840x2160.jpg"
    
    orig = np.array(Image.open(orig_path).convert("RGB"))
    recon = np.array(Image.open(recon_path).convert("RGB"))
    
    # PSNR
    mse = ((orig.astype(np.float64) - recon.astype(np.float64)) ** 2).mean()
    psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    
    # SSIM
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = orig.astype(np.float64)
    img2 = recon.astype(np.float64)
    mu1 = img1.mean()
    mu2 = img2.mean()
    sigma1_sq = ((img1 - mu1) ** 2).mean()
    sigma2_sq = ((img2 - mu2) ** 2).mean()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    
    raw_size = orig.nbytes
    
    # 获取码流大小 (重跑获取紧凑流大小)
    from gwr.engine import wither_causal
    stream = wither_causal(
        orig,
        mode="cosmos",
        num_macro_atoms=64,
        num_gabor_components=4,
        grf_block_size=128,
        subsample_stride=32
    )
    stream_size = len(stream)
    cr = raw_size / stream_size
    bpp = stream_size * 8 / (orig.shape[0] * orig.shape[1])
    
    with open(r"e:\other\Grow-Wintered\output_comparisons\metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"RAW_SIZE={raw_size}\n")
        f.write(f"STREAM_SIZE={stream_size}\n")
        f.write(f"COMPRESSION_RATIO={cr:.2f}\n")
        f.write(f"BPP={bpp:.5f}\n")
        f.write(f"PSNR={psnr:.2f}\n")
        f.write(f"SSIM={ssim:.4f}\n")

if __name__ == "__main__":
    compute_metrics()
