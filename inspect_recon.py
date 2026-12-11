import numpy as np
from PIL import Image

orig_path = r"e:\other\Grow-Wintered\output_comparisons\scenery_4k_original_3840x2160.jpg"
recon_path = r"e:\other\Grow-Wintered\output_comparisons\scenery_4k_cosmos_recon_3840x2160.jpg"

orig = np.array(Image.open(orig_path))
recon = np.array(Image.open(recon_path))

print("Orig shape:", orig.shape, "dtype:", orig.dtype)
print("Orig min, max, mean, std:", orig.min(), orig.max(), orig.mean(), orig.std())
print("Recon shape:", recon.shape, "dtype:", recon.dtype)
print("Recon min, max, mean, std:", recon.min(), recon.max(), recon.mean(), recon.std())

diff = np.abs(orig.astype(float) - recon.astype(float))
print("Diff mean (MAE):", diff.mean())
print("Diff max:", diff.max())

# 看通道相关系数
for ch, name in enumerate(['R', 'G', 'B']):
    corr = np.corrcoef(orig[..., ch].flatten(), recon[..., ch].flatten())[0, 1]
    print(f"Channel {name} correlation:", corr)
