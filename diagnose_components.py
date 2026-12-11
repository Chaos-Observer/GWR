import numpy as np
from PIL import Image
from gwr.engine import wither_causal, grow_causal
from gwr.manifold.solver import ContinuousOMPSolver, ContinuousDictionary
from gwr.residual.cosmos_grf import CosmosGRF
from gwr.procedural.noise_field import ProceduralNoiseField
from gwr.procedural.analyzer import TextureAnalyzer

img = Image.open(r"C:\Windows\Web\Screen\img100.jpg").convert("RGB")
arr = np.array(img)
h, w, c = arr.shape

print("Testing Layer 0...")
solver = ContinuousOMPSolver(max_atoms=64)
macro_desc = solver.solve(arr, target_sparsity=64, subsample_stride=32)
macro_recon = solver.reconstruct(macro_desc, target_h=h, target_w=w, fixed_point=True)
print("Macro R mean:", macro_recon[..., 0].mean(), "std:", macro_recon[..., 0].std())

res_l0 = arr.astype(np.int32) - np.clip(macro_recon, 0, 255)
print("Res L0 R mean:", res_l0[..., 0].mean(), "std:", res_l0[..., 0].std())

gabor_comps = TextureAnalyzer.extract_gabor_components(res_l0[..., 0], top_k=4)
print("Gabor comps for R:", gabor_comps)
if len(gabor_comps) > 0:
    gabor_eval = ProceduralNoiseField.eval_gabor_bank(h, w, gabor_comps, fixed_point=False)
    print("Gabor eval R min:", gabor_eval.min(), "max:", gabor_eval.max(), "mean:", gabor_eval.mean(), "std:", gabor_eval.std())

payload, meta = CosmosGRF.extract_statistics(res_l0[..., 0], block_size=128)
print("Cosmos payload meta:", meta)
grf = CosmosGRF.synthesize_field(payload, target_shape=(h, w))
print("GRF synth min:", grf.min(), "max:", grf.max(), "mean:", grf.mean(), "std:", grf.std())
