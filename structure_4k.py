"""Run: python structure_4k.py [--out NEW_DIRECTORY]; decode: --decode STREAM PNG."""
import argparse
import io
import json
import math
import struct
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

HEADER = struct.Struct('>4sBII')
LANCZOS = Image.Resampling.LANCZOS


def decode(stream):
    magic, version, w, h = HEADER.unpack_from(stream)
    if (magic, version) != (b'S4KA', 1) or min(w, h) < 1 or w*h > Image.MAX_IMAGE_PIXELS:
        raise ValueError('Invalid S4KA v1 dimensions or header')
    with Image.open(io.BytesIO(stream[HEADER.size:]), formats=['AVIF']) as avif:
        rgb = avif.convert('RGB')
    return rgb if rgb.size == (w, h) else rgb.resize((w, h), LANCZOS)


def psnr(a, b):
    err = np.subtract(a, b, dtype=np.float32)
    mse = np.square(err, out=err).mean(dtype=np.float64)
    return 10*math.log10(255**2/mse) if mse else math.inf


def stats(a, b, size, jpeg):
    channels = [float(structural_similarity(a[..., i], b[..., i], data_range=255,
                gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False)) for i in range(3)]
    return dict(bytes=size, jpeg_ratio=jpeg/size, rgb_ratio=a.nbytes/size,
                psnr=psnr(a, b), ssim=float(np.mean(channels)), ssim_rgb=channels)


def search(img, ref, budget):
    start = clock()
    trials, fits = [], []
    for scale in (1, 0.75, 0.5, 0.25):
        size = tuple(max(1, round(v*scale)) for v in img.size)
        t = clock()
        sample = img if size == img.size else img.resize(size, LANCZOS)
        resize_s = clock()-t
        lo, hi = 0, 100
        while lo <= hi:
            q = (lo+hi)//2
            t = clock()
            buf = io.BytesIO()
            sample.save(buf, 'AVIF', quality=q, speed=8, max_threads=4, subsampling='4:2:0')
            blob = HEADER.pack(b'S4KA', 1, *img.size) + buf.getvalue()
            record = dict(scale=scale, size=size, quality=q, bytes=len(blob), encode_s=clock()-t+resize_s)
            trials.append(record)
            if len(blob) <= budget:
                record['psnr'] = psnr(ref, np.asarray(decode(blob)))
                fits.append((record, blob))
                lo = q+1
            else:
                hi = q-1
    best = max(fits, key=lambda item: item[0]['psnr'])
    native = max((v for v in fits if v[0]['scale']==1), key=lambda item: item[0]['psnr'], default=None)
    return best, native, trials, clock()-start


def save_checked(path, arr):
    Image.fromarray(arr).save(path)
    with Image.open(path) as saved:
        if not np.array_equal(np.asarray(saved), arr):
            raise ValueError(f'PNG pixels differ: {path}')


def outputs(out, name, ref, pixels):
    save_checked(out / (name+'.png'), pixels)
    diff = np.abs(ref.astype(np.int16)-pixels)*3
    save_checked(out / (name+'_diff_x3.png'), diff.clip(0,255).astype(np.uint8))


def benchmark(src, out):
    from gwr import wither_causal, grow_causal
    out.mkdir(parents=True, exist_ok=False)
    data = src.read_bytes()
    original = out / 'original.jpg'
    original.write_bytes(data)
    if original.read_bytes() != data:
        raise IOError('JPEG copy differs')
    with Image.open(original) as source:
        img = source.convert('RGB')
    ref = np.asarray(img)
    report = dict(source=str(src), dimensions=img.size, jpeg_bytes=len(data), rgb_bytes=ref.nbytes, budgets={})
    for ratio in (300, 1000):
        budget = ref.nbytes//ratio
        best, native, trials, elapsed = search(img, ref, budget)
        entry = dict(budget_bytes=budget, search_s=elapsed, trials=trials, native=None)
        for key, item in [('winner',best), ('native',native)]:
            if item is None:
                continue
            record, blob = item
            path = out / f'{ratio}_{key}.s4ka'
            path.write_bytes(blob)
            blob = path.read_bytes()
            t = clock()
            pixels = np.asarray(decode(blob))
            dt = clock()-t
            entry[key] = dict(record, **{'decode_s':dt})
            entry[key].update(stats(ref,pixels,len(blob),len(data)))
            if entry[key]['psnr'] != record['psnr']:
                raise ValueError('Disk stream PSNR differs')
            if key == 'winner':
                outputs(out,str(ratio),ref,pixels)
        report['budgets'][ratio] = entry
        print(ratio, entry['winner'], entry['native'], 'search_s', elapsed, flush=True)
    t = clock()
    blob = wither_causal(ref, mode='cosmos', num_macro_atoms=64, num_gabor_components=4, grf_block_size=128, subsample_stride=32)
    enc = clock()-t
    path = out/'legacy.bin'
    path.write_bytes(blob)
    blob = path.read_bytes()
    t = clock()
    pixels = grow_causal(blob)
    dec = clock()-t
    outputs(out,'legacy',ref,pixels)
    report['legacy'] = dict(stats(ref,pixels,len(blob),len(data)), encode_s=enc, decode_s=dec)
    print('legacy', report['legacy'], 'jpeg_bytes', len(data))
    (out/'metrics.json').write_text(json.dumps(report,indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(r'C:\Windows\Web\Screen\img100.jpg'))
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'output_structure_4k')
    p.add_argument('--decode', type=Path, nargs=2, metavar=('STREAM','PNG'))
    args = p.parse_args()
    if args.decode:
        decode(args.decode[0].read_bytes()).save(args.decode[1], 'PNG')
    else:
        benchmark(args.source,args.out)
