"""往返测试：python -m pytest tests  或  python tests/test_roundtrip.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gwr import wither, grow
from gwr.v2 import transform as T


def _imgs():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:61, 0:97]
    smooth = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    return [
        smooth,
        rng.integers(0, 256, (33, 45), dtype=np.uint8),
        rng.integers(0, 256, (40, 52, 3), dtype=np.uint8),
        np.stack([smooth, smooth[::-1], 255 - smooth], -1),
        np.full((16, 16), 7, np.uint8),
    ]


def test_transforms():
    rng = np.random.default_rng(1)
    x = rng.integers(-300, 300, (64, 32))
    assert (T.idwt2(T.dwt2(x, 3, True), 3, True) == x).all()
    f = rng.normal(0, 50, (64, 32))
    assert np.abs(T.idwt2(T.dwt2(f, 3, False), 3, False) - f).max() < 1e-9
    rgb = rng.integers(0, 256, (9, 11, 3))
    assert (T.ycocg_r_inv(T.ycocg_r_fwd(rgb)) == rgb).all()


def test_lossless_all_modes():
    for img in _imgs():
        for mode in ("auto", "wavelet", "spatial"):
            rec = grow(wither(img, 0, mode=mode))
            assert rec.shape == img.shape and (rec == img).all(), (img.shape, mode)


def test_lossy():
    for img in _imgs():
        for d in (4, 16):
            rec = grow(wither(img, d))
            assert rec.shape == img.shape
            assert np.abs(rec.astype(int) - img).mean() < d


def test_near_lossless_bound():
    img = _imgs()[0]
    for d in (3, 5, 9):
        rec = grow(wither(img, d, mode="spatial"))
        assert np.abs(rec.astype(int) - img).max() <= (d - 1) // 2


def test_v3_preproc():
    from gwr import v3
    for img in _imgs():
        c = v3.wither(img)
        rec = v3.grow(c)
        assert rec.shape == img.shape and (rec == img).all()
        for d in (8, 16):
            assert v3.grow(v3.wither(img, d)).shape == img.shape


def test_predbank():
    """PREDBANK 往返：灰度、彩色、非 2 的幂尺寸。"""
    from gwr.v3 import preproc as P

    rng = np.random.default_rng(2)
    y, x = np.mgrid[0:61, 0:97]
    gray = (128 + 60 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
    rgb = np.stack([gray, gray[::-1], 255 - gray], -1)
    odd = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    for img in (gray, rgb, odd):
        cand = [c for c in P.candidates(img, lossy=False) if c[0] == P.PREDBANK]
        assert cand, img.shape
        kind, data, payload = cand[0]
        rec = P.inverse(kind, data, payload, img.shape)
        assert rec.shape == img.shape and (rec == img).all(), img.shape


if __name__ == "__main__":
    for fn in (test_transforms, test_lossless_all_modes, test_lossy, test_near_lossless_bound,
               test_v3_preproc, test_predbank):
        fn()
        print("ok", fn.__name__)
