"""丰富测试集：按类别组织，含灰度/彩色、非 2 的幂尺寸。"""
import warnings
import numpy as np
from skimage import data, transform

warnings.filterwarnings("ignore")


def _u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _crop(a, max_side=512):
    h, w = a.shape[:2]
    if max(h, w) <= max_side:
        return a
    s = max_side / max(h, w)
    return _u8(transform.resize(a, (round(h * s), round(w * s)), anti_aliasing=True, preserve_range=True))


def mandelbrot(h=384, w=512):
    y, x = np.mgrid[-1.2:1.2:h * 1j, -2.1:1.0:w * 1j]
    c = x + 1j * y
    z = np.zeros_like(c)
    it = np.zeros(c.shape)
    for i in range(80):
        z = z * z + c
        m = np.abs(z) <= 2
        it[m] = i
        z[~m] = 2
    return _u8(255 * (it / it.max()) ** 0.5)


def sierpinski(n=512):
    y, x = np.mgrid[0:n, 0:n]
    return _u8(np.where((x & y) == 0, 230, 25))


def synthetic_ui(h=360, w=480):
    rng = np.random.default_rng(3)
    a = np.full((h, w, 3), 245, np.uint8)
    for _ in range(14):
        y0, x0 = rng.integers(0, h - 40), rng.integers(0, w - 60)
        a[y0:y0 + rng.integers(15, 80), x0:x0 + rng.integers(30, 160)] = rng.integers(0, 255, 3)
    a[::24, :] = 200
    return a


def gradient_plus_noise(n=384):
    y, x = np.mgrid[0:n, 0:n] / n
    base = 60 + 140 * (0.6 * x + 0.4 * y) + 25 * np.sin(12 * x) * np.cos(9 * y)
    return _u8(base + np.random.default_rng(7).normal(0, 3, (n, n)))


def white_noise(n=256):
    return np.random.default_rng(11).integers(0, 256, (n, n), dtype=np.uint8)


def load():
    """返回 [(名称, 类别, 图像)]"""
    sets = [
        ("camera", "自然-灰度", data.camera()),
        ("moon", "自然-灰度", data.moon()),
        ("astronaut", "自然-彩色", data.astronaut()),
        ("coffee", "自然-彩色", data.coffee()),
        ("chelsea", "自然-彩色", data.chelsea()),
        ("rocket", "自然-彩色", data.rocket()),
        ("brick", "纹理", data.brick()),
        ("grass", "纹理", data.grass()),
        ("gravel", "纹理", data.gravel()),
        ("page", "文档", data.page()),
        ("text", "文档", data.text()),
        ("coins", "科学/医学", data.coins()),
        ("cell", "科学/医学", data.cell()),
        ("ihc", "科学/医学", data.immunohistochemistry()),
        ("retina", "科学/医学", data.retina()),
        ("hubble", "科学/医学", data.hubble_deep_field()),
        ("ui", "合成图形", synthetic_ui()),
        ("colorwheel", "合成图形", data.colorwheel()),
        ("checker", "合成图形", data.checkerboard()),
        ("grad_noise", "合成图形", gradient_plus_noise()),
        ("mandelbrot", "分形", mandelbrot()),
        ("sierpinski", "分形", sierpinski()),
        ("noise", "随机噪声", white_noise()),
    ]
    return [(n, c, _crop(np.ascontiguousarray(a))) for n, c, a in sets]


if __name__ == "__main__":
    for n, c, a in load():
        print(f"{n:12s} {c:8s} {a.shape}")
