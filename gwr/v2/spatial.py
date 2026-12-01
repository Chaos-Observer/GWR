"""像素域生长模型（屏幕内容 / 平坦色块 / 分形图案的专用路径）。

生长 = 按光栅顺序用已长出的邻居预测当前像素（MED 预测器），只存预测残差。
bound=0 严格无损；bound>0 为近无损（每像素误差 <= bound，JPEG-LS 式）。
上下文：邻域梯度活动度 + 邻居相等模式 + 色度参考亮度残差是否为 0。
"""
import numpy as np
from numba import njit

from .kernel import _bit, _bypass, _blen

S_ZERO, S_SGN, S_GT1, S_GT2, S_PRE = 0, 400, 440, 840, 1240
S_NCTX = 4096


@njit(cache=True)
def code_plane(enc, x, rec, E, ref, cls, bound, P, st, buf):
    """x: 编码端原值；rec: 重建值（两端都写）；E: 量化残差（两端都写）；ref: 亮度残差图或空。"""
    h, w = rec.shape
    step = 2 * bound + 1
    has_ref = ref.shape[0] > 0
    for y in range(h):
        for i in range(w):
            a = rec[y, i - 1] if i > 0 else (rec[y - 1, i] if y > 0 else 0)
            b = rec[y - 1, i] if y > 0 else a
            c = rec[y - 1, i - 1] if (y > 0 and i > 0) else b
            d = rec[y - 1, i + 1] if (y > 0 and i + 1 < w) else b
            mx, mn = max(a, b), min(a, b)
            if c >= mx:
                pred = mn
            elif c <= mn:
                pred = mx
            else:
                pred = a + b - c
            act = abs(a - c) + abs(b - c) + abs(d - b)
            aq = min(_blen(act), 9)
            eq = (1 if a == b else 0) + (2 if b == d else 0)
            rf = 0
            if has_ref:
                rf = 1 if ref[y, i] != 0 else 0
            base = (((cls * 2 + rf) * 4 + eq) * 10 + aq)
            qe = 0
            if enc:
                e = x[y, i] - pred
                if bound > 0:
                    qe = (e + bound) // step if e >= 0 else -((-e + bound) // step)
                else:
                    qe = e
            v = abs(qe)
            nz = _bit(st, buf, P, S_ZERO + base, 1 if v else 0, enc, True)
            if nz:
                sw = 0 if i == 0 else (1 if E[y, i - 1] > 0 else (-1 if E[y, i - 1] < 0 else 0))
                sn = 0 if y == 0 else (1 if E[y - 1, i] > 0 else (-1 if E[y - 1, i] < 0 else 0))
                neg = _bit(st, buf, P, S_SGN + cls * 9 + (sw + 1) * 3 + (sn + 1), 1 if qe < 0 else 0, enc, True)
                mc = cls * 10 + aq
                if _bit(st, buf, P, S_GT1 + base, 1 if v > 1 else 0, enc, True):
                    if _bit(st, buf, P, S_GT2 + base, 1 if v > 2 else 0, enc, True):
                        r = v - 2 if enc else 0
                        k = _blen(r) - 1 if enc else 0
                        j = 0
                        while True:
                            bb = _bit(st, buf, P, S_PRE + mc * 20 + min(j, 19), 1 if (enc and j < k) else 0, enc, True)
                            if not bb:
                                break
                            j += 1
                        rv = 1
                        for t in range(j - 1, -1, -1):
                            rv = (rv << 1) | _bypass(st, buf, (r >> t) & 1 if enc else 0, enc)
                        v = rv + 2
                    else:
                        v = 2
                else:
                    v = 1
                qe = -v if neg else v
            else:
                qe = 0
            E[y, i] = qe
            rec[y, i] = pred + qe * step
