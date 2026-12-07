"""像素域生长模型（屏幕内容 / 平坦色块 / 分形图案的专用路径）。

生长 = 按光栅顺序用已长出的邻居预测当前像素（MED 预测器），只存预测残差。
bound=0 严格无损；bound>0 为近无损（每像素误差 <= bound，JPEG-LS 式）。
上下文：邻域梯度活动度 + 邻居相等模式 + 色度参考亮度残差是否为 0。

预测器库（bank）：8 个因果预测器 + 逐像素 EMA 误差选择，选择零边信息，解码端可复现。
上下文表（ctxbank）：按 (dx,dy) 方向 9 档 × 边缘强度 2 档 × 活动度 10 档 共 180 个上下文，
编码端第一遍统计各上下文下 8 个预测器的残差绝对值和，取 argmin 得静态表（3 bit/项），
表写进空间流头部，解码端查表即可，无因果性问题。
"""
import numpy as np
from numba import njit

from .kernel import _bit, _bypass, _blen

S_ZERO, S_SGN, S_GT1, S_GT2, S_PRE = 0, 400, 440, 840, 1240
S_NCTX = 4096

BANK_N = 8          # 预测器个数

CTX_N = 9 * 2 * 10          # 上下文表项数：方向 9 × 边缘 2 × 活动度 10
CTX_BITS = 3                # 每项存预测器编号所需位数
CTX_BYTES = (CTX_N * CTX_BITS + 7) // 8     # 68 字节


@njit(cache=True)
def _bank_pred(pid, a, b, c, d, lo, hi):
    """单个因果预测器（只用左 a、上 b、左上 c、右上 d），整数并裁剪到平面范围。"""
    if pid == 0:                       # W
        p = a
    elif pid == 1:                     # N
        p = b
    elif pid == 2:                     # (W+N)//2
        p = (a + b) // 2
    elif pid == 3:                     # MED / LOCO-I
        if a > b:
            mx, mn = a, b
        else:
            mx, mn = b, a
        if c >= mx:
            p = mn
        elif c <= mn:
            p = mx
        else:
            p = a + b - c
    elif pid == 4:                     # Paeth
        q = a + b - c
        pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
        if pa <= pb and pa <= pc:
            p = a
        elif pb <= pc:
            p = b
        else:
            p = q
    elif pid == 5:                     # W+N-NW
        p = a + b - c
    elif pid == 6:                     # (2W+N+NW)//3
        p = (2 * a + b + c) // 3
    else:                              # (W+2N+NE)//3
        p = (a + 2 * b + d) // 3
    if p < lo:
        return lo
    if p > hi:
        return hi
    return p


@njit(cache=True)
def _ctx_index(a, b, c, d):
    """因果上下文索引：dx/dy 各 3 档（负/零/正）× 边缘强度 2 档 × 活动度 10 档 = 180。"""
    dx = a - c
    dy = b - c
    sx = 0 if dx < 0 else (2 if dx > 0 else 1)
    sy = 0 if dy < 0 else (2 if dy > 0 else 1)
    mag = (dx if dx >= 0 else -dx) + (dy if dy >= 0 else -dy)
    es = 1 if mag > 1 else 0
    act = (a - c if a >= c else c - a) + (b - c if b >= c else c - b) + (d - b if d >= b else b - d)
    aq = _blen(act)
    if aq > 9:
        aq = 9
    return ((sx * 3 + sy) * 2 + es) * 10 + aq


@njit(cache=True)
def _qres(e, bound, step):
    """量化残差（与 code_plane 中一致），用于第一遍统计。"""
    if bound > 0:
        if e >= 0:
            return (e + bound) // step
        return -((-e + bound) // step)
    return e


@njit(cache=True)
def train_table(x, cls, bound, tab):
    """第一遍：按上下文累加各预测器 |量化残差|，每项取 argmin（平局优先 MED=3）。"""
    h, w = x.shape
    step = 2 * bound + 1
    lo = 0 if cls == 0 else -255
    hi = 255
    sums = np.zeros((CTX_N, BANK_N), np.int64)
    for y in range(h):
        for i in range(w):
            a = x[y, i - 1] if i > 0 else (x[y - 1, i] if y > 0 else 0)
            b = x[y - 1, i] if y > 0 else a
            c = x[y - 1, i - 1] if (y > 0 and i > 0) else b
            d = x[y - 1, i + 1] if (y > 0 and i + 1 < w) else b
            ctx = _ctx_index(a, b, c, d)
            xv = x[y, i]
            for k in range(BANK_N):
                q = _qres(xv - _bank_pred(k, a, b, c, d, lo, hi), bound, step)
                if q < 0:
                    q = -q
                sums[ctx, k] += q
    for t in range(CTX_N):
        best = sums[t, 3]
        pid = 3
        for k in range(BANK_N):
            if k != 3 and sums[t, k] < best:
                best, pid = sums[t, k], k
        tab[t] = pid


@njit(cache=True)
def code_plane(enc, x, rec, E, ref, cls, bound, P, st, buf, mode, tab):
    """x: 编码端原值；rec: 重建值（两端都写）；E: 量化残差（两端都写）；ref: 亮度残差图或空。
    mode=0 纯 MED；mode=1 8 预测器 + EMA 选择；mode=2 按上下文查静态表（tab，两端一致）。"""
    h, w = rec.shape
    step = 2 * bound + 1
    has_ref = ref.shape[0] > 0
    lo = 0 if cls == 0 else -255
    hi = 255
    err = np.zeros(BANK_N, np.int64)
    preds = np.empty(BANK_N, np.int64)
    for y in range(h):
        for i in range(w):
            a = rec[y, i - 1] if i > 0 else (rec[y - 1, i] if y > 0 else 0)
            b = rec[y - 1, i] if y > 0 else a
            c = rec[y - 1, i - 1] if (y > 0 and i > 0) else b
            d = rec[y - 1, i + 1] if (y > 0 and i + 1 < w) else b
            pid = 3
            if mode == 1:
                for k in range(BANK_N):
                    preds[k] = _bank_pred(k, a, b, c, d, lo, hi)
                # 平局优先 MED（pid=3）：完全可预测处不因并列而被别的预测器挤掉
                best = err[3]
                pid = 3
                for k in range(BANK_N):
                    if k != 3 and err[k] < best:
                        best, pid = err[k], k
                pred = preds[pid]
            elif mode == 2:
                pid = tab[_ctx_index(a, b, c, d)]
                pred = _bank_pred(pid, a, b, c, d, lo, hi)
            else:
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
            if mode == 1:
                # 用刚还原的像素更新各预测器自身的误差；解码端同样持有 rec，故零边信息
                for k in range(BANK_N):
                    ek = rec[y, i] - preds[k]
                    if ek < 0:
                        ek = -ek
                    err[k] = err[k] - err[k] // 32 + ek
