"""v2 熵编码内核（numba 加速）。

编码与解码共用 code_band()，enc=True 时写入、enc=False 时读出，保证解码端逐比特复现。
每个系数的编码 = 凋零掩码(是否存活) + 存活者的幅值 + 符号，全部用自适应上下文。

特性开关（可消融）：
  F_ACT    凋零上下文用“邻居幅值加权活动度”（关）= 只数存活邻居个数（v1 的因果 CA）
  F_PARENT 凋零上下文加入父节点（上一层同方向子带）幅值
  F_DUAL   双速率概率估计（快+慢两个估计取平均）
  F_MAGCTX 幅值编码按邻域活动度分上下文
  F_SIGN   符号用邻居符号做上下文（关 = 旁路直存）
"""
import numpy as np
from numba import njit

F_ACT, F_PARENT, F_DUAL, F_MAGCTX, F_SIGN, F_MANT = 1, 2, 4, 8, 16, 32

PB = 15
PONE = 1 << PB
TOP = 1 << 24
NACT = 12
CTX_SIG, CTX_GT1, CTX_GT2, CTX_PRE, CTX_MANT, CTX_SGN = 0, 1280, 1408, 1536, 4096, 6144
NCTX = 8192


def new_probs():
    return np.full((NCTX, 2), PONE // 2, dtype=np.int64)


def new_encoder(cap):
    st = np.zeros(8, dtype=np.int64)
    st[1] = 0xFFFFFFFF
    st[3] = 1
    return st, np.zeros(cap, dtype=np.uint8)


def new_decoder(data):
    buf = np.zeros(len(data) + 16, dtype=np.uint8)
    buf[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    st = np.zeros(8, dtype=np.int64)
    st[1] = 0xFFFFFFFF
    code = 0
    for i in range(5):
        code = ((code << 8) | int(buf[i])) & 0xFFFFFFFF
    st[5], st[6] = code, 5
    return st, buf


@njit(cache=True)
def _shift_low(st, buf):
    low = st[0]
    if low < 0xFF000000 or low >= (1 << 32):
        carry = low >> 32
        temp = st[2]
        while True:
            buf[st[4]] = (temp + carry) & 0xFF
            st[4] += 1
            temp = 0xFF
            st[3] -= 1
            if st[3] == 0:
                break
        st[2] = (low >> 24) & 0xFF
    st[3] += 1
    st[0] = (low & 0x00FFFFFF) << 8


@njit(cache=True)
def _norm(st, buf, enc):
    while st[1] < TOP:
        st[1] <<= 8
        if enc:
            _shift_low(st, buf)
        else:
            st[5] = ((st[5] << 8) | buf[st[6]]) & 0xFFFFFFFF
            st[6] += 1


@njit(cache=True)
def _bit(st, buf, P, ctx, b, enc, dual):
    p = (P[ctx, 0] + P[ctx, 1]) >> 1 if dual else P[ctx, 0]
    bound = (st[1] >> PB) * p
    if enc:
        if b:
            st[0] += bound
            st[1] -= bound
        else:
            st[1] = bound
    else:
        if st[5] < bound:
            st[1] = bound
            b = 0
        else:
            st[5] -= bound
            st[1] -= bound
            b = 1
    if dual:
        if b:
            P[ctx, 0] -= P[ctx, 0] >> 4
            P[ctx, 1] -= P[ctx, 1] >> 7
        else:
            P[ctx, 0] += (PONE - P[ctx, 0]) >> 4
            P[ctx, 1] += (PONE - P[ctx, 1]) >> 7
    else:
        if b:
            P[ctx, 0] -= P[ctx, 0] >> 5
        else:
            P[ctx, 0] += (PONE - P[ctx, 0]) >> 5
    _norm(st, buf, enc)
    return b


@njit(cache=True)
def _bypass(st, buf, b, enc):
    st[1] >>= 1
    if enc:
        if b:
            st[0] += st[1]
    else:
        if st[5] >= st[1]:
            st[5] -= st[1]
            b = 1
        else:
            b = 0
    _norm(st, buf, enc)
    return b


@njit(cache=True)
def finish(st, buf):
    for _ in range(5):
        _shift_low(st, buf)
    return st[4]


@njit(cache=True)
def _blen(v):
    n = 0
    while v:
        v >>= 1
        n += 1
    return n

@njit(cache=True)
def code_band(enc, q, par, bclass, bgrp, sorient, P, st, buf, flags):
    """q: (bh,bw) int64 量化系数（解码时原地写入）；par: 父子带 |q|（无父则 shape (0,0)）。"""
    bh, bw = q.shape
    dual = (flags & F_DUAL) != 0
    A = np.zeros((bh + 2, bw + 4), dtype=np.int64)
    has_par = par.shape[0] > 0 and (flags & F_PARENT) != 0
    for y in range(bh):
        for x in range(bw):
            W = A[y + 2, x + 1]
            N = A[y + 1, x + 2]
            NW = A[y + 1, x + 1]
            NE = A[y + 1, x + 3]
            if flags & F_ACT:
                act = 2 * (W + N) + NW + NE + A[y + 2, x] + A[y, x + 2]
                aq = min(_blen(act), NACT - 1)
            else:
                aq = (W > 0) + (N > 0) + (NW > 0) + (NE > 0)
            pq = 0
            if has_par:
                pv = par[y >> 1, x >> 1]
                pq = 0 if pv == 0 else (1 if pv <= 2 else 2)
            v = abs(q[y, x]) if enc else 0
            sig = _bit(st, buf, P, CTX_SIG + (bclass * NACT + aq) * 3 + pq, 1 if v else 0, enc, dual)
            if not sig:
                continue
            # ---- 存活者幅值 ----
            mq = aq if (flags & F_MAGCTX) else 0
            mc = bgrp * NACT + mq
            if _bit(st, buf, P, CTX_GT1 + mc, 1 if v > 1 else 0, enc, dual):
                if _bit(st, buf, P, CTX_GT2 + mc, 1 if v > 2 else 0, enc, dual):
                    r = v - 2 if enc else 0
                    k = _blen(r) - 1 if enc else 0
                    i = 0
                    while True:
                        b = _bit(st, buf, P, CTX_PRE + mc * 20 + min(i, 19), 1 if (enc and i < k) else 0, enc, dual)
                        if not b:
                            break
                        i += 1
                    k = i
                    rv = 1
                    for j in range(k - 1, -1, -1):
                        bb = (r >> j) & 1 if enc else 0
                        pos = k - 1 - j
                        if (flags & F_MANT) and pos < 2:
                            # 最高两位用上下文：同一位平面内，邻域活动度强的系数更容易出 1
                            bb = _bit(st, buf, P, CTX_MANT + pos * NACT + mq, bb, enc, dual)
                        else:
                            bb = _bypass(st, buf, bb, enc)
                        rv = (rv << 1) | bb
                    v = rv + 2
                else:
                    v = 2
            else:
                v = 1
            # ---- 符号 ----
            neg = 1 if (enc and q[y, x] < 0) else 0
            if flags & F_SIGN:
                sw = 0 if x == 0 else (1 if q[y, x - 1] > 0 else (-1 if q[y, x - 1] < 0 else 0))
                sn = 0 if y == 0 else (1 if q[y - 1, x] > 0 else (-1 if q[y - 1, x] < 0 else 0))
                neg = _bit(st, buf, P, CTX_SGN + sorient * 9 + (sw + 1) * 3 + (sn + 1), neg, enc, dual)
            else:
                neg = _bypass(st, buf, neg, enc)
            A[y + 2, x + 2] = v
            if not enc:
                q[y, x] = -v if neg else v
