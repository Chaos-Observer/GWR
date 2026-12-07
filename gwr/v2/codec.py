"""GWR v2：凋零(压缩) / 生长(解压) 编解码器。

架构：
  颜色变换(YCoCg-R 无损 / YCoCg 有损) -> 对称填充到 2^L 倍数 -> 小波(5/3 无损 | 9/7 有损)
  -> 凋零：死区量化(rounding 可调)，量化为 0 即凋零
  -> 熵编码：kernel.code_band，凋零掩码由解码端可复现的因果 CA 上下文预测
  -> 生长：由粗到细逐子带解码 + 自适应重建偏移 + 逆变换
  -> 兜底：编码结果大于原始数据时直接存原始数据（随机噪声等）
另有像素域生长路径（spatial.py，MED 预测 + 上下文残差，适合屏幕内容/分形图案），
mode="auto" 时按 J = MSE + λ·bpp 在两条路径间选择（无损时直接比体积）。
"""
import struct
import numpy as np

from . import kernel as K
from . import spatial as S
from . import transform as T

ALL_FLAGS = K.F_ACT | K.F_PARENT | K.F_DUAL | K.F_MAGCTX | K.F_SIGN | K.F_MANT
HDR = "<HHBBBBBff"          # H W C levels lossless flags raw delta rounding

DEFAULT = dict(flags=ALL_FLAGS, rounding=0.38, chroma=1.6, adapt_offset=True, raw_fallback=True)


def _channels_fwd(img, lossless):
    if img.ndim == 2:
        return [img.astype(np.int64 if lossless else np.float64)]
    return T.ycocg_r_fwd(img) if lossless else T.ycocg_fwd_f(img)


def _channels_inv(ch, lossless, h, w):
    ch = [c[:h, :w] for c in ch]
    if len(ch) == 1:
        out = ch[0]
    else:
        out = T.ycocg_r_inv(ch) if lossless else T.ycocg_inv_f(ch)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _ctx(level, orient, ci):
    chroma = 1 if ci > 0 else 0
    bclass = min(level - 1, 3) * 4 + orient + 16 * chroma
    bgrp = (8 + chroma) if orient == 0 else min(level - 1, 3) + 4 * chroma
    return bclass, bgrp, orient


def _code_all(enc, Q, levels, flags, P, st, buf):
    empty = np.zeros((0, 0), dtype=np.int64)
    for ci, q in enumerate(Q):
        prev = {}
        for name, lv, o, sl in T.bands(q.shape, levels):
            bq = np.ascontiguousarray(q[sl]) if enc else np.zeros(q[sl].shape, np.int64)
            par = prev.get((lv + 1, o), empty)
            bc, bg, so = _ctx(lv, o, ci)
            K.code_band(enc, bq, par, bc, bg, so, P, st, buf, flags)
            if not enc:
                q[sl] = bq
            if o:
                prev[(lv, o)] = np.abs(bq)


LAMBDA = 2 * np.log(2) / 12          # 高码率近似下 dD/dR，J = MSE + LAMBDA*delta^2*bpp


def _pack_table(tab):
    """把预测器编号数组按 3 bit/项 打包成固定 CTX_BYTES 字节。"""
    out = bytearray(S.CTX_BYTES)
    acc = nb = pos = 0
    for v in tab:
        acc |= (int(v) & 7) << nb
        nb += S.CTX_BITS
        if nb >= 8:
            out[pos] = acc & 0xFF
            pos += 1
            acc >>= 8
            nb -= 8
    if nb:
        out[pos] = acc & 0xFF
    return bytes(out)


def _unpack_table(b):
    tab = np.empty(S.CTX_N, np.int64)
    acc = nb = pos = 0
    for i in range(S.CTX_N):
        while nb < S.CTX_BITS:
            acc |= int(b[pos]) << nb
            pos += 1
            nb += 8
        tab[i] = acc & 7
        acc >>= S.CTX_BITS
        nb -= S.CTX_BITS
    return tab


def _spatial_encode(chans, bound, mode, tabs, nbytes):
    """单遍编码；返回 (码流, 重建图, 各通道重建平面)。"""
    empty_tab = np.zeros(0, np.int64)
    st, buf = K.new_encoder(nbytes)
    P = np.full((S.S_NCTX, 2), K.PONE // 2, dtype=np.int64)
    recs, empty = [], np.zeros((0, 0), np.int64)
    luma_E = empty
    for ci, ch in enumerate(chans):
        x = np.ascontiguousarray(ch)
        tab = tabs[ci] if mode == 2 else empty_tab
        rec, E = np.zeros_like(x), np.zeros_like(x)
        S.code_plane(True, x, rec, E, luma_E if ci else empty, ci, bound, P, st, buf, mode, tab)
        if ci == 0:
            luma_E = E
        recs.append(rec)
    n = K.finish(st, buf)
    out = np.clip(recs[0] if len(recs) == 1 else T.ycocg_r_inv(recs), 0, 255).astype(np.uint8)
    return bytes(buf[:n]), out, recs


def _train_tables(planes, bound):
    """逐通道统计上下文表（每平面 180 项预测器编号）。"""
    tabs = []
    for ci, p in enumerate(planes):
        tab = np.empty(S.CTX_N, np.int64)
        S.train_table(np.ascontiguousarray(p), ci, bound, tab)
        tabs.append(tab)
    return tabs


def _spatial(img, bound, mode):
    """像素域路径编码；返回 (码流, 重建图)。
    mode=0 纯 MED；mode=1 预测器库 + EMA；mode=2 上下文表（表随流头部下发）。
    模式 2 在 bound>0 时做两遍迭代：T0 用原值训练并编码得到重建平面；T1 用重建值重新训练再编码；
    取较小码流，对应表写入流头（解码端仍只按流头的表查表）。
    bound==0（严格无损）时 rec≡x，T1 与 T0 逐位相同，故跳过第二遍，省去一份零收益的耗时。"""
    chans = _channels_fwd(img, True)
    nbytes = img.size * 8 + 4096
    if mode != 2:
        body, out, _ = _spatial_encode(chans, bound, mode, None, nbytes)
        return body, out
    tabs0 = _train_tables(chans, bound)
    body0, out0, rec0 = _spatial_encode(chans, bound, mode, tabs0, nbytes)
    if bound <= 0:
        return b"".join(_pack_table(t) for t in tabs0) + body0, out0
    tabs1 = _train_tables(rec0, bound)
    body1, out1, _ = _spatial_encode(chans, bound, mode, tabs1, nbytes)
    if len(body1) < len(body0):
        tabs, body, out = tabs1, body1, out1
    else:
        tabs, body, out = tabs0, body0, out0
    tab_bytes = b"".join(_pack_table(t) for t in tabs)
    return tab_bytes + body, out


def _spatial_best(img, bound):
    """三种选择器各编一次取最小者；首字节为标志（0=MED, 1=EMA 库, 2=上下文表）。
    0 号候选与改前完全相同，因此结果绝不回退。"""
    best, best_rec = None, None
    for mode in (0, 1, 2):
        body, rec = _spatial(img, bound, mode)
        cand = bytes([mode]) + body
        if best is None or len(cand) < len(best):
            best, best_rec = cand, rec
    return best, best_rec


def _spatial_dec(body, h, w, C, bound):
    mode = body[0]
    off = 1
    tabs = []
    if mode == 2:
        for _ in range(C):
            tabs.append(_unpack_table(body[off:off + S.CTX_BYTES]))
            off += S.CTX_BYTES
    empty_tab = np.zeros(0, np.int64)
    st, buf = K.new_decoder(body[off:])
    P = np.full((S.S_NCTX, 2), K.PONE // 2, dtype=np.int64)
    recs, empty = [], np.zeros((0, 0), np.int64)
    luma_E = empty
    for ci in range(C):
        tab = tabs[ci] if mode == 2 else empty_tab
        rec, E = np.zeros((h, w), np.int64), np.zeros((h, w), np.int64)
        S.code_plane(False, empty, rec, E, luma_E if ci else empty, ci, bound, P, st, buf, mode, tab)
        if ci == 0:
            luma_E = E
        recs.append(rec)
    return np.clip(recs[0] if C == 1 else T.ycocg_r_inv(recs), 0, 255).astype(np.uint8)


def wither(img, delta=0.0, mode="auto", **opt):
    """凋零（压缩）。delta=0 无损；delta>0 为像素域量化步长。
    mode: "wavelet" 小波生长 | "spatial" 像素域生长 | "auto" 按率失真代价自动选择。"""
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., :3]
    if mode == "wavelet":
        return _wither_wavelet(img, delta, **opt)
    h, w = img.shape[:2]
    C = 1 if img.ndim == 2 else 3
    bound = 0 if delta <= 0 else max(0, int(round((delta - 1) / 2)))
    sb, srec = _spatial_best(img, bound)
    sdata = struct.pack(HDR, h, w, C, 0, int(delta <= 0), 0, 2, float(bound), 0.0) + sb
    if mode == "spatial":
        return sdata
    if delta <= 0:
        wdata = _wither_wavelet(img, 0, **opt)
        return sdata if len(sdata) < len(wdata) else wdata
    wdata, wrec = _wither_wavelet(img, delta, return_rec=True, **opt)
    n = h * w
    lam = LAMBDA * delta ** 2
    jw = ((wrec.astype(float) - img) ** 2).mean() + lam * len(wdata) * 8 / n
    js = ((srec.astype(float) - img) ** 2).mean() + lam * len(sdata) * 8 / n
    return sdata if js < jw else wdata


def _recon_wavelet(Q, offs, levels, delta, o, h, w, C):
    """由量化系数直接重建（不做熵解码），用于有损模式的代价评估。"""
    nb = len(T.bands(Q[0].shape, levels))
    chans = []
    for ci, q in enumerate(Q):
        g = T.band_gains(q.shape, levels, False)
        coef = np.zeros(q.shape)
        for bi, (name, lv, ori, sl) in enumerate(T.bands(q.shape, levels)):
            step = delta * (o["chroma"] if ci else 1.0) / g[name]
            off = offs[ci * nb + bi] / 64 - 0.5
            qq = q[sl]
            coef[sl] = np.sign(qq) * (np.abs(qq) + off) * step
        chans.append(T.idwt2(coef, levels, False) + (128 if ci == 0 else 0))
    return _channels_inv(chans, False, h, w)


def _wither_wavelet(img, delta=0.0, return_rec=False, **opt):
    o = {**DEFAULT, **opt}
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., :3]
    h, w = img.shape[:2]
    C = 1 if img.ndim == 2 else 3
    lossless = delta <= 0
    levels = o.get("levels") or T.auto_levels(h, w)
    flags = o["flags"]
    chans = _channels_fwd(img, lossless)
    Q, offs = [], []
    for ci, ch in enumerate(chans):
        x = T.pad_to(ch - (128 if ci == 0 else 0), levels)
        coef = T.dwt2(x, levels, lossless)
        if lossless:
            Q.append(coef)
            continue
        g = T.band_gains(x.shape, levels, False)
        q = np.zeros(coef.shape, np.int64)
        for name, lv, ori, sl in T.bands(x.shape, levels):
            step = delta * (o["chroma"] if ci else 1.0) / g[name]
            a = np.abs(coef[sl]) / step
            qa = np.floor(a + o["rounding"]).astype(np.int64)
            q[sl] = np.sign(coef[sl]).astype(np.int64) * qa
            nz = qa > 0
            off = float((a[nz] - qa[nz]).mean()) if (o["adapt_offset"] and nz.any()) else 0.0
            offs.append(int(np.clip(round((off + 0.5) * 64), 0, 255)))
        Q.append(q)
    st, buf = K.new_encoder(sum(q.size for q in Q) * 6 + 4096)
    P = K.new_probs()
    _code_all(True, Q, levels, flags, P, st, buf)
    n = K.finish(st, buf)
    body = bytes(buf[:n]) + bytes(offs)
    raw = 0
    if o["raw_fallback"] and len(body) >= img.size:
        body, raw = img.tobytes(), 1
    hdr = struct.pack(HDR, h, w, C, levels, int(lossless), flags, raw, float(delta), float(o["chroma"]))
    data = hdr + body
    if return_rec:
        return data, (img if raw else _recon_wavelet(Q, offs, levels, delta, o, h, w, C))
    return data


def grow(data):
    """生长（解压）。"""
    hs = struct.calcsize(HDR)
    h, w, C, levels, lossless, flags, raw, delta, chroma = struct.unpack(HDR, data[:hs])
    body = data[hs:]
    if raw == 2:
        return _spatial_dec(body, h, w, C, int(delta))
    if raw:
        a = np.frombuffer(body, np.uint8)
        return a.reshape((h, w) if C == 1 else (h, w, 3)).copy()
    m = 1 << levels
    H, W = -(-h // m) * m, -(-w // m) * m
    Q = [np.zeros((H, W), np.int64) for _ in range(C)]
    nb = len(T.bands((H, W), levels))
    noff = 0 if lossless else nb * C
    st, buf = K.new_decoder(body[:len(body) - noff] if noff else body)
    _code_all(False, Q, levels, flags, K.new_probs(), st, buf)
    offs = list(body[len(body) - noff:]) if noff else []
    chans = []
    for ci, q in enumerate(Q):
        if lossless:
            x = T.idwt2(q, levels, True)
        else:
            g = T.band_gains((H, W), levels, False)
            coef = np.zeros((H, W))
            for bi, (name, lv, ori, sl) in enumerate(T.bands((H, W), levels)):
                step = delta * (chroma if ci else 1.0) / g[name]
                off = offs[ci * nb + bi] / 64 - 0.5
                qq = q[sl]
                coef[sl] = np.sign(qq) * (np.abs(qq) + off) * step
            x = T.idwt2(coef, levels, False)
        chans.append(x + (128 if ci == 0 else 0))
    return _channels_inv(chans, bool(lossless), h, w)


def bpp(data, img):
    return len(data) * 8 / (img.shape[0] * img.shape[1])
