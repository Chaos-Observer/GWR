"""可逆整数提升小波变换 (Reversible Integer Lifting Wavelet Transform - CDF 5/3)。

在连续因果场（CCF）架构中充当 Layer 2 的 Bit-Exact（逐位确定性双射保真）通道：
1. 完全基于整数加减法与位移运算 (LeGall 5/3 或 CDF 5/3)。
2. 正反变换具有严格数学双射性质，逆变换无任何浮点舍入误差，保证 100% 逐位还原。
3. 对流形残差进行多尺度空间解耦，将高频与低频残差集中在零附近，形成极陡峭的拉普拉斯分布。
"""

import numpy as np


class IntegerLiftingWavelet2D:
    """可逆 2D 整数提升小波 (CDF 5/3)。"""

    @staticmethod
    def _forward_1d(x: np.ndarray, axis: int = -1) -> np.ndarray:
        """1D 整数提升小波正变换。
        d[n] = x[2n+1] - floor((x[2n] + x[2n+2]) / 2)
        s[n] = x[2n] + floor((d[n-1] + d[n] + 2) / 4)
        """
        x = np.asarray(x, dtype=np.int32)
        if axis != -1 and axis != x.ndim - 1:
            x = np.swapaxes(x, axis, -1)

        n = x.shape[-1]
        if n <= 1:
            if axis != -1 and axis != x.ndim - 1:
                return np.swapaxes(x, axis, -1)
            return x

        half = (n + 1) // 2
        # 分离偶数索引与奇数索引
        even = x[..., 0::2].copy()
        odd = x[..., 1::2].copy()

        n_even = even.shape[-1]
        n_odd = odd.shape[-1]

        # 1. 预测步: high-pass d[n] = odd[n] - ((even[n] + even[n+1]) >> 1)
        # 边界镜像拓展
        even_pad = np.pad(even, [(0, 0)] * (x.ndim - 1) + [(0, 1)], mode="edge")
        predict = (even_pad[..., :n_odd] + even_pad[..., 1:n_odd + 1]) >> 1
        d = odd - predict

        # 2. 更新步: low-pass s[n] = even[n] + ((d[n-1] + d[n] + 2) >> 2)
        d_pad = np.pad(d, [(0, 0)] * (x.ndim - 1) + [(1, 0)], mode="edge")
        update = (d_pad[..., :n_even] + d_pad[..., 1:n_even + 1] + 2) >> 2
        s = even + update

        res = np.concatenate([s, d], axis=-1)
        if axis != -1 and axis != x.ndim - 1:
            res = np.swapaxes(res, axis, -1)
        return res

    @staticmethod
    def _inverse_1d(w: np.ndarray, axis: int = -1) -> np.ndarray:
        """1D 整数提升小波逆变换。"""
        w = np.asarray(w, dtype=np.int32)
        if axis != -1 and axis != w.ndim - 1:
            w = np.swapaxes(w, axis, -1)

        n = w.shape[-1]
        if n <= 1:
            if axis != -1 and axis != w.ndim - 1:
                return np.swapaxes(w, axis, -1)
            return w

        half = (n + 1) // 2
        s = w[..., :half].copy()
        d = w[..., half:].copy()

        n_even = s.shape[-1]
        n_odd = d.shape[-1]

        # 1. 逆更新步: even[n] = s[n] - ((d[n-1] + d[n] + 2) >> 2)
        d_pad = np.pad(d, [(0, 0)] * (w.ndim - 1) + [(1, 0)], mode="edge")
        update = (d_pad[..., :n_even] + d_pad[..., 1:n_even + 1] + 2) >> 2
        even = s - update

        # 2. 逆预测步: odd[n] = d[n] + ((even[n] + even[n+1]) >> 1)
        even_pad = np.pad(even, [(0, 0)] * (w.ndim - 1) + [(0, 1)], mode="edge")
        predict = (even_pad[..., :n_odd] + even_pad[..., 1:n_odd + 1]) >> 1
        odd = d + predict

        # 交叉重组
        out = np.empty_like(w)
        out[..., 0::2] = even
        out[..., 1::2] = odd

        if axis != -1 and axis != w.ndim - 1:
            out = np.swapaxes(out, axis, -1)
        return out

    @classmethod
    def decompose_2d(cls, arr: np.ndarray, levels: int = 2) -> np.ndarray:
        """2D 多尺度小波分解 (行变换 + 列变换)。"""
        res = arr.astype(np.int32).copy()
        h, w = res.shape[:2]

        cur_h, cur_w = h, w
        for _ in range(levels):
            if cur_h < 2 or cur_w < 2:
                break
            # 水平方向分解
            sub = res[:cur_h, :cur_w]
            sub = cls._forward_1d(sub, axis=1)
            # 垂直方向分解
            sub = cls._forward_1d(sub, axis=0)
            res[:cur_h, :cur_w] = sub
            cur_h = (cur_h + 1) // 2
            cur_w = (cur_w + 1) // 2

        return res

    @classmethod
    def reconstruct_2d(cls, arr: np.ndarray, levels: int = 2) -> np.ndarray:
        """2D 多尺度小波逆重构。"""
        res = arr.astype(np.int32).copy()
        h, w = res.shape[:2]

        # 收集每一层的分辨率尺寸
        sizes = []
        cur_h, cur_w = h, w
        for _ in range(levels):
            if cur_h < 2 or cur_w < 2:
                break
            sizes.append((cur_h, cur_w))
            cur_h = (cur_h + 1) // 2
            cur_w = (cur_w + 1) // 2

        # 逆序重构
        for lh, lw in reversed(sizes):
            sub = res[:lh, :lw]
            # 垂直方向逆变换
            sub = cls._inverse_1d(sub, axis=0)
            # 水平方向逆变换
            sub = cls._inverse_1d(sub, axis=1)
            res[:lh, :lw] = sub

        return res
