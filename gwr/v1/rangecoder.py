"""自适应二进制区间编码器（LZMA 风格）。

编码器与解码器暴露同一接口 bit(ctx, b) / bypass(b)：
编码器写入 b 并返回 b；解码器忽略 b，返回解出的比特。
这样编解码共用一套建模代码，天然保证对称（解码端能复现编码端的每个决策）。
"""

PROB_BITS = 11
PROB_ONE = 1 << PROB_BITS
MOVE_BITS = 5
TOP = 1 << 24


class Encoder:
    is_encoder = True

    def __init__(self, n_ctx=8192):
        self.p = [PROB_ONE >> 1] * n_ctx
        self.low = 0
        self.range = 0xFFFFFFFF
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self):
        low = self.low
        if (low & 0xFFFFFFFF) < 0xFF000000 or low >= (1 << 32):
            carry = low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (low & 0x00FFFFFF) << 8

    def bit(self, ctx, b):
        p = self.p[ctx]
        bound = (self.range >> PROB_BITS) * p
        if b:
            self.low += bound
            self.range -= bound
            self.p[ctx] = p - (p >> MOVE_BITS)
        else:
            self.range = bound
            self.p[ctx] = p + ((PROB_ONE - p) >> MOVE_BITS)
        while self.range < TOP:
            self.range <<= 8
            self._shift_low()
        return 1 if b else 0

    def bypass(self, b):
        self.range >>= 1
        if b:
            self.low += self.range
        while self.range < TOP:
            self.range <<= 8
            self._shift_low()
        return 1 if b else 0

    def finish(self):
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class Decoder:
    is_encoder = False

    def __init__(self, data, n_ctx=8192):
        self.p = [PROB_ONE >> 1] * n_ctx
        self.data = data
        self.pos = 0
        self.range = 0xFFFFFFFF
        self.code = 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF

    def _byte(self):
        if self.pos < len(self.data):
            v = self.data[self.pos]
            self.pos += 1
            return v
        return 0

    def bit(self, ctx, b=0):
        p = self.p[ctx]
        bound = (self.range >> PROB_BITS) * p
        if self.code < bound:
            self.range = bound
            self.p[ctx] = p + ((PROB_ONE - p) >> MOVE_BITS)
            r = 0
        else:
            self.code -= bound
            self.range -= bound
            self.p[ctx] = p - (p >> MOVE_BITS)
            r = 1
        while self.range < TOP:
            self.range <<= 8
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF
        return r

    def bypass(self, b=0):
        self.range >>= 1
        if self.code >= self.range:
            self.code -= self.range
            r = 1
        else:
            r = 0
        while self.range < TOP:
            self.range <<= 8
            self.code = ((self.code << 8) | self._byte()) & 0xFFFFFFFF
        return r
