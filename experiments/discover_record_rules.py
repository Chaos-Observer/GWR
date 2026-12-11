"""独立实验：python experiments/discover_record_rules.py；不读写正式 GWR 格式。"""

import random
import struct
import sys
import zlib
from pathlib import Path

MAGIC = b'RR\x01'
MOD = 1 << 32
MASK = MOD - 1
# 原长、步距、偏移、字节序、旁路压缩标记、乘数、增量、种子、补丁数
LAYOUT = struct.Struct('<QBBBBIIIQ')
PATCH = struct.Struct('<QI')
ORDERS = ('little', 'big')


def _pack(data):
    compressed = zlib.compress(data, 9)
    return (1, compressed) if len(compressed) < len(data) else (0, data)


def _discover(data):
    best_score, best = 0, None
    for step in range(1, 33):
        count = len(data) // step
        if count < 16:
            continue
        # 1..3 字节记录放不下独立的 32 位字段，因此没有合法偏移。
        for off in range(step - 3):
            for endian, order in enumerate(ORDERS):
                xs = [int.from_bytes(data[i*step+off:i*step+off+4], order)
                      for i in range(min(count, 64))]
                seen = set()
                for i in range(min(12, len(xs)-2)):
                    x, y, z = xs[i:i+3]
                    d, e = (y-x) & MASK, (z-y) & MASK
                    # 解 d*a=e mod 2^32；消去公因子，取一个同余代表。
                    g = (d & -d) or MOD
                    if e % g:
                        continue
                    a = (e//g * pow(d//g, -1, MOD//g)) % (MOD//g)
                    b = (y-a*x) & MASK
                    # 奇乘数可从干净三元组倒推，避免首记录异常污染种子。
                    seed = xs[0]
                    if a & 1:
                        seed, inv = x, pow(a, -1, MOD)
                        for _ in range(i):
                            seed = ((seed-b)*inv) & MASK
                    key = a, b, seed
                    if key in seen:
                        continue
                    seen.add(key)
                    v, hits = seed, 0
                    for actual in xs:
                        hits += actual == v
                        v = (v*a+b) & MASK
                    if hits*4 < 3*len(xs):
                        continue
                    score = count * (4*len(xs) - PATCH.size*(len(xs)-hits)) // len(xs)
                    if score > best_score:
                        best_score, best = score, (step, off, endian, a, b, seed)
    return best


def encode(data: bytes) -> bytes:
    mode, payload = _pack(data)
    fallback = MAGIC + bytes([mode]) + payload
    rule = _discover(data)
    if rule is None:
        return fallback
    step, off, endian, a, b, v = rule
    seed, count = v, len(data)//step
    patches, other = bytearray(), bytearray()
    for i in range(count):
        pos = i*step + off
        actual = int.from_bytes(data[pos:pos+4], ORDERS[endian])
        if actual != v:
            patches.extend(PATCH.pack(i, actual))
        v = (a*v+b) & MASK
        other.extend(data[i*step:pos])
        other.extend(data[pos+4:(i+1)*step])
    other.extend(data[count*step:])
    flag, payload = _pack(other)
    header = LAYOUT.pack(len(data), step, off, endian, flag, a, b, seed, len(patches)//PATCH.size)
    candidate = MAGIC + b'\x02' + header + patches + payload
    return candidate if len(candidate) < len(fallback) else fallback


def decode(blob: bytes) -> bytes:
    if not blob.startswith(MAGIC) or len(blob) < 4:
        raise ValueError('无效版本头')
    mode = blob[3]
    if mode in (0, 1):
        return zlib.decompress(blob[4:]) if mode else blob[4:]
    if mode != 2 or len(blob) < 4 + LAYOUT.size:
        raise ValueError('无效模式或布局头')
    n, step, off, endian, flag, a, b, v, k = LAYOUT.unpack_from(blob, 4)
    if not (4 <= step <= 32 and off <= step-4 and endian < 2 and flag < 2):
        raise ValueError('无效布局')
    count = n//step
    pos = 4 + LAYOUT.size
    end = pos + PATCH.size*k
    if k > count or end > len(blob):
        raise ValueError('无效补丁长度')
    patches = dict(PATCH.iter_unpack(blob[pos:end]))
    if len(patches) != k or any(i >= count for i in patches):
        raise ValueError('无效补丁索引')
    other = zlib.decompress(blob[end:]) if flag else blob[end:]
    if len(other) != n-4*count:
        raise ValueError('旁路长度不匹配')
    out = bytearray()
    for i in range(count):
        pos = i*(step-4)
        out.extend(other[pos:pos+off])
        out.extend(patches.get(i, v).to_bytes(4, ORDERS[endian]))
        out.extend(other[pos+off:(i+1)*(step-4)])
        # 补丁只覆盖输出，不改变生成器状态。
        v = (a*v+b) & MASK
    out.extend(other[count*(step-4):])
    return bytes(out)


def _mixed(step, off, order, count):
    rng = random.Random(716)
    v, out = rng.getrandbits(32), bytearray()
    for i in range(count):
        rec = bytearray(rng.randbytes(step))
        actual = v ^ int(i in (0, 7, 71, count-1))
        rec[off:off+4] = actual.to_bytes(4, order)
        out.extend(rec)
        v = (1664525*v+1013904223) & MASK
    return bytes(out) + rng.randbytes(3)


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    try:
        from gwr.archive import wither_bytes, grow_bytes
    except ImportError as err:
        wither_bytes = None
        print('GWR 不可用:', err)
    cases = [('空', b''), ('短', b'\x00\xff\x80'),
             ('混合LE', _mixed(13, 5, 'little', 96)),
             ('混合BE', _mixed(21, 9, 'big', 4096)),
             ('随机', random.Random(535).randbytes(1024))]
    for name in ('requirements.txt', 'gwr/v3/__init__.py', 'test_small_recon.jpg'):
        cases.append((name, (root/name).read_bytes()))
    print('样本 | 原始 | zlib裸流 | 完整原型 | 模式/布局 | GWR字节流')
    for name, data in cases:
        blob = encode(data)
        assert decode(blob) == data, name
        mode = ('raw', 'zlib', 'rule')[blob[3]]
        if name.startswith('混合'):
            assert mode == 'rule', name
        if mode == 'rule':
            _, step, off, endian, _, _, _, _, k = LAYOUT.unpack_from(blob, 4)
            mode += f'({step},{off},{ORDERS[endian]},补丁{k})'
        baseline = '跳过'
        if wither_bytes is not None and len(data) <= 2048:
            gwr = wither_bytes(data)
            assert grow_bytes(gwr) == data, name
            baseline = len(gwr)
        print(name, len(data), len(zlib.compress(data, 9)), len(blob), mode, baseline, sep=' | ')


if __name__ == '__main__':
    main()
