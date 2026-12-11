"""Run directly for the full-file benchmark. LRB v1 is not a GWR format."""
import lzma
import random
import struct
import sysconfig
import time
import zlib
from pathlib import Path

import numpy as np

BLOCK = 32768
STRIDES = (1, 2, 3, 4, 8, 16, 32, 64)
HEADER = struct.Struct('<4sBQ')
MAGIC = b'LRB\x01'
REF = struct.Struct('<I')
COPY = 255


def transform(block, mode, inverse=False):
    if mode == 0:
        return block
    stride = STRIDES[(mode-1) % len(STRIDES)]
    xor = mode > len(STRIDES)
    a = np.frombuffer(block, dtype=np.uint8)
    if inverse:
        # Zero padding makes the last partial row legal; it cannot affect earlier rows.
        rows = np.pad(a, (0, -len(a) % stride)).reshape(-1, stride)
        op = np.bitwise_xor if xor else np.add
        return op.accumulate(rows, axis=0, dtype=np.uint8).tobytes()[:len(a)]
    op = np.bitwise_xor if xor else np.subtract
    return block[:stride] + op(a[stride:], a[:-stride]).tobytes()


def choose(block):
    # Score two small windows with a cheap LZ proxy, breaking ties in favor of identity.
    windows = [block[:512]]
    if len(block) > 1024:
        windows.append(block[len(block)//2:len(block)//2+512])
    return min(range(2*len(STRIDES)+1), key=lambda m: len(zlib.compress(
        b''.join(transform(w, m) for w in windows), 1)))


def rule_stream(data, predict, copy):
    table, literals, seen = bytearray(), bytearray(), {}
    for pos in range(0, len(data), BLOCK):
        block = data[pos:pos+BLOCK]
        if copy and block in seen and len(block) > REF.size:
            table.append(COPY)
            table.extend(REF.pack(seen[block]))
        else:
            if copy:
                seen[block] = pos//BLOCK
            mode = choose(block) if predict else 0
            table.append(mode)
            literals.extend(transform(block, mode))
    return HEADER.pack(MAGIC, 3, len(data)) + lzma.compress(table+literals, preset=6)


def candidates(data):
    yield 'raw', HEADER.pack(MAGIC, 0, len(data)) + data
    yield 'zlib9', HEADER.pack(MAGIC, 1, len(data)) + zlib.compress(data, 9)
    yield 'xz6', HEADER.pack(MAGIC, 2, len(data)) + lzma.compress(data, preset=6)
    for name, p, c in [('identity', False, False), ('copy', False, True),
                       ('predict', True, False), ('predict+copy', True, True)]:
        yield name, rule_stream(data, p, c)


def encode(data):
    return min((blob for _, blob in candidates(data)), key=len)


def decode(blob):
    if len(blob) < HEADER.size:
        raise ValueError('short header')
    magic, mode, n = HEADER.unpack_from(blob)
    if magic != MAGIC or mode > 3:
        raise ValueError('invalid header')
    body = blob[HEADER.size:]
    if mode == 1:
        body = zlib.decompress(body)
    elif mode >= 2:
        body = lzma.decompress(body)
    if mode == 3:
        count = (n+BLOCK-1)//BLOCK
        if count > len(body):
            raise ValueError('short table')
        pos, table = 0, []
        for i in range(count):
            if pos >= len(body):
                raise ValueError('short mode table')
            tag = body[pos]
            pos += 1
            if tag == COPY:
                if pos+REF.size > len(body):
                    raise ValueError('short reference')
                src, = REF.unpack_from(body, pos)
                pos += REF.size
                if src >= i:
                    raise ValueError('invalid reference')
                table.append(~src)
            elif tag <= 2*len(STRIDES):
                table.append(tag)
            else:
                raise ValueError('invalid predictor')
        out = bytearray()
        for tag in table:
            size = min(BLOCK, n-len(out))
            if tag < 0:
                start = (~tag)*BLOCK
                out.extend(out[start:start+size])
            else:
                out.extend(transform(body[pos:pos+size], tag, True))
                pos += size
        if pos != len(body):
            raise ValueError('incorrect literal length')
        body = bytes(out)
    if len(body) != n:
        raise ValueError('incorrect decoded length')
    return body


def self_test():
    rng = random.Random(332)
    for n in (1, 3, 63, 64, 65, BLOCK-1, BLOCK, BLOCK+1):
        sample = rng.randbytes(n)
        for tag in range(2*len(STRIDES)+1):
            assert transform(transform(sample, tag), tag, True) == sample
    block = rng.randbytes(BLOCK)
    repeated = block+rng.randbytes(BLOCK)+block+b'odd'
    for sample in (b'', b'x', block[:-1], block, block+b'x', repeated):
        for _, blob in candidates(sample):
            assert decode(blob) == sample
    assert encode(block) == HEADER.pack(MAGIC, 0, BLOCK)+block
    assert len(rule_stream(repeated, False, True)) < len(rule_stream(repeated, False, False)) or lzma.decompress(rule_stream(repeated, False, True)[HEADER.size:])[2] == COPY
    print('PASS: all predictors; empty/odd/block boundaries; exact copy; random raw fallback', flush=True)


def benchmark(path):
    data = path.read_bytes()
    sizes, best, best_name = {}, None, None
    start = time.perf_counter()
    for name, blob in candidates(data):
        if decode(blob) != data:
            raise AssertionError(name)
        sizes[name] = len(blob)
        if best is None or len(blob) < best:
            best, best_name = len(blob), name
    print(f'{path}\n  bare bytes: raw={len(data)} zlib9={sizes["zlib9"]-HEADER.size} '
          f'xz6={sizes["xz6"]-HEADER.size}\n  complete bytes: {sizes}\n  best={best_name}:{best} '
          f'all verified; encode+verify={time.perf_counter()-start:.3f}s', flush=True)


if __name__ == '__main__':
    self_test()
    libs = Path(sysconfig.get_path('purelib'))/'numpy.libs'
    dlls = sorted(libs.glob('*openblas*.dll'))
    if not dlls:
        raise FileNotFoundError(libs/'*openblas*.dll')
    for path in [Path('C:/Windows/Fonts/mingliub.ttc'), *dlls]:
        benchmark(path)
