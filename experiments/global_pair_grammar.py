"""Standalone global pair grammar. Run with zero or more full input file paths."""
import argparse
import lzma
from pathlib import Path
import random
import struct
from time import perf_counter

import numpy as np


HEADER = struct.Struct('<4sIQ')  # magic, rule count, root length
ROUNDS = 12
PER_ROUND = 1024
MIN_COUNT = 8


def encode(data):
    tokens = np.frombuffer(data, dtype=np.uint8).astype(np.uint16)
    rules = []
    for _ in range(ROUNDS):
        # Align pairs again after every contraction. This samples disjoint pairs
        # across the entire current stream, including nonterminal symbols.
        n = len(tokens) // 2
        if n < MIN_COUNT:
            break
        keys = tokens[:2*n:2].astype(np.uint32) << 16
        keys |= tokens[1:2*n:2]
        values, counts = np.unique(keys, return_counts=True)
        eligible = np.flatnonzero(counts >= MIN_COUNT)
        if not len(eligible):
            break
        # Stable tie break by ascending pair key.
        chosen = eligible[np.argsort(-counts[eligible], kind='stable')[:PER_ROUND]]
        pairs = np.sort(values[chosen])
        slot = np.searchsorted(pairs, keys).clip(max=len(pairs)-1)
        hit = pairs[slot] == keys
        first = 256 + len(rules)
        rules.extend((int(k) >> 16, int(k) & 65535) for k in pairs)
        tokens[:2*n:2][hit] = first + slot[hit]
        keep = np.ones(len(tokens), dtype=bool)
        keep[1:2*n:2] = ~hit
        tokens = tokens[keep]
    # One low byte per token, plus a packed bitmap and high bytes for refs.
    refs = tokens >= 256
    return b''.join((HEADER.pack(b'GPG1', len(rules), len(tokens)),
                     np.asarray(rules, dtype='<u2').tobytes(),
                     np.packbits(refs).tobytes(), tokens.astype('u1').tobytes(),
                     (tokens[refs] >> 8).astype('u1').tobytes()))


def decode(blob):
    magic, count, length = HEADER.unpack_from(blob)
    if magic != b'GPG1' or count > ROUNDS * PER_ROUND:
        raise ValueError('invalid header')
    start = HEADER.size
    end = start + 4 * count
    expansion = [bytes([i]) for i in range(256)]
    for left, right in struct.iter_unpack('<HH', blob[start:end]):
        expansion.append(expansion[left] + expansion[right])
    mask_end = end + (length + 7) // 8
    refs = np.unpackbits(np.frombuffer(blob[end:mask_end], dtype='u1'), count=length).astype(bool)
    tokens = np.frombuffer(blob, dtype='u1', count=length, offset=mask_end).astype(np.uint16)
    high = np.frombuffer(blob, dtype='u1', offset=mask_end + length)
    if len(high) != np.count_nonzero(refs):
        raise ValueError('invalid reference stream length')
    tokens[refs] |= high.astype(np.uint16) << 8
    out = bytearray()
    for i in range(0, length, 65536):
        out.extend(b''.join(map(expansion.__getitem__, tokens[i:i+65536].tolist())))
    return bytes(out)


def self_test():
    rng = random.Random(1729)
    for data in ([rng.randbytes(n) for n in (*range(33), 255, 256, 257, 65537)] +
                 [b'x'*8193, b'abcd'*4096, bytes(range(256))*128]):
        blob = encode(data)
        assert decode(blob) == data
        if data == b'abcd'*4096:
            count = HEADER.unpack_from(blob)[1]
            pairs = struct.iter_unpack('<HH', blob[HEADER.size:HEADER.size+4*count])
            assert any(max(pair) >= 256 for pair in pairs)


def timed(fn, value):
    t = perf_counter()
    result = fn(value)
    return result, perf_counter() - t


def xz6(data):
    return lzma.compress(data, format=lzma.FORMAT_XZ, preset=6)


def benchmark(path):
    data = path.read_bytes()
    blob, enc = timed(encode, data)
    packed, gx = timed(xz6, blob)
    baseline, bx = timed(xz6, data)
    restored, dec = timed(decode, lzma.decompress(packed))
    assert restored == data and lzma.decompress(baseline) == data
    _, count, root = HEADER.unpack_from(blob)
    print(f'{path} bytes={len(data)} rules={count} root_tokens={root} naked={len(blob)} '
          f'grammar_xz={len(packed)} whole_xz={len(baseline)} encode_s={enc:.3f} '
          f'grammar_xz_s={gx:.3f} whole_xz_s={bx:.3f} decode_s={dec:.3f} exact=True', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    self_test()
    print('self-tests passed', flush=True)
    for path in args.paths:
        benchmark(path)
