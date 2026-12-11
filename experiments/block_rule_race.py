"""Standalone versioned block-rule experiment; run directly for the benchmarks."""
import argparse
import hashlib
import json
import lzma
import struct
import sysconfig
import time
import zlib
from pathlib import Path

BLOCK = 4096
HEAD = struct.Struct('<4sBBQI')
REF = struct.Struct('<Q')
MAGIC = b'BRL\x01'
MODES = ('stored', 'lzma2', 'x86+lzma2', 'rules+lzma2')


def rules(data):
    out, seen = bytearray(), {}
    for pos in range(0, len(data), BLOCK):
        block = data[pos:pos + BLOCK]
        if block.count(block[:1]) == len(block):
            out.extend(b'C' + block[:1])
        elif block in seen:
            out.extend(b'R' + REF.pack(seen[block]))
        else:
            seen[block] = pos
            out.extend(b'L' + block)
    return out


def expand(payload, n):
    pos, out = 0, bytearray()
    while len(out) < n:
        size = min(n - len(out), BLOCK)
        tag = payload[pos:pos + 1]
        pos += 1
        if tag == b'L' and pos + size <= len(payload):
            out.extend(payload[pos:pos + size])
            pos += size
        elif tag == b'C' and pos < len(payload):
            out.extend(payload[pos:pos + 1] * size)
            pos += 1
        elif tag == b'R' and pos + REF.size <= len(payload):
            src, = REF.unpack_from(payload, pos)
            pos += REF.size
            if src % BLOCK or src + size > len(out):
                raise ValueError('invalid block reference')
            out.extend(out[src:src + size])
        else:
            raise ValueError('invalid block token')
    if pos != len(payload):
        raise ValueError('extra block tokens')
    return bytes(out)


def filters(mode, preset):
    chain = [{'id': lzma.FILTER_X86}] if mode == 2 else []
    return chain + [{'id': lzma.FILTER_LZMA2, 'preset': preset}]


def candidates(data, preset):
    crc = zlib.crc32(data)
    for mode in range(len(MODES)):
        payload = rules(data) if mode == 3 else data
        if mode:
            payload = lzma.compress(payload, format=lzma.FORMAT_RAW, filters=filters(mode, preset))
        yield HEAD.pack(MAGIC, mode, preset, len(data), crc) + payload


def encode(data, preset=4):
    return min(candidates(data, preset), key=len)


def decode(blob):
    if len(blob) < HEAD.size:
        raise ValueError('truncated header')
    magic, mode, preset, n, crc = HEAD.unpack_from(blob)
    if magic != MAGIC or mode >= len(MODES) or preset > 9:
        raise ValueError('invalid header')
    payload = blob[HEAD.size:]
    if mode:
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters(mode, preset))
        bound = n + ((n + BLOCK - 1) // BLOCK) if mode == 3 else n
        payload = dec.decompress(payload, max_length=bound + 1)
        if not dec.eof or dec.unused_data or len(payload) > bound:
            raise ValueError('invalid compressed stream')
    data = expand(payload, n) if mode == 3 else payload
    if len(data) != n or zlib.crc32(data) != crc:
        raise ValueError('incorrect length or checksum')
    return data


def check(data, blob):
    if decode(blob) != data:
        raise AssertionError('byte mismatch')


def benchmark(path, preset):
    data = path.read_bytes()
    if len(data) <= 19 * 1024**2:
        raise ValueError(f'not a full >19 MiB input: {path}')
    start = time.perf_counter()
    blobs = list(candidates(data, preset))
    best = min(blobs, key=len)
    elapsed = time.perf_counter() - start
    for blob in blobs:
        check(data, blob)
    return dict(path=str(path), size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                preset=preset, seconds=round(elapsed, 3), selected=MODES[best[4]],
                candidates=dict(zip(MODES, map(len, blobs))), zlib6=len(zlib.compress(data, 6)),
                xz=len(lzma.compress(data, preset=preset)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=(4, 6), type=int, default=4)
    args = parser.parse_args()
    block = bytes(range(256)) * 16
    for sample in (b'', b'x', block, block * 2 + b'\xff' * BLOCK + b'end'):
        for candidate in candidates(sample, args.preset):
            check(sample, candidate)
    libs = Path(sysconfig.get_path('purelib')) / 'numpy.libs'
    dlls = sorted(libs.glob('*openblas*.dll'))
    if not dlls:
        raise FileNotFoundError(str(libs / '*openblas*.dll'))
    for path in [Path(r'C:\Windows\Fonts\mingliub.ttc'), *dlls]:
        print(json.dumps(benchmark(path, args.preset)), flush=True)
