"""Lossless single-file rule archives. Strict packs are at most 1024 bytes."""
import argparse
import hashlib
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

from gwr.generators.lcg import (
    synthesize_lcg, generate_lcg,
    synthesize_quadratic_affine, generate_quadratic
)
from gwr.generators.lfsr import (
    berlekamp_massey_gf256, generate_gf256_lfsr,
    berlekamp_massey_gf2, generate_gf2_lfsr
)
from gwr.generators.piecewise import (
    synthesize_piecewise, generate_piecewise,
    synthesize_sparse_patch, generate_sparse_patch,
    synthesize_strided, generate_strided,
)
from gwr.generators.grammar import synthesize_grammar, generate_grammar
from gwr.generators.automata import (
    synthesize_eca, generate_eca,
    synthesize_k_auto, generate_k_auto,
)
from gwr.generators.topology import synthesize_topology, generate_topology


HEADER = struct.Struct('<4sBQ32s')
MAGIC = b'GWR1'
BUDGET = 1024
MAX_DATA = 64 << 20
MAX_PACK = MAX_DATA + (1 << 20)
NAMES = {
    1: 'affine-le',
    2: 'periodic',
    3: 'conventional-zlib',
    4: 'lfsr-gf256',
    5: 'lfsr-gf2',
    6: 'lcg-int',
    7: 'quad-affine',
    8: 'piecewise-affine',
    9: 'sparse-patch',
    10: 'strided-channel',
    11: 'grammar-repair',
    12: 'cellular-eca',
    13: 'k-automatic',
    14: 'morton-topology',
}


class NoMatch(ValueError):
    pass


def read_bounded(path, limit):
    with path.open('rb') as f:
        if os.fstat(f.fileno()).st_size > limit:
            raise ValueError(f'{path}: exceeds {limit} byte limit')
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'{path}: exceeds {limit} byte limit')
    return data


def affine_blocks(size, width, start, step):
    mask = (1 << (8 * width)) - 1
    for pos in range(0, size, width * 4096):
        words = min(4096, (size - pos) // width)
        yield b''.join(((start + (pos // width + i) * step) & mask).to_bytes(width, 'little')
                       for i in range(words))


def rules(data):
    n = len(data)
    max_payload = BUDGET - HEADER.size

    # Mode 1: 1st-order affine in Z/(2^(8w)Z)
    for w in (1, 2, 4, 8):
        if n < 3 * w or n % w:
            continue
        a = int.from_bytes(data[:w], 'little')
        d = (int.from_bytes(data[w:2*w], 'little') - a) % (1 << (8*w))
        probe = min(16*w, n)
        if next(affine_blocks(probe, w, a, d)) != data[:probe]:
            continue
        if all(data.startswith(block, i*w*4096)
               for i, block in enumerate(affine_blocks(n, w, a, d))):
            yield 1, data[:w] + d.to_bytes(w, 'little')

    # Mode 7: 2nd-order quadratic recurrence delta^2 s_t = c2 mod 2^(8w)
    for w in (1, 2, 4, 8):
        if n < 4 * w or n % w:
            continue
        quad = synthesize_quadratic_affine(data, width=w)
        if quad is not None:
            c0, c1, c2, _ = quad
            p = struct.pack('<B', w) + c0.to_bytes(w, 'little') + c1.to_bytes(w, 'little') + c2.to_bytes(w, 'little')
            if len(p) <= max_payload:
                yield 7, p

    # Mode 6: Integer LCG s_{t+1} = (a * s_t + c) mod 2^(8w)
    for w in (1, 2, 4, 8):
        if n < 3 * w or n % w:
            continue
        lcg = synthesize_lcg(data, width=w)
        if lcg is not None:
            a, c, s0 = lcg
            p = struct.pack('<B', w) + a.to_bytes(w, 'little') + c.to_bytes(w, 'little') + s0.to_bytes(w, 'little')
            if len(p) <= max_payload:
                yield 6, p

    # Mode 2: Short periodic repetition
    if n <= 1:
        yield 2, data
    limit = min(n // 2, max_payload)
    if limit:
        prefix = data[:2*limit]
        p = (prefix + prefix).find(prefix, 1)
        if p > limit:
            p = next((k for k in range(1, limit + 1) if prefix[k:] == prefix[:-k]), 0)
        if p and memoryview(data)[p:] == memoryview(data)[:-p]:
            yield 2, data[:p]

    # Mode 4: GF(256) Berlekamp-Massey LFSR
    # Payload format: <H (L) + coeffs (L bytes) + seed (L bytes) => 2 + 2L <= max_payload
    max_gf256_L = (max_payload - 2) // 2
    if n >= 4:
        bm256 = berlekamp_massey_gf256(data, max_degree=max_gf256_L)
        if bm256 is not None:
            coeffs, seed = bm256
            L = len(coeffs)
            p = struct.pack('<H', L) + bytes(coeffs) + seed
            if len(p) <= max_payload:
                yield 4, p

    # Mode 5: GF(2) Bitwise Berlekamp-Massey LFSR
    # Payload format: <H (L) + mask_bytes + seed_bytes => 2 + 2 * ceil(L/8) <= max_payload
    max_gf2_bits = (max_payload - 2) // 2 * 8
    if n >= 4:
        bm2 = berlekamp_massey_gf2(data, max_bits=max_gf2_bits)
        if bm2 is not None:
            L, mask, seed_bytes = bm2
            m_len = (L + 7) // 8
            mask_bytes = mask.to_bytes(m_len, 'little')
            p = struct.pack('<H', L) + mask_bytes + seed_bytes
            if len(p) <= max_payload:
                yield 5, p

    # Mode 8: Piecewise RLE / Affine
    pw = synthesize_piecewise(data, max_payload)
    if pw is not None:
        yield 8, pw

    # Mode 9: Sparse Base + Byte Patches
    sp = synthesize_sparse_patch(data, max_payload)
    if sp is not None:
        yield 9, sp

    # Mode 10: Strided Channel De-interleaving
    st = synthesize_strided(data, max_payload)
    if st is not None:
        yield 10, st

    # Mode 11: Minimal Grammar / Re-Pair Substitution
    gr = synthesize_grammar(data, max_payload)
    if gr is not None:
        yield 11, gr

    # Mode 12: 1D Elementary Cellular Automaton
    eca = synthesize_eca(data, max_payload)
    if eca is not None:
        yield 12, eca

    # Mode 13: k-Automatic Fractal Sequence
    ka = synthesize_k_auto(data, max_payload)
    if ka is not None:
        yield 13, ka

    # Mode 14: Morton 2D Topological Reordering
    topo = synthesize_topology(data, max_payload)
    if topo is not None:
        yield 14, topo


def decode(blob):
    if len(blob) < HEADER.size:
        raise ValueError('truncated header')
    magic, mode, size, digest = HEADER.unpack_from(blob)
    if magic != MAGIC or mode not in NAMES or size > MAX_DATA:
        raise ValueError('unsupported header or decoded size exceeds 64 MiB')
    payload = blob[HEADER.size:]
    if mode != 3 and len(blob) > BUDGET:
        raise ValueError('oversized rule archive')
    if mode == 1:
        w = len(payload) // 2
        if len(payload) not in (2, 4, 8, 16) or size % w:
            raise ValueError('invalid affine parameters')
        data = b''.join(affine_blocks(size, w, int.from_bytes(payload[:w], 'little'),
                                     int.from_bytes(payload[w:], 'little')))
    elif mode == 2:
        if bool(size) != bool(payload) or len(payload) > size:
            raise ValueError('invalid period')
        count, tail = divmod(size, len(payload) or 1)
        data = payload * count + payload[:tail]
    elif mode == 4:
        if len(payload) < 2:
            raise ValueError('truncated gf256 lfsr payload')
        L, = struct.unpack_from('<H', payload)
        if len(payload) != 2 + 2 * L or size < L:
            raise ValueError('invalid gf256 lfsr payload dimensions')
        coeffs = list(payload[2:2 + L])
        seed = payload[2 + L:2 + 2 * L]
        data = generate_gf256_lfsr(coeffs, seed, size)
    elif mode == 5:
        if len(payload) < 2:
            raise ValueError('truncated gf2 lfsr payload')
        L, = struct.unpack_from('<H', payload)
        m_len = (L + 7) // 8
        if len(payload) != 2 + 2 * m_len or (size * 8) < L:
            raise ValueError('invalid gf2 lfsr payload dimensions')
        mask = int.from_bytes(payload[2:2 + m_len], 'little')
        seed_bytes = payload[2 + m_len:2 + 2 * m_len]
        data = generate_gf2_lfsr(L, mask, seed_bytes, size)
    elif mode == 6:
        if len(payload) < 1:
            raise ValueError('truncated lcg payload')
        w, = struct.unpack_from('<B', payload)
        if w not in (1, 2, 4, 8) or len(payload) != 1 + 3 * w or size % w:
            raise ValueError('invalid lcg parameters')
        a = int.from_bytes(payload[1:1 + w], 'little')
        c = int.from_bytes(payload[1 + w:1 + 2 * w], 'little')
        s0 = int.from_bytes(payload[1 + 2 * w:1 + 3 * w], 'little')
        data = generate_lcg(a, c, s0, w, size)
    elif mode == 7:
        if len(payload) < 1:
            raise ValueError('truncated quad-affine payload')
        w, = struct.unpack_from('<B', payload)
        if w not in (1, 2, 4, 8) or len(payload) != 1 + 3 * w or size % w:
            raise ValueError('invalid quad-affine parameters')
        c0 = int.from_bytes(payload[1:1 + w], 'little')
        c1 = int.from_bytes(payload[1 + w:1 + 2 * w], 'little')
        c2 = int.from_bytes(payload[1 + 2 * w:1 + 3 * w], 'little')
        data = generate_quadratic(c0, c1, c2, w, size)
    elif mode == 8:
        data = generate_piecewise(payload, size)
    elif mode == 9:
        data = generate_sparse_patch(payload, size)
    elif mode == 10:
        data = generate_strided(payload, size)
    elif mode == 11:
        data = generate_grammar(payload, size)
    elif mode == 12:
        data = generate_eca(payload, size)
    elif mode == 13:
        data = generate_k_auto(payload, size)
    elif mode == 14:
        data = generate_topology(payload, size)
    else:
        stream = zlib.decompressobj()
        data = stream.decompress(payload, size + 1)
        if not stream.eof or stream.unused_data or stream.unconsumed_tail:
            raise ValueError('incomplete, trailing or oversized zlib data')
    if len(data) != size or hashlib.sha256(data).digest() != digest:
        raise ValueError('decoded length or SHA-256 mismatch')
    return mode, data


def encode(data, fallback):
    rule = min(rules(data), key=lambda item: len(item[1]), default=None)
    if rule is None:
        if not fallback:
            raise NoMatch('no matching rule within 1024 bytes; no archive written')
        rule = 3, zlib.compress(data)
    mode, payload = rule
    blob = HEADER.pack(MAGIC, mode, len(data), hashlib.sha256(data).digest()) + payload
    if decode(blob)[1] != data:
        raise ValueError('full-input verification failed')
    return mode, blob


def publish(path, data):
    # Publish a complete file without racing an existence check or replacing a target.
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.link(tmp.name, path)
    finally:
        os.unlink(tmp.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest='op', required=True)
    for op in ('pack', 'unpack', 'verify'):
        cmd = ops.add_parser(op)
        cmd.add_argument('input', type=Path)
        if op != 'verify':
            cmd.add_argument('output', type=Path, help='new file; never overwritten')
        else:
            cmd.add_argument('original', nargs='?', type=Path, help='also compare every source byte')
        if op == 'pack':
            cmd.add_argument('--fallback', action='store_true', help='allow conventional zlib beyond 1024 bytes on no-match')
    args = parser.parse_args(argv)
    try:
        if args.op == 'pack':
            data = read_bounded(args.input, MAX_DATA)
            mode, blob = encode(data, args.fallback)
            publish(args.output, blob)
        else:
            blob = read_bounded(args.input, MAX_PACK)
            mode, data = decode(blob)
            if args.op == 'unpack':
                publish(args.output, data)
            elif args.original is not None and data != read_bounded(args.original, MAX_DATA):
                raise ValueError('original file differs')
        print(f'{NAMES[mode]} input_bytes={len(data)} archive_bytes={len(blob)}')
        return 0
    except NoMatch as exc:
        print(exc, file=sys.stderr)
        return 3
    except (OSError, ValueError, zlib.error) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
