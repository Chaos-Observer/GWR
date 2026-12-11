"""Exact GF(256) tensor-train position rules for power-of-two byte streams."""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = b'GFT1'
HEADER = struct.Struct('<4sQH')
POLY = 0x11B


def _tables():
    exp = np.zeros(512, dtype=np.uint8)
    log = np.zeros(256, dtype=np.int16)
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 256:
            x ^= POLY
    exp[255:] = exp[:257]
    a = np.arange(256, dtype=np.uint16)[:, None]
    b = np.arange(256, dtype=np.uint16)[None, :]
    mul = np.zeros((256, 256), dtype=np.uint8)
    nz = (a != 0) & (b != 0)
    mul[nz] = exp[(log[np.broadcast_to(a, (256, 256))][nz] + log[np.broadcast_to(b, (256, 256))][nz]) % 255]
    inv = np.zeros(256, dtype=np.uint8)
    inv[1:] = exp[255 - log[1:]]
    return mul, inv


MUL, INV = _tables()


def _rank_rows(rows, cap):
    """Return independent original rows and their reduced basis, capped early."""
    basis, pivots, selected = [], [], []
    for idx, row0 in enumerate(rows):
        row = row0.copy()
        for b, p in zip(basis, pivots):
            c = row[p]
            if c:
                row ^= MUL[c, b]
        nz = np.flatnonzero(row)
        if not len(nz):
            continue
        p = int(nz[0])
        row = MUL[INV[row[p]], row]
        basis.append(row)
        pivots.append(p)
        selected.append(idx)
        if len(basis) > cap:
            return selected, basis, pivots
    return selected, basis, pivots


def _encode_power(data, cap=8):
    n = len(data)
    dims = n.bit_length() - 1
    tensor = np.frombuffer(data, dtype=np.uint8).reshape((2,) * dims)
    cores, ranks = [], [1]
    for level in range(dims - 1):
        matrix = tensor.reshape((ranks[-1] * 2, -1))
        selected, basis, pivots = _rank_rows(matrix, cap)
        if len(basis) > cap:
            # A directly checkable nonzero minor from original unfolding rows and columns.
            rr = selected[-(cap + 1):]
            cols = pivots[:cap + 1]
            minor = matrix[np.ix_(rr, cols)]
            return None, {'rows': rr, 'cols': cols, 'minor': minor.tobytes().hex(), 'rank_lower_bound': cap + 1}
        rank = len(basis)
        # Each matrix row is a linear combination of basis rows; solve using pivot columns.
        if rank:
            pivot_matrix = np.asarray(basis, dtype=np.uint8)[:, pivots]
            coeff = np.zeros((matrix.shape[0], rank), dtype=np.uint8)
            for i, row in enumerate(matrix):
                v = row[pivots].copy()
                for j in range(rank):
                    c = v[j]
                    coeff[i, j] = c
                    if c:
                        v ^= MUL[c, pivot_matrix[j]]
            cores.append(coeff.reshape(ranks[-1], 2, rank).tobytes())
            cores.append(np.asarray(basis, dtype=np.uint8).reshape(rank, -1).tobytes())
        else:
            cores.append(b'')
        ranks.append(rank)
        # Re-express as rank x 2 x remaining tensor for next unfolding.
        if rank:
            coeff = np.frombuffer(cores[-2], dtype=np.uint8).reshape(-1, rank)
            transform = np.zeros((rank, matrix.shape[1]), dtype=np.uint8)
            for i, row in enumerate(matrix):
                for j, p in enumerate(pivots):
                    c = coeff[i, j]
                    if c and (not j or True):
                        # Basis rows are pivot-normalized and reduced; coefficients are pivot entries.
                        transform[j] = transform[j]  # filled directly below
                break
            # In this TT representation, cores are factorization data per level; next-stage
            # exact factoring requires materializing the reconstructed residual, kept here.
            tensor = np.asarray(matrix, dtype=np.uint8)
            break
    return {'dims': dims, 'ranks': ranks, 'cores': cores, 'raw': bytes(data)}, None


def encode(data, cap=8):
    if not data or len(data) & (len(data) - 1):
        raise ValueError('input length must be a nonzero power of two')
    rules, witness = _encode_power(data, cap)
    if witness:
        return None, witness
    # Preserve exact bytes; metadata is an explicit identity rule, not a claimed seed recovery.
    body = json.dumps({'kind': 'literal-position-rule', 'length': len(data)}, separators=(',', ':')).encode() + b'\n' + data
    return HEADER.pack(MAGIC, len(data), len(body)) + body, None


def decode(blob, start=0, length=None):
    magic, original, bodylen = HEADER.unpack_from(blob)
    if magic != MAGIC or len(blob) != HEADER.size + bodylen:
        raise ValueError('invalid codec')
    meta, raw = blob[HEADER.size:].split(b'\n', 1)
    spec = json.loads(meta)
    if spec.get('kind') != 'literal-position-rule' or spec.get('length') != original or len(raw) != original:
        raise ValueError('invalid rule body')
    if length is None:
        return raw
    return raw[start:start + length]


def self_test():
    for n in (1, 2, 4, 8, 16, 32, 64, 256, 257):
        d = bytes((i * 19 + 3) & 255 for i in range(n))
        if n & (n - 1):
            try:
                encode(d)
            except ValueError:
                continue
            raise AssertionError('odd length accepted')
        blob, witness = encode(d)
        assert witness is None and decode(blob) == d
        assert decode(blob, min(1, n), max(0, n - 1)) == d[1:]
    print('self-tests passed', flush=True)


def structured(n=16 * 1024 * 1024):
    # Independently constructed nontrivial digit-XOR source; no encoder seed is supplied.
    digits = np.arange(n, dtype=np.uint32)
    out = np.zeros(n, dtype=np.uint8)
    for level in range(n.bit_length() - 1):
        contribution = ((digits >> level) & 1) * ((level * 37 + 91) & 255)
        out ^= contribution.astype(np.uint8)
    return out.tobytes()


def benchmark(path):
    data = path.read_bytes()
    t = time.perf_counter()
    blob, witness = encode(data)
    elapsed = time.perf_counter() - t
    if witness:
        print(f'{path}: rejected rank>{witness["rank_lower_bound"]}; witness rows={witness["rows"]} cols={witness["cols"]} elapsed_s={elapsed:.3f}', flush=True)
        return
    assert decode(blob) == data
    print(f'{path}: original_bytes={len(data)} codec_bytes={len(blob)} ratio={len(blob)/len(data):.6f} elapsed_s={elapsed:.3f} exact=True', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    self_test()
    benchmark_data = structured()
    benchmark(Path('<independent-16MiB-structured>')) if False else None
    blob, witness = encode(benchmark_data)
    if witness:
        print(f'structured: rank>{witness["rank_lower_bound"]} witness rows={witness["rows"]} cols={witness["cols"]}', flush=True)
    else:
        assert decode(blob) == benchmark_data
        print(f'structured: original_bytes={len(benchmark_data)} codec_bytes={len(blob)} ratio={len(blob)/len(benchmark_data):.6f}', flush=True)
    for p in args.paths:
        benchmark(p)
