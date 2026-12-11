"""Experimental GFM1: AES field, MSB-first binary addresses, right zero padding."""
import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np

LIMIT = 64 << 20
HEADER = struct.Struct('<4sI')


def tables():
    a = np.arange(256, dtype=np.uint16)
    m = np.zeros((256, 256), dtype=np.uint8)
    for bit in range(8):
        m[:, np.arange(256) >> bit & 1 == 1] ^= a.astype('B')[:, None]
        a = (a << 1) ^ ((a >> 7) * 0x11b)
    return m, (m == 1).argmax(axis=1)


M, INV = tables()


def depth(n):
    return max(1, (max(1, n) - 1).bit_length())


def eliminate(rows, cap):
    """A = C B: each new residual is normalized at its first nonzero column."""
    basis, piv, ids = [], [], []
    coeff = np.zeros((len(rows), min(cap + 1, *rows.shape)), 'B')
    for i, row in enumerate(rows):
        v = row.copy()
        for j, (p, b) in enumerate(zip(piv, basis)):
            c = v[p]
            coeff[i, j] = c
            if c:
                v ^= M[c, b]
        p = int(v.argmax()) if v.size else 0
        if v.size and v[p]:
            # Any nonzero residual entry extends the nonsingular pivot minor.
            coeff[i, len(basis)] = v[p]
            ids.append(i)
            piv.append(p)
            basis.append(M[INV[v[p]], v])
            if len(basis) > cap:
                break
    return coeff[:, :len(basis)], np.asarray(basis, dtype='B'), ids, piv


def encode(data, max_rank=8):
    if len(data) > LIMIT or not 1 <= max_rank <= 64:
        raise ValueError('input limit 64 MiB; rank cap must be 1..64')
    d = depth(len(data))
    a = np.zeros(1 << d, 'B')
    a[:len(data)] = np.frombuffer(data, 'B')
    blob = bytearray(HEADER.pack(b'GFM1', len(data)))
    known = {}
    left = 1
    for level in range(d):
        if level + 1 == d:
            core = a.reshape(left * 2, 1)
        else:
            rows = a.reshape(left * 2, -1)
            core, a, ids, _ = eliminate(rows, max_rank)
            if len(ids) > max_rank:
                raise ValueError(f'rank exceeds {max_rank} at depth {level + 1}')
            if not ids:  # Rank-one representation of the zero tensor.
                core = np.zeros((2 * left, 1), 'B')
                a = np.zeros((1, rows.shape[1]), 'B')
        right = core.shape[1]
        key = (left, right, core.tobytes())
        if key in known:
            blob.extend((0, known[key]))
        else:
            blob.append(right)
            blob.extend(key[2])
            known[key] = level
        left = right
    return bytes(blob)


def decode(blob):
    if len(blob) < HEADER.size:
        raise ValueError('short header')
    magic, n = HEADER.unpack_from(blob)
    if magic != b'GFM1' or n > LIMIT:
        raise ValueError('bad header')
    pos, left, cores = HEADER.size, 1, []
    for level in range(depth(n)):
        if pos >= len(blob):
            raise ValueError('missing layer')
        right = blob[pos]
        pos += 1
        if right == 0:
            if pos >= len(blob) or blob[pos] >= level:
                raise ValueError('invalid reference')
            core = cores[blob[pos]]
            pos += 1
            if core.shape[0] != left:
                raise ValueError('incompatible layer')
        else:
            if right > 64:
                raise ValueError('invalid rank')
            size = 2 * left * right
            core = np.frombuffer(blob, 'B', count=size, offset=pos).reshape(left, 2, right)
            pos += size
        cores.append(core)
        left = core.shape[2]
        if left > min(1 << (level + 1), 1 << (depth(n) - level - 1)):
            raise ValueError('rank exceeds unfolding dimensions')
    if pos != len(blob) or left != 1:
        raise ValueError('bad termination')
    a = np.ones((1, 1), 'B')
    for core in reversed(cores):
        # Each expanded suffix array is bounded by the padded input length.
        b = np.zeros((core.shape[0], 2, a.shape[1]), 'B')
        for (i, bit, j), c in np.ndenumerate(core):
            if c:
                b[i, bit] ^= M[c, a[j]]
        a = b.reshape(core.shape[0], -1)
    if a[0, n:].any():
        raise ValueError('nonzero padding')
    return a[0, :n].tobytes()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def witness(path, cap):
    if not 1 <= cap <= 64:
        raise ValueError('rank cap must be 1..64')
    n = path.stat().st_size
    d = depth(n)
    cut = d // 2
    width = 1 << (d - cut)
    # Probe only original entries, capped at 128 rows and 256 columns.
    nr = min(128, n // width)
    nc = min(256, width)
    if nr <= cap or nc <= cap:
        raise ValueError('bounded probe inconclusive')
    rid = np.linspace(0, n // width - 1, nr, dtype=np.int64)
    cid = np.linspace(0, width - 1, nc, dtype=np.int64)
    with path.open('rb') as f:
        sample = np.empty((nr, nc), 'B')
        for i, r in enumerate(rid):
            f.seek(int(r) * width)
            sample[i] = np.frombuffer(f.read(width), 'B')[cid]
    _, _, rows, cols = eliminate(sample, cap)
    if len(rows) <= cap:
        raise ValueError('bounded probe inconclusive')
    return dict(format='GFM1-minor', size=n, sha256=digest(path), cut=cut, max_rank=cap,
                rows=rid[rows].tolist(), cols=cid[cols].tolist(), minor=sample[np.ix_(rows, cols)].tobytes().hex())


def verify(path, w):
    n = path.stat().st_size
    if (w['format'] != 'GFM1-minor' or n != w['size'] or digest(path) != w['sha256']
            or not 0 < w['cut'] < depth(n) or not 1 <= w['max_rank'] <= 64):
        raise ValueError('witness metadata mismatch')
    width = 1 << (depth(n) - w['cut'])
    k = w['max_rank'] + 1
    rows, cols = w['rows'], w['cols']
    for ids, limit in ((rows, 1 << w['cut']), (cols, width)):
        if len(ids) != k or len(set(ids)) != k or not all(0 <= x < limit for x in ids):
            raise ValueError('bad indices')
    with path.open('rb') as f:
        a = np.zeros((k, k), 'B')
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                if r * width + c < n:
                    f.seek(r * width + c)
                    a[i, j] = f.read(1)[0]
    if a.tobytes().hex() != w['minor']:
        raise ValueError('minor differs')
    # Independent square-matrix check, using row swaps and diagonal pivots.
    for j in range(k):
        nz = np.flatnonzero(a[j:, j])
        if not nz.size:
            raise ValueError('singular minor')
        p = j + int(nz[0])
        a[[j, p]] = a[[p, j]]
        a[j] = M[INV[a[j, j]], a[j]]
        a[j+1:] ^= M[a[j+1:, j, None], a[j]]


def generate(bits=24):
    # Direct address recursion: composition of scalar affine maps. Each suffix
    # is affine in the prefix state, hence every unfolding has rank at most 2.
    x = np.array([23], 'B')
    for j in range(bits):
        y = np.empty(2 * len(x), 'B')
        y[::2] = M[3 + j, x] ^ (59 + j)
        y[1::2] = M[85 - j, x] ^ (117 + j)
        x = y
    return x.tobytes()


def selftest():
    assert M[0x57, 0x13] == 0xfe and np.all(M[np.arange(1, 256), INV[1:]] == 1)
    rng = np.random.default_rng(35)
    for data in [b'', b'\0', bytes(73), generate(10)] + [rng.bytes(i) for i in (1, 2, 3, 7, 16, 65, 128)]:
        assert decode(encode(data, 16)) == data
    assert decode(encode(generate(12), 2)) == generate(12)
    try:
        encode(generate(12), 1)
    except ValueError:
        return
    raise AssertionError('expected rank > 1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('encode', 'decode', 'witness', 'verify', 'generate', 'selftest'):
        p = sub.add_parser(cmd)
        if cmd != 'selftest':
            p.add_argument('path', type=Path)
        if cmd in ('encode', 'decode', 'witness', 'verify'):
            p.add_argument('other', type=Path)
        if cmd in ('encode', 'witness'):
            p.add_argument('--max-rank', type=int, default=8)
    args = parser.parse_args()
    start = time.perf_counter()
    cmd = args.cmd
    if cmd == 'selftest':
        selftest()
    elif cmd == 'generate':
        args.path.write_bytes(generate())
    elif cmd == 'witness':
        w = witness(args.path, args.max_rank)
        args.other.write_text(json.dumps(w, indent=2), encoding='ascii')
    elif cmd == 'verify':
        verify(args.path, json.loads(args.other.read_text(encoding='ascii')))
    else:
        if args.path.stat().st_size > (LIMIT if cmd == 'encode' else 1 << 20):
            raise ValueError('input exceeds experimental limit')
        data = args.path.read_bytes()
        out = encode(data, args.max_rank) if cmd == 'encode' else decode(data)
        args.other.write_bytes(out)
        print(f'input={len(data)} output={len(out)}')
    print(f'{cmd} OK {time.perf_counter()-start:.4f}s')


if __name__ == '__main__':
    main()
