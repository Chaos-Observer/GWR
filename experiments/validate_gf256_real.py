"""Check real-file GFM1 size lower bounds. Run from the repository root.

Fetch the two URL sources in SOURCES to their named temp files before running.
With --verify the manifest is read-only; SHA256 pins the exact input editions.
Permutations act AFTER GFM1 right zero extension, on the entire address cube.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import gf256_matrix_chain as g

OUT = Path(__file__).with_name('gf256_real_results.json')
WIN = Path(os.environ.get('SystemRoot', 'C:/Windows'))
TMP = Path(tempfile.gettempdir())
SOURCES = [
    (TMP/'gfm-HorseHead.fits', 'https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/HorseHead.fits'),
    (TMP/'gfm-Shakespeare.txt', 'https://www.gutenberg.org/files/100/100-0.txt'),
    (Path(os.environ['LOCALAPPDATA'])/'Programs/Python/Python314/python314.dll', 'CPython 3.14 Windows installation: python314.dll'),
    *[(WIN/p, 'Windows installation: '+p) for p in ('Media/Ring05.wav', 'Web/Screen/img103.png', 'Fonts/msyh.ttc', 'System32/ntoskrnl.exe', 'System32/wbem/cimwin32.mof')],
]
LAYOUTS = ('msb', 'even_then_odd', 'rotate_left_3')


def axes(d, layout):
    a = list(range(d))  # original axes, numbered from MSB
    return {'msb': a, 'even_then_odd': a[::2]+a[1::2], 'rotate_left_3': a[3:]+a[:3]}[layout]


def sample(data, order, rows, cols):
    d = len(order)
    width = 1 << (d-d//2)
    addr = np.array(rows)[:, None]*width + np.array(cols)
    src = np.zeros_like(addr)
    for j, axis in enumerate(order):
        src |= ((addr >> (d-1-j)) & 1) << (d-1-axis)
    return np.where(src < len(data), data[np.minimum(src, len(data)-1)], 0)


def cube(data, order):
    d = len(order)
    a = np.zeros(1 << d, 'B')
    a[:len(data)] = data
    return a.reshape((2,)*d).transpose(order).reshape(1 << (d//2), -1)


def mul(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        b >>= 1
        a = (a << 1) ^ (0x11b if a & 128 else 0)
    return c


# Independent field implementation and diagonal-pivot determinant.
T = np.array([[mul(i,j) for j in range(256)] for i in range(256)], 'B')


def det(a):
    a = a.copy()
    val = 1
    for j in range(len(a)):
        nz = np.flatnonzero(a[j:,j])
        if not nz.size:
            return 0
        p = j+int(nz[0])
        a[[j,p]] = a[[p,j]]  # sign is +1 in characteristic two
        pivot = a[j,j]
        val = T[val,pivot]
        inv = np.flatnonzero(T[pivot] == 1)[0]
        a[j+1:] ^= T[T[a[j+1:,j,None],inv], a[j]]
    return int(val)


def check(data, layout, w):
    d = g.depth(len(data))
    a = cube(data, axes(d, layout))
    for ids, limit in zip((w['rows'], w['cols']), a.shape):
        if len(ids) != 33 or len(set(ids)) != 33 or not all(0 <= i < limit for i in ids):
            raise ValueError('bad certificate indices')
    value = det(a[np.ix_(w['rows'], w['cols'])])
    if not value or value != w['det']:
        raise ValueError('bad minor determinant')


def certify(data, layout):
    d = g.depth(len(data))
    rng = np.random.default_rng(1729)
    rows, cols = [np.sort(rng.choice(1 << k, 192, replace=False)) for k in (d//2, d-d//2)]
    a = sample(data, axes(d, layout), rows, cols)
    _, _, r, c = g.eliminate(a, 32)
    if len(r) != 33:
        raise ValueError('inconclusive bounded probe: '+layout)
    return {'rows': rows[r].tolist(), 'cols': cols[c].tolist(), 'det': det(a[np.ix_(r,c)])}


def selftest():
    g.selftest()
    assert np.array_equal(T, g.M)
    assert det(np.array([[0,0x57],[0x13,0]], 'B')) == 0xfe
    assert det(np.array([[3,4],[3,4]], 'B')) == 0
    for n in (63, 83):
        a = np.arange(n, dtype='B')
        for layout in LAYOUTS:
            order = axes(g.depth(n), layout)
            full = cube(a, order)
            assert np.array_equal(full, sample(a, order, range(full.shape[0]), range(full.shape[1])))
            raw = full.tobytes()
            assert g.decode(g.encode(raw, 16)) == raw
    assert 2*33*17 == 1122 > 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    selftest()
    print('codec, field, determinant, padded layout selftests OK')
    stored = json.loads(OUT.read_text()) if args.verify else None
    result = {'codec_sha256': hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(), 'budget_bytes': 1024, 'minor_order': 33, 'dense_core_lower_bound_bytes': 1122, 'files': []}
    for index,(path, source) in enumerate(SOURCES):
        raw = path.read_bytes()
        assert 0 < len(raw) <= g.LIMIT
        data = np.frombuffer(raw, 'B')
        rec = dict(name=path.name, source=source, length=len(raw), sha256=hashlib.sha256(raw).hexdigest(), cut=g.depth(len(raw))//2, layouts={})
        for layout in LAYOUTS:
            w = stored['files'][index]['layouts'][layout] if stored else certify(data, layout)
            check(data, layout, w)
            rec['layouts'][layout] = w
        result['files'].append(rec)
        print(path.name, len(raw), [w['det'] for w in rec['layouts'].values()])
    if args.verify:
        if result != stored:
            raise ValueError('manifest mismatch')
    else:
        OUT.write_text(json.dumps(result, separators=(',', ':'))+'\n', encoding='ascii')


if __name__ == '__main__':
    main()
