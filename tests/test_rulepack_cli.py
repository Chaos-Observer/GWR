import hashlib
from pathlib import Path
import random
import struct
import subprocess
import sys


CLI = [sys.executable, '-m', 'gwr.rulepack']
ROOT = Path(__file__).resolve().parents[1]


def run(*args, code=0):
    result = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == code, (result.stdout, result.stderr)
    if code:
        assert not result.stdout
    return result.stdout


def test_rules(tmp_path):
    affine = b''.join(struct.pack('<I', (17 + 100003*i) % 2**32) for i in range(100000))
    period = random.Random(16).randbytes(979)
    for i, (data, mode) in enumerate([(affine, 'affine-le'), (period*300 + period[:50], 'periodic'), (b'', 'periodic')]):
        src, pack, out = [tmp_path / f'{i}.{suffix}' for suffix in ('src', 'pack', 'out')]
        src.write_bytes(data)
        assert mode in run('pack', src, pack)
        assert pack.stat().st_size <= 1024
        if i == 1:
            assert pack.stat().st_size == 1024
        run('verify', pack, src)
        src.unlink()
        run('unpack', pack, out)
        assert out.read_bytes() == data
        run('unpack', pack, out, code=1)
        assert out.read_bytes() == data


def test_failures(tmp_path):
    src, pack, out = [tmp_path / suffix for suffix in ('src', 'pack', 'out')]
    src.write_bytes(b'abcd' * 30000 + b'x')
    run('pack', src, pack, code=3)
    assert not pack.exists()
    assert 'conventional-zlib' in run('pack', src, pack, '--fallback')
    run('verify', pack, src)
    valid = pack.read_bytes()
    src.write_bytes(b'x')
    run('verify', pack, src, code=1)
    for broken in (valid[:-1], valid + b'x', valid[:5] + struct.pack('<Q', 2**48) + valid[13:],
                   valid[:13] + hashlib.sha256(b'x').digest() + valid[45:]):
        pack.write_bytes(broken)
        run('unpack', pack, out, code=1)
        assert not out.exists()
