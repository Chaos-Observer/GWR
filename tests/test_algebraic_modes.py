import hashlib
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import unittest

from gwr.generators.lcg import generate_lcg, generate_quadratic
from gwr.generators.lfsr import generate_gf2_lfsr, generate_gf256_lfsr
from gwr.generators.automata import generate_eca, generate_k_auto
from gwr.rulepack import BUDGET, HEADER, NoMatch, decode, encode


CLI = [sys.executable, '-m', 'gwr.rulepack']
ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, code=0):
    result = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
    if code:
        assert not result.stdout
    return result.stdout


class TestAlgebraicModes(unittest.TestCase):
    def _verify_cli_roundtrip(self, tmp_path: Path, name: str, data: bytes, expected_mode: str, max_archive_bytes: int = BUDGET):
        src = tmp_path / f'{name}.src'
        pack = tmp_path / f'{name}.pack'
        out = tmp_path / f'{name}.out'
        src.write_bytes(data)

        stdout = run_cli('pack', str(src), str(pack))
        self.assertIn(expected_mode, stdout)
        archive_size = pack.stat().st_size
        self.assertLessEqual(archive_size, max_archive_bytes)

        run_cli('verify', str(pack), str(src))
        src.unlink()
        run_cli('unpack', str(pack), str(out))
        self.assertEqual(out.read_bytes(), data)
        return archive_size

    def test_mode4_gf256_lfsr_1mb(self):
        import tempfile
        rng = random.Random(2026)
        L = 32
        coeffs = [rng.randint(1, 255) for _ in range(L)]
        seed = rng.randbytes(L)
        size = 1 << 20  # 1 MiB
        data = generate_gf256_lfsr(coeffs, seed, size)

        with tempfile.TemporaryDirectory() as td:
            archive_size = self._verify_cli_roundtrip(
                Path(td), 'gf256_1mb', data, 'lfsr-gf256', max_archive_bytes=HEADER.size + 2 + 2 * L
            )
            self.assertEqual(archive_size, HEADER.size + 2 + 2 * L)

    def test_mode4_gf256_budget_boundary(self):
        import tempfile
        rng = random.Random(99)
        # Max GF(256) degree under 1024-byte archive: 45 + 2 + 2*488 = 1023 <= 1024
        L_ok = 488
        coeffs_ok = [rng.randint(1, 255) for _ in range(L_ok)]
        seed_ok = rng.randbytes(L_ok)
        data_ok = generate_gf256_lfsr(coeffs_ok, seed_ok, 4096)

        mode, blob = encode(data_ok, fallback=False)
        self.assertEqual(mode, 4)
        self.assertEqual(len(blob), 1023)
        self.assertEqual(decode(blob)[1], data_ok)

        # Degree 489 exceeds payload budget: 45 + 2 + 2*489 = 1025 > 1024
        L_over = 489
        coeffs_over = [rng.randint(1, 255) for _ in range(L_over)]
        seed_over = rng.randbytes(L_over)
        data_over = generate_gf256_lfsr(coeffs_over, seed_over, 4096)

        with self.assertRaises(NoMatch):
            encode(data_over, fallback=False)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / 'over.src'
            pack = td_path / 'over.pack'
            src.write_bytes(data_over)
            run_cli('pack', str(src), str(pack), code=3)
            self.assertFalse(pack.exists())
            stdout = run_cli('pack', str(src), str(pack), '--fallback')
            self.assertIn('conventional-zlib', stdout)
            run_cli('verify', str(pack), str(src))

    def test_mode5_gf2_lfsr_1mb(self):
        import tempfile
        # Primitive polynomial x^31 + x^3 + 1 -> taps at 31 and 3 (1-indexed: bit 2 and bit 30)
        L = 31
        mask = (1 << 30) | (1 << 2)
        seed_bytes = b'\xa5\x5a\xf0\x0f'
        size = 1 << 20  # 1 MiB
        data = generate_gf2_lfsr(L, mask, seed_bytes, size)

        with tempfile.TemporaryDirectory() as td:
            archive_size = self._verify_cli_roundtrip(
                Path(td), 'gf2_1mb', data, 'lfsr-gf2', max_archive_bytes=128
            )
            self.assertEqual(archive_size, HEADER.size + 2 + 2 * ((L + 7) // 8))

    def test_mode6_lcg_widths_and_2mb(self):
        import tempfile
        # 64-bit LCG (MMIX parameters) over 2 MiB
        a64 = 6364136223846793005
        c64 = 1442695040888963407
        s0_64 = 0x123456789ABCDEF0
        data64 = generate_lcg(a64, c64, s0_64, width=8, length=2 << 20)

        with tempfile.TemporaryDirectory() as td:
            archive_size = self._verify_cli_roundtrip(
                Path(td), 'lcg64_2mb', data64, 'lcg-int', max_archive_bytes=HEADER.size + 1 + 24
            )
            self.assertEqual(archive_size, HEADER.size + 25)

        # 32-bit LCG with even difference d0 (trailing zeros > 0) to verify lifting
        a32 = 1664525
        c32 = 1013904224  # chosen so s1 - s0 is even
        s0_32 = 2
        data32 = generate_lcg(a32, c32, s0_32, width=4, length=1 << 16)
        mode, blob = encode(data32, fallback=False)
        self.assertEqual(mode, 6)
        self.assertEqual(len(blob), HEADER.size + 1 + 12)
        self.assertEqual(decode(blob)[1], data32)

    def test_mode7_quad_affine_1mb(self):
        import tempfile
        c0 = 123456789
        c1 = 987654321
        c2 = 0xDEADBEEF
        data = generate_quadratic(c0, c1, c2, width=4, length=1 << 20)

        with tempfile.TemporaryDirectory() as td:
            archive_size = self._verify_cli_roundtrip(
                Path(td), 'quad_1mb', data, 'quad-affine', max_archive_bytes=HEADER.size + 1 + 12
            )
            self.assertEqual(archive_size, HEADER.size + 13)

    def test_uncompressible_and_corrupted_archives(self):
        import tempfile
        high_entropy = random.Random(42).randbytes(65536)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / 'rand.src'
            pack = td_path / 'rand.pack'
            out = td_path / 'rand.out'
            src.write_bytes(high_entropy)

            run_cli('pack', str(src), str(pack), code=3)
            self.assertFalse(pack.exists())

            stdout = run_cli('pack', str(src), str(pack), '--fallback')
            self.assertIn('conventional-zlib', stdout)
            run_cli('verify', str(pack), str(src))

            # Corrupt a valid Mode 6 archive and verify strict rejection
            lcg_data = generate_lcg(1664525, 1013904223, 7, width=4, length=1024)
            _, valid_blob = encode(lcg_data, fallback=False)
            corrupt_cases = [
                valid_blob[:-1],
                valid_blob + b'\x00',
                valid_blob[:5] + struct.pack('<Q', 1025) + valid_blob[13:],
                valid_blob[:13] + hashlib.sha256(b'corrupt').digest() + valid_blob[45:],
                valid_blob + b'x' * (BUDGET + 1 - len(valid_blob)),
            ]
            for idx, bad in enumerate(corrupt_cases):
                bad_pack = td_path / f'bad_{idx}.pack'
                bad_pack.write_bytes(bad)
                run_cli('unpack', str(bad_pack), str(out), code=1)
                self.assertFalse(out.exists())

    def test_mode11_to_14_nature_math_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Mode 11: Grammar / Re-Pair repetitive template
            tmpl = b'id=100,status=active,role=worker\n' * 80
            m11, b11 = encode(tmpl, fallback=False)
            self.assertIn(m11, (2, 11))
            self.assertLessEqual(len(b11), BUDGET)
            self.assertEqual(decode(b11)[1], tmpl)

            # Mode 12: 1D ECA Rule 30
            p12 = struct.pack('<BH', 30, 8) + b'\x00\x00\x00\x00\x01\x00\x00\x00'
            eca_data = generate_eca(p12, 2048)
            self._verify_cli_roundtrip(td_path, 'eca_rule30', eca_data, 'cellular-eca', max_archive_bytes=64)

            # Mode 13: k-Automatic Thue-Morse
            p13 = struct.pack('<BB', 2, 2) + bytes([0, 1, 1, 0]) + bytes([65, 66])
            tm_data = generate_k_auto(p13, 4096)
            self._verify_cli_roundtrip(td_path, 'thue_morse', tm_data, 'k-automatic', max_archive_bytes=64)

            # Mode 14: Morton 2D 64x64 quadrant-constant grid
            w = 64
            grid = bytearray(w * w)
            for y in range(w):
                for x in range(w):
                    grid[y * w + x] = (10 if x < 32 else 20) + (0 if y < 32 else 5)
            self._verify_cli_roundtrip(td_path, 'morton_64x64', bytes(grid), 'morton-topology', max_archive_bytes=256)


if __name__ == '__main__':
    unittest.main()
