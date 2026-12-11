"""Space-Filling Curve Topological Reordering (Mode 14: Morton Z-order / Hilbert).

Bijectively reorders 2D grid data (W x H bytes, where N = W * H and W = 2^k)
along a Morton Z-order space-filling curve so spatially adjacent 2D regions
become contiguous 1D runs, then encodes the reordered 1D stream via
Piecewise RLE/Affine (Mode 8).

Payload format:
  <BB: curve_type (0=Morton-2D), log2_width (k, so W = 1 << k)
  inner_payload: Mode 8 (piecewise-affine) payload of the reordered stream
"""

import struct
from typing import Optional

from gwr.generators.piecewise import generate_piecewise, synthesize_piecewise


def _morton_index(x: int, y: int) -> int:
    """Interleave bits of x (even bits) and y (odd bits) for 2D Morton Z-order."""
    z = 0
    bit = 0
    while x or y:
        z |= ((x & 1) << bit) | ((y & 1) << (bit + 1))
        x >>= 1
        y >>= 1
        bit += 2
    return z


def _morton_reorder(data: bytes, k: int) -> bytes:
    """Reorder row-major W x W (W = 2^k) 2D grid into Morton Z-order 1D stream."""
    w = 1 << k
    n = w * w
    if len(data) != n:
        raise ValueError("Morton 2D requires square power-of-2 size")
    out = bytearray(n)
    for y in range(w):
        row_off = y * w
        for x in range(w):
            out[_morton_index(x, y)] = data[row_off + x]
    return bytes(out)


def _morton_unorder(reordered: bytes, k: int) -> bytes:
    """Inverse bijection: Morton Z-order 1D stream back to row-major W x W 2D grid."""
    w = 1 << k
    n = w * w
    if len(reordered) != n:
        raise ValueError("Morton 2D requires square power-of-2 size")
    out = bytearray(n)
    for y in range(w):
        row_off = y * w
        for x in range(w):
            out[row_off + x] = reordered[_morton_index(x, y)]
    return bytes(out)


def synthesize_topology(data: bytes, max_payload: int) -> Optional[bytes]:
    n = len(data)
    if n < 64 or max_payload < 6:
        return None
    # Check if n is a square power of 2: n = 4^k = (2^k)^2
    if n & (n - 1) != 0:
        return None
    bit_len = n.bit_length() - 1
    if bit_len % 2 != 0:
        return None
    k = bit_len // 2
    if k < 3 or k > 9:
        # Cap at 512x512 (256 KiB) for fast exact bijection
        return None

    reordered = _morton_reorder(data, k)
    inner = synthesize_piecewise(reordered, max_payload - 2)
    if inner is not None:
        return struct.pack('<BB', 0, k) + inner
    return None


def generate_topology(payload: bytes, size: int) -> bytes:
    if len(payload) < 2:
        raise ValueError("truncated topology payload")
    curve_type, k = struct.unpack_from('<BB', payload, 0)
    if curve_type != 0 or k < 3 or k > 12:
        raise ValueError("unsupported topology curve or dimension")
    expected_n = 1 << (2 * k)
    if size != expected_n:
        raise ValueError("topology size mismatch")
    reordered = generate_piecewise(payload[2:], size)
    return _morton_unorder(reordered, k)
