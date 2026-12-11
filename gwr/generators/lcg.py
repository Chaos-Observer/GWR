"""Integer ring Linear Congruential and Piecewise Affine difference engines.

Provides exact algebraic synthesis:
- LCG in Z/(2^w Z): s_{t+1} = (a * s_t + c) mod 2^w for w in (8, 16, 32, 64)
- Higher-order polynomial/affine difference recurrence: delta^d s_t = 0 mod 2^w
- Piecewise affine segments: sequence of affine spans within rulepack budget.
"""

from typing import Optional, Tuple, List
import struct


def synthesize_lcg(sequence: bytes, width: int = 4) -> Optional[Tuple[int, int, int]]:
    """Synthesize LCG parameters (a, c, s0) mod 2^(8*width) from sequence.
    
    Relation: s_{i+1} = (a * s_i + c) mod 2^w
    Requires len(sequence) >= 3 * width.
    """
    w = width
    mod = 1 << (8 * w)
    n = len(sequence)
    if n < 3 * w or n % w != 0:
        return None

    words_count = n // w
    # Read first 3 words
    s0 = int.from_bytes(sequence[0:w], 'little')
    s1 = int.from_bytes(sequence[w:2*w], 'little')
    s2 = int.from_bytes(sequence[2*w:3*w], 'little')

    # s1 - s0 = d0, s2 - s1 = d1
    d0 = (s1 - s0) % mod
    d1 = (s2 - s1) % mod

    # d1 = a * d0 mod mod
    # If d0 is odd, inv(d0, mod) exists uniquely.
    # If d0 is even: d0 = 2^k * odd_part.
    # To have exact LCG, d1 must be divisible by 2^k.
    if d0 == 0:
        # Constant or trivial
        if d1 != 0:
            return None
        a = 1
        c = 0
    else:
        # Count trailing zeros of d0
        tz = (d0 & -d0).bit_length() - 1
        if (d1 & ((1 << tz) - 1)) != 0:
            return None
        reduced_mod = mod >> tz
        d0_odd = d0 >> tz
        d1_red = d1 >> tz
        # pow(d0_odd, -1, reduced_mod)
        try:
            inv_d0 = pow(d0_odd, -1, reduced_mod)
            a_cand = (d1_red * inv_d0) % reduced_mod
        except ValueError:
            return None

        # Check all possible lifts of a_cand to mod 2^w (2^tz candidates, usually tz <= 6)
        if tz > 6:
            # Too many degrees of freedom
            return None

        found_a = None
        for step in range(1 << tz):
            a_lift = a_cand + step * reduced_mod
            c_lift = (s1 - a_lift * s0) % mod
            # Quick check on s2
            if (a_lift * s1 + c_lift) % mod == s2:
                # Check s3 if available
                if words_count > 3:
                    s3 = int.from_bytes(sequence[3*w:4*w], 'little')
                    if (a_lift * s2 + c_lift) % mod != s3:
                        continue
                found_a = a_lift
                break

        if found_a is None:
            return None
        a = found_a

    c = (s1 - a * s0) % mod

    # Verify candidate against entire sequence
    cur = s0
    step_bytes = 4096 * w
    for pos in range(0, n, step_bytes):
        chunk_len = min(step_bytes, n - pos)
        chunk_words = chunk_len // w
        expected = bytearray(chunk_len)
        for i in range(chunk_words):
            expected[i*w:(i+1)*w] = cur.to_bytes(w, 'little')
            cur = (a * cur + c) % mod
        if sequence[pos:pos+chunk_len] != expected:
            return None

    return a, c, s0


def generate_lcg(a: int, c: int, s0: int, width: int, length: int) -> bytes:
    """Generate exact byte sequence from LCG parameters."""
    w = width
    mod = 1 << (8 * w)
    words = length // w
    out = bytearray(length)
    cur = s0
    for i in range(words):
        out[i*w:(i+1)*w] = cur.to_bytes(w, 'little')
        cur = (a * cur + c) % mod
    return bytes(out)


def synthesize_quadratic_affine(sequence: bytes, width: int = 4) -> Optional[Tuple[int, int, int, int]]:
    """Synthesize degree-2 recurrence: delta^2 s_t = const mod 2^w.
    
    s_t = A * t^2 + B * t + C mod 2^w.
    Equivalent to:
    delta s_t = s_{t+1} - s_t = 2A * t + (A + B)
    delta^2 s_t = 2A = const.
    """
    w = width
    mod = 1 << (8 * w)
    n = len(sequence)
    if n < 4 * w or n % w != 0:
        return None

    # delta^2 s_t = c2
    # delta s_0 = c1
    # s_0 = c0
    # s_{t+1} = s_t + delta s_t
    # delta s_{t+1} = delta s_t + c2
    s0 = int.from_bytes(sequence[0:w], 'little')
    s1 = int.from_bytes(sequence[w:2*w], 'little')
    s2 = int.from_bytes(sequence[2*w:3*w], 'little')
    s3 = int.from_bytes(sequence[3*w:4*w], 'little')

    d0 = (s1 - s0) % mod
    d1 = (s2 - s1) % mod
    d2 = (s3 - s2) % mod

    c2 = (d1 - d0) % mod
    if (d2 - d1) % mod != c2:
        return None

    c1 = d0
    c0 = s0

    # Verify across entire sequence
    cur_s = c0
    cur_d = c1
    step_bytes = 4096 * w
    for pos in range(0, n, step_bytes):
        chunk_len = min(step_bytes, n - pos)
        chunk_words = chunk_len // w
        expected = bytearray(chunk_len)
        for i in range(chunk_words):
            expected[i*w:(i+1)*w] = cur_s.to_bytes(w, 'little')
            cur_s = (cur_s + cur_d) % mod
            cur_d = (cur_d + c2) % mod
        if sequence[pos:pos+chunk_len] != expected:
            return None

    return c0, c1, c2, w


def generate_quadratic(c0: int, c1: int, c2: int, width: int, length: int) -> bytes:
    """Generate exact byte sequence from quadratic recurrence."""
    w = width
    mod = 1 << (8 * w)
    words = length // w
    out = bytearray(length)
    cur_s = c0
    cur_d = c1
    for i in range(words):
        out[i*w:(i+1)*w] = cur_s.to_bytes(w, 'little')
        cur_s = (cur_s + cur_d) % mod
        cur_d = (cur_d + c2) % mod
    return bytes(out)
