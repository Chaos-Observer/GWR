"""Galois Field LFSR and Berlekamp-Massey Synthesis Engine.

Provides exact algebraic synthesis:
- GF(2) Berlekamp-Massey for bitwise linear recurring sequences
- GF(256) (AES field 0x11b) Berlekamp-Massey for byte-oriented linear recurrence
- Bounded-budget generation and verification for lossless rulepacks.
"""

from typing import Optional, Tuple, List


# GF(256) field tables with AES polynomial x^8 + x^4 + x^3 + x + 1 (0x11b)
# Note: 0x03 (x + 1) is a primitive element (generator of order 255) for 0x11b;
# 0x02 only has order 51.
def _build_gf256_tables():
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        exp[i + 255] = x
        log[x] = i
        # Multiply by 0x03 (x + 1) mod 0x11b
        x2 = x << 1
        if x2 & 0x100:
            x2 ^= 0x11b
        x ^= x2
    return exp, log


GF256_EXP, GF256_LOG = _build_gf256_tables()


def gf256_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF256_EXP[GF256_LOG[a] + GF256_LOG[b]]


def gf256_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    return GF256_EXP[255 - GF256_LOG[a]]


def berlekamp_massey_gf256(sequence: bytes, max_degree: int = 512) -> Optional[Tuple[List[int], bytes]]:
    """Synthesize the shortest LFSR feedback polynomial over GF(256).

    A sequence s_0, s_1, ... satisfies:
        s_t = sum_{i=1}^L c_i * s_{t-i}  for all t >= L.
    Returns (c_coeffs, initial_state) if degree L <= max_degree and sequence is exact.
    """
    n = len(sequence)
    if n == 0:
        return None
    if n <= 2:
        return None

    # C(D) is feedback polynomial: C(D) = 1 - sum_{i=1}^L c_i D^i
    # Over char 2 fields, - is + (XOR).
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1

    # We probe up to min(n, 2 * max_degree + 64) for polynomial candidate
    probe_limit = min(n, 2 * max_degree + 64)
    s = sequence

    for i in range(probe_limit):
        # Calculate discrepancy d = s_i + sum_{j=1}^L C_j * s_{i-j}
        d = s[i]
        for j in range(1, len(C)):
            if C[j] != 0:
                d ^= gf256_mul(C[j], s[i - j])

        if d == 0:
            m += 1
        else:
            T = list(C)
            # scale = d * b^{-1}
            scale = gf256_mul(d, gf256_inv(b))
            
            # C = C ^ (scale * B shifted by m)
            needed_len = max(len(C), len(B) + m)
            if len(C) < needed_len:
                C.extend([0] * (needed_len - len(C)))
            for j in range(len(B)):
                if B[j] != 0:
                    C[j + m] ^= gf256_mul(scale, B[j])

            # Trim leading zeros from C
            while len(C) > 1 and C[-1] == 0:
                C.pop()

            if 2 * L <= i:
                L = i + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1

            if L > max_degree:
                return None

    if L == 0 or L > max_degree or len(C) <= 1:
        return None

    # c_i coefficients: C(D) = 1 + c_1 D + c_2 D^2 + ... + c_L D^L
    # s_t = sum_{j=1}^L c_j * s_{t-j}
    coeffs = C[1:L + 1]
    if len(coeffs) < L:
        coeffs.extend([0] * (L - len(coeffs)))

    # Verify candidate against entire sequence
    # Streaming verification
    state = list(s[:L])
    for t in range(L, n):
        pred = 0
        for j, c in enumerate(coeffs, 1):
            if c != 0:
                pred ^= gf256_mul(c, state[-j])
        if pred != s[t]:
            return None
        state.append(pred)
        if len(state) > L:
            state.pop(0)

    # Return (coeffs, initial_state)
    return coeffs, s[:L]


def generate_gf256_lfsr(coeffs: List[int], seed: bytes, length: int) -> bytes:
    """Generate exact byte sequence from GF(256) LFSR parameters."""
    L = len(coeffs)
    if len(seed) != L or length < L:
        raise ValueError("Invalid seed length or total length")

    out = bytearray(seed)
    # Circular buffer or sliding window
    buf = list(seed)
    ptr = 0

    for _ in range(length - L):
        val = 0
        for j, c in enumerate(coeffs):
            if c != 0:
                # element is buf[(ptr - 1 - j) % L]
                idx = (ptr - 1 - j) % L
                val ^= gf256_mul(c, buf[idx])
        out.append(val)
        buf[ptr] = val
        ptr = (ptr + 1) % L

    return bytes(out)


def berlekamp_massey_gf2(sequence: bytes, max_bits: int = 4096) -> Optional[Tuple[int, int, bytes]]:
    """Synthesize shortest LFSR over GF(2) at bit level.

    Returns (length_L, feedback_mask_int, seed_bytes) if exact.
    """
    total_bits = len(sequence) * 8
    if total_bits < 16:
        return None

    # Unpack sequence to bit list for synthesis
    probe_bits = min(total_bits, 2 * max_bits + 128)
    bits = [ (sequence[i // 8] >> (i % 8)) & 1 for i in range(probe_bits) ]

    C = 1  # polynomial represented as integer bitmask (1 is bit 0)
    B = 1
    L = 0
    m = 1
    b = 1

    for i in range(probe_bits):
        # Discrepancy d = sum_{j=0}^L C_j * s_{i-j} mod 2
        d = 0
        for j in range(L + 1):
            if (C >> j) & 1:
                d ^= bits[i - j]

        if d == 0:
            m += 1
        else:
            T = C
            C ^= (B << m)
            if 2 * L <= i:
                L = i + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1
            if L > max_bits:
                return None

    if L == 0 or L > max_bits:
        return None

    # Feedback mask: bits 1..L of C
    # bit j of mask corresponds to coefficient of s_{t-j}
    mask = (C >> 1) & ((1 << L) - 1)

    # Full sequence verification
    # Run full LFSR and check against all bytes
    seed_bits = [ (sequence[i // 8] >> (i % 8)) & 1 for i in range(L) ]
    # Reg contains bits s_{t-1}, s_{t-2}, ..., s_{t-L}
    # where bit 0 is s_{t-1}, bit 1 is s_{t-2}...
    reg = 0
    for j in range(L):
        if seed_bits[L - 1 - j]:
            reg |= (1 << j)

    seed_bytes_needed = (L + 7) // 8
    seed_bytes = sequence[:seed_bytes_needed]

    cur_byte = 0
    cur_bit = 0
    byte_idx = 0

    for bit_idx in range(total_bits):
        if bit_idx < L:
            out_bit = seed_bits[bit_idx]
        else:
            # calculate parity of (reg & mask)
            parity = bin(reg & mask).count('1') & 1
            out_bit = parity
            reg = ((reg << 1) | out_bit) & ((1 << L) - 1)

        cur_byte |= (out_bit << cur_bit)
        cur_bit += 1
        if cur_bit == 8:
            if cur_byte != sequence[byte_idx]:
                return None
            cur_byte = 0
            cur_bit = 0
            byte_idx += 1

    return L, mask, seed_bytes


def generate_gf2_lfsr(L: int, mask: int, seed_bytes: bytes, length: int) -> bytes:
    """Generate exact byte sequence from GF(2) LFSR parameters."""
    total_bits = length * 8
    seed_bits = [(seed_bytes[i // 8] >> (i % 8)) & 1 for i in range(L)]
    
    reg = 0
    for j in range(L):
        if seed_bits[L - 1 - j]:
            reg |= (1 << j)

    out = bytearray()
    cur_byte = 0
    cur_bit = 0

    for bit_idx in range(total_bits):
        if bit_idx < L:
            out_bit = seed_bits[bit_idx]
        else:
            parity = bin(reg & mask).count('1') & 1
            out_bit = parity
            reg = ((reg << 1) | out_bit) & ((1 << L) - 1)

        cur_byte |= (out_bit << cur_bit)
        cur_bit += 1
        if cur_bit == 8:
            out.append(cur_byte)
            cur_byte = 0
            cur_bit = 0

    return bytes(out)

