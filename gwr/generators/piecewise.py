"""Piecewise, Sparse-Patch, and Strided-Channel Algebraic Generators.

Provides exact lossless synthesis & decoding for:
- Mode 8 (piecewise-affine): Segmented RLE / 1st-order affine runs
- Mode 9 (sparse-patch): Global base rule (constant / affine / periodic) + sparse byte exceptions
- Mode 10 (strided-channel): Byte-stride de-interleaving into independent sub-streams
"""

import struct
from typing import List, Optional, Tuple


def encode_uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def decode_uleb128(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated uleb128")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("uleb128 overflow")


# ---------------------------------------------------------------------------
# Mode 8: Piecewise RLE / Affine
# Payload format:
#   <H num_segments
#   For each segment:
#     tag (1 byte): bit 7 = is_affine (0=RLE constant byte, 1=1-byte affine)
#                   bits 0..6 = unused (0)
#     length: uleb128 (>= 1)
#     if RLE: val (1 byte)
#     if affine: a0 (1 byte), step (1 byte)
# ---------------------------------------------------------------------------

def synthesize_piecewise(data: bytes, max_payload: int) -> Optional[bytes]:
    n = len(data)
    if n < 4:
        return None

    # Fast probe: if first 256 bytes have > 128 runs, unlikely to fit in budget
    probe_n = min(n, 256)
    probe_runs = 1
    for i in range(1, probe_n):
        if data[i] != data[i - 1]:
            probe_runs += 1
    if probe_runs > 128 and n > 512:
        return None

    out = bytearray(2)  # reserve 2 bytes for num_segments
    segs = 0
    i = 0

    while i < n:
        # Check RLE run
        rle_end = i + 1
        b0 = data[i]
        while rle_end < n and data[rle_end] == b0:
            rle_end += 1
        rle_len = rle_end - i

        # Check 1-byte affine run if RLE is short (< 4) and at least 3 bytes remain
        aff_len = 0
        if rle_len < 4 and i + 2 < n:
            step = (data[i + 1] - b0) & 0xFF
            if step != 0:
                aff_end = i + 2
                expected = (b0 + 2 * step) & 0xFF
                while aff_end < n and data[aff_end] == expected:
                    aff_end += 1
                    expected = (expected + step) & 0xFF
                aff_len = aff_end - i

        if aff_len >= 4 and aff_len > rle_len:
            seg_bytes = b"\x80" + encode_uleb128(aff_len) + bytes((b0, (data[i + 1] - b0) & 0xFF))
            i += aff_len
        else:
            seg_bytes = b"\x00" + encode_uleb128(rle_len) + bytes((b0,))
            i += rle_len

        if len(out) + len(seg_bytes) > max_payload:
            return None
        out.extend(seg_bytes)
        segs += 1

    if segs == 0 or segs > 65535:
        return None
    struct.pack_into("<H", out, 0, segs)
    return bytes(out)


def generate_piecewise(payload: bytes, expected_size: int) -> bytes:
    if len(payload) < 2:
        raise ValueError("truncated piecewise payload")
    segs, = struct.unpack_from("<H", payload, 0)
    pos = 2
    out = bytearray()
    for _ in range(segs):
        if pos >= len(payload):
            raise ValueError("truncated piecewise segment")
        tag = payload[pos]
        pos += 1
        length, pos = decode_uleb128(payload, pos)
        if length == 0 or len(out) + length > expected_size:
            raise ValueError("invalid piecewise segment length")
        if tag == 0x00:
            if pos >= len(payload):
                raise ValueError("truncated RLE segment")
            val = payload[pos]
            pos += 1
            out.extend(bytes((val,)) * length)
        elif tag == 0x80:
            if pos + 2 > len(payload):
                raise ValueError("truncated affine segment")
            a0 = payload[pos]
            step = payload[pos + 1]
            pos += 2
            out.extend(((a0 + k * step) & 0xFF) for k in range(length))
        else:
            raise ValueError("unsupported piecewise tag")
    if pos != len(payload) or len(out) != expected_size:
        raise ValueError("piecewise size mismatch")
    return bytes(out)


# ---------------------------------------------------------------------------
# Mode 9: Sparse Base + Byte Patches
# Payload format:
#   base_type (1 byte): 0 = constant byte (val: 1B)
#                       1 = 1-byte affine (a0: 1B, step: 1B)
#   num_patches: uleb128
#   patches: [delta_offset (uleb128), byte_val (1B)] * num_patches
# ---------------------------------------------------------------------------

def synthesize_sparse_patch(data: bytes, max_payload: int) -> Optional[bytes]:
    n = len(data)
    if n < 8:
        return None

    # Candidate 0: Most frequent byte in a fast sample
    sample = data[:min(n, 4096)]
    counts = [0] * 256
    for b in sample:
        counts[b] += 1
    top_byte = max(range(256), key=lambda x: counts[x])

    # Quick reject if top_byte is < 50% in sample and n > 2048
    if counts[top_byte] * 2 < len(sample) and n > 2048:
        return None

    out = bytearray([0x00, top_byte])
    patches: List[Tuple[int, int]] = []
    max_patches = (max_payload - 4) // 2

    last_idx = 0
    for idx, b in enumerate(data):
        if b != top_byte:
            delta = idx - last_idx
            last_idx = idx
            patches.append((delta, b))
            if len(patches) > max_patches:
                return None

    out.extend(encode_uleb128(len(patches)))
    for delta, b in patches:
        out.extend(encode_uleb128(delta))
        out.append(b)
        if len(out) > max_payload:
            return None

    return bytes(out)


def generate_sparse_patch(payload: bytes, expected_size: int) -> bytes:
    if len(payload) < 2:
        raise ValueError("truncated sparse-patch payload")
    base_type = payload[0]
    pos = 1
    if base_type == 0x00:
        base_val = payload[pos]
        pos += 1
        out = bytearray([base_val] * expected_size)
    else:
        raise ValueError("unsupported sparse-patch base_type")

    num_patches, pos = decode_uleb128(payload, pos)
    cur_idx = 0
    for _ in range(num_patches):
        delta, pos = decode_uleb128(payload, pos)
        if pos >= len(payload):
            raise ValueError("truncated patch value")
        val = payload[pos]
        pos += 1
        cur_idx += delta
        if cur_idx >= expected_size:
            raise ValueError("patch offset out of bounds")
        out[cur_idx] = val

    if pos != len(payload):
        raise ValueError("trailing bytes in sparse-patch payload")
    return bytes(out)


# ---------------------------------------------------------------------------
# Mode 10: Strided Channel De-interleaving
# Payload format:
#   stride (1 byte, S in {2, 3, 4, 8, 16})
#   For each channel c in 0..S-1:
#     ch_mode (1 byte): 0 = constant (val: 1B)
#                       1 = 1-byte affine (a0: 1B, step: 1B)
#                       2 = periodic (plen: uleb128, period bytes)
# ---------------------------------------------------------------------------

def _fit_channel(ch: bytes, budget: int) -> Optional[bytes]:
    m = len(ch)
    if m == 0:
        return b"\x00\x00"
    b0 = ch[0]
    if all(x == b0 for x in ch):
        return b"\x00" + bytes((b0,))
    if m >= 3:
        step = (ch[1] - b0) & 0xFF
        if all(ch[k] == ((b0 + k * step) & 0xFF) for k in range(m)):
            return b"\x01" + bytes((b0, step))
    # Short periodic
    limit = min(m // 2, budget - 3)
    if limit >= 1:
        prefix = ch[:2 * limit]
        p = (prefix + prefix).find(prefix, 1)
        if p > limit:
            p = next((k for k in range(1, limit + 1) if prefix[k:] == prefix[:-k]), 0)
        if p and memoryview(ch)[p:] == memoryview(ch)[:-p]:
            return b"\x02" + encode_uleb128(p) + ch[:p]
    return None


def synthesize_strided(data: bytes, max_payload: int) -> Optional[bytes]:
    n = len(data)
    if n < 16:
        return None

    for stride in (2, 3, 4, 8, 16):
        if n < stride * 4:
            continue
        out = bytearray([stride])
        ok = True
        for c in range(stride):
            rem = max_payload - len(out)
            if rem < 2:
                ok = False
                break
            ch = data[c::stride]
            encoded_ch = _fit_channel(ch, rem)
            if encoded_ch is None or len(out) + len(encoded_ch) > max_payload:
                ok = False
                break
            out.extend(encoded_ch)
        if ok:
            return bytes(out)
    return None


def generate_strided(payload: bytes, expected_size: int) -> bytes:
    if len(payload) < 1:
        raise ValueError("truncated strided payload")
    stride = payload[0]
    if stride not in (2, 3, 4, 8, 16):
        raise ValueError("invalid stride")
    pos = 1
    out = bytearray(expected_size)
    for c in range(stride):
        if pos >= len(payload):
            raise ValueError("truncated strided channel")
        ch_len = (expected_size - c + stride - 1) // stride if expected_size > c else 0
        ch_mode = payload[pos]
        pos += 1
        if ch_mode == 0:
            if pos >= len(payload):
                raise ValueError("truncated channel const")
            val = payload[pos]
            pos += 1
            ch_data = bytes((val,)) * ch_len
        elif ch_mode == 1:
            if pos + 2 > len(payload):
                raise ValueError("truncated channel affine")
            a0 = payload[pos]
            step = payload[pos + 1]
            pos += 2
            ch_data = bytes(((a0 + k * step) & 0xFF) for k in range(ch_len))
        elif ch_mode == 2:
            plen, pos = decode_uleb128(payload, pos)
            if plen == 0 or pos + plen > len(payload) or plen > ch_len:
                raise ValueError("invalid channel period")
            pat = payload[pos:pos + plen]
            pos += plen
            cnt, tail = divmod(ch_len, plen)
            ch_data = pat * cnt + pat[:tail]
        else:
            raise ValueError("unsupported channel mode")
        out[c::stride] = ch_data
    if pos != len(payload):
        raise ValueError("trailing bytes in strided payload")
    return bytes(out)
