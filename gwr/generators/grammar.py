"""Minimal Grammar / Re-Pair Substitution System (Mode 11).

Synthesizes a deterministic context-free grammar (straight-line program / L-system)
by iteratively replacing the most frequent adjacent symbol pair (digram) with a new
non-terminal symbol, then encoding the rules + top-level sequence within max_payload.

Payload format:
  <H: num_rules (R)
  For each rule i in 0..R-1 (symbol id = 256 + i):
    left_sym:  uleb128
    right_sym: uleb128
  top_len: uleb128
  top_syms: top_len * uleb128
"""

from collections import Counter
import struct
from typing import Dict, List, Optional, Tuple

from gwr.generators.piecewise import decode_uleb128, encode_uleb128


def synthesize_grammar(data: bytes, max_payload: int) -> Optional[bytes]:
    n = len(data)
    if n == 0:
        return None
    # Quick lower bound: even with optimal grammar, if unique bytes + minimal overhead > max_payload, skip
    # Also if n <= max_payload - 4, Mode 2 or trivial grammar works, but we want real compression.
    if n > 262144:
        # Cap grammar synthesis input at 256 KiB to keep O(n) iterations fast
        return None

    seq = list(data)
    rules: List[Tuple[int, int]] = []
    next_sym = 256

    # Estimate encoded size helper
    def _encode_grammar(r_list: List[Tuple[int, int]], top: List[int]) -> bytes:
        out = bytearray(struct.pack('<H', len(r_list)))
        for a, b in r_list:
            out.extend(encode_uleb128(a))
            out.extend(encode_uleb128(b))
        out.extend(encode_uleb128(len(top)))
        for s in top:
            out.extend(encode_uleb128(s))
        return bytes(out)

    # Iteratively replace most frequent non-overlapping digram
    max_iters = 512
    for _ in range(max_iters):
        if len(seq) < 4:
            break
        counts: Counter[Tuple[int, int]] = Counter()
        i = 0
        m = len(seq)
        while i < m - 1:
            pair = (seq[i], seq[i + 1])
            counts[pair] += 1
            if i + 2 < m and seq[i + 2] == seq[i] and seq[i + 1] == seq[i]:
                # Skip overlapping triple
                i += 2
            else:
                i += 1

        if not counts:
            break
        best_pair, freq = counts.most_common(1)[0]
        # Replacing a pair saves (freq - 1) symbols, minus ~2-4 bytes for the rule
        if freq < 3:
            break

        rules.append(best_pair)
        sym = next_sym
        next_sym += 1

        new_seq: List[int] = []
        i = 0
        while i < m:
            if i + 1 < m and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                new_seq.append(sym)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq

        # Early check if already within budget
        if len(rules) * 3 + len(seq) <= max_payload:
            encoded = _encode_grammar(rules, seq)
            if len(encoded) <= max_payload:
                return encoded

    if len(rules) * 3 + len(seq) > max_payload * 2:
        return None
    encoded = _encode_grammar(rules, seq)
    if len(encoded) <= max_payload:
        return encoded
    return None


def generate_grammar(payload: bytes, size: int) -> bytes:
    if len(payload) < 2:
        raise ValueError("truncated grammar payload")
    num_rules, = struct.unpack_from('<H', payload, 0)
    pos = 2
    rules: Dict[int, Tuple[int, int]] = {}
    for idx in range(num_rules):
        a, pos = decode_uleb128(payload, pos)
        b, pos = decode_uleb128(payload, pos)
        rules[256 + idx] = (a, b)

    top_len, pos = decode_uleb128(payload, pos)
    top: List[int] = []
    for _ in range(top_len):
        s, pos = decode_uleb128(payload, pos)
        top.append(s)
    if pos != len(payload):
        raise ValueError("trailing bytes in grammar payload")

    # Iterative DFS expansion with memoization for small subtrees
    memo: Dict[int, bytes] = {}

    def _expand(sym: int) -> bytes:
        if sym < 256:
            return bytes((sym,))
        if sym in memo:
            return memo[sym]
        # Iterative stack expansion to avoid recursion limit
        out = bytearray()
        stack = [sym]
        while stack:
            cur = stack.pop()
            if cur < 256:
                out.append(cur)
            elif cur in memo:
                out.extend(memo[cur])
            else:
                pair = rules.get(cur)
                if pair is None:
                    raise ValueError(f"unknown grammar symbol {cur}")
                stack.append(pair[1])
                stack.append(pair[0])
            if len(out) > size:
                raise ValueError("grammar expansion exceeds declared size")
        res = bytes(out)
        if len(res) <= 4096:
            memo[sym] = res
        return res

    result = bytearray()
    for s in top:
        result.extend(_expand(s))
        if len(result) > size:
            raise ValueError("grammar expansion exceeds declared size")

    if len(result) != size:
        raise ValueError("grammar decoded length mismatch")
    return bytes(result)
