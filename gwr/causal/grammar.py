r"""GWR 离散文法诱导与符号等价重写求解器（Grammar Induction & Symbolic Rewriting）。

前沿数学工具支撑：
1. 柯尔莫哥洛夫复杂性与最小描述长度（MDL / Algorithmic Information Theory）：
   针对一维离散符号流（文本、结构化代码、配置、程序指令），真实物理数据往往存在深度的层级递归结构。
   香农熵只衡量符号概率分布，而文法诱导（Grammar Induction）提取的是深层生成式语法。
2. 层次化无环代换文法（Straight-Line Grammar / Re-Pair 算法）：
   - 在序列中统计出现频次最高的相邻符号对 (Pair)；
   - 引入新的非终结符变量产生式 A -> BC 进行迭代替换折叠；
   - 产生式展开构成严格无环的有向无环图（DAG），以“极简语法规则集 + 紧凑启动种子”实现宏观长文本的指数级折叠。
3. 严格双射生长与无损还原：
   - 终结符为原始字节 0..255；
   - 非终结符规则在解码端执行拓扑排序并自顶向下递归展开，保证 100% 逐位双射严格还原。
"""

import struct
from collections import Counter
from typing import Dict, List, Tuple


KIND_GRAMMAR_REPAIR = 0x30


class GrammarModel:
    def __init__(self, start_seq: List[int], rules: List[Tuple[int, int]]):
        """
        start_seq: 顶层压缩符号序列（包含终结符 0..255 与非终结符 256..256+M-1）
        rules: 产生式规则列表，索引 i 对应非终结符 256 + i -> (rules[i][0], rules[i][1])
        """
        self.start_seq = start_seq
        self.rules = rules

    def expand(self) -> bytes:
        """从顶层启动符号序列和文法产生式规则，因果展开（Grow）为原始字节流。"""
        out = bytearray()
        
        # 预先展开所有非终结符的字节叶子序列，或者使用递归栈展开
        # 缓存每个非终结符展开后的 bytearray
        rule_cache: Dict[int, bytearray] = {}
        
        def get_expansion(sym: int) -> bytearray:
            if sym < 256:
                return bytearray([sym])
            if sym in rule_cache:
                return rule_cache[sym]
            
            rule_idx = sym - 256
            left, right = self.rules[rule_idx]
            expanded = get_expansion(left) + get_expansion(right)
            rule_cache[sym] = expanded
            return expanded

        # 顺序计算所有 rules 的 expansion (由于 rules 拓扑递增，索引小的先解析)
        for i, (left, right) in enumerate(self.rules):
            sym = 256 + i
            rule_cache[sym] = get_expansion(left) + get_expansion(right)

        for sym in self.start_seq:
            if sym < 256:
                out.append(sym)
            else:
                out.extend(rule_cache[sym])

        return bytes(out)


def induce_grammar_repair(data: bytes, max_rules: int = 1024, min_freq: int = 3) -> GrammarModel:
    """对原始字节流进行迭代最频繁二元对替换文法诱导（Recursive Re-Pair Induction）。
    
    参数:
        data: 输入字节流
        max_rules: 最大提炼的文法产生式规则数量
        min_freq: 触发文法提炼的最小重现频率阈值
    """
    if len(data) <= 4:
        return GrammarModel(list(data), [])

    seq = list(data)
    rules: List[Tuple[int, int]] = []
    next_var = 256

    for _ in range(max_rules):
        n = len(seq)
        if n < 4:
            break

        # 统计所有相邻不重叠二元对的频次
        counts: Counter = Counter()
        i = 0
        while i < n - 1:
            pair = (seq[i], seq[i + 1])
            counts[pair] += 1
            i += 1

        if not counts:
            break

        best_pair, best_count = counts.most_common(1)[0]
        # 若最频繁二元对出现次数过低，提炼规则无法获得净收益，停止诱导
        if best_count < min_freq:
            break

        # 替换所有匹配的二元对
        new_seq = []
        i = 0
        p0, p1 = best_pair
        while i < n:
            if i < n - 1 and seq[i] == p0 and seq[i + 1] == p1:
                new_seq.append(next_var)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1

        rules.append(best_pair)
        next_var += 1
        seq = new_seq

    return GrammarModel(seq, rules)


def serialize_grammar(model: GrammarModel) -> bytes:
    """序列化文法模型为极紧凑二进制流。
    
    格式：
    [num_rules: uint16]
    对于每个规则 i:
        [left: uint16, right: uint16] (每个规则 4 字节)
    [seq_len: uint32]
    对于 seq 中的每个符号:
        如果规则总数 < 256，所有非终结符 < 512，可用 16-bit 整数存储；
        或使用可变长度 / 定宽 uint16
    """
    num_rules = len(model.rules)
    buf = bytearray()
    buf.extend(struct.pack("<H", num_rules))
    
    for left, right in model.rules:
        buf.extend(struct.pack("<HH", left, right))

    seq_len = len(model.start_seq)
    buf.extend(struct.pack("<I", seq_len))
    
    # 存储符号序列
    # 若最大符号 < 256（即无规则），可以直接以 8 位存储；
    # 否则若最大符号 < 65536，以 uint16 存储
    max_sym = max(model.start_seq) if model.start_seq else 0
    if max_sym < 256:
        buf.append(1)  # 宽度 1 字节
        buf.extend(bytes(model.start_seq))
    else:
        buf.append(2)  # 宽度 2 字节
        for s in model.start_seq:
            buf.extend(struct.pack("<H", s))

    return bytes(buf)


def deserialize_grammar(blob: bytes) -> GrammarModel:
    """反序列化二进制文法模型。"""
    offset = 0
    num_rules = struct.unpack_from("<H", blob, offset)[0]
    offset += 2

    rules = []
    for _ in range(num_rules):
        left, right = struct.unpack_from("<HH", blob, offset)
        offset += 4
        rules.append((left, right))

    seq_len = struct.unpack_from("<I", blob, offset)[0]
    offset += 4

    width = blob[offset]
    offset += 1

    start_seq = []
    if width == 1:
        start_seq = list(blob[offset:offset + seq_len])
    else:
        for _ in range(seq_len):
            sym = struct.unpack_from("<H", blob, offset)[0]
            offset += 2
            start_seq.append(sym)

    return GrammarModel(start_seq, rules)


def encode_grammar_stream(data: bytes, max_rules: int = 2048) -> bytes:
    """一维离散符号流文法折叠编码。"""
    model = induce_grammar_repair(data, max_rules=max_rules)
    return serialize_grammar(model)


def decode_grammar_stream(payload: bytes) -> bytes:
    """一维离散符号流文法展开还原。"""
    model = deserialize_grammar(payload)
    return model.expand()
