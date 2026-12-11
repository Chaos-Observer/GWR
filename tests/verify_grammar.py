from gwr.causal.grammar import encode_grammar_stream, decode_grammar_stream

# Test 1: Repeated text
text = b"Hello, Cosmos! " * 50 + b"Wither and Grow. " * 30 + b"Grammar induction test string.\n" * 10
compressed = encode_grammar_stream(text, max_rules=256)
recovered = decode_grammar_stream(compressed)

assert text == recovered, "Roundtrip failed for text!"
print(f"Text test passed! Original: {len(text)}B, Compressed: {len(compressed)}B, Ratio: {len(compressed)/len(text):.3f}")

# Test 2: Source code / structured text
code = b"""
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

class Processor:
    def __init__(self, name):
        self.name = name
    def process(self, data):
        return [factorial(x) for x in data]
""" * 20
c_code = encode_grammar_stream(code, max_rules=512)
r_code = decode_grammar_stream(c_code)
assert code == r_code, "Roundtrip failed for code!"
print(f"Code test passed! Original: {len(code)}B, Compressed: {len(c_code)}B, Ratio: {len(c_code)/len(code):.3f}")
