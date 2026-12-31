"""Usage: variant.py <network.rs> <variant>, such as `base` or `pw2-dw2`: the number of pixels that a function handles at once."""
import re, sys
path, variant = sys.argv[1:]
source = open(path).read()
functions = {"pw": "fn pointwise_channels", "dw": "fn depthwise_row", "im": "fn apply_to_row"}
for part in variant.split("-"):
    if part == "base":
        continue
    start = source.index(functions[part[:2]])
    end = source.index("\n    }\n", start)
    body, count = re.subn(r"\b(POINTWISE_)?PIXELS\b", part[2:], source[start:end])
    assert count, part
    source = source[:start] + body + source[end:]
open(path, "w").write(source)
