"""Compare the COBOL and Python-MLX greedy token streams."""
import json

meta = json.load(open("data/meta.json"))
cobol = open("results/cobol_text.txt").read()
pymlx = open("results/pymlx_text.txt").read() if __import__("os").path.exists(
    "results/pymlx_text.txt") else None
if pymlx is None:
    print("run tools/mlx_ref.py with PYMLX_TEXT=1 first")
    raise SystemExit(0)
n = min(len(cobol.rstrip()), len(pymlx.rstrip()))
same = sum(1 for a, b in zip(cobol, pymlx) if a == b)
print(f"cobol_len={len(cobol.rstrip())} pymlx_len={len(pymlx.rstrip())}")
print(f"identical_prefix={same}")
print("MATCH" if cobol.rstrip() == pymlx.rstrip() else "DIVERGE")
print("cobol:", repr(cobol.rstrip()))
print("pymlx:", repr(pymlx.rstrip()))
