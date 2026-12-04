"""Benchmark COBOL/MLX vs Python MLX on identical weights, prompt, decode.

Both engines: same 116k-parameter model, same prompt, greedy decode, KV cache,
per-step host sync for sampling. Each runs NREP times; median reported.
"""
import re
import statistics
import subprocess
import sys

NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def parse(text):
    pf = re.search(r"prefill_us=[+]?(\d+)", text)
    gn = re.search(r"gen_us=[+]?(\d+)", text)
    ng = re.search(r"ngen_done=[+]?(\d+)", text)
    if not (pf and gn and ng):
        raise SystemExit(f"parse failed:\n{text}")
    return int(pf.group(1)), int(gn.group(1)), int(ng.group(1))


def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return p.stdout + p.stderr


NGEN = int(open("data/gen.cfg").read().split()[0])
rows = {}
for name, cmd in [
    ("cobol", "./build/gpt"),
    ("pymlx", f".venv/bin/python tools/mlx_ref.py {NGEN}"),
]:
    vals = []
    for _ in range(NREP):
        out = run(cmd)
        pf, gn, ng = parse(out)
        vals.append((pf, gn, ng))
    pfs = [v[0] for v in vals]
    gns = [v[1] for v in vals]
    ngen = vals[0][2] - 1
    rows[name] = (statistics.median(pfs), statistics.median(gns), ngen)

print(f"{'engine':8s} {'prefill_ms':>10s} {'decode_ms':>10s} {'tok/s':>8s} {'ms/tok':>8s}")
for name, (pf, gn, ngen) in rows.items():
    print(f"{name:8s} {pf/1000:10.2f} {gn/1000:10.2f} {ngen/(gn/1e6):8.1f} {gn/1000/ngen:8.3f}")
c, p = rows["cobol"], rows["pymlx"]
print(f"\ndecode speedup cobol/python: {p[1]/c[1]:.2f}x")
print(f"prefill speedup cobol/python: {p[0]/c[0]:.2f}x")
