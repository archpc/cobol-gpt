#!/bin/sh
# Benchmark COBOL/MLX vs Python MLX on identical weights, prompt, and decode.
set -e
cd "$(dirname "$0")/.."

NGEN=$(awk '{print $1}' data/gen.cfg)
echo "=== COBOL engine (MLX GPU) ==="
./build/gpt | grep -E "prefill_us|gen_us|device"
echo "=== Python MLX engine (same weights) ==="
.venv/bin/python tools/mlx_ref.py "$NGEN" | grep -E "prefill_us|gen_us"
echo "=== token stream match ==="
.venv/bin/python tools/check_tokens.py
