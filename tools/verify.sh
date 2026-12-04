#!/bin/sh
# Capture logits/tokens from every engine and run the verification matrix.
set -e
cd "$(dirname "$0")/.."

NGEN=$(awk '{print $1}' data/gen.cfg)

./build/gpt > results/run_gpu.log 2>&1
cp results/cobol_logits.f32 results/logits_cobol_gpu.f32
cp results/cobol_text.txt   results/text_cobol.txt

GPT_DEVICE=cpu ./build/gpt > results/run_cpu.log 2>&1
cp results/cobol_logits.f32 results/logits_cobol_cpu.f32

.venv/bin/python tools/reference.py > results/run_reference.log 2>&1
cp results/ref_logits.f32 results/logits_numpy.f32

.venv/bin/python tools/mlx_ref.py "$NGEN" > results/run_pymlx.log 2>&1
cp results/pymlx_logits.f32 results/logits_pymlx.f32
cp results/pymlx_text.txt   results/text_pymlx.txt

.venv/bin/python tools/verify.py | tee results/verify.log
