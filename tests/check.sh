#!/bin/sh
# Source-level checks that need neither MLX nor the trained weights.
set -eu
cd "$(dirname "$0")/.."

COBC=${COBC:-cobc}
command -v "$COBC" >/dev/null 2>&1 || { echo "error: $COBC not found" >&2; exit 2; }

"$COBC" -fsyntax-only -free -Wall src/gpt.cob
python3 -m py_compile tools/*.py
echo "syntax checks passed"
