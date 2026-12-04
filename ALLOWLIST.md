# Source allowlist

This release contains only the files below. Nothing else from the source tree is
included.

## Included

    README.md
    Makefile
    .gitignore
    src/gpt.cob
    src/shim.c
    tools/bench.py
    tools/bench.sh
    tools/check_tokens.py
    tools/compare.py
    tools/mlx_matmul_precision.py
    tools/mlx_ref.py
    tools/reference.py
    tools/stage_compare.py
    tools/train_gpt.py
    tools/verify.py
    tools/verify.sh
    data/gen.cfg
    data/meta.json
    data/prompt.txt
    data/tinyshakespeare.txt
    data/weights.idx
    tests/check.sh

## Excluded

    .venv/                local Python environment (installed packages)
    build/                compiled gpt binary and shim.o
    results/              logs, logits dumps and generated text
    data/weights.bin      454 KB trained float32 weight blob
    tools/__pycache__/    bytecode

`data/tinyshakespeare.txt` is the public-domain tiny-shakespeare corpus used by
`tools/train_gpt.py`; it is included so weights can be regenerated. No trained
weights are redistributed. `data/weights.idx` is the small tensor-name/shape
index only.

The Makefile's Homebrew include/library paths are overridable with `MLX_INC=`
and `MLX_LIB=`.

## Verification

    sh tests/check.sh

This runs `cobc -fsyntax-only` on `src/gpt.cob` and byte-compiles every Python
tool; both pass. Runtime verification is not possible in this release because
the trained weights and the MLX environment are not included. The original
measured verification matrix is recorded in `README.md`.

## License

No license file exists in the source project and none was added.
