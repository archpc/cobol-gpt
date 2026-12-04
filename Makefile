MLX_INC ?= /opt/homebrew/include
MLX_LIB ?= /opt/homebrew/lib
CC ?= clang
COBC ?= cobc
CFLAGS = -O2 -I$(MLX_INC)
COBFLAGS = -x -free -O2 -Wno-others
LDFLAGS = -L$(MLX_LIB) -lmlxc -lmlx

all: build/gpt

build:
	@mkdir -p build results

build/shim.o: src/shim.c | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/gpt: src/gpt.cob build/shim.o | build
	$(COBC) $(COBFLAGS) -o $@ src/gpt.cob build/shim.o $(LDFLAGS)

venv:
	@test -d .venv || uv venv --python 3.12 .venv
	@uv pip install --python .venv/bin/python mlx numpy

# one-time: train the tiny GPT and export weights
weights: venv
	.venv/bin/python tools/train_gpt.py 12000

run: build/gpt
	./build/gpt

# full matrix: COBOL (GPU + CPU) vs NumPy reference vs Python MLX
verify: build/gpt venv
	sh tools/verify.sh

bench: build/gpt venv
	.venv/bin/python tools/bench.py 5 | tee results/bench.log

clean:
	rm -rf build

.PHONY: all venv weights run verify bench clean
