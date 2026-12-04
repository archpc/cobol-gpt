"""Python MLX reference engine: same weights, same math, KV cache, greedy.

Used only as a benchmarking and correctness baseline for the COBOL engine.
The COBOL program never calls into this.
"""
import json
import sys
import time

import mlx.core as mx
import numpy as np

GELU_C = 0.7978845608028654


def load(path_bin="data/weights.bin", path_idx="data/weights.idx"):
    blob = np.fromfile(path_bin, dtype=np.float32)
    w = {}
    for line in open(path_idx):
        p = line.split()
        if not p:
            continue
        name, off, nd = p[0], int(p[1]) // 4, int(p[2])
        shape = tuple(int(x) for x in p[3:3 + nd])
        n = int(np.prod(shape))
        w[name] = mx.array(blob[off:off + n].reshape(shape))
    return w


class Engine:
    def __init__(self, w, cfg):
        self.w, self.cfg = w, cfg
        self.D, self.nh = cfg["n_embd"], cfg["n_head"]
        self.hd = self.D // self.nh
        self.eps = cfg["eps"]
        self.cache = [None] * cfg["n_layer"]

    def ln(self, x, g, b):
        mu = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)
        return (x - mu) * mx.rsqrt(var + self.eps) * g + b

    def forward(self, ids, npast):
        w, T = self.w, len(ids)
        tc = npast + T
        x = w["wte"][ids] + w["wpe"][npast:npast + T]
        mask = w["mask"][npast:npast + T, 0:tc]
        for l in range(self.cfg["n_layer"]):
            p = f"l{l}."
            h = self.ln(x, w[p + "ln1_g"], w[p + "ln1_b"])
            qkv = h @ w[p + "wqkv"]
            q = qkv[:, :self.D].reshape(T, self.nh, self.hd).transpose(1, 0, 2)
            k = qkv[:, self.D:2 * self.D].reshape(T, self.nh, self.hd)
            v = qkv[:, 2 * self.D:].reshape(T, self.nh, self.hd)
            if self.cache[l] is not None:
                k = mx.concatenate([self.cache[l][0], k], axis=0)
                v = mx.concatenate([self.cache[l][1], v], axis=0)
            self.cache[l] = (k, v)
            scores = (q @ k.transpose(1, 2, 0)) * (1.0 / self.hd ** 0.5) + mask
            pr = mx.softmax(scores, axis=2)
            o = (pr @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(T, self.D)
            x = x + o @ w[p + "wo"]
            h = self.ln(x, w[p + "ln2_g"], w[p + "ln2_b"])
            h = h @ w[p + "wfc"]
            h = 0.5 * h * (1.0 + mx.tanh(GELU_C * (h + 0.044715 * h * h * h)))
            x = x + h @ w[p + "wproj"]
        x = self.ln(x, w["lnf_g"], w["lnf_b"])
        return x @ w["lm_head_t"]


def main():
    w = load()
    meta = json.load(open("data/meta.json"))
    cfg = meta["cfg"]
    chars = meta["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    prompt = open("data/prompt.txt").read().rstrip("\n")
    while prompt.endswith(" "):
        prompt = prompt[:-1]
    ngen = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ids = [stoi[c] for c in prompt]

    eng = Engine(w, cfg)
    # warmup: compile Metal kernels, then reset the cache
    wl = eng.forward(mx.array([0]), 0)
    mx.eval(wl)
    eng.cache = [None] * cfg["n_layer"]
    t0 = time.perf_counter()
    logits = eng.forward(mx.array(ids), 0)
    mx.eval(logits)
    t1 = time.perf_counter()
    np.array(logits).astype(np.float32).tofile("results/pymlx_logits.f32")

    out = []
    nxt = int(mx.argmax(logits[-1]).item())
    nxt += 1
    out.append(chars[nxt - 1])
    npast = len(ids)
    t2 = time.perf_counter()
    for _ in range(ngen - 1):
        logits = eng.forward(mx.array([nxt - 1]), npast)
        nxt = int(mx.argmax(logits[-1]).item()) + 1
        mx.eval()
        out.append(chars[nxt - 1])
        npast += 1
    t3 = time.perf_counter()

    print(f"prefill_us={int((t1 - t0) * 1e6)}")
    print(f"gen_us={int((t3 - t2) * 1e6)}")
    print(f"ngen_done={ngen}")
    text = "".join(out)
    print("--- python mlx generated ---")
    print(text)
    open("results/pymlx_text.txt", "w").write(text)


if __name__ == "__main__":
    main()
