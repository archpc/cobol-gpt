"""Train a tiny char-level GPT in MLX and export weights for the COBOL engine.

Architecture is fixed and mirrored exactly by the COBOL implementation:
  pre-LN GPT-2 block, learned pos emb, packed QKV, GELU-tanh MLP, untied head.
"""
import json
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

CFG = dict(vocab=65, block=64, n_layer=2, n_head=4, n_embd=64, mlp=4, eps=1e-5)
GELU_C = 0.7978845608028654


def layernorm(x, g, b, eps):
    mu = mx.mean(x, axis=-1, keepdims=True)
    var = mx.var(x, axis=-1, keepdims=True)
    return (x - mu) * mx.rsqrt(var + eps) * g + b


def causal_mask(T):
    m = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    return mx.array(m)


def split_heads(x, B, T, nh, hd):
    return x.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)   # (B, nh, T, hd)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["n_embd"]
        self.ln1_g = mx.ones((d,))
        self.ln1_b = mx.zeros((d,))
        self.wqkv = mx.random.normal((d, 3 * d)) * 0.02
        self.wo = mx.random.normal((d, d)) * 0.02
        self.ln2_g = mx.ones((d,))
        self.ln2_b = mx.zeros((d,))
        self.wfc = mx.random.normal((d, cfg["mlp"] * d)) * 0.02
        self.wproj = mx.random.normal((cfg["mlp"] * d, d)) * 0.02

    def __call__(self, x, mask, cache=None):
        nh, d = CFG["n_head"], CFG["n_embd"]
        hd = d // nh
        B, T = x.shape[0], x.shape[1]
        h = layernorm(x, self.ln1_g, self.ln1_b, CFG["eps"])
        qkv = h @ self.wqkv
        q = split_heads(qkv[..., :d], B, T, nh, hd)
        k = split_heads(qkv[..., d:2 * d], B, T, nh, hd)
        v = split_heads(qkv[..., 2 * d:], B, T, nh, hd)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / hd ** 0.5)
        scores = scores + mask
        p = mx.softmax(scores, axis=-1, precise=True)
        o = (p @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        x = x + o @ self.wo
        h = layernorm(x, self.ln2_g, self.ln2_b, CFG["eps"])
        h = h @ self.wfc
        h = 0.5 * h * (1.0 + mx.tanh(GELU_C * (h + 0.044715 * h * h * h)))
        x = x + h @ self.wproj
        return x, (k, v)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        c = CFG
        self.wte = mx.random.normal((c["vocab"], c["n_embd"])) * 0.02
        self.wpe = mx.random.normal((c["block"], c["n_embd"])) * 0.01
        self.blocks = [Block(c) for _ in range(c["n_layer"])]
        self.lnf_g = mx.ones((c["n_embd"],))
        self.lnf_b = mx.zeros((c["n_embd"],))
        self.lm_head = mx.random.normal((c["vocab"], c["n_embd"])) * 0.02

    def __call__(self, idx):
        x = self.wte[idx] + self.wpe[:idx.shape[1]]
        mask = causal_mask(idx.shape[1])[None, None]
        for b in self.blocks:
            x, _ = b(x, mask)
        x = layernorm(x, self.lnf_g, self.lnf_b, CFG["eps"])
        return x @ self.lm_head.T


def load_data():
    text = open("data/tinyshakespeare.txt", "rb").read().decode("utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int32)
    n = int(0.9 * len(data))
    return data[:n], data[n:], chars


def loss_fn(model, x, y):
    logits = model(x)
    return nn.losses.cross_entropy(logits, y, reduction="mean")


def main():
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    train, val, chars = load_data()
    assert len(chars) == CFG["vocab"], f"vocab {len(chars)} != {CFG['vocab']}"
    mx.random.seed(1234)
    model = GPT()
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=0.01)
    lg = nn.value_and_grad(model, loss_fn)
    B, T = 32, CFG["block"]
    rng = np.random.default_rng(0)
    t0 = time.time()
    for it in range(1, iters + 1):
        opt.learning_rate = 3e-3 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / iters)))
        ix = rng.integers(0, len(train) - T - 1, size=B)
        x = mx.array(np.stack([train[i:i + T] for i in ix]))
        y = mx.array(np.stack([train[i + 1:i + T + 1] for i in ix]))
        loss, grads = lg(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        if it % 200 == 0:
            vx = mx.array(np.stack([val[i:i + T] for i in range(0, 4 * T, T)]))
            vy = mx.array(np.stack([val[i + 1:i + T + 1] for i in range(0, 4 * T, T)]))
            print(f"iter {it:5d} loss {loss.item():.4f} val {loss_fn(model, vx, vy).item():.4f} "
                  f"{(time.time()-t0)/it*1000:.0f} ms/it", flush=True)
    export(model, chars)
    print("done", f"{time.time()-t0:.1f}s")


def export(model, chars):
    """Flat f32 blob + text index; order must match COBOL's expected table."""
    entries = []

    def add(name, arr):
        a = np.array(arr)
        entries.append((name, a.reshape(-1).astype(np.float32), list(a.shape)))

    add("wte", model.wte)
    add("wpe", model.wpe)
    for i, b in enumerate(model.blocks):
        add(f"l{i}.ln1_g", b.ln1_g)
        add(f"l{i}.ln1_b", b.ln1_b)
        add(f"l{i}.wqkv", b.wqkv)
        add(f"l{i}.wo", b.wo)
        add(f"l{i}.ln2_g", b.ln2_g)
        add(f"l{i}.ln2_b", b.ln2_b)
        add(f"l{i}.wfc", b.wfc)
        add(f"l{i}.wproj", b.wproj)
    add("lnf_g", model.lnf_g)
    add("lnf_b", model.lnf_b)
    add("lm_head_t", model.lm_head.T)   # (D,V): COBOL does x @ lm_head_t
    add("mask", causal_mask(CFG["block"]))

    blob = bytearray()
    lines = []
    for name, a, shape in entries:
        off = len(blob)
        blob += a.tobytes()
        lines.append(f"{name} {off} {len(shape)} " + " ".join(str(s) for s in shape))
    open("data/weights.bin", "wb").write(bytes(blob))
    open("data/weights.idx", "w").write("\n".join(lines) + "\n")
    json.dump({"cfg": CFG, "chars": "".join(chars), "n_entries": len(entries)},
              open("data/meta.json", "w"), indent=1)
    print(f"exported {len(entries)} tensors, {len(blob)} bytes")


if __name__ == "__main__":
    main()
