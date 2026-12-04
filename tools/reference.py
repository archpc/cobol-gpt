"""Independent NumPy (float32) reference forward pass for the exported weights.

Mirrors the COBOL execution order exactly so logits can be compared within
numerical tolerance. Used only for verification, never at inference time.
"""
import json
import sys

import numpy as np

GELU_C = np.float32(0.7978845608028654)
SCALE_C = np.float32(0.044715)


def load(path_bin="data/weights.bin", path_idx="data/weights.idx"):
    blob = np.fromfile(path_bin, dtype=np.float32)
    w = {}
    for line in open(path_idx):
        parts = line.split()
        if not parts:
            continue
        name, off, nd = parts[0], int(parts[1]) // 4, int(parts[2])
        shape = tuple(int(x) for x in parts[3:3 + nd])
        n = int(np.prod(shape))
        w[name] = blob[off:off + n].reshape(shape)
    return w


def layernorm(x, g, b, eps):
    mu = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    var = np.var(x, axis=-1, keepdims=True, dtype=np.float32)
    return (x - mu) * (1.0 / np.sqrt(var + eps)).astype(np.float32) * g + b


def forward(w, idx, cfg, verbose=False):
    V, D = cfg["vocab"], cfg["n_embd"]
    nh, hd, L = cfg["n_head"], D // cfg["n_head"], cfg["n_layer"]
    eps = np.float32(cfg["eps"])
    T = len(idx)
    x = (w["wte"][list(idx)] + w["wpe"][:T]).astype(np.float32)
    mask = w["mask"][:T, :T]
    for l in range(L):
        p = f"l{l}."
        h = layernorm(x, w[p + "ln1_g"], w[p + "ln1_b"], eps)
        qkv = h @ w[p + "wqkv"]
        q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        q = q.reshape(T, nh, hd).transpose(1, 0, 2)
        k = k.reshape(T, nh, hd).transpose(1, 0, 2)
        v = v.reshape(T, nh, hd).transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / hd ** 0.5) + mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        e = np.exp(scores)
        p_att = e / np.sum(e, axis=-1, keepdims=True)
        o = (p_att @ v).transpose(1, 0, 2).reshape(T, D)
        x = (x + o @ w[p + "wo"]).astype(np.float32)
        h = layernorm(x, w[p + "ln2_g"], w[p + "ln2_b"], eps)
        h = h @ w[p + "wfc"]
        h = np.float32(0.5) * h * (np.float32(1.0) + np.tanh(
            GELU_C * (h + SCALE_C * h * h * h)))
        x = (x + h @ w[p + "wproj"]).astype(np.float32)
        if verbose:
            print(f"  layer {l} out rms {np.sqrt(np.mean(x.astype(np.float64)**2)):.4f}")
    x = layernorm(x, w["lnf_g"], w["lnf_b"], eps)
    return (x @ w["lm_head_t"]).astype(np.float32)


def main():
    w = load()
    meta = json.load(open("data/meta.json"))
    cfg = meta["cfg"]
    stoi = {c: i for i, c in enumerate(meta["chars"])}
    if len(sys.argv) > 1:
        prompt = sys.argv[1]
    else:
        prompt = open("data/prompt.txt").read().rstrip("\n")
        while prompt.endswith(" "):
            prompt = prompt[:-1]
    idx = [stoi[c] for c in prompt]
    logits = forward(w, idx, cfg, verbose=True)
    logits.astype(np.float32).tofile("results/ref_logits.f32")
    print(f"prompt={prompt!r} T={len(idx)} logits {logits.shape}")
    print("ref top1 per position:", np.argmax(logits, axis=-1).tolist())
    with open("results/ref_prompt.txt", "w") as f:
        f.write(prompt)


if __name__ == "__main__":
    main()
