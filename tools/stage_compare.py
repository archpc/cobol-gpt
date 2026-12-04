"""Compare COBOL layer-by-layer intermediates with the NumPy reference."""
import json
import sys

import numpy as np

sys.path.insert(0, "tools")
import reference as R  # noqa: E402

w = R.load()
meta = json.load(open("data/meta.json"))
cfg = meta["cfg"]
stoi = {c: i for i, c in enumerate(meta["chars"])}
prompt = open("data/prompt.txt").read().rstrip("\n")
while prompt.endswith(" "):
    prompt = prompt[:-1]
idx = [stoi[c] for c in prompt]

V, D = cfg["vocab"], cfg["n_embd"]
nh, hd = cfg["n_head"], D // cfg["n_head"]
eps = np.float32(cfg["eps"])
T = len(idx)


def load(name):
    return np.fromfile(f"results/d_{name}.f32", dtype=np.float32)


def cmp(name, ref):
    a = load(name)
    b = np.asarray(ref, dtype=np.float32).reshape(-1)
    if a.size != b.size:
        print(f"{name:6s} SIZE {a.size} vs {b.size}")
        return
    d = np.abs(a - b)
    print(f"{name:6s} max={d.max():.3e} mean={d.mean():.3e} ref_rms={np.sqrt((b**2).mean()):.3f}")


x = (w["wte"][idx] + w["wpe"][:T]).astype(np.float32)
cmp("x", x)
p = "l0."
h = R.layernorm(x, w[p + "ln1_g"], w[p + "ln1_b"], eps)
cmp("ln1", h)
qkv = h @ w[p + "wqkv"]
cmp("qkv", qkv)
q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
qt = q.reshape(T, nh, hd).transpose(1, 0, 2)
cmp("q", qt)
kt = k.reshape(T, nh, hd).transpose(1, 0, 2)
vt = v.reshape(T, nh, hd).transpose(1, 0, 2)
scores = (qt @ kt.transpose(0, 2, 1)) * np.float32(0.25) + w["mask"][:T, :T]
cmp("sc", scores)
e = np.exp(scores - scores.max(-1, keepdims=True))
pa = e / e.sum(-1, keepdims=True)
cmp("p", pa)
o = (pa @ vt).transpose(1, 0, 2).reshape(T, D)
cmp("attn", o)
x1 = (x + o @ w[p + "wo"]).astype(np.float32)
cmp("res1", x1)
