"""Full verification matrix: COBOL vs NumPy vs Python MLX.

Assumes results/ contains:
  logits_cobol_cpu.f32, logits_cobol_gpu.f32, logits_numpy.f32, logits_pymlx.f32
  text_cobol.txt, text_pymlx.txt
Produced by: make verify (see Makefile / tools/verify.sh).
"""
import numpy as np

V = 65


def load(name):
    return np.fromfile(f"results/{name}", dtype=np.float32)


def rep(name, a, b, tol):
    a, b = a.reshape(-1, V), b.reshape(-1, V)
    d = np.abs(a - b)
    cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    top1 = int((a.argmax(1) == b.argmax(1)).sum())
    verdict = "PASS" if d.max() < tol else "FAIL"
    print(f"{name:26s} max={d.max():.3e} mean={d.mean():.3e} "
          f"cos_min={cos.min():.7f} top1={top1}/{a.shape[0]} {verdict} (tol {tol:g})")


cpu = load("logits_cobol_cpu.f32")
gpu = load("logits_cobol_gpu.f32")
ref = load("logits_numpy.f32")
pmx = load("logits_pymlx.f32")

print("=== logits (row = position, col = vocab) ===")
rep("cobol_cpu vs numpy", cpu, ref, 2e-4)
rep("cobol_gpu vs numpy", gpu, ref, 5e-2)
rep("cobol_gpu vs python_mlx", gpu, pmx, 5e-3)
rep("python_mlx vs numpy", pmx, ref, 5e-2)

t1 = open("results/text_cobol.txt").read()
t2 = open("results/text_pymlx.txt").read()
print("\n=== greedy token stream (56 tokens) ===")
print("identical:", t1 == t2)
print("cobol:", repr(t1))
