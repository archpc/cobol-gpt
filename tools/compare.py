"""Compare COBOL/MLX logits against the independent NumPy reference."""
import numpy as np

a = np.fromfile("results/cobol_logits.f32", dtype=np.float32)
b = np.fromfile("results/ref_logits.f32", dtype=np.float32)
print(f"cobol elements={a.size} ref elements={b.size}")
if a.size != b.size:
    print("SIZE MISMATCH")
    raise SystemExit(1)
d = np.abs(a - b)
scale = np.maximum(np.abs(b), 1e-6)
print(f"max_abs_diff={d.max():.3e}")
print(f"mean_abs_diff={d.mean():.3e}")
print(f"max_rel_diff={(d/scale).max():.3e}")
Ta, Va = a.reshape(-1, 65), b.reshape(-1, 65)
print("cobol top1:", Ta.argmax(-1).tolist())
print("ref   top1:", Va.argmax(-1).tolist())
print("top1 agree:", int((Ta.argmax(-1) == Va.argmax(-1)).sum()), "/", Ta.shape[0])
print("cosine per pos:", np.round([float(x) for x in np.sum(Ta*Va,1)/(np.linalg.norm(Ta,axis=1)*np.linalg.norm(Va,axis=1))], 6)[:8].tolist())
ok = d.max() < 2e-4
print("TOLERANCE_PASS" if ok else "TOLERANCE_FAIL", "(max_abs_diff < 2e-4)")

import os
if os.path.exists("results/pymlx_logits.f32"):
    c = np.fromfile("results/pymlx_logits.f32", dtype=np.float32)
    if c.size == a.size:
        d2 = np.abs(a - c)
        print(f"cobol_vs_python_mlx: max={d2.max():.3e} mean={d2.mean():.3e}")
        print("backend_match:", "YES" if d2.max() < 5e-3 else "NO")
