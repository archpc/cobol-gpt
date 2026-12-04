
import numpy as np, mlx.core as mx
np.random.seed(0)
A = np.random.randn(6,64).astype(np.float32)
B = np.random.randn(64,192).astype(np.float32)
ref = (A.astype(np.float64) @ B.astype(np.float64))
c_np = A @ B
c_mx = np.array(mx.matmul(mx.array(A), mx.array(B)))
c_mx32 = np.array(mx.matmul(mx.array(A), mx.array(B), stream=mx.cpu))
def rel(x): return np.abs(x-ref.astype(np.float32)).max()/np.abs(ref).max()
print("numpy f32 vs f64: %.3e" % rel(c_np))
print("mlx gpu  vs f64: %.3e" % rel(c_mx))
print("mlx cpu  vs f64: %.3e" % rel(c_mx32))
print("mx default device:", mx.default_device())
