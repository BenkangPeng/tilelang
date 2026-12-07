"""
Partial Copy
"""

import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def partial_copy(A):
    M = T.const("M")
    N = T.const("N")
    dtype = "float32"
    A: T.Tensor((M, N), dtype=dtype)
    B = T.empty((M, N), dtype=dtype)

    with T.Kernel(1, threads=16):
        T.fill(B, -1.0)
        # Copy A[:, 0:3] to B[:, 0:3]
        T.copy(A[:, :3], B[:, :2])

    return B


M = 6
N = 8
A = torch.arange(0, 48, 1, dtype=torch.float32).reshape(6, 8).cuda()
B = partial_copy(A)
print(B)
