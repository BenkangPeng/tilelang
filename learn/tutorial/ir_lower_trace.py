"""
TL_LOWER_TRACE=1  python learn/tutorial/ir_lower_trace.py
"""

import tilelang
import tilelang.language as T
import torch


@tilelang.jit
def copy_simple(A, M=64, dtype="float32"):
    A: T.Tensor((M,), dtype=dtype)
    B = T.empty((M,), dtype=dtype)

    with T.Kernel(1, threads=16) as _:
        T.copy(A, B)

    return B


A = torch.arange(0, 64, dtype=torch.float32).cuda()
B = copy_simple(A)
