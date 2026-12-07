import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.engine.callback import register_cuda_postproc_callback


@register_cuda_postproc_callback
def tilelang_callback_cuda_postproc(code, _):
    print(code)  # print the final CUDA code
    code = "// modified by tilelang_callback_cuda_postproc\n" + code
    return code


dtype = "float32"
M = K = N = 256
BLOCK_M = BLOCK_N = BLOCK_K = 64


@T.prim_func
def matmul(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):

    with T.Kernel(M // BLOCK_M, N // BLOCK_N, threads=256) as (bx, by):
        A_local = T.alloc_shared((BLOCK_M, BLOCK_K), dtype=dtype)
        B_local = T.alloc_shared((BLOCK_K, BLOCK_N), dtype=dtype)
        C_local = T.alloc_fragment((BLOCK_M, BLOCK_N), dtype=dtype)
        T.clear(C_local)

        for k in T.Pipelined(K // BLOCK_K):
            T.copy(A[bx * BLOCK_M, k * BLOCK_K], A_local)
            T.copy(B[k * BLOCK_K, by * BLOCK_N], B_local)
            T.gemm(A_local, B_local, C_local)

        # Explicit shape + start-only copy; implicility infer the shape
        T.copy(C_local, C[bx * BLOCK_M, by * BLOCK_N])


kernel = tilelang.compile(matmul, target="cuda")
kernel_source = kernel.get_kernel_source()
print(kernel_source)
"""
// modified by tilelang_callback_cuda_postproc
#include "cuda_runtime.h"
...
"""
