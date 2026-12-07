import tilelang
import tilelang.language as T
import torch


@tilelang.jit
def copy_through_shared_mem(A, M=64, dtype="float32"):
    A: T.Tensor((M,), dtype=dtype)
    B = T.empty((M,), dtype=dtype)

    with T.Kernel(1, threads=16) as _:
        A_shared = T.alloc_shared((64,), dtype=dtype)
        # data copy between two tensors with different shapes/region
        T.copy(A[:16], A_shared)
        # Wait all the threads finish
        T.sync_threads()
        # 只有(0,0)号线程运行T.print
        T.print(A_shared, msg="S after copy")
        # 异常行为

        T.copy(A_shared, B)

    return B


A = torch.arange(0, 64, dtype=torch.float32).cuda()
B = copy_through_shared_mem(A)
