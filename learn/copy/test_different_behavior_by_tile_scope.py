"""
the same region extents produce different behavior by scope(shared, global, fragment)
"""
import torch
import tilelang
import tilelang.language as T


def make_copy(via_shared):
    @T.prim_func
    def main(
        A: T.Tensor((64,), "float32"),
        B: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1, threads=32):
            if via_shared:
                S = T.alloc_shared((64,), "float32")

                # T.sync_threads()
                # S[0:64] : [0]
                # T.print(S, msg="S before copy`")

                # A[0:16] : [0:16]
                T.copy(A[:16], S[:], annotations={"prefer_instruction": "sync"})
                # Wait for all threads to finish the copy
                T.sync_threads()
                # S[0:64] : [0:64] !!! Strange behavior
                T.print(S, msg="S after copy")
                T.copy(S[:], B[:], annotations={"prefer_instruction": "sync"})
            else:
                # Write A[0:16] into B[0:16] and left B[16:64] unchanged.
                T.copy(A[:16], B[:])
    return main


for via_shared in (False, True):
    a = torch.arange(64, device="cuda", dtype=torch.float32)
    b = torch.full((64,), -1.0, device="cuda", dtype=torch.float32)
    try:
        kernel = tilelang.compile(make_copy(via_shared), target="cuda")
        kernel(a, b)
        torch.cuda.synchronize()
        print(via_shared, b.cpu().tolist())
    except Exception as error:
        print(via_shared, type(error).__name__, str(error))
