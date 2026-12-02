"""Check the mHC C entry with a partial token tile and a known TF32 dot."""
import ctypes
import sys
from pathlib import Path

import torch

from tessera.serving.mhc_fusion import HC_MULT, HIDDEN, NMIX, _Params


def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise ValueError("the mHC audit requires sm_86")
    lib = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    launch = lib.tessera_mhc_fused_post_pre
    launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
    tokens, k = 3, HC_MULT * HIDDEN

    def full(shape, value, dtype=torch.float32):
        return torch.full(shape, value, device="cuda", dtype=dtype)

    bf16 = torch.bfloat16
    x = full((tokens, HIDDEN), 1, bf16)
    residual = full((tokens, k), 0, bf16)
    post = full((tokens, HC_MULT), 1)
    comb = full((tokens, HC_MULT**2), 0)
    fn = full((NMIX, k), 0)
    # The last staged K block contributes to each dot, with a different sign and magnitude.
    weights = torch.arange(NMIX, device="cuda", dtype=torch.float32) - 12
    fn[:, -1] = weights
    scale, base, norm = full((3,), 0), full((NMIX,), 0), full((HIDDEN,), 1, bf16)
    outputs = [torch.full_like(t, float("nan")) for t in (residual, post, comb, x)]
    part, sq = full((tokens, NMIX), float("nan")), full((tokens,), float("nan"))
    tensors = [x, residual, post, comb, fn, scale, base, norm, *outputs, part, sq]
    p = _Params(*(t.data_ptr() for t in tensors), tokens, 1, 0, 0, 0, 2, 0, 1, None, 16)
    status = launch(ctypes.byref(p), 1, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"tessera_mhc_fused_post_pre returned cudaError {status}")
    torch.cuda.synchronize()
    torch.testing.assert_close(part, weights.expand_as(part), rtol=0, atol=0)
    for t, value in zip([sq, *outputs], [k, 1, 1, 0.25, 1], strict=True):
        torch.testing.assert_close(t, torch.full_like(t, value), rtol=0, atol=0)
    print("PASS: 3 tokens, split 1, tile 16. All TF32 dots, square sums and four outputs exact.")


if __name__ == "__main__":
    main()
