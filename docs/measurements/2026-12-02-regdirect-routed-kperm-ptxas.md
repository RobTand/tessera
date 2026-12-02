# Register-direct routed `kperm` device-guard `ptxas` audit

This receipt records the [issue 2090](https://github.com/RobTand/tessera/issues/2090) device-guard evaluation on NVIDIA GB10 (`sparky`, `sm_121`).
It compares unfiltered `ptxas -v` register, stack, and spill counts for `src/tessera/serving/csrc/regdirect_routed.cu`.

## Verdict

Adding a `kperm` bounds check inside `load_expert()` spills registers in three of the four `rd_decode` kernels.
It also increases `rd_prefill<2, 8, false, false>` from `244` to `255` registers.
Because host `validate_planes()` already checks every `kperm` row once per payload, `regdirect_routed.cu` stays unchanged.

## Build command and inputs

Both variants compiled on `sparky` in Flux job `f5xbmmZEvEK` using exact production `_ext()` flags:
`-O3 -lineinfo -std=c++17 -gencode arch=compute_121,code=sm_121 -Xptxas=-v --compiler-options -fPIC -DTORCH_API_INCLUDE_EXTENSION_H`.

- `base.cu` (`1a389e6c0` `regdirect_routed.cu`): SHA-256 `908d593a62c98bd2c4e08f1ae1a1bab82543ea07fc304c56fb094f534e097711`.
- `candidate.cu` (`load_expert()` checks `unsigned(v) >= unsigned(groups)` via `__syncthreads_or(bad)` and post-loop `CUDA_KERNEL_ASSERT`): SHA-256 `4178c302f01771364460a7339751a8c87dab319945c1b4338db92393613d79ab`.
- Unfiltered `ptxas-base.raw.log`: SHA-256 `74742187aba2393851e79fbf62e253534797b781f056900c795160820c289b0f`.
- Unfiltered `ptxas-candidate.raw.log`: SHA-256 `2b59b38efb72e03ce44da4d26761f8faf721ff3849d068dd5d65cefdc9fa777b`.
- Receipt directory: `/mnt/shared/flux-jobs/tessera-2090-20261202T135936Z-RtMsB0/ptxas/`.
- Note on wrapper exit status: both `nvcc` compilations exited `0` and wrote full raw `ptxas` logs.
  The post-compile summary script exited `1` on `base.keys() == candidate.keys()` because anonymous-namespace symbol names include `base_cu` vs `candidate_cu`.

## Unfiltered `ptxas -v` comparison (`sm_121`, all 12 kernels)

| Kernel | Base (`1a389e6c0`) stack / st / ld / regs | Candidate (`load_expert` guard) stack / st / ld / regs |
|---|---:|---:|
| `rd_decode<0, false>` | `0 B / 0 B / 0 B / 128` | `0 B / 0 B / 0 B / 128` |
| `rd_decode<0, true>` | `0 B / 0 B / 0 B / 128` | **`8 B / 8 B / 8 B / 128`** |
| `rd_decode<2, false>` | `0 B / 0 B / 0 B / 128` | **`16 B / 16 B / 12 B / 128`** |
| `rd_decode<2, true>` | `0 B / 0 B / 0 B / 128` | **`16 B / 20 B / 20 B / 128`** |
| `rd_prefill<0, 8, false, false>` | `0 B / 0 B / 0 B / 253` | `0 B / 0 B / 0 B / 255` |
| `rd_prefill<0, 8, false, true>` | `0 B / 0 B / 0 B / 255` | `0 B / 0 B / 0 B / 255` |
| `rd_prefill<0, 16, true, false>` | `0 B / 0 B / 0 B / 247` | `0 B / 0 B / 0 B / 245` |
| `rd_prefill<0, 16, true, true>` | `0 B / 0 B / 0 B / 249` | `0 B / 0 B / 0 B / 252` |
| `rd_prefill<2, 8, false, false>` | `0 B / 0 B / 0 B / 244` | **`0 B / 0 B / 0 B / 255`** |
| `rd_prefill<2, 8, false, true>` | `0 B / 0 B / 0 B / 254` | `0 B / 0 B / 0 B / 255` |
| `rd_prefill<2, 16, false, false>` | `0 B / 0 B / 0 B / 255` | `0 B / 0 B / 0 B / 255` |
| `rd_prefill<2, 16, false, true>` | `0 B / 0 B / 0 B / 255` | `0 B / 0 B / 0 B / 255` |
