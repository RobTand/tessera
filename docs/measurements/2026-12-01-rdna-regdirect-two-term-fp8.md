# Two-term E4M3FN activations in RDNA register-direct

Tracking issue: https://github.com/RobTand/tessera/issues/1995.

## Mechanism

Standalone `tessera.rdna_regdirect.forward` accepts optional `x_lo` and `a_scale_lo` together.
Both tensors are validated before JIT build or kernel launch: half-supplied pairs, shape/dtype/device mismatches, and non-contiguous inputs fail closed with `GrammarError` in Python and `TORCH_CHECK` in C++.

When a 16-row tile (`MT=1`) has one to eight remaining routes (`tile_uses_residual`), rows `0..7` accumulate the high term (`x`, `a_scale`) and idle rows `8..15` accumulate the residual term (`x_lo`, `a_scale_lo`) against the same decoded weight fragment.
Tiles with nine or more remaining routes and all wider tiles (`MT > 1`) fall back cleanly to the high term alone.
Because residual activation depends on per-tile route occupancy, this occupancy-dependent precision trade is `needs-decision` before any serving entry.

The row+8 partner mapping is derived from `WmmaLayout<11>` and `WmmaLayout<12>` in `src/tessera/serving/csrc/rdna_wmma.cuh` (`wmma_c_row8_partner`, `wmma_c_row8_partner_value`) and proved at compile time by `static_assert(WmmaLayout<11>::verify_row8_partner())` and `static_assert(WmmaLayout<12>::verify_row8_partner())`.
On `gfx1201`, lane `lane ^ 16` holds the partner row at the same element index; on `gfx1151`, the same lane holds the partner at element `e ^ 4`.

Default-off launches (`x_lo=None`, `a_scale_lo=None`) dispatch to `kernel<L, P, NT, MT, Dump>` (`kernel_impl<..., Residual=false>`) and `reduce_splits<P, V>`, preserving the same dispatch and FP32 operation order as https://github.com/RobTand/tessera/pull/1960 (`Params` adds two pointers for `x_lo` and `a_scale_lo`, and `launch()` adds residual/alignment guards; live `hipcc -O3` ISA parity vs `5968094e` is recorded below).
Eligible residual launches dispatch to `kernel_residual<L, P, NT>` (`kernel_impl<..., 1, false, true>`).
For Split-K, one compile-time-proved predicate (`split_uses_paired_partials` in `src/tessera/serving/csrc/rdna_regdirect.cuh`, checked by `static_assert(verify_split_paired_invariant())`) is shared by host scratch allocation, `launch` dispatch, `kernel_residual` writes, and `reduce_splits_paired` reads:

- Dense `MT=1` launches allocate paired `float2` scratch (`2 * rows` FP32 values per `(slice, proj, route)`) iff `1 <= routes <= 8` (`available == routes` by construction).
- Routed `MT=1` launches (`routed_bm == 16`) with `x_lo` supplied allocate paired `float2` scratch across the launch so Wave 4C routed Split-K can never overrun a single-width buffer when any expert tail tile has `<= 8` routes while total `routes > 8`. `reduce_splits_paired` reconstructs each route's 16-row tile remaining count via `tile_available_for_pos` to match the kernel's per-tile decision.

## Pre-rebase dual-silicon receipts (commit `c6caa86c` on base `11adae18`)

The receipts below were measured on commit `c6caa86c6d5aecc4544a8dd05d2fae9d88d95e39` (pre-Wave-4C base `11adae18`) before rebasing onto https://github.com/RobTand/tessera/pull/1960 (`5968094e`).

### `gfx1201` (`celestia`, RX 9070 XT, ROCm 7.1 / Clang 21.1.8, PyTorch 2.12.1+rocm7.1)

- `check_rdna_regdirect_two_term.py gfx1201`: passed 36/36 bit-exact (including all 18 residual cases, signed-zero, and NaN).
- `check_rdna_regdirect.py gfx1201`: passed `2,787,884` E4M3 bytes and BF16 outputs.
- `pytest --strict-cuda tests/test_rdna_regdirect_two_term.py tests/test_rdna_regdirect.py`: passed 43/43 (`0` failed, `0` skipped, `cuda_surface.executed=2`, cold `23.46s`, warm `5.16s`).
- ISA audit on `c6caa86c`: 54 kernels / 50 tile variants reported `0` SGPR spills, `0` VGPR spills, and `0` private bytes (`gfx1201` VGPR 67–167 / SGPR 62–107; `gfx1151` compile-only VGPR 67–180 / SGPR 57–106).
- Historical pre-rebase CPU and compile-only BuildBuddy logs on `c6caa86c`:
  - [Pre-fix Bazel log (`c6caa86c`)](https://app.buildbuddy.io/invocation/320a0644-d97d-4f43-b89d-42d705006c04)
  - [Post-fix CPU tests (`c6caa86c`)](https://app.buildbuddy.io/invocation/73a722ad-1555-48fd-bb65-4bcfca18ce7d)
  - [Byte-baseline audit (`c6caa86c`)](https://app.buildbuddy.io/invocation/033eefc1-57b1-48c9-90d4-61958cc308f6)
  - [Binding build (`c6caa86c`)](https://app.buildbuddy.io/invocation/c43a9ef1-0ba3-42f8-9ec5-5974c82e6fef)

### `gfx1151` (`void`, Strix Halo Radeon 8060S, ROCm 7.13 / Clang 23.0.0git, PyTorch 2.12.0a0+rocm7.13)

- `14/14` CPU tests passed.
- `check_rdna_regdirect_two_term.py:70` (at `c6caa86c`) strict `torch.equal` failed starting at `routes=4` for both single-term and two-term solely due to `gfx1151` hardware one's-complement FP32 WMMA dot cancellation (`1–2` BF16 ULPs on nonzero outputs; `~4.6e-11..3.7e-8` on exact `0.0` cancellations). Signed-zero and NaN checks had `0` mismatches.
- Live Strix Halo accuracy and graph-captured latency (`12` alternating pairs of `32` replays, `4` experts x `4` routes, `N=1024`, `K=1024`):

| Projection | Single-term routed BF16 RMSE | Two-term routed BF16 RMSE | RMSE delta | Single-term median us | Two-term median us | Latency delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P=1` (down) | `0.079564` | `0.004678` | `-94.1209%` | `71.593` | `71.267` | `-0.46%` (within noise, `n = 12` pairs) |
| `P=2` (gate/up) | `0.464485` | `0.023754` | `-94.8859%` | `106.381` | `106.113` | `-0.25%` (within noise, `n = 12` pairs) |

## Post-rebase status (onto `6dbd88df`, post-https://github.com/RobTand/tessera/pull/1960 `5968094e`)

- **Checker fix:** `tests/csrc/check_rdna_regdirect_two_term.py` keeps strict bit-exact `torch.equal` on `gfx1201` and applies the shared probe-derived one's-complement WMMA host oracle (`tests/csrc/test_rdna_regdirect.hip::rdna_wmma_bounds`) on `gfx1151`, reporting exact and banded comparisons separately, requiring strict bit parity on positive-only fixtures, asserting `pair_splits > 1` on the routed Split-K `[8, 9, 15, 2], K=560` case, and exercising the captured multi-tile tail branch (`[24, 2, 1, 1]` at `bm=16`).
- **Pre-fix BuildBuddy evidence (post-rebase test suite on base `6dbd88df`):** [Wrapper invocation `df4c7591-8cd4-4e39-9961-036c4fa32749`](https://app.buildbuddy.io/invocation/df4c7591-8cd4-4e39-9961-036c4fa32749) / [Child test `4f727ab3-20a9-4b62-aec9-aed59620cb4b`](https://app.buildbuddy.io/invocation/4f727ab3-20a9-4b62-aec9-aed59620cb4b) failed `18/18` (`TypeError: forward() got an unexpected keyword argument 'x_lo'` on 15 boundary cases; `AssertionError: rdna_wmma.cuh missing wmma_c_row8_partner`; `AssertionError: rdna_regdirect.cuh missing tile_uses_residual`; `TypeError: active_rows() got an unexpected keyword argument 'bm'`).
- **Post-rebase BuildBuddy CPU receipt (commit `ae8d4977`, uncached `--nocache_test_results`):** [Wrapper invocation `845627dc-d20e-471a-8336-c5bee268ce74`](https://app.buildbuddy.io/invocation/845627dc-d20e-471a-8336-c5bee268ce74) / [Child test `021d912c-6bce-4bfb-80eb-2d13a54422f9`](https://app.buildbuddy.io/invocation/021d912c-6bce-4bfb-80eb-2d13a54422f9) — **7/7 targets passed** (`//tests:test_rdna_regdirect_two_term` 18/18, `.bytes` 2/0/16, `//tests:test_rdna_regdirect` 42/0/2, `.bytes` 0/0/1, `//tests:test_rdna_quant_contract` 6/0/1, `//tests:test_rdna_window` 30/0/3, `//tests:test_issue_refs` 3/0/0; amd64 CPU executors, `0` CUDA allocations).
- **Live dual-GPU receipts on `ae8d4977` (`.cu`/`.cuh`/`.py` unchanged in subsequent checker/doc commits):**
  - **`hipcc -O3` ISA delta vs `5968094e` (`gfx1201` and `gfx1151`):** `0/55` default-off symbols changed (identical VGPR/SGPR/spill counts on all 50 tile variants, 4 default reducers, and `sum_kernel`), and `0` static LDS / `0` private bytes / `0/0` SGPR/VGPR spills across all 74 symbols (`15` `kernel_residual` + `4` `reduce_splits_paired`: `gfx1201` `kernel_residual` VGPR `99–158`, `reduce_splits_paired` `11–39`; `gfx1151` `kernel_residual` VGPR `123–170`, `reduce_splits_paired` `12–34`).
  - **`check_rdna_regdirect.py`:** `gfx1201` (`celestia`) `PASS exact_comparisons=4578198 banded_comparisons=0 peak_bf16_ulps=0`; `gfx1151` (`void`) `PASS exact_comparisons=3732461 banded_comparisons=69 peak_bf16_ulps=13932`.
  - **Cold & warm serial `pytest --strict-cuda tests/test_rdna_regdirect_two_term.py tests/test_rdna_regdirect.py`:** `62/62` passed (`0` failed, `0` skipped, `cuda_surface.executed=2`, `0` hipBLASLt `DT_NEEDED`) on both `gfx1201` (peak `1,245,696 B`, same `.so` inode `57814372` / SHA-256 `c97ca7b4...`) and `gfx1151` (same `.so` SHA-256 `691772cc...`).
  - **Pending device check (Rule 7):** On `ae8d4977`, `check_rdna_regdirect_two_term.py` halted on both GPUs at line 289 on the `positive=True, P=2, K=560` fixture because the unscaled positive sums (~130) saturated SwiGLU `limit=3.125` on all 268 outputs (both `single` and `actual` matched their references bit-for-bit, and both references saturated to the same clamped BF16 values), so the routed cases and `measure()` after line 361 did not execute on `ae8d4977`. The follow-up commit scales positive-only inputs by `(2048, 65536)` to keep `P=2, K=560` unsaturated and awaits a fresh `check_rdna_regdirect_two_term.py` pass receipt on `celestia` and `void`.

On an admitted ROCm device, run the post-rebase checks from the repository root with the device's architecture:

```sh
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect.py gfx1201
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect_two_term.py gfx1201
```
