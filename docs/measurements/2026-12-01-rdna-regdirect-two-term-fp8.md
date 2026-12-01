# Two-term E4M3FN activations in RDNA register-direct

The standalone `forward` accepts `x_lo` and `a_scale_lo` together. Each scale is FP32 and belongs to the same activation row as its bytes. The kernel uses the pair when a 16-row tile has one to eight routes left. This includes the last tile of a larger expert. Wider tiles and tiles with nine or more routes use the high term.

Rows 0 through 7 take the high term. Rows 8 through 15 take the low term. Both use the same decoded weight fragment. On gfx1201, lane `lane ^ 16` holds the partner row at the same element index. On gfx1151, the same lane holds the partner at element `i + 4` for `i < 4`.

With Split-K, the writer stores each high and low FP32 partial together as a pair. The reducer adds each term's slices in order. It multiplies each sum by its activation scale, adds the products in FP32, then applies the weight scale and the existing output operation. The extra scratch for an eligible split launch is `4 * splits * projections * routes * output_width` bytes.

## CPU evidence

All 14 new cases failed before the change with `TypeError: forward() got an unexpected keyword argument 'x_lo'`. Both cases of `test_forward_passes_both_planes` and all 12 cases of `test_refuses_invalid_pair_before_build` had this failure. The amd64 run used two xdist workers with work stealing. It had zero skips and zero uncollected modules. PyTorch reported `torch 2.11.0+cpu reports no CUDA device`. [Pre-fix Bazel log](https://app.buildbuddy.io/invocation/320a0644-d97d-4f43-b89d-42d705006c04)

After the change, the new file passed all 14 cases. The existing register-direct file passed 27 and skipped two with `requires a ROCm device`. Both targets used two xdist workers with work stealing. They recorded zero uncollected modules and zero device allocations. The amd64 executor ran both targets without a cached test result. The runner generated the Bazel targets in its checkout. [Tests](https://app.buildbuddy.io/invocation/73a722ad-1555-48fd-bb65-4bcfca18ce7d) · [Executor records](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/cpu-final/executions.json)

All 18 byte-baseline cases passed on amd64 across eight shards. Each shard reported zero skips, zero uncollected modules and zero device allocations. [Byte-baseline audit](https://app.buildbuddy.io/invocation/033eefc1-57b1-48c9-90d4-61958cc308f6)

## Compiler evidence

Flux job `f5qJUZKwyi7` exited 0 on dl380g10. Clang 21.1.8 compiled the standalone driver for both architectures with warnings treated as errors. All 50 primary variants per target passed the existing LDS and register checks. Every kernel descriptor reported zero private bytes and zero SGPR or VGPR spills. [Flux verdict](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/isa2/status.json)

The first implementation spilled two scalar registers in the gfx1201 L=12 down kernel. The final kernel stores paired partials together and selects the epilogue before its output loop. [Initial compiler result](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/green/bazel.log)

The K loop still uses the same weight decoder. Each variant had the same static WMMA and LDS table-load counts as its counterpart on base `11adae18`. The counts in the table sum the instructions in all 50 variants.

| Target | WMMA instructions | LDS byte loads | Compiler log |
| --- | ---: | ---: | --- |
| gfx1201 | 760 | 4,920 | [gfx1201](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/isa2/gfx1201.log) |
| gfx1151 | 760 | 4,480 | [gfx1151](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/isa2/gfx1151.log) |

The full PyTorch binding compiled for both targets with ROCm 7.1 headers and `-Werror`. Flux job `f5qKDgH8SJj` exited 0. [Binding build](https://app.buildbuddy.io/invocation/c43a9ef1-0ba3-42f8-9ec5-5974c82e6fef) · [Flux verdict](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/final/status.json)

## Device evidence

The standing Flux instance listed dl380g10 and the two GB10 hosts. It advertised no AMD GPU. The gfx1201 and gfx1151 output comparisons, BF16-reference error reduction and device timing remain unmeasured. [Flux resource inventory](/mnt/shared/flux-jobs/rdna-two-term-bkhK6JHv/resources.json)

On an admitted ROCm device, run the following command from the repository root. Use the device's architecture as the argument.

```sh
PYTHONPATH=src python3 tests/csrc/check_rdna_regdirect_two_term.py gfx1201
```

The device check compares BF16 output bits with an FP64 dot-product reference on exact inputs. It covers both projections, one and four K slices, all three activation row modes, mixed expert sizes, and zero residuals. The benchmark uses per-row FP32 scales for both terms. It reports routed RMSE against BF16 activations and median microseconds per prequantized forward over 12 alternating pairs of 32 graph-captured calls.
