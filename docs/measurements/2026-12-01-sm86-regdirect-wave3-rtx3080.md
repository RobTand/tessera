# RTX 3080 sm_86 register-direct Wave 3

Runs took place on trixie on 2026-12-02 UTC. The baseline was Wave 2 commit `052d794a`. The tested Wave 3 code was `22a11e60fc7169597248c7ef8714d3cb9b5c1af3`.

## Results

A pair gives the forward and reverse sweep results, in that order.

| Case | Measure | Wave 2 | Wave 3 |
|---|---|---:|---:|
| Routed gate/up, M=4, fp16 | Cold GB/s | 346.8 / 344.7 | 346.9 / 345.8 |
| Routed gate/up, M=4, fp16 | Tokens/J | 32.5 / 32.3 | 32.8 / 32.4 |
| Routed down, M=1, fp16 | Cold µs | 59.4 / 59.4 | 68.6 / 68.4 |
| Routed down, M=1, fp16 | Warm µs | 56.4 / 56.6 | 66.6 / 66.6 |
| Routed down, M=1, fp16 | Tokens/J | 52.6 / 52.2 | 47.3 / 46.7 |
| Routed gate/up, M=64, two-term | Cold µs | 1548.6 / 1551.4 | 428.0 / 428.0 |
| Routed down, M=64, two-term | Cold µs | 836.6 / 839.7 | 264.2 / 264.2 |
| Routed gate/up, M=64, two-term | Tokens/J | 119.3 / 117.5 | 422.5 / 421.3 |
| Routed down, M=64, two-term | Tokens/J | 215.8 / 216.9 | 707.7 / 705.1 |
| Dense down, M=256, fp16 | Cold µs | 75.8 / 75.8 | 68.6 / 68.6 |
| Dense gate/up, M=64, e4m3 | Cold µs | 69.6 / 69.6 | 61.4 / 61.4 |
| Dense gate/up, M=64, fp16 | Cold µs | 59.4 / 59.4 | 57.3 / 58.4 |

Routed M=4 FP16 gate/up reached 51.3% in the forward sweep and 51.2% in reverse. The 70% target requires 472.9 GB/s. Each alternative LUT placement reduced throughput. The production kernel retains the shared lookup.

Routed FP16 down at M=1 slowed by 15.5% / 15.2% cold and 18.0% / 17.6% warm. Tokens/J fell by 10.1% / 10.5%. A possible cause is the occupancy change after `d040c47a` removed the FP16 residual branch at compile time. RT=1 fell from 126–128 in the Wave 3 trials to 75 registers and rose from two to three blocks per SM. Trial C at two blocks took 58.4 / 59.4 µs and Trial D at three took 68.6 / 68.6 µs. These trials did not isolate occupancy. Routed FP16 down cold time improved 1.5–6.6% at M≥4. The capacity decision remains open. [Issue 1940](https://github.com/RobTand/tessera/issues/1940)

At routed M=64, preserving the route groups cut cold time by 3.6× for gate/up and 3.2× for down. All groups in this workload used the high term only. Smaller groups still read the residual and retained the error reduction shown below.

Dense M=256 FP16 down took 68.6 µs in both orders and delivered 11,734 / 11,819 tokens/J. The dedicated RT=8 kernel used 114 registers per thread. Dense M=64 E4M3 gate/up took 61.4 µs in both orders, 7.1% / 5.3% above FP16. The separate widening pass narrowed the gap but missed 5% parity.

The broad one-stage trial slowed routed M=1 down and dense M=16 E4M3 gate/up. Both retain two stages. [Dense trial](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/mix/dense.json) · [Routed trial](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/mix/routed.json)

Dense M=256 FP16 gate/up lost 4.5% / 8.6% in tokens/J while cold time rose 1.0 / 1.9 µs (0.7% / 1.4%). Reverse-sweep board power rose from 324.6 to 343.3 W.

In the preconditioned widening trial, the 64-bit load took 62.46 µs in both orders. The 128-bit load took 61.44 / 62.46 µs with 128 threads and 62.46 / 61.44 µs with 256 threads. Both improved tokens/J but neither reduced cold time in both orders. The production kernel keeps the 64-bit load. Its RT=4 FP16 gate/up MMA uses 152 registers and one resident block per SM. The 128-register target remains open.

## Method

The RTX 3080 has 68 SMs and 10 GB of GDDR6X. Gate/up used 1,024 output rows and 4,096 input columns. Down used 4,096 rows and 1,024 columns. The first half of the K slots used R3. The second half used R4. The routed sweep used eight experts per token from a pool of 32.

CUDA events timed 21 graph replays for each median. The cold arm copied 64 MiB before each replay. NVML sampled board power during repeated warm replays. Tokens/J divides completed input tokens by integrated board energy.

Bandwidth counts each active expert’s eight resident planes once, plus input and output bytes. Wave 3 counts residual input rows only when the tile reads them. Scratch and repeated loads are outside this measure. The measurements cover synthetic projections. They contain no DRAM transaction counters, bank replay counters or served KL. The driver reserved performance counters for administrators. [Driver settings](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/profile-access.log)

Each percentage uses the requested 675.6 GB/s copy reference. The fresh median copy rates for dense and routed runs were 672.2 / 672.2 GB/s on Wave 2 and 672.2 / 672.2 GB/s on Wave 3.

The preconditioned comparison ran each graph for an extra power sampling interval before timing. Its first cell started under sustained board load. [Paired control](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/pair.json) · [One wire stage](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/ring1/pair.json) · [Predicated boundary loads](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/edge1/pair.json)

## Correctness and resources

The serial strict-CUDA run passed 127 tests on the RTX 3080. It skipped 0 tests and left zero modules uncollected. [Population](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/surface.json) · [Test log](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/cuda.log)

Wave 2 failed the new route expectation with `AssertionError: assert False`. Its four mixed-tail cases also failed `assert torch.equal(result, reference)`. Dense M=8 failed the high-only expectation. The final replay test checked the zero arrival counter after each replay. [Routed failure](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/prefix.log) · [Mixed tails](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/mixed-red.log) · [Dense failure](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/dense-red.log)

The full-wave planner test first reported `TypeError: geometry() got an unexpected keyword argument 'dense_down_blocks_per_sm'`. [CPU planner red](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/wave-red/buildbuddy.log)

The dense activation conversion test first failed with `AttributeError: module 'tessera.sm86_regdirect' has no attribute '_widen_rows'`. It checks all 256 codes across a block boundary. [Activation conversion red](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/qa/widen-red.log)

The all-code identity test checked dense byte and routed wide LUTs against FP64 with exact BF16 output and matching NaNs. Forcing the finite path produced `Mismatched elements: 8960 / 16768`. Zeroing finite subnormals produced `Mismatched elements: 929 / 16768`. [NaN mutation](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/nan-mutant/verdict.log) · [Subnormal mutation](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/subnormal-mutant/verdict.log)

The fixed-part comparison found 0 differing BF16 bit patterns across 80 routed and large dense cases. It included NaN tables and route weights. The separate dense comparison covered 48 cases. [Wave 3 bits](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/fixed-extra.log) · [Wave 1 bits](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/wave1/fixed-extra.log) · [Dense bits](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/compare.log)

Earlier GPU runs used exported source files. Their population reports have unknown Git identity. The final CUDA run used a Git checkout. Its source verification was `verified`. The kernel, launcher, tests and benchmark manifest SHA-256 is `c67da05769b08225fe260da975cbb12728d79ecb8e356356570256c9e22edf61`. [Manifest](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/manifest.sha256) · [Exit check](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/manifest-exit.log) · [Trial manifests](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/source-manifests.tsv)

All GPU runs used the trixie lock with one build job, one native math thread and a 2,100 MiB RAM limit. The highest cgroup peak was 1,740.1 MiB. The highest sampled board memory was 775 MiB. NVML sampled memory about every 200 ms. PyTorch recorded 358.8 MiB of peak live tensors in the final routed run. [Resource logs](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/resource-peaks.tsv)

BuildBuddy ran the scoped amd64 CPU targets through Flux. The final-head job also checked the generated BUILD files. [Final BuildBuddy log](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final-cpu/buildbuddy.log) · [BUILD-file exit](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final-cpu/build-files-exit)

### Routed activation error

Relative RMSE uses the same quantized weights with FP16 input from BF16 rows as the reference.

| Projection | M | High only | Residual input supplied | Reduction |
|---|---:|---:|---:|---:|
| Gate/up | 1 | 0.082584 | 0.002421 | 97.07% |
| Gate/up | 4 | 0.081982 | 0.002381 | 97.10% |
| Gate/up | 8 | 0.083502 | 0.002433 | 97.09% |
| Gate/up | 16 | 0.083500 | 0.002381 | 97.15% |
| Gate/up | 64 | 0.083903 | 0.083903 | 0.00% |
| Down | 1 | 0.026263 | 0.001567 | 94.03% |
| Down | 4 | 0.026627 | 0.001548 | 94.19% |
| Down | 8 | 0.026479 | 0.001482 | 94.40% |
| Down | 16 | 0.026533 | 0.001496 | 94.36% |
| Down | 64 | 0.026513 | 0.026513 | 0.00% |

[RMSE samples](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/accuracy.jsonl)

## Ablations

A split the two row lookups between shared memory and `__ldg`. B used `__ldg` for both and removed the shared LUT prologue. Both requested minimum shared-memory carveout. C rotated the second byte-table copy by 16 banks for alternate lanes. The split and replicated Down trials used byte tables. The control used a widened table for routed Down.

Static instruction order and the modeled bank conflicts motivated the trials. Neither establishes replay cycles or the time per barrier. [Full trial timings, compiler counts and test logs](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/ablation-tables.md) · [All timing samples as TSV](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/timings.tsv)

| Trial | Change | Gate/up M=4 cold GB/s | Down M=4 cold GB/s | Gate/up M=64 E4M3 cold µs | Down M=256 FP16 cold µs | Maximum spill store / load B |
|---|---|---:|---:|---:|---:|---:|
| widen64 | Control with 64-bit activation loads | · | · | 62.5 / 62.5 | · | 0 / 0 |
| widen128 | Use 128-bit activation loads and 128 threads | · | · | 61.4 / 62.5 | · | 0 / 0 |
| widen256 | Use 128-bit activation loads and 256 threads | · | · | 62.5 / 61.4 | · | 0 / 0 |
| A | Split byte lookup between shared memory and read-only global memory | 238.8 / 237.8 | 206.9 / 209.1 | · | · | 0 / 0 |
| B | Read both bytes from global memory with __ldg | 170.6 / 169.9 | 158.8 / 158.8 | · | · | 16 / 20 |
| C | Use two shared copies and rotate the second copy by 16 banks | 266.6 / 263.6 | 299.7 / 297.2 | · | · | 0 / 0 |
| D | Limit RT=1 to 64 registers and RT=4 to 128 | 267.9 / 265.4 | 309.2 / 307.6 | · | · | 232 / 472 |
| B64 | Use all-global byte lookups with 128 threads and 64 output rows | 83.9 / 83.7 | 158.8 / 158.8 | · | · | 48 / 52 |
| direct | Read RT=4 activations directly for both input formats | · | · | 70.7 / 71.7 | 76.8 / 76.8 | 0 / 0 |
| down8 | Stage dense FP16 down activations cooperatively at RT=8 | · | · | 69.6 / 69.6 | 115.7 / 116.7 | 0 / 0 |
| short | Use direct RT=4 loads and one wire stage | · | · | 71.7 / 72.7 | 75.8 / 75.8 | 0 / 0 |
| wide | Use widened shared tables for both projections | · | · | 74.8 / 75.8 | 76.8 / 76.8 | 0 / 0 |
| short8 | Use one wire stage and shared activations at RT=8 | · | · | 68.6 / 69.6 | 100.4 / 100.4 | 0 / 0 |
| coop | Stage RT=4 FP16 activations cooperatively | · | · | 69.6 / 69.6 | 92.2 / 93.2 | 0 / 0 |
| stage | Alternate the warp that widens each shared activation slot | · | · | 69.6 / 70.7 | 76.8 / 76.8 | 0 / 0 |
| short64 | Use direct RT=4 loads, one stage and 64 output rows | · | · | 70.7 / 70.7 | 88.1 / 89.1 | 8 / 4 |
| edge | Predicate the eight boundary lanes | 328.2 / 346.8 | 309.2 / 306.0 | · | · | 0 / 0 |
| cg | Bypass L1 for wire loads | 110.3 / 117.9 | 99.1 / 100.8 | · | · | 0 / 0 |
| ring1 | Use one wire stage | 333.9 / 354.2 | 309.2 / 309.2 | · | · | 36 / 32 |
| edge1 | Use one wire stage and predicate boundary loads | 333.9 / 354.2 | 315.8 / 314.2 | · | · | 0 / 0 |
| bitpack | Pack two byte weights with PRMT | 329.2 / 346.8 | 304.4 / 304.4 | · | · | 0 / 0 |
| small | Use shared LUTs and 64 output rows | 284.9 / 301.9 | 297.1 / 296.7 | · | · | 8 / 4 |
| finiteB | Read the LUT from global memory, precheck finite values, and bypass L1 for wire loads | 109.7 / 116.5 | 97.6 / 98.7 | · | · | 68 / 140 |
| permute | Use one PRMT and shifts to construct R4 indices | 329.2 / 348.9 | 304.4 / 306.0 | · | · | 0 / 0 |
| cast | Widen dense E4M3 inputs in a separate PyTorch cast | · | · | 68.6 / 68.6 | 76.8 / 76.8 | 0 / 0 |
| raw | Stage raw E4M3 bytes with cp.async before widening | · | · | 76.8 / 77.8 | · | 0 / 0 |
| rawcap | Stage raw E4M3 bytes and cap RT=4 at 128 registers | · | · | 81.9 / 82.9 | · | 104 / 328 |
| rawshort | Use raw staging, a register cap and one wire stage | · | · | 76.8 / 76.8 | · | 92 / 208 |
| eightcap | Cap shared-activation FP16 RT=8 at 128 registers | · | · | · | 79.9 / 79.9 | 548 / 872 |
| eightdirect | Cap direct-activation FP16 RT=8 at 128 registers | · | · | · | 74.8 / 74.8 | 688 / 1044 |
| eightshort | Cap FP16 RT=8 with one wire stage | · | · | · | 78.8 / 78.8 | 176 / 876 |
| lane8 | Let each lane stage and read its own FP16 RT=8 fragment | · | · | · | 87.0 / 87.0 | 684 / 1036 |
| rawstream | Consume each raw E4M3 shared fragment at the MMA | · | · | 81.9 / 82.9 | · | 68 / 252 |
| global8 | Load each FP16 RT=8 fragment from global memory at the MMA | · | · | · | 85.0 / 86.0 | 388 / 756 |
| stream8 | Load each shared FP16 RT=8 fragment at the MMA | · | · | · | 80.9 / 79.9 | 548 / 872 |
| stream4 | Load each widened E4M3 RT=4 fragment at the MMA | · | · | 76.8 / 77.8 | · | 68 / 252 |
| lane8short | Use lane-private FP16 RT=8 staging with one wire stage | · | · | · | 84.0 / 82.9 | 272 / 640 |
| lanegate | Let each lane stage its own raw E4M3 gate fragment | · | · | 85.0 / 86.0 | · | 36 / 32 |
| slim | Load the current wire slot without speculative prefetch | 321.9 / 341.7 | 306.0 / 304.4 | · | · | 28 / 24 |
| slice | Decode four weights per row before each MMA | 331.3 / 352.0 | 308.6 / 309.2 | · | · | 0 / 0 |
| slimslice | Decode four weights and load only the current wire slot | 321.9 / 340.7 | 309.2 / 310.8 | · | · | 28 / 24 |
| slimcap | Use the four-weight decoder, no prefetch and a register cap | 256.7 / 270.3 | 312.5 / 312.5 | · | · | 60 / 60 |
| slice8 | Use the four-weight decoder and a register cap at RT=8 | · | · | · | 78.8 / 77.8 | 128 / 592 |
| wave1 | Rerun the original Wave 1 dense FP16 down kernel | · | · | · | 69.6 / 70.7 | · |
| onewave | Use a single task per CTA, exact widening and lane-private FP16 staging | · | · | · | 71.7 / 73.7 | 328 / 48 |
| noring | Use a single task per CTA with no speculative wire loads | · | · | · | 72.7 / 72.7 | 268 / 84 |
| exact8 | Use ordinary wire loads for the single-task RT=8 kernel | · | · | · | 72.7 / 73.7 | 336 / 88 |
| nativecast | Widen dense activations with a vector CUDA kernel | · | · | 63.5 / 64.5 | 76.8 / 76.8 | 0 / 0 |
| slotmajor | Widen and reorder dense input by K slot before projection | · | · | 69.6 / 69.6 | 73.7 / 73.7 | 48 / 52 |
| slot8 | Reorder dense input by K slot and run down at RT=8 | · | · | 69.6 / 70.7 | 124.9 / 126.0 | 48 / 52 |
| dense8 | Use a dense RT=8 down loop with lane-private cp.async | · | · | · | 72.7 / 73.7 | 284 / 100 |
| two | Limit dense prefill to RT=2 | · | · | 72.7 / 72.7 | 140.3 / 140.3 | 0 / 0 |
| one | Limit dense prefill to RT=1 | · | · | 111.6 / 111.6 | 199.7 / 199.7 | 0 / 0 |
| late | Issue the next raw word before MMA and widen it after both projections | · | · | 71.7 / 71.7 | · | 36 / 32 |
| latecap | Use late widening with a 128-register bound | · | · | 71.7 / 71.7 | · | 48 / 52 |
| latestream | Use late widening and read each shared fragment at the MMA | · | · | 71.7 / 71.7 | · | 48 / 52 |
| oldloop | Use the Wave 1 history load order in a dedicated dense kernel | · | · | · | 68.4 / 69.6 | 128 / 88 |
| sixteen | Use 16 route tiles with direct activation loads | · | · | · | 113.7 / 113.7 | 104 / 692 |
| sixteenshared | Stage activations cooperatively at RT=16 | · | · | · | 134.1 / 134.1 | 0 / 0 |
| sixteenstream | Read one RT=16 fragment from shared memory at each MMA | · | · | · | 135.2 / 135.2 | 0 / 0 |
| denseonly | Run a single-task dense RT=8 kernel for a full K partition | · | · | · | 69.6 / 69.6 | 284 / 100 |
| keep | Retain dense prefill wire loads in L2 | · | · | 72.7 / 73.7 | 77.8 / 77.8 | 0 / 0 |
| tileorder | Schedule route items consecutively for each output tile | · | · | 70.7 / 71.7 | 77.8 / 77.8 | 24 / 20 |
| keeporder | Retain wire loads and schedule route items by output tile | · | · | 74.8 / 74.8 | 77.8 / 77.8 | 0 / 0 |
| fullgrid | Launch a separate block for each dense prefill task | · | · | 70.7 / 71.7 | 78.8 / 77.8 | 36 / 36 |
| static | Remove residual-pointer checks at compile time for RT>1 and FP16 | · | · | 68.6 / 69.6 | 74.8 / 74.8 | 120 / 340 |
| staticraw | Remove residual-pointer checks in the raw shared-fragment kernel | · | · | 81.9 / 82.9 | 88.1 / 88.1 | 732 / 228 |
| staticeight | Remove residual-pointer checks in the lane-private RT=8 kernel | · | · | 66.6 / 67.6 | 97.3 / 97.3 | 2792 / 224 |

## Dense projections

| Run | Projection | M | Input | Warm µs | Cold µs | Warm GB/s | Cold GB/s | % of copy | Board W | Tokens/J |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 2 | Gate/up | 1 | e4m3 | 25.6 / 26.6 | 28.7 / 28.7 | 145.8 / 140.2 | 130.2 / 130.2 | 19.3 / 19.3 | 272.4 / 264.7 | 150.6 / 155.8 |
| Wave 2 | Gate/up | 1 | fp16 | 26.6 / 24.6 | 28.7 / 26.6 | 140.3 / 152.0 | 130.3 / 140.3 | 19.3 / 20.8 | 169.8 / 279.9 | 253.5 / 153.2 |
| Wave 2 | Gate/up | 4 | e4m3 | 28.7 / 28.7 | 31.7 / 31.7 | 130.8 / 130.8 | 118.1 / 118.1 | 17.5 / 17.5 | 265.8 / 262.0 | 551.9 / 560.9 |
| Wave 2 | Gate/up | 4 | fp16 | 27.6 / 27.6 | 29.7 / 29.7 | 136.2 / 136.2 | 126.8 / 126.8 | 18.8 / 18.8 | 255.1 / 272.0 | 607.8 / 562.0 |
| Wave 2 | Gate/up | 16 | e4m3 | 44.0 / 45.1 | 47.1 / 47.1 | 86.8 / 84.9 | 81.2 / 81.2 | 12.0 / 12.0 | 233.9 / 241.8 | 1600.8 / 1553.8 |
| Wave 2 | Gate/up | 16 | fp16 | 44.0 / 44.0 | 46.1 / 47.1 | 88.3 / 88.3 | 84.4 / 82.6 | 12.5 / 12.2 | 239.7 / 239.7 | 1569.6 / 1557.5 |
| Wave 2 | Gate/up | 64 | e4m3 | 64.5 / 65.5 | 69.6 / 69.6 | 63.8 / 62.9 | 59.2 / 59.2 | 8.8 / 8.8 | 268.4 / 278.8 | 3748.6 / 3603.2 |
| Wave 2 | Gate/up | 64 | fp16 | 56.3 / 56.3 | 59.4 / 59.4 | 77.8 / 77.8 | 73.8 / 73.8 | 10.9 / 10.9 | 261.3 / 275.6 | 4461.3 / 4196.6 |
| Wave 2 | Gate/up | 256 | e4m3 | 165.9 / 166.2 | 173.1 / 172.0 | 31.9 / 31.9 | 30.6 / 30.8 | 4.5 / 4.6 | 319.2 / 316.8 | 4872.5 / 4910.4 |
| Wave 2 | Gate/up | 256 | fp16 | 129.0 / 128.0 | 136.2 / 136.2 | 49.2 / 49.6 | 46.6 / 46.6 | 6.9 / 6.9 | 316.0 / 324.6 | 6325.6 / 6146.9 |
| Wave 2 | Down | 1 | e4m3 | 18.4 / 18.4 | 20.5 / 20.5 | 101.9 / 101.9 | 91.7 / 91.7 | 13.6 / 13.6 | 241.5 / 260.9 | 240.8 / 226.1 |
| Wave 2 | Down | 1 | fp16 | 17.4 / 17.4 | 19.5 / 19.5 | 108.0 / 108.0 | 96.6 / 96.6 | 14.3 / 14.3 | 255.2 / 248.4 | 248.5 / 251.4 |
| Wave 2 | Down | 4 | e4m3 | 19.5 / 19.5 | 21.5 / 21.5 | 98.0 / 98.0 | 88.7 / 88.7 | 13.1 / 13.1 | 245.1 / 248.0 | 915.3 / 917.2 |
| Wave 2 | Down | 4 | fp16 | 18.4 / 19.5 | 20.5 / 20.5 | 103.7 / 98.2 | 93.3 / 93.3 | 13.8 / 13.8 | 254.2 / 251.8 | 955.6 / 952.6 |
| Wave 2 | Down | 16 | e4m3 | 23.6 / 23.6 | 25.6 / 25.6 | 85.6 / 85.6 | 78.8 / 78.8 | 11.7 / 11.7 | 239.6 / 263.2 | 3006.7 / 2747.0 |
| Wave 2 | Down | 16 | fp16 | 23.6 / 23.6 | 25.6 / 25.6 | 86.3 / 86.3 | 79.4 / 79.4 | 11.8 / 11.8 | 237.1 / 244.6 | 3108.0 / 2973.7 |
| Wave 2 | Down | 64 | e4m3 | 38.9 / 39.9 | 42.0 / 42.0 | 63.2 / 61.6 | 58.6 / 58.6 | 8.7 / 8.7 | 287.4 / 309.2 | 5904.7 / 5507.4 |
| Wave 2 | Down | 64 | fp16 | 37.9 / 36.9 | 38.9 / 38.9 | 66.6 / 68.5 | 64.9 / 64.9 | 9.6 / 9.6 | 277.7 / 292.7 | 6520.4 / 6127.5 |
| Wave 2 | Down | 256 | e4m3 | 84.0 / 85.0 | 90.1 / 90.1 | 50.4 / 49.8 | 46.9 / 46.9 | 6.9 / 6.9 | 326.8 / 322.8 | 9377.9 / 9493.1 |
| Wave 2 | Down | 256 | fp16 | 73.7 / 73.7 | 75.8 / 75.8 | 60.9 / 60.9 | 59.3 / 59.3 | 8.8 / 8.8 | 318.3 / 329.9 | 10801.1 / 10433.9 |
| Wave 3 | Gate/up | 1 | e4m3 | 25.6 / 25.6 | 28.7 / 28.7 | 145.8 / 145.8 | 130.2 / 130.2 | 19.3 / 19.3 | 267.8 / 262.4 | 152.3 / 157.6 |
| Wave 3 | Gate/up | 1 | fp16 | 26.6 / 24.6 | 28.7 / 27.6 | 140.3 / 152.0 | 130.3 / 135.1 | 19.3 / 20.0 | 176.7 / 277.5 | 241.3 / 153.9 |
| Wave 3 | Gate/up | 4 | e4m3 | 28.7 / 28.7 | 30.7 / 30.7 | 130.8 / 130.8 | 122.1 / 122.1 | 18.1 / 18.1 | 265.3 / 259.1 | 557.9 / 573.2 |
| Wave 3 | Gate/up | 4 | fp16 | 27.6 / 27.6 | 29.7 / 29.7 | 136.2 / 136.2 | 126.8 / 126.8 | 18.8 / 18.8 | 251.3 / 271.0 | 619.8 / 572.5 |
| Wave 3 | Gate/up | 16 | e4m3 | 44.0 / 43.0 | 46.1 / 46.1 | 86.8 / 88.9 | 83.0 / 83.0 | 12.3 / 12.3 | 244.1 / 244.4 | 1573.5 / 1572.1 |
| Wave 3 | Gate/up | 16 | fp16 | 37.9 / 37.9 | 38.9 / 39.9 | 102.7 / 102.7 | 100.0 / 97.4 | 14.8 / 14.4 | 249.0 / 248.9 | 1803.6 / 1775.1 |
| Wave 3 | Gate/up | 64 | e4m3 | 59.4 / 59.4 | 61.4 / 61.4 | 69.4 / 69.4 | 67.0 / 67.0 | 9.9 / 9.9 | 281.5 / 287.1 | 3970.3 / 3871.5 |
| Wave 3 | Gate/up | 64 | fp16 | 55.3 / 56.3 | 57.3 / 58.4 | 79.2 / 77.8 | 76.4 / 75.1 | 11.3 / 11.1 | 268.2 / 284.5 | 4436.2 / 4127.4 |
| Wave 3 | Gate/up | 256 | e4m3 | 138.2 / 139.3 | 141.3 / 143.4 | 38.3 / 38.1 | 37.5 / 37.0 | 5.6 / 5.5 | 340.4 / 324.4 | 5484.4 / 5759.6 |
| Wave 3 | Gate/up | 256 | fp16 | 132.1 / 133.1 | 137.2 / 138.1 | 48.0 / 47.7 | 46.3 / 46.0 | 6.8 / 6.8 | 320.1 / 343.3 | 6041.5 / 5619.1 |
| Wave 3 | Down | 1 | e4m3 | 18.4 / 19.5 | 20.5 / 20.5 | 101.9 / 96.6 | 91.7 / 91.7 | 13.6 / 13.6 | 236.7 / 258.0 | 243.8 / 228.4 |
| Wave 3 | Down | 1 | fp16 | 18.4 / 17.4 | 19.5 / 19.5 | 102.0 / 108.0 | 96.6 / 96.6 | 14.3 / 14.3 | 249.8 / 244.2 | 248.3 / 251.2 |
| Wave 3 | Down | 4 | e4m3 | 19.5 / 20.5 | 21.5 / 21.5 | 98.0 / 93.1 | 88.7 / 88.7 | 13.1 / 13.1 | 243.2 / 253.1 | 919.4 / 891.6 |
| Wave 3 | Down | 4 | fp16 | 18.4 / 18.4 | 20.5 / 20.5 | 103.7 / 103.7 | 93.3 / 93.3 | 13.8 / 13.8 | 253.1 / 247.1 | 949.4 / 953.2 |
| Wave 3 | Down | 16 | e4m3 | 22.5 / 22.5 | 24.6 / 24.6 | 89.5 / 89.5 | 82.1 / 82.1 | 12.1 / 12.1 | 245.8 / 268.6 | 3130.0 / 2870.4 |
| Wave 3 | Down | 16 | fp16 | 22.5 / 22.5 | 24.6 / 24.6 | 90.3 / 90.3 | 82.7 / 82.7 | 12.2 / 12.2 | 241.5 / 249.2 | 3183.1 / 3019.1 |
| Wave 3 | Down | 64 | e4m3 | 38.9 / 38.9 | 41.0 / 42.0 | 63.2 / 63.2 | 60.1 / 58.6 | 8.9 / 8.7 | 288.0 / 307.5 | 6000.3 / 5531.7 |
| Wave 3 | Down | 64 | fp16 | 36.9 / 37.9 | 38.9 / 38.9 | 68.5 / 66.6 | 64.9 / 64.9 | 9.6 / 9.6 | 285.3 / 287.8 | 6342.4 / 6286.0 |
| Wave 3 | Down | 256 | e4m3 | 84.0 / 82.9 | 87.7 / 86.0 | 50.4 / 51.0 | 48.2 / 49.2 | 7.1 / 7.3 | 313.6 / 325.8 | 9893.1 / 9534.6 |
| Wave 3 | Down | 256 | fp16 | 66.6 / 66.6 | 68.6 / 68.6 | 67.5 / 67.5 | 65.5 / 65.5 | 9.7 / 9.7 | 316.1 / 313.0 | 11734.4 / 11819.1 |

## Routed projections

| Run | Projection | M | Input | Warm µs | Cold µs | Warm GB/s | Cold GB/s | % of copy | Board W | Tokens/J |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 2 | Gate/up | 1 | e4m3 | 103.4 / 103.6 | 105.5 / 105.5 | 288.4 / 288.0 | 282.8 / 282.7 | 41.9 / 41.8 | 344.8 / 342.3 | 28.0 / 27.9 |
| Wave 2 | Gate/up | 1 | fp16 | 101.4 / 97.3 | 103.4 / 99.3 | 294.2 / 306.6 | 288.4 / 300.3 | 42.7 / 44.5 | 221.3 / 344.3 | 46.3 / 29.6 |
| Wave 2 | Gate/up | 1 | two-term | 103.4 / 104.4 | 105.5 / 106.5 | 288.4 / 285.6 | 282.8 / 280.1 | 41.9 / 41.5 | 341.5 / 343.8 | 28.1 / 27.6 |
| Wave 2 | Gate/up | 4 | e4m3 | 375.8 / 377.9 | 378.9 / 377.9 | 317.5 / 315.7 | 314.9 / 315.7 | 46.6 / 46.7 | 345.9 / 346.6 | 30.0 / 29.7 |
| Wave 2 | Gate/up | 4 | fp16 | 341.0 / 343.8 | 344.1 / 346.1 | 349.9 / 347.0 | 346.8 / 344.7 | 51.3 / 51.0 | 346.8 / 345.9 | 32.5 / 32.3 |
| Wave 2 | Gate/up | 4 | two-term | 374.8 / 377.9 | 377.9 / 380.9 | 318.4 / 315.8 | 315.8 / 313.2 | 46.7 / 46.4 | 343.4 / 344.5 | 30.0 / 29.6 |
| Wave 2 | Gate/up | 8 | e4m3 | 378.0 / 380.9 | 379.9 / 382.1 | 315.8 / 313.4 | 314.2 / 312.4 | 46.5 / 46.2 | 344.8 / 344.6 | 59.6 / 59.2 |
| Wave 2 | Gate/up | 8 | fp16 | 345.3 / 348.2 | 345.4 / 348.2 | 345.8 / 343.0 | 345.7 / 343.0 | 51.2 / 50.8 | 344.2 / 346.0 | 65.0 / 64.3 |
| Wave 2 | Gate/up | 8 | two-term | 377.9 / 381.2 | 380.9 / 384.0 | 316.0 / 313.2 | 313.5 / 311.0 | 46.4 / 46.0 | 345.5 / 345.2 | 59.0 / 58.6 |
| Wave 2 | Gate/up | 16 | e4m3 | 379.9 / 382.0 | 380.9 / 385.0 | 314.7 / 313.0 | 313.8 / 310.5 | 46.5 / 46.0 | 345.2 / 344.5 | 118.4 / 118.2 |
| Wave 2 | Gate/up | 16 | fp16 | 348.2 / 350.2 | 351.2 / 351.1 | 343.6 / 341.5 | 340.5 / 340.7 | 50.4 / 50.4 | 346.2 / 346.2 | 128.2 / 127.4 |
| Wave 2 | Gate/up | 16 | two-term | 379.9 / 382.0 | 383.0 / 386.0 | 314.8 / 313.2 | 312.3 / 309.8 | 46.2 / 45.9 | 343.7 / 346.6 | 117.5 / 116.0 |
| Wave 2 | Gate/up | 64 | e4m3 | 423.9 / 432.3 | 426.0 / 434.2 | 284.3 / 278.8 | 282.9 / 277.6 | 41.9 / 41.1 | 346.2 / 346.0 | 423.4 / 420.6 |
| Wave 2 | Gate/up | 64 | fp16 | 451.6 / 451.8 | 450.7 / 454.7 | 267.5 / 267.4 | 268.0 / 265.7 | 39.7 / 39.3 | 342.7 / 346.6 | 409.1 / 402.9 |
| Wave 2 | Gate/up | 64 | two-term | 1508.4 / 1530.9 | 1548.6 / 1551.4 | 80.1 / 78.9 | 78.0 / 77.9 | 11.5 / 11.5 | 344.5 / 349.2 | 119.3 / 117.5 |
| Wave 2 | Down | 1 | e4m3 | 59.6 / 60.4 | 62.5 / 62.7 | 252.0 / 248.8 | 240.6 / 239.9 | 35.6 / 35.5 | 342.5 / 342.3 | 49.6 / 49.1 |
| Wave 2 | Down | 1 | fp16 | 56.4 / 56.6 | 59.4 / 59.4 | 266.6 / 265.7 | 253.2 / 253.2 | 37.5 / 37.5 | 342.6 / 342.8 | 52.6 / 52.2 |
| Wave 2 | Down | 1 | two-term | 59.7 / 61.4 | 62.7 / 64.4 | 251.7 / 244.8 | 240.0 / 233.5 | 35.5 / 34.6 | 342.5 / 340.3 | 49.0 / 48.9 |
| Wave 2 | Down | 4 | e4m3 | 207.9 / 210.9 | 212.0 / 215.2 | 289.2 / 285.0 | 283.6 / 279.4 | 42.0 / 41.4 | 347.1 / 344.7 | 54.4 / 54.4 |
| Wave 2 | Down | 4 | fp16 | 197.6 / 197.6 | 198.7 / 198.7 | 304.4 / 304.4 | 302.8 / 302.8 | 44.8 / 44.8 | 346.7 / 345.6 | 58.4 / 58.1 |
| Wave 2 | Down | 4 | two-term | 209.9 / 213.0 | 214.0 / 217.8 | 286.6 / 282.4 | 281.1 / 276.3 | 41.6 / 40.9 | 345.9 / 345.8 | 54.0 / 53.6 |
| Wave 2 | Down | 8 | e4m3 | 213.0 / 214.0 | 215.9 / 218.1 | 283.7 / 282.3 | 279.9 / 277.0 | 41.4 / 41.0 | 347.6 / 344.3 | 106.3 / 106.6 |
| Wave 2 | Down | 8 | fp16 | 197.6 / 198.7 | 199.7 / 201.1 | 306.0 / 304.5 | 302.9 / 300.8 | 44.8 / 44.5 | 343.3 / 347.4 | 117.1 / 115.1 |
| Wave 2 | Down | 8 | two-term | 217.2 / 220.2 | 220.2 / 221.2 | 278.5 / 274.7 | 274.7 / 273.5 | 40.7 / 40.5 | 343.1 / 346.0 | 105.6 / 104.2 |
| Wave 2 | Down | 16 | e4m3 | 214.0 / 217.1 | 216.3 / 218.4 | 285.1 / 281.0 | 282.0 / 279.3 | 41.7 / 41.3 | 347.1 / 344.9 | 210.8 / 211.1 |
| Wave 2 | Down | 16 | fp16 | 199.7 / 201.7 | 202.9 / 205.8 | 306.2 / 303.1 | 301.4 / 297.0 | 44.6 / 44.0 | 344.7 / 344.1 | 230.4 / 229.5 |
| Wave 2 | Down | 16 | two-term | 219.2 / 219.1 | 219.4 / 219.1 | 278.9 / 279.0 | 278.7 / 279.0 | 41.3 / 41.3 | 346.0 / 345.9 | 206.6 / 205.7 |
| Wave 2 | Down | 64 | e4m3 | 267.3 / 272.4 | 271.4 / 275.5 | 241.5 / 237.0 | 237.9 / 234.3 | 35.2 / 34.7 | 350.3 / 344.6 | 677.6 / 686.8 |
| Wave 2 | Down | 64 | fp16 | 281.6 / 281.6 | 283.6 / 282.8 | 231.1 / 231.1 | 229.4 / 230.1 | 34.0 / 34.1 | 341.5 / 343.9 | 673.3 / 664.7 |
| Wave 2 | Down | 64 | two-term | 817.2 / 820.2 | 836.6 / 839.7 | 79.6 / 79.3 | 77.8 / 77.5 | 11.5 / 11.5 | 347.5 / 345.5 | 215.8 / 216.9 |
| Wave 3 | Gate/up | 1 | e4m3 | 102.4 / 104.4 | 105.5 / 106.5 | 291.3 / 285.6 | 282.8 / 280.1 | 41.9 / 41.5 | 346.1 / 343.6 | 28.0 / 27.9 |
| Wave 3 | Gate/up | 1 | fp16 | 103.4 / 99.3 | 105.5 / 101.4 | 288.4 / 300.3 | 282.8 / 294.2 | 41.9 / 43.6 | 223.0 / 344.4 | 45.6 / 29.2 |
| Wave 3 | Gate/up | 1 | two-term | 103.4 / 103.4 | 106.5 / 106.5 | 288.4 / 288.4 | 280.1 / 280.1 | 41.5 / 41.5 | 346.3 / 345.6 | 27.8 / 27.5 |
| Wave 3 | Gate/up | 4 | e4m3 | 370.9 / 372.7 | 371.5 / 372.7 | 321.7 / 320.1 | 321.1 / 320.1 | 47.5 / 47.4 | 346.3 / 345.2 | 30.3 / 30.1 |
| Wave 3 | Gate/up | 4 | fp16 | 340.0 / 343.0 | 344.0 / 345.1 | 351.0 / 347.8 | 346.9 / 345.8 | 51.3 / 51.2 | 344.2 / 345.7 | 32.8 / 32.4 |
| Wave 3 | Gate/up | 4 | two-term | 371.7 / 373.8 | 373.8 / 372.7 | 321.0 / 319.2 | 319.2 / 320.1 | 47.3 / 47.4 | 346.7 / 346.7 | 29.9 / 29.8 |
| Wave 3 | Gate/up | 8 | e4m3 | 375.8 / 374.8 | 374.8 / 374.8 | 317.7 / 318.5 | 318.5 / 318.5 | 47.1 / 47.1 | 345.0 / 345.1 | 60.1 / 59.8 |
| Wave 3 | Gate/up | 8 | fp16 | 346.1 / 343.0 | 346.1 / 346.1 | 345.0 / 348.1 | 345.0 / 345.0 | 51.1 / 51.1 | 346.2 / 345.4 | 64.6 / 64.5 |
| Wave 3 | Gate/up | 8 | two-term | 377.9 / 373.8 | 379.9 / 375.8 | 316.0 / 319.5 | 314.3 / 317.8 | 46.5 / 47.0 | 347.0 / 345.7 | 59.3 / 59.3 |
| Wave 3 | Gate/up | 16 | e4m3 | 375.8 / 374.8 | 375.8 / 373.8 | 318.1 / 319.0 | 318.1 / 319.8 | 47.1 / 47.3 | 347.0 / 344.1 | 119.2 / 119.9 |
| Wave 3 | Gate/up | 16 | fp16 | 345.1 / 347.1 | 348.2 / 348.2 | 346.6 / 344.6 | 343.6 / 343.6 | 50.9 / 50.9 | 347.7 / 346.6 | 127.9 / 127.8 |
| Wave 3 | Gate/up | 16 | two-term | 377.9 / 377.6 | 378.9 / 376.8 | 316.5 / 316.8 | 315.7 / 317.4 | 46.7 / 47.0 | 345.9 / 346.8 | 118.3 / 117.6 |
| Wave 3 | Gate/up | 64 | e4m3 | 425.0 / 427.0 | 428.0 / 429.1 | 283.6 / 282.3 | 281.6 / 280.9 | 41.7 / 41.6 | 344.7 / 346.3 | 425.3 / 422.1 |
| Wave 3 | Gate/up | 64 | fp16 | 435.2 / 430.1 | 434.1 / 432.1 | 277.6 / 280.9 | 278.2 / 279.5 | 41.2 / 41.4 | 347.6 / 344.2 | 418.9 / 422.4 |
| Wave 3 | Gate/up | 64 | two-term | 428.4 / 425.0 | 428.0 / 428.0 | 281.4 / 283.6 | 281.6 / 281.6 | 41.7 / 41.7 | 346.7 / 347.5 | 422.5 / 421.3 |
| Wave 3 | Down | 1 | e4m3 | 60.4 / 60.4 | 62.5 / 63.5 | 248.8 / 248.8 | 240.6 / 236.8 | 35.6 / 35.0 | 341.7 / 341.1 | 50.0 / 49.5 |
| Wave 3 | Down | 1 | fp16 | 66.6 / 66.6 | 68.6 / 68.4 | 225.9 / 225.9 | 219.2 / 219.7 | 32.4 / 32.5 | 334.3 / 335.1 | 47.3 / 46.7 |
| Wave 3 | Down | 1 | two-term | 60.4 / 61.4 | 63.5 / 63.5 | 248.9 / 244.8 | 236.9 / 236.9 | 35.1 / 35.1 | 345.7 / 344.9 | 49.0 / 48.6 |
| Wave 3 | Down | 4 | e4m3 | 208.9 / 209.9 | 213.9 / 213.0 | 287.8 / 286.4 | 281.1 / 282.3 | 41.6 / 41.8 | 346.9 / 343.8 | 54.5 / 54.7 |
| Wave 3 | Down | 4 | fp16 | 192.5 / 191.5 | 194.6 / 193.5 | 312.5 / 314.2 | 309.2 / 310.8 | 45.8 / 46.0 | 345.9 / 343.7 | 59.6 / 59.6 |
| Wave 3 | Down | 4 | two-term | 212.0 / 210.9 | 215.0 / 215.0 | 283.8 / 285.2 | 279.7 / 279.7 | 41.4 / 41.4 | 343.3 / 342.9 | 54.4 / 54.3 |
| Wave 3 | Down | 8 | e4m3 | 213.0 / 214.0 | 218.1 / 217.1 | 283.7 / 282.3 | 277.0 / 278.3 | 41.0 / 41.2 | 346.9 / 342.7 | 106.4 / 107.4 |
| Wave 3 | Down | 8 | fp16 | 193.5 / 192.5 | 196.6 / 195.6 | 312.5 / 314.2 | 307.6 / 309.2 | 45.5 / 45.8 | 346.1 / 344.4 | 117.8 / 118.1 |
| Wave 3 | Down | 8 | two-term | 218.1 / 218.1 | 220.2 / 221.2 | 277.3 / 277.3 | 274.7 / 273.5 | 40.7 / 40.5 | 341.2 / 343.9 | 106.1 / 105.1 |
| Wave 3 | Down | 16 | e4m3 | 215.0 / 215.1 | 220.2 / 218.1 | 283.7 / 283.6 | 277.1 / 279.7 | 41.0 / 41.4 | 346.9 / 344.8 | 211.1 / 212.2 |
| Wave 3 | Down | 16 | fp16 | 196.6 / 195.6 | 199.7 / 198.7 | 311.0 / 312.6 | 306.2 / 307.8 | 45.3 / 45.6 | 344.3 / 345.2 | 233.9 / 232.9 |
| Wave 3 | Down | 16 | two-term | 220.3 / 219.1 | 222.2 / 219.1 | 277.6 / 279.0 | 275.2 / 279.0 | 40.7 / 41.3 | 346.5 / 347.6 | 206.3 / 205.2 |
| Wave 3 | Down | 64 | e4m3 | 261.1 / 261.1 | 264.2 / 265.1 | 247.2 / 247.2 | 244.3 / 243.5 | 36.2 / 36.0 | 346.8 / 345.5 | 703.1 / 705.6 |
| Wave 3 | Down | 64 | fp16 | 264.2 / 262.1 | 265.2 / 264.2 | 246.3 / 248.2 | 245.4 / 246.3 | 36.3 / 36.5 | 346.6 / 347.6 | 698.0 / 699.3 |
| Wave 3 | Down | 64 | two-term | 261.1 / 260.5 | 264.2 / 264.2 | 247.2 / 247.8 | 244.3 / 244.3 | 36.2 / 36.2 | 344.8 / 346.0 | 707.7 / 705.1 |

## Retained compiler resources

| Projection | RT | Input | Wide LUT | Registers | Stack B | Spill stores B | Spill loads B |
|---|---:|---|---|---:|---:|---:|---:|
| Down | 1 | E4M3 | No | 100 | 0 | 0 | 0 |
| Down | 1 | E4M3 | Yes | 127 | 0 | 0 | 0 |
| Down | 1 | Dump | No | 98 | 0 | 0 | 0 |
| Down | 1 | FP16 | No | 126 | 0 | 0 | 0 |
| Down | 1 | FP16 | Yes | 75 | 0 | 0 | 0 |
| Down | 2 | E4M3 | No | 97 | 0 | 0 | 0 |
| Down | 2 | E4M3 | Yes | 98 | 0 | 0 | 0 |
| Down | 2 | FP16 | No | 95 | 0 | 0 | 0 |
| Down | 2 | FP16 | Yes | 80 | 0 | 0 | 0 |
| Down | 4 | E4M3 | No | 126 | 0 | 0 | 0 |
| Down | 4 | E4M3 | Yes | 125 | 0 | 0 | 0 |
| Down | 4 | FP16 | No | 128 | 0 | 0 | 0 |
| Down | 4 | FP16 | Yes | 128 | 0 | 0 | 0 |
| Gate/up | 1 | E4M3 | No | 105 | 0 | 0 | 0 |
| Gate/up | 1 | Dump | No | 104 | 0 | 0 | 0 |
| Gate/up | 1 | FP16 | No | 100 | 0 | 0 | 0 |
| Gate/up | 2 | E4M3 | No | 124 | 0 | 0 | 0 |
| Gate/up | 2 | FP16 | No | 115 | 0 | 0 | 0 |
| Gate/up | 4 | E4M3 | No | 157 | 0 | 0 | 0 |
| Gate/up | 4 | FP16 | No | 152 | 0 | 0 | 0 |
| Dense down, full K | 8 | FP16 | No | 114 | 0 | 0 | 0 |

[ptxas log](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/ptxas.log) · [Loaded library resources](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/resources.log) · [Active blocks per SM](/mnt/shared/flux-jobs/tessera-sm86-wave3-6M519YAF/final/capacity.json)
