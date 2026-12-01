# TrellisMX decode and rate–distortion on NVIDIA GB10

Keep the register-direct L14 LUT for prefill. Its strongest decode challenger was NPK at R3 on gate/up. For quality, test H512 NPK/CHANNEL at R3 against the current wire in a matched-residency served-KL run before changing the format.

## What changed on silicon

The LUT finished sooner in all 12 prefill comparisons. NPK took 18.0% to 55.2% longer in the full-shard study's timing run. Removing the LUT freed 32 KiB per CTA for gate/up and 16 KiB for down. Occupancy stayed at two CTAs per SM for decode and one for prefill. The compiled NPK loops removed all 128 static `LDS.U8` instructions from each specialized kernel. They kept the same number of tensor-core instructions.

NPK won 10 of 30 decode timings in the primary run. Nine wins held in both arm orders in both GPU jobs. They were R3 gate/up at M = 1, 16, 64 and 256, R3 down at 256, and R4 gate/up and down at 64 and 256. The largest primary decode improvement was 6.46%, at R3 gate/up, M = 256. In every one of the 42 primary cells the LUT delivered more useful MACs per joule. Observed mean board power ranged from 34.1 to 71.9 W against the nominal 140 W envelope. Timing excludes activation rotations, online quantization and two-term execution. [Primary timing and power](../../experiments/trellismx_lessons/receipts/bench.json) · [Independent timing repeat](../../experiments/trellismx_lessons/receipts/row_tile/bench.json) · [Compiler evidence](../../experiments/trellismx_lessons/receipts/compiler.json)

## Where the quality result changes

R3 was the first sampled payload where rotated NPK/CHANNEL used fewer stored bits and produced lower A16 output error on all four rank-local projections. The exact R3 rates were **3.0087890625 bpp for gate/up and 3.031494140625 bpp for down**. The unrotated LUT used 3.0390625 and 3.0625 bpp. H512 reduced the four-projection mean error by 1.75%. H128 reduced it by 0.96%. At R4, H128 had the larger gain, 2.30%. Both block sizes retained their R3 and R4 advantage under all four activation contracts in the geometric mean.

At R2, H128 and H512 NPK/CHANNEL raised mean A16 error by 0.36% and 0.46%. The MX weight plane changed that ranking. H128 NPK/MX gave 0.24249 versus 0.24280 for the unrotated LUT, at 2.2509765625 bpp for gate/up and 2.250244140625 for down. The FP32 CHANNEL alternative was cheaper. The earlier 128-row, five-fit screen gave H128 NPK/CHANNEL a 0.42% A16 advantage at R2. The full-shard, two-fit result reversed it. These three integer payloads do not locate an exact crossover between R2 and R3. [Full-shard scores and byte counts](../../experiments/trellismx_lessons/receipts/frontier.json) · [Tile sensitivity](../../experiments/trellismx_lessons/receipts/row_tile/frontier.json)

The activation and weight effects differ. On fixed H128 NPK/CHANNEL weights at R4, MX-A8 gave 0.066737 output error, T-A8 gave 0.066686, and two-term gave 0.062160. With MX weights and MX-A8, the result was 0.068436. Thus CHANNEL plus two-term reduced the combined error by 9.17%. At R2 and H128 the same combined comparison gave less than 0.01% relative difference. The scale-effects table gives all six paired comparisons. This study measures projection output error. A matched-byte BF16-teacher served-KL measurement is still required for promotion.

## Run receipts

| Run | Flux job | Source | Verdict |
|---|---|---|---|
| Full rank-local GB10 study | `f5qKH3D21NP` | `828349d57a2bb2f3059c1ba2bab85b8e555841f0` | Exit 0 in 525 s |
| GB10 128-row sensitivity study | `f5qGSHA3GQF` | `919a176763c5b42ea4787ecf62806a6045dc5fda` | Exit 0 in 304 s |
| CPU requirements, pre-implementation | `f5qAUy9XUk7` | `952428c8` | Six expected failures |
| CPU contracts, two xdist workers | `f5qDZX5njJw` | `07de8501` | Exit 0, six passed |

Both GPU runs used sparklina and the same IMG-N manifest, `sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a`. Local image ID was `acc684c06ec79aa303deda50a15c422084690d3252d2449e9702b40de571fe63`. Both Flux allocations held all four GPU shares. The container records include CPU affinity and scratch cleanup. [Image receipt](../../experiments/trellismx_lessons/receipts/image.json) · [Flux records](../../experiments/trellismx_lessons/receipts/jobs.json)

The upstream E4M3 law adds the two halves in FP16, doubles the result in FP32, rounds to E4M3 and canonicalizes zero. All 65,536 CUDA bytes matched the CPU reference. The literal `lo + 2*hi` expression differed on 64,329 states after zero normalization. The reference byte array has SHA-256 `f81eb38a599601d856c28a8c6c6e334d57f547827124c452655c0e0ada6fe1ec`. Each run also checked 36 one-hot fixtures through the real split and unsplit mainloops. Each fixture covered 256 rows and 64 input columns. Every BF16 output matched the scalar-state reference. [State and projection checks](../../experiments/trellismx_lessons/receipts/bench.json)

## Method

Study A runs on one NVIDIA GB10 with 48 SMs and 24 MiB of L2. Each token visits eight distinct experts. A fixed permutation balances visits across 288 experts. Gate/up uses K = 4096 and two 1024-row projections. Down uses K = 1024 and 4096 output rows. Both arms use the same seeded fragment words, E4M3 activations, BF16 output epilogue, route ordering, and active expert set.

The arms use different state widths and emit different weights. These are synthetic, repeated routed projections.

The build takes the device code from Tessera's register-direct kernel. It specializes the whole-bit rate and preserves the depth-four wire ring, warp shuffles, E4M3 `mma.sync.m16n8k32`, split-K reduction, prefill activation staging, and SwiGLU epilogue. Each binary uses the production grid rule with its own maximum resident CTAs. At R2 both arms need more history than the production R3/R4 path. At R3 only L16 needs the extra history. Occupancy in the tables is the CUDA runtime's maximum resident CTAs per SM for that binary and launch allocation. The compiler receipt includes register, spill and instruction counts. [Production CUDA](../../src/tessera/serving/csrc/regdirect_routed.cu) · [Geometry](../../src/tessera/regdirect_routed.py) · [Standalone benchmark](../../experiments/trellismx_lessons/bench.cu)

Each cell runs LUT then NPK, followed by NPK then LUT. Each observation has a pilot, a warm-up targeted at 1.05 seconds to cover the power sensor's averaging window, and three event-timed batches targeted at 90 ms each. Tables show the mean of the two order-specific observations. Each observation uses the median of its three batch means. The raw receipt keeps all batch means and power samples.

NVML samples board power every 50 ms during timing. GMAC/J counts useful routed multiply-accumulates and divides by device time and mean sampled watts. It includes the board's baseline power. At small M the active weights can fit in L2. Effective GB/s counts the active payload, boundary history, tables, FP32 scales, logical input, and output once per projection call. It excludes partial sums and launch metadata. Physical DRAM transactions require hardware counters.

Study B scores every weight of the first TP2 shard for four BF16 expert-0 projections. Gate/up has 1024 output rows and all 4096 input columns. Down has all 4096 output rows and the first 1024 intermediate columns. Its reference is the BF16 rank-local partial product. Each projection contains 4,194,304 weights. The preliminary run used 128 output rows and each projection's full input width.

The source index maps L5, L20 and L42 to shards 106, 29 and 95 in the BF16 checkpoint. The probe contains shard 29. Each layer capture has 8192 input rows and no expert assignments. The last 1024 supply all four activation contracts. Down uses expert 0's BF16 gate and up products on those rows, with the model's SwiGLU limit of 10. The checkpoint download records revision `a6c167b62691b2bac901344b65cb651a70f53e43`. Each projection uses real weights and real layer inputs.

Output error is the Frobenius norm of the difference from the unrotated BF16-input, BF16-weight reference, divided by the reference norm. Products accumulate in FP32 with TF32 disabled. Each projection gets equal weight in the geometric mean. [Frontier script](../../experiments/trellismx_lessons/frontier.py) · [Earlier frontier protocol](../../experiments/tessera_frontier.py)

H128 and H512 each rotate the weight and activation input axes with the same normalized Walsh–Hadamard matrix and per-column Rademacher signs. All activation contracts begin with the rotated input rounded to BF16. A16 uses those values directly. MX-A8 uses `ceil(log2(amax/448))` per 32 elements, as in the upstream P8 record writer. T-A8 uses an FP32 `amax/448` scale per token. T-A8-2term encodes the residual with a second per-token scale. Every activation contract reads the same encoded weights within its weight arm. [Activation and scale contracts](../../experiments/trellismx_lessons/formats.py) · [P8 writer](https://github.com/brandonmmusic-max/glm53-trellismx-remainder-kld/blob/55d7a09b1a9827019909a56ba721b84e15c5dc52/scripts/build_dx2_b12x.py)

The L14 arm uses Tessera's production seeded Gaussian-quantile table snapped to E4M3 and its fitted channel spread. The NPK arm uses the upstream state law. All arms use the same Tessera GPU window Viterbi recurrence, with zero start, free terminal state and scale-squared branch weights. The encoder alternates exact path search and least-squares scale fitting for two passes on the full shards and five on the preliminary tiles, stopping early on identical stored scales. The last scale fit holds the selected path fixed. Each reported exact path minimizes the objective at its search scale. The pass budget applies to every weight arm. The comparison between runs changes both the population and the fit budget.

The MX refit lands each positive scale on the nearest representable power of two in linear space. The reader unpacks the emitted R-bit symbols and reconstructs every state before scoring. This protocol isolates the weight and activation choices in Tessera's column trellis. TrellisMX's full tile encoder also uses tail biting, GPTQ and other fitted gains. [Tessera Viterbi](../../src/tessera/window_viterbi.py) · [TrellisMX reference at ac56a85](https://github.com/brandonmmusic-max/trellismx-sub3bit-engram-kit/blob/ac56a854d72aef7a7b81ade03dcef51ebc865e39/trellismx_kit/trellis_ref.py) · [Upstream encoding recipe](https://github.com/brandonmmusic-max/trellismx-sub3bit-engram-kit/blob/ac56a854d72aef7a7b81ade03dcef51ebc865e39/README.md)

Effective bpp divides the bytes of the packed branch symbols, weight scales, table and packed rotation signs by the number of scored weights, then multiplies by eight. The experiment uses one FP32 CHANNEL scale per row as requested. Tessera's on-disk CHANNEL uses FP16 rows and an FP32 global scale.

At K = 4096 and 1024, the FP32 scale costs 0.0078125 and 0.03125 bpp. UE8M0/32 costs 0.25 bpp. On either full rank-local matrix, the 16 KiB LUT costs 0.03125 bpp. Packed signs cost 0.0009765625 bpp for gate/up and 0.000244140625 bpp for down. On the preliminary tiles the LUT cost was 0.25 and 0.50 bpp, respectively. No container header, activation workspace or served-model residency is included. [CHANNEL wire](../../src/tessera/scale_channel.py)

## Full-shard tables

Each timing table gives paired figures in LUT / NPK order. A time ratio below one favors NPK. The quality tables use relative Frobenius error. In the final table, percentages give the change in error relative to the denominator. A negative value indicates lower error.

### Gate/up device measurements

| R | M | ms, LUT / NPK | NPK/LUT ms | GB/s, LUT / NPK | W, LUT / NPK | GMAC/J, LUT / NPK |
|---|---|---|---|---|---|---|
| 2 | 1 | 0.1106 / 0.1461 | 1.321 | 155.7 / 116.3 | 47.7 / 66.1 | 13.8 / 6.9 |
| 2 | 4 | 0.4164 / 0.5686 | 1.365 | 165.5 / 119.6 | 63.4 / 66.7 | 10.2 / 7.1 |
| 2 | 16 | 1.5312 / 2.1688 | 1.416 | 180.0 / 125.4 | 66.3 / 69.0 | 10.6 / 7.2 |
| 2 | 64 | 3.3956 / 4.9295 | 1.452 | 182.8 / 124.3 | 67.9 / 66.6 | 18.6 / 13.1 |
| 2 | 256 | 3.5115 / 4.9528 | 1.410 | 177.9 / 124.4 | 66.8 / 65.6 | 73.2 / 52.9 |
| 2 | 2048 | 5.6805 / 8.1992 | 1.443 | 116.4 / 79.6 | 64.0 / 62.9 | 378.0 / 266.5 |
| 2 | 4096 | 10.3574 / 16.0781 | 1.552 | 67.9 / 43.2 | 61.9 / 52.7 | 428.5 / 324.3 |
| 3 | 1 | 0.1569 / 0.1518 | 0.968 | 163.3 / 167.3 | 52.8 / 65.0 | 8.1 / 6.8 |
| 3 | 4 | 0.5694 / 0.5772 | 1.014 | 179.9 / 176.0 | 55.0 / 69.6 | 8.6 / 6.7 |
| 3 | 16 | 2.3554 / 2.2765 | 0.967 | 174.0 / 178.5 | 52.5 / 64.9 | 8.7 / 7.3 |
| 3 | 64 | 5.3278 / 4.9874 | 0.936 | 173.2 / 183.5 | 53.0 / 65.4 | 15.2 / 13.2 |
| 3 | 256 | 5.3631 / 5.0166 | 0.935 | 172.8 / 183.2 | 55.3 / 67.4 | 57.9 / 50.8 |
| 3 | 2048 | 5.8456 / 8.1214 | 1.389 | 164.8 / 117.7 | 64.4 / 66.6 | 365.4 / 254.0 |
| 3 | 4096 | 10.6549 / 16.3104 | 1.531 | 94.3 / 61.2 | 64.2 / 55.6 | 401.6 / 303.2 |
| 4 | 1 | 0.1932 / 0.1963 | 1.016 | 176.1 / 172.0 | 46.4 / 56.3 | 7.5 / 6.1 |
| 4 | 4 | 0.7317 / 0.7524 | 1.028 | 186.1 / 179.5 | 46.8 / 57.9 | 7.8 / 6.2 |
| 4 | 16 | 3.0267 / 3.0128 | 0.995 | 179.9 / 179.4 | 45.0 / 58.8 | 7.9 / 6.1 |
| 4 | 64 | 6.8724 / 6.7045 | 0.976 | 178.4 / 181.4 | 44.7 / 58.7 | 14.0 / 10.9 |
| 4 | 256 | 6.9933 / 6.7623 | 0.967 | 175.9 / 180.5 | 46.3 / 59.2 | 53.1 / 43.0 |
| 4 | 2048 | 6.4197 / 7.5729 | 1.180 | 197.3 / 166.0 | 59.8 / 67.5 | 358.3 / 268.9 |
| 4 | 4096 | 10.6104 / 15.4949 | 1.460 | 123.3 / 83.8 | 63.6 / 55.7 | 407.2 / 318.7 |

### Down device measurements

| R | M | ms, LUT / NPK | NPK/LUT ms | GB/s, LUT / NPK | W, LUT / NPK | GMAC/J, LUT / NPK |
|---|---|---|---|---|---|---|
| 2 | 1 | 0.0652 / 0.0851 | 1.304 | 133.9 / 101.2 | 57.4 / 63.2 | 9.0 / 6.2 |
| 2 | 4 | 0.2198 / 0.2972 | 1.353 | 159.0 / 115.9 | 63.1 / 69.7 | 9.7 / 6.5 |
| 2 | 16 | 0.8292 / 1.1564 | 1.395 | 168.6 / 119.1 | 67.0 / 69.6 | 9.7 / 6.7 |
| 2 | 64 | 1.9292 / 2.6839 | 1.391 | 164.1 / 116.3 | 65.5 / 62.5 | 17.0 / 12.8 |
| 2 | 256 | 2.0476 / 2.7257 | 1.331 | 161.5 / 119.7 | 63.4 / 62.3 | 66.2 / 50.6 |
| 2 | 2048 | 3.4702 / 4.6162 | 1.330 | 133.4 / 99.3 | 62.8 / 63.6 | 315.1 / 234.0 |
| 2 | 4096 | 5.3375 / 6.9739 | 1.307 | 115.0 / 87.4 | 60.4 / 58.7 | 426.5 / 335.6 |
| 3 | 1 | 0.0752 / 0.0855 | 1.137 | 172.0 / 149.8 | 56.6 / 66.8 | 7.9 / 5.9 |
| 3 | 4 | 0.2799 / 0.3089 | 1.104 | 184.8 / 165.8 | 57.5 / 67.0 | 8.3 / 6.5 |
| 3 | 16 | 1.0298 / 1.1923 | 1.158 | 201.0 / 171.8 | 60.9 / 67.8 | 8.6 / 6.6 |
| 3 | 64 | 2.4290 / 2.6721 | 1.100 | 192.5 / 173.3 | 60.8 / 66.6 | 14.5 / 12.1 |
| 3 | 256 | 2.7525 / 2.6705 | 0.970 | 175.0 / 178.7 | 60.2 / 69.3 | 51.8 / 46.4 |
| 3 | 2048 | 3.7059 / 4.8498 | 1.309 | 165.7 / 125.7 | 62.1 / 64.1 | 298.8 / 221.0 |
| 3 | 4096 | 5.3294 / 7.1333 | 1.338 | 143.5 / 106.6 | 63.0 / 60.3 | 409.4 / 319.4 |
| 4 | 1 | 0.1010 / 0.1041 | 1.030 | 169.5 / 163.3 | 48.9 / 54.9 | 6.8 / 5.9 |
| 4 | 4 | 0.3525 / 0.3588 | 1.018 | 194.4 / 189.5 | 48.1 / 62.3 | 7.9 / 6.0 |
| 4 | 16 | 1.4216 / 1.4329 | 1.008 | 192.8 / 189.8 | 50.6 / 62.8 | 7.5 / 6.0 |
| 4 | 64 | 3.2873 / 3.1814 | 0.968 | 188.2 / 193.0 | 49.0 / 62.6 | 13.3 / 10.8 |
| 4 | 256 | 3.6578 / 3.4396 | 0.940 | 173.0 / 182.6 | 49.6 / 61.5 | 47.3 / 40.7 |
| 4 | 2048 | 3.9405 / 4.6557 | 1.182 | 194.2 / 163.3 | 57.8 / 63.4 | 302.2 / 232.7 |
| 4 | 4096 | 5.4001 / 6.6764 | 1.236 | 169.7 / 136.5 | 62.0 / 62.6 | 410.5 / 328.9 |

### Compiled kernel resources

| Projection | Route tiles | R | Blocks/SM, LUT / NPK | Registers/thread, LUT / NPK | SMEM bytes/CTA, LUT / NPK |
|---|---|---|---|---|---|
| gate/up | 1 | 2 | 2 / 2 | 127 / 124 | 33296 / 528 |
| gate/up | 1 | 3 | 2 / 2 | 128 / 128 | 33296 / 528 |
| gate/up | 1 | 4 | 2 / 2 | 128 / 128 | 33296 / 528 |
| gate/up | 8 | 2 | 1 / 1 | 204 / 189 | 53760 / 20992 |
| gate/up | 8 | 3 | 1 / 1 | 214 / 201 | 53760 / 20992 |
| gate/up | 8 | 4 | 1 / 1 | 224 / 213 | 53760 / 20992 |
| gate/up | 16 | 2 | 1 / 1 | 200 / 204 | 74240 / 41472 |
| gate/up | 16 | 3 | 1 / 1 | 214 / 204 | 74240 / 41472 |
| gate/up | 16 | 4 | 1 / 1 | 217 / 207 | 74240 / 41472 |
| down | 1 | 2 | 2 / 2 | 126 / 125 | 16912 / 528 |
| down | 1 | 3 | 2 / 2 | 126 / 124 | 16912 / 528 |
| down | 1 | 4 | 2 / 2 | 128 / 128 | 16912 / 528 |
| down | 8 | 2 | 1 / 1 | 184 / 175 | 53760 / 37376 |
| down | 8 | 3 | 1 / 1 | 196 / 183 | 53760 / 37376 |
| down | 8 | 4 | 1 / 1 | 206 / 193 | 53760 / 37376 |
| down | 16 | 2 | 1 / 1 | 249 / 244 | 90624 / 74240 |
| down | 16 | 3 | 1 / 1 | 251 / 245 | 90624 / 74240 |
| down | 16 | 4 | 1 / 1 | 254 / 252 | 90624 / 74240 |

### Output error by format and activation

| R | H | Weight format | Gate/up bpp | Down bpp | Weight error | A16 | MX-A8 | T-A8 | T-A8-2term |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0 | tessera_lut14_channel_norot | 2.0390625 | 2.0625 | 0.26624 | 0.24280 | 0.24395 | 0.24390 | 0.24280 |
| 2 | 128 | npk16_channel_had | 2.0087890625 | 2.031494140625 | 0.26576 | 0.24368 | 0.24485 | 0.24484 | 0.24368 |
| 2 | 128 | npk16_mxfp8_had | 2.2509765625 | 2.250244140625 | 0.26290 | 0.24249 | 0.24368 | 0.24367 | 0.24249 |
| 2 | 128 | tessera_lut14_channel_had | 2.0400390625 | 2.062744140625 | 0.26541 | 0.24394 | 0.24509 | 0.24512 | 0.24394 |
| 2 | 512 | npk16_channel_had | 2.0087890625 | 2.031494140625 | 0.26575 | 0.24391 | 0.24509 | 0.24505 | 0.24391 |
| 2 | 512 | npk16_mxfp8_had | 2.2509765625 | 2.250244140625 | 0.26289 | 0.24248 | 0.24369 | 0.24367 | 0.24248 |
| 2 | 512 | tessera_lut14_channel_had | 2.0400390625 | 2.062744140625 | 0.26540 | 0.24474 | 0.24593 | 0.24589 | 0.24474 |
| 3 | 0 | tessera_lut14_channel_norot | 3.0390625 | 3.0625 | 0.13632 | 0.12409 | 0.12642 | 0.12630 | 0.12409 |
| 3 | 128 | npk16_channel_had | 3.0087890625 | 3.031494140625 | 0.13371 | 0.12290 | 0.12524 | 0.12523 | 0.12290 |
| 3 | 128 | npk16_mxfp8_had | 3.2509765625 | 3.250244140625 | 0.13378 | 0.12232 | 0.12470 | 0.12468 | 0.12233 |
| 3 | 128 | tessera_lut14_channel_had | 3.0400390625 | 3.062744140625 | 0.13572 | 0.12394 | 0.12629 | 0.12627 | 0.12394 |
| 3 | 512 | npk16_channel_had | 3.0087890625 | 3.031494140625 | 0.13369 | 0.12192 | 0.12432 | 0.12429 | 0.12192 |
| 3 | 512 | npk16_mxfp8_had | 3.2509765625 | 3.250244140625 | 0.13375 | 0.12289 | 0.12527 | 0.12524 | 0.12290 |
| 3 | 512 | tessera_lut14_channel_had | 3.0400390625 | 3.062744140625 | 0.13571 | 0.12387 | 0.12623 | 0.12619 | 0.12387 |
| 4 | 0 | tessera_lut14_channel_norot | 4.0390625 | 4.0625 | 0.06999 | 0.06362 | 0.06804 | 0.06784 | 0.06362 |
| 4 | 128 | npk16_channel_had | 4.0087890625 | 4.031494140625 | 0.06810 | 0.06216 | 0.06674 | 0.06669 | 0.06216 |
| 4 | 128 | npk16_mxfp8_had | 4.2509765625 | 4.250244140625 | 0.06978 | 0.06397 | 0.06844 | 0.06837 | 0.06397 |
| 4 | 128 | tessera_lut14_channel_had | 4.0400390625 | 4.062744140625 | 0.06958 | 0.06365 | 0.06811 | 0.06805 | 0.06366 |
| 4 | 512 | npk16_channel_had | 4.0087890625 | 4.031494140625 | 0.06808 | 0.06244 | 0.06699 | 0.06691 | 0.06244 |
| 4 | 512 | npk16_mxfp8_had | 4.2509765625 | 4.250244140625 | 0.06976 | 0.06384 | 0.06831 | 0.06828 | 0.06385 |
| 4 | 512 | tessera_lut14_channel_had | 4.0400390625 | 4.062744140625 | 0.06956 | 0.06335 | 0.06784 | 0.06779 | 0.06336 |

### Scale and activation effects on the rotated NPK weights

| R | H | CHANNEL/MX at A16 | T-A8/MX-A8 on CHANNEL | 2term/MX-A8 on CHANNEL | CHANNEL T-A8 / MX MX-A8 | CHANNEL 2term / MX MX-A8 |
|---|---|---|---|---|---|---|
| 2 | 128 | +0.491% | -0.003% | -0.478% | +0.478% | +0.001% |
| 2 | 512 | +0.589% | -0.014% | -0.481% | +0.561% | +0.091% |
| 3 | 128 | +0.471% | -0.012% | -1.869% | +0.421% | -1.445% |
| 3 | 512 | -0.793% | -0.027% | -1.929% | -0.786% | -2.674% |
| 4 | 128 | -2.827% | -0.076% | -6.859% | -2.557% | -9.171% |
| 4 | 512 | -2.202% | -0.113% | -6.787% | -2.044% | -8.589% |


## Reproduction and test evidence

Run the payload in an admitted exclusive GB10 job with four GPU shares, four CPU cores, 16 GiB combined host and GPU memory, and a ten-minute wall limit. The recorded checkout goes in `$OUT/repo`. The script checks the image digest, compiles six sm_121 binaries, checks all operands and projection controls, then runs both studies. Pass `--row-tile` to the frontier script to reproduce the preliminary population. Run `python3 experiments/trellismx_lessons/tables.py` to render the tables from the saved JSON. [Flux payload](../../experiments/trellismx_lessons/run.sh) · [Source and output file list](../../experiments/trellismx_lessons)

BuildBuddy ran `//experiments/trellismx_lessons:cpu` on the self-hosted amd64 executor through Flux. The red run used the stub at `952428c8`. All six cases failed at their first call to the missing operation. The final test target at `07de8501` ran pytest-xdist with two workers and work stealing. All six cases passed, with zero skips, zero uncollected modules and zero CUDA allocations. Torch 2.11.0+cpu reported no CUDA device. [BuildBuddy red](https://app.buildbuddy.io/invocation/013ef8b6-e528-466d-b932-dc0fc09a957d) · [BuildBuddy green](https://app.buildbuddy.io/invocation/cb0780ca-1513-48db-8f8e-e9872145b949)

| CPU test case | Pre-implementation failure in `experiments.trellismx_lessons.formats` |
|---|---|
| `test_npk_all_state_bytes` | `AttributeError: ... has no attribute 'npk_bytes'` |
| `test_signed_hadamard_is_orthogonal[128]` | `AttributeError: ... has no attribute 'rotate'` |
| `test_signed_hadamard_is_orthogonal[512]` | `AttributeError: ... has no attribute 'rotate'` |
| `test_scale_storage[channel-12]` | `AttributeError: ... has no attribute 'weight_scale'` |
| `test_scale_storage[mx-384]` | `AttributeError: ... has no attribute 'weight_scale'` |
| `test_two_term_activation_error` | `AttributeError: ... has no attribute 'activation'` |

Setup attempts exposed a BuildBuddy flag requirement, pytest's disabled plugin autoload, a missing CUDA specialization brace, a hidden host symbol, and a missing dynamic SMEM launch argument. Compute Sanitizer traced the last failure to the LUT write in `load_expert`. The successful runs include those corrections. The JSON records each admitted job, terminal verdict and shared log directory. [Job receipts](../../experiments/trellismx_lessons/receipts/jobs.json)
