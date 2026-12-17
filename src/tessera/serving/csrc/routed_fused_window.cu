// The fused routed window MoE kernel (tessera#640): one persistent,
// warp-specialised CUDA kernel serves a routed expert stack's gate/up
// projection WITH its SwiGLU epilogue, and a second launch of the same kernel
// serves the down projection with a deterministic route-sorted output.
//
// WHAT IT COMPUTES.  The same functions of the wire as the Triton grouped
// window GEMM (``tessera.window_gemm_grouped``): the 14-bit window state of
// row ``n`` in column ``k`` is the last 14 bits of that column's MSB-first bit
// stream (``rate`` bits per row per column: 1..8 on the routed launches, up
// to RATE_MAX on the dense one -- the run table's
// one rate or two ADJACENT rates, the pair bracketing the stack's root) ending
// after row ``n``, looked up in the expert's table.  The row scale multiplies
// the fp32 accumulator once per output, after the dot, on both families: the
// BF16 (value) family ``acc * row_scale[n]``, the E4M3 family
// ``(acc * a_scale[row]) * row_scale[n]``. Only a scale overflow uses FP64. The E4M3 table
// entry ``native[codes[state]]`` is composed on the host into an f16 table
// (exact: e4m3 -> f16 is lossless) and the fp8 activation is converted to f16
// on the way into shared memory (also exact), so the E4M3 stack runs on the
// f16 tensor-core instruction with f32 accumulation.
//
// HOW IT IS SCHEDULED.  Work items are ``(expert, n-block, route superblock)``
// triples; their count is a function of the routing, computed on the device
// (``item_off`` = prefix sum of ceil(routes_e / 64)) and claimed through one
// device counter, so the grid is the SM count and no host synchronisation
// exists.  Eight producer warps stream the packed words with ``cp.async``,
// decode them through the shared-memory table into a swizzled 16-bit B tile
// and stage the A tile; eight consumer warps run ``ldmatrix`` + ``mma.sync``
// on a double-buffered stage behind named barriers, and write the epilogue.
// Every weight is decoded once per (item, superblock) and reused across the
// superblock's 64 routes.
//
// DETERMINISM.  The down projection writes each route's bf16-rounded,
// route-weighted row into a ``[routes, H]`` buffer indexed by the route's
// original position; ``token_sum`` then adds each token's ``top_k`` rows in
// fixed route order in fp32 and rounds once.  No atomics anywhere, so two
// runs are bitwise equal.  The device work counter is zeroed by the caller
// inside the same stream (a graph-captured memset), so a captured forward
// replays.
//
// THE DENSE CASE.  A dense Linear is the E = 1, top_k = 1, unweighted case of
// the down projection: ``routed_fused_kernel<FP8, 2, DENSE=true, SPLIT>`` reads
// the same words/table/scale planes for one "expert", takes row ``m`` of ``x``
// as route ``m`` (no routing tables are read), and writes ``y[m, n]`` straight
// into a column slice of the module's output (``out_stride`` is the slice's row
// stride), so a merged Linear's roles are one launch each and no concatenation
// follows.  When the item count ``ceil(M / 64) * N / 128`` would leave SMs idle
// (decode: M <= 64 on a 4096-row role is 32 items for 48 SMs) the K range is
// split ``S`` ways (``k_split``, at most ``K / 64`` so every split item keeps
// two K chunks; see ``dense_forward``); each split accumulates its chunk range into
// an fp32 workspace ``[S, M, N]`` and ``dense_reduce_kernel`` sums the ``S``
// partials in fixed order and applies the epilogue -- deterministic, and the
// same fp32 operation order as the unsplit epilogue once the sum is formed.
// On the E4M3 libraries (``MULTI``, tessera#750 WP2) an unsplit launch can take
// a merged Linear's roles -- their 128-row blocks are one item list, each
// role's planes its own tensors (``DenseRoles``); a split launch takes one role.
// The dense identity is ``tessera::fused_window_dense`` (``serving.native_
// window``), decoders ``native_fused_window_dense`` / ``native_fused_window_dense_bf16``.
//
// The Python owner is ``tessera.routed_fused``; the contract publishes this
// file as two ``native_extensions`` entries (one per family, see ``ext``).

#include <torch/extension.h>
#include <c10/util/ArrayRef.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if TESSERA_ROUTED_FUSED_FP4
#include "nvfp4_quant.cuh"
#endif
#include <cstdint>
#include "dense_schedule.cuh"
#include <type_traits>
#include <utility>
#include <cmath>
#include <limits>
#include <mutex>
#include <vector>

#ifndef TESSERA_ROUTED_FUSED_FP8
#error "compile with -DTESSERA_ROUTED_FUSED_FP8=0 (the value family's library) or =1 (the E4M3 family's)"
#endif

#if TESSERA_ROUTED_FUSED_FP8 && !TESSERA_ROUTED_FUSED_FP4
#include "two_term_fp8_quant.cuh"
#endif

namespace {

// One library per family (``ext.NATIVE_EXTENSIONS`` publishes two entries,
// each with its own lane decoder), so a library never holds a kernel it does
// not serve and the family is part of the library's name.
constexpr bool FAMILY_FP8 = TESSERA_ROUTED_FUSED_FP8 != 0;
// The E4M3 family's tensor-core instruction.  0 (``tessera_routed_fused_e4m3``)
// widens the E4M3 table entry and activation to f16 -- both exactly -- and
// runs ``mma.sync.m16n8k16.f32.f16.f16.f32``.  1
// (``tessera_routed_fused_mma_e4m3``) keeps both operands E4M3 and runs
// ``mma.sync.m16n8k32.f32.e4m3.e4m3.f32``: the same exact products at twice
// the instruction's K, one fp32 truncation per 32 products instead of per 16,
// and byte-wide tables and tiles (see ``E4M3 MMA LAYOUT`` below).  Its own
// library and decoders, because its accumulation order differs.
#ifndef TESSERA_ROUTED_FUSED_MMA8
#define TESSERA_ROUTED_FUSED_MMA8 0
#endif
constexpr bool FAMILY_MMA8 = TESSERA_ROUTED_FUSED_MMA8 != 0;
#ifndef TESSERA_ROUTED_FUSED_MX_MMA
#define TESSERA_ROUTED_FUSED_MX_MMA 0
#endif
constexpr bool MX_HARDWARE_MMA = TESSERA_ROUTED_FUSED_MX_MMA != 0;
constexpr int MX_MIN_SCALE_SHIFT = MX_HARDWARE_MMA ? 0 : 2;
constexpr int MX_MAX_SCALE_SHIFT = 3;
// Experimental compile gate only; the same wire/forward ABI and original
// specializations remain available in this binary. No serving promotion.
#ifndef TESSERA_ROUTED_FUSED_PAIRED_K32
#define TESSERA_ROUTED_FUSED_PAIRED_K32 0
#endif
constexpr bool PAIRED_K32_BUILD = TESSERA_ROUTED_FUSED_PAIRED_K32 != 0 && FAMILY_MMA8;
static_assert(!FAMILY_MMA8 || FAMILY_FP8, "the E4M3 instruction serves the E4M3 family only");
// The E2M1 family (``tessera_routed_fused_e2m1``, -DTESSERA_ROUTED_FUSED_FP4=1
// with FP8=0): the E2M1x2 window wire over its LUT16 group-scale plane, on the
// block-scaled FP4 instruction (see THE E2M1 FAMILY below).  Its kernel, its
// host entries and its module attributes are compiled only into its own
// library, which is built for the architecture-specific target
// (``backend.offload_flags(token, arch_specific=True)``: ptxas refuses the
// instruction for the generic one); the other three libraries compile none of
// it, and none of theirs is compiled into it.
#ifndef TESSERA_ROUTED_FUSED_FP4
#define TESSERA_ROUTED_FUSED_FP4 0
#endif
constexpr bool FAMILY_FP4 = TESSERA_ROUTED_FUSED_FP4 != 0;
static_assert(!FAMILY_FP4 || (!FAMILY_FP8 && !FAMILY_MMA8), "the E2M1 family is its own library");

constexpr int THREADS = 512;
constexpr int PRODUCER_THREADS = 256;
constexpr int BM = 64;                              // routes per superblock
constexpr int BN = 128;                             // B columns per item (two halves)
[[maybe_unused]] constexpr int HALF = 64;
constexpr int BK = 32;                              // k columns per chunk
// The dense identity's row quantum (N-tail): a role's last BN block may be
// partial.  The epilogue stores SEGW <= 4 columns at a time and the split
// reduce four, so a role's rows are a multiple of 4 and each store is wholly
// inside the role or wholly past it.
[[maybe_unused]] constexpr int DENSE_ROW_QUANTUM = 4;
// Column rates the decode reads (bits per code): a column's 512-row chunk is
// ``16 * rate`` int32 words, a 64-row half of it ``2 * rate`` words.  Rates 4
// and 8 put a lane's eight rows on word boundaries; every other rate re-aligns
// the lane's window once per chunk (``decode_rows``).  The run table's rates
// are the grammar's -- one rate, or the two ADJACENT rates bracketing the root
// (``grammar.rate_set``); a non-adjacent pair is refused by name
// (``routed_fused.run_pair``) and traps here -- and every rate up to RATE_MAX
// is read on the dense launch, up to ROUTED_RATE_MAX on the routed ones.
// Each (low rate, one or two runs) pair is its own KERNEL instantiation
// (``routed_fused_kernel<..., RL, TWO>``), chosen on the host from the
// launch's ``tile_words`` (``pair_of``): one launch carries one pair, so each
// pair gets its own register allocation and scheduling instead of sharing
// one kernel's with every other pair (``launch_decodes``).
constexpr int RATE_MIN = 1;
// The largest rate this library decodes, on its dense launch.  A code's
// window is WINDOW_BITS = 14 bits, so the value family's BF16 grid reads rates
// 1..14 (tessera#750 item 4: rates 15 and 16 widen the window to 15 and 16
// bits, whose 64 KB and 128 KB tables leave the one-table block one word
// stage and none).  The E4M3 grids' codes are 8 bits, and so are the E2M1
// family's (a code is two E2M1 nibbles).
constexpr int RATE_MAX = (FAMILY_FP8 || FAMILY_FP4) ? 8 : 14;
// The routed-expert launches (gate/up and down) read 1..8 in every family.
// The two-table gate/up launch has no room for a slot above rate 8 even at two
// word stages (101,840 B at rate 9 against sm_121's 101,376 B), and the down
// launch reads the same run tables as the stack's gate/up.
constexpr int ROUTED_RATE_MAX = 8;
constexpr int BDESC_INTS = 12;                      // per-32-column descriptor (see ``col_map``)
constexpr int TILE_ROWS = 512;
// The 64-row pieces inside one 512-row tile (the piece-major layout's plan:
// a column's chunk is PIECES_PER_TILE pieces of 2*rate words each).
constexpr int PIECES_PER_TILE = TILE_ROWS / 64;
constexpr int WINDOW_BITS = 14;
constexpr int TABLE_ENTRIES = 1 << WINDOW_BITS;
static_assert(RATE_MAX <= WINDOW_BITS && ROUTED_RATE_MAX <= RATE_MAX, "a code fits its window");
constexpr int STAGES = 2;
// The word stages a launch's chunk loop cycles through: three (words issued
// two chunks ahead of their decode) wherever the pair's slot fits the block at
// three, and WORD_STAGES_MIN (one chunk ahead) where it does not -- only the
// 16-bit libraries' two-table gate/up launch at slot 16, the pairs that read a
// rate-7 or rate-8 run (``word_stages``).
constexpr int WORD_STAGES = 3;
constexpr int WORD_STAGES_MIN = 2;
// The activation prefetch distance, in chunks (0: none).  Each chunk's A row
// is loaded into registers one chunk ahead (``load_a``), and the chunk loop's
// last register move waits for it.  NCU on the routed launch (M = 1, 512 and
// 2048) put that wait on the producers' critical path: the warps that stage A
// rows stalled on it, and every other producer waited for them at the
// producers' barrier.  A ``prefetch.global.L1`` of the row A_PREFETCH chunks
// ahead brings the line in while earlier chunks decode.
//
// Measured on the E4M3 instruction's routed launches only (recorded prefill
// routing, drift-symmetric, output bitwise equal; pf4one-ab-20260930T*): at
// distance 4 the one-run R1024 launch ran at 0.847 (M 512) and 0.861
// (M 2048) of no prefetch, where removing the A load altogether bounds it at
// 0.82-0.83; on the two-run R1088 launch the same prefetch cost 2.7-4.2%,
// and gated off there it measured 1.000/0.998.  So the kernel prefetches on
// the launches that measurement covers -- the E4M3 instruction's routed
// one-run pairs (``PREFETCH_A``) -- and nowhere else.
#ifndef TESSERA_ROUTED_FUSED_A_PREFETCH
#define TESSERA_ROUTED_FUSED_A_PREFETCH 4
#endif
constexpr int A_PREFETCH = TESSERA_ROUTED_FUSED_A_PREFETCH;
// Experimental mode-0 one-run R4 consumer schedule (tessera#739). Both
// independent B column groups load before the first group's MMAs. Register
// lifetime changes, but accumulator K order and shared ownership do not.
#ifndef TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH
#define TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH 0
#endif
static_assert(TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH == 0 ||
              TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH == 1, "B schedule is 0 or 1");
[[maybe_unused]] constexpr bool MMA8_GATE_UP_B_PREFETCH =
    FAMILY_MMA8 && TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH;
static_assert(A_PREFETCH == 0 || A_PREFETCH >= 2, "distance 1 is the load itself");
// The activation ring on the E4M3 instruction (tessera#739), default off.
// Instead of loading each chunk's A row into registers one chunk ahead
// (``load_a``), whose wait is the chunk loop's last register move, every
// A-staging producer copies its 16 raw E4M3 bytes (``cp_async16``) two chunks
// ahead into a per-word-stage slot of its own, in the word stages' commit
// group, so the chunk's ``cp_async_wait`` covers it; ``store_a`` then reads the
// slot back from shared memory and writes the same fragment-order bytes as
// before.  Only the thread that copies a slot ever reads it, so no barrier is
// added.  The bytes, the A tile and every MMA are unchanged: the output is
// bitwise the register path's.  At 1 the ring serves the routed two-run
// launches only.  Measured against the no-load ceiling (the A load replaced by
// a register value; opus-739-20261004T182357Z, T8R release stacks, every cell
// bitwise): the two-run routed R1088/R832 launches run at 0.90-0.94 of master
// for M >= 512 (ceiling 0.87-0.94); the one-run R1024 launch's ceiling is
// 0.97-0.99 behind ``prefetch_a``, which the ring did not beat (at most
// +3.1%); and the dense and shared launches have no load wait to hide
// (ceiling ~1.0)
// and lost up to 5% to the ring's extra instructions
// (docs/measurements/2026-10-04-mma8-activation-ring.md).  The ring is
// WORD_STAGES * bmt * BK bytes after the A tiles (``a_region_bytes``),
// allocated in every launch's layout when the flag is on.
#ifndef TESSERA_ROUTED_FUSED_MMA8_A_RING
#define TESSERA_ROUTED_FUSED_MMA8_A_RING 0
#endif
static_assert(TESSERA_ROUTED_FUSED_MMA8_A_RING >= 0 && TESSERA_ROUTED_FUSED_MMA8_A_RING <= 1,
              "the activation ring is 0 or 1");
constexpr int MMA8_A_RING = FAMILY_MMA8 ? TESSERA_ROUTED_FUSED_MMA8_A_RING : 0;
// Folded BF16 qualification arm (tessera#874), never enabled by default.
// Reuses load_a addressing; no additional shared-memory allocation.
#ifndef TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH
#define TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH 0
#endif
constexpr int VALUE_A_PREFETCH = TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH;
static_assert(VALUE_A_PREFETCH == 0 || VALUE_A_PREFETCH >= 2,
              "value prefetch distance 1 is the load itself");

// One table entry and one A/B tile element: 16-bit, or one E4M3 byte on the
// E4M3 instruction.
constexpr int ELEM_BYTES = FAMILY_MMA8 ? 1 : 2;
constexpr int TABLE_BYTES = TABLE_ENTRIES * ELEM_BYTES;         // 32768 (16384), one table
constexpr int B_STAGE_BYTES = BK * BN * ELEM_BYTES;             // 8192 (4096)
constexpr int A_STAGE_BYTES = BM * BK * ELEM_BYTES;             // 4096 (2048)
using TabT = std::conditional_t<FAMILY_MMA8, uint8_t, uint16_t>;
constexpr int WSCALE_FLOATS = 2 * BN;                           // two item slots
constexpr int DESC_INTS = 2 * 8;
// The shared-memory layout.  The word stages come LAST and are sized at
// launch by the stack's rates: ``Params::slot_words`` int32 words per (half,
// column) slot -- ``slot_words_for_rate`` of the larger rate (2 * rate, plus
// the two words the odd-rate copies start early by), rounded to a multiple of
// 4 so the 16-byte copies stay aligned.  A block on sm_121 may opt in to
// 101,376 B of dynamic shared memory; the two-table gate/up launch needs
// 91,600 + 256 * slot_words per word stage, so at three stages it fits slots
// up to 12 words (rates <= 6) and not the 16-word slot of rates 7 and 8
// (103,888 B); there it runs two stages (99,792 B, ``word_stages``).  The
// one-table down/dense launch (MODE 2) fits every rate at three.  The host
// entries check the launch against the device's own limit.
//
// The descriptor ring (``OFF_DRING``) holds a two-run chunk's block
// descriptors (``col_map``: BDESC_INTS int32 per projection, one for down and
// dense, two for gate/up) for DRING_STAGES chunks.  They arrive with the word
// stages' copies, two chunks ahead of the words that need them, so a two-run
// chunk maps its columns from shared memory: ``issue_words`` and
// ``load_prev`` each read the global descriptor once per chunk before, and
// that global latency sat on the chunk loop's critical path.  A one-run
// unit's map is computed, so it never touches the ring.
constexpr int DRING_STAGES = 4;
// THE STAGED STREAM HISTORY (tessera#750).  A half's decode needs the 32
// stream bits before its first word (``load_prev``).  That word sits outside
// the half's copied words, so the chunk loop loaded it from global memory one
// chunk ahead, into a register the loop's last move waited on.  NCU on the
// R1024 gate/up launch at M = 512 (E4M3 instruction): that register move
// (``MOV R66, R72``, the half-1 word) was the kernel's hottest instruction, 7.5%
// of all warp samples, all long scoreboard, and the producers' barrier behind
// it another 10.2%: each chunk waited one global latency, whatever the number
// of producer warps (sixteen measured no faster).  On the E4M3 instruction the
// word therefore rides the word stages' own copies instead: ``issue_words``
// copies it (4 bytes, ``cp_async4``) into a per-stage slot two chunks ahead,
// the chunk's ``cp_async_wait`` and producers' barrier cover it, and the
// decode reads it from shared memory.  It costs WORD_STAGES * 2 * BK int32
// (768 B) of shared memory, which the 16-bit libraries' two-table gate/up
// layout cannot spare at rates 5 and 6 (560 B of headroom), so the value
// family and the 16-bit E4M3 library keep the register path.
constexpr bool PREV_STAGED = FAMILY_MMA8;
constexpr int PREV_STAGE_INTS = 2 * BK;             // one word per (half, column)
constexpr int PREV_REGION_BYTES = PREV_STAGED ? WORD_STAGES * PREV_STAGE_INTS * 4 : 0;
// The wide superblock (tessera#741): 128 routes per item instead of BM = 64,
// so one decoded B tile feeds twice the rows.  Its A region is twice the
// size (``a_region_bytes``), which fits the one-table down/dense launch at
// every rate in both E4M3 libraries and the two-table gate/up launch at every
// rate on the E4M3 instruction, whose 8-bit tiles leave the room; the 16-bit
// gate/up layout fits it at none (``has_width``).  The consumers skip every
// 16-row MMA block that lies wholly past the item's routes (``mb``), at either
// width, so a wide item whose routes fit 64 rows issues the MMAs a 64-route
// item would.  Each output row keeps its own K order and its own epilogue, so
// the output is bitwise the 64-route launch's; the host picks the width per
// launch (``routed_fused.superblock_rows``).  The value family stages four
// threads per A row, so it keeps BM.
constexpr int BM_WIDE = 128;
// The A region: STAGES tiles of ``bmt`` rows, then (MMA8_A_RING) the
// activation ring's WORD_STAGES raw tiles.
constexpr int A_RING_STAGES = MMA8_A_RING ? WORD_STAGES : 0;
__host__ __device__ constexpr int a_region_bytes(int bmt) { return (STAGES + A_RING_STAGES) * bmt * BK * ELEM_BYTES; }
static_assert(a_region_bytes(BM) == (STAGES + A_RING_STAGES) * A_STAGE_BYTES, "the 64-route layout is the published one");
// THE SECOND TABLE (tessera#2560).  The first table is at offset 0.  The
// gate/up launch's up table comes after the word stages, where its offset is
// a constant of the instantiation.  When gate and up read one table (the host
// passes the same tensor twice), the launch omits it and needs TABLE_BYTES
// less (``launch_smem_bytes(..., shared)``).  The word stages are sized at the
// two-table figure either way, so sharing changes no pipeline depth.
template <int MODE, int BMT = BM, bool PAIRED = false> struct Layout {
    static constexpr int MICROS = PAIRED ? 2 : 1;
    static constexpr int PROJ = (MODE == 2) ? 1 : 2;             // projections per item
    static constexpr int DRING_STAGE = PROJ * BDESC_INTS;        // int32 per ring slot
    static constexpr int OFF_TABLES = 0;
    static constexpr int OFF_B = OFF_TABLES + TABLE_BYTES;
    static constexpr int OFF_A = OFF_B + STAGES * MICROS * B_STAGE_BYTES;
    static constexpr int OFF_WSCALE = OFF_A + MICROS * a_region_bytes(BMT);
    static constexpr int OFF_DESC = OFF_WSCALE + WSCALE_FLOATS * 4;
    static constexpr int OFF_CLAIM = OFF_DESC + DESC_INTS * 4;
    static constexpr int OFF_DRING = OFF_CLAIM + 16;
    // The staged stream history (PREV_STAGED; empty on the 16-bit libraries).
    static constexpr int OFF_PREV = OFF_DRING + DRING_STAGES * DRING_STAGE * 4;
    // 58,832 / 58,640; 30,928 / 30,736 on the E4M3 instruction
    static constexpr int OFF_W = OFF_PREV + (PAIRED ? STAGES * MICROS * PREV_STAGE_INTS * 4 : PREV_REGION_BYTES);
    static_assert(OFF_W % 16 == 0, "the word stages take 16-byte copies");
    static_assert(OFF_DRING % 16 == 0, "the descriptor ring takes 16-byte copies");
};
constexpr int SLOT_WORDS_MAX = 2 * RATE_MAX;                    // the RATE_MAX slot: 28 (value), 16 (E4M3)
__host__ __device__ constexpr int w_stage_ints(int slot_words) { return 2 * BK * slot_words; }
// The fixed part with every table the launch can hold: 91,600 (gate/up) /
// 58,640 (down); 47,312 / 30,736 on the E4M3 instruction.
__host__ __device__ constexpr int smem_fixed(int mode) {
    return mode == 2 ? Layout<2>::OFF_W : Layout<0>::OFF_W + TABLE_BYTES;
}
__host__ __device__ constexpr int smem_bytes_ws(int mode, int slot_words, int word_stages) {
    return smem_fixed(mode) + word_stages * w_stage_ints(slot_words) * 4;
}
// The per-block dynamic shared memory sm_121 (GB10, the contract's target)
// lets a kernel opt in to.  It bounds which pairs are INSTANTIATED, and at how
// many word stages; every launch is checked against the live device's own
// limit (``check_slot``), and ``routed_fused.SM121_MAX_DYNAMIC_SMEM`` is the
// same figure.
constexpr int SM121_SMEM_OPTIN = 101376;
// The word stages a launch of ``mode`` at ``slot_words``-word slots takes:
// WORD_STAGES where they fit the target's block, else WORD_STAGES_MIN.  A
// pure function of the two, so the host sizes the block the kernel lays out
// (``routed_fused.word_stages``).
__host__ __device__ constexpr int word_stages(int mode, int slot_words) {
    return smem_bytes_ws(mode, slot_words, WORD_STAGES) <= SM121_SMEM_OPTIN ? WORD_STAGES : WORD_STAGES_MIN;
}
__host__ __device__ constexpr int smem_bytes(int mode, int slot_words) {
    return smem_bytes_ws(mode, slot_words, word_stages(mode, slot_words));
}
// The same at ``bmt``-route superblocks: the published figure at BM, the
// larger A region at BM_WIDE.
__host__ __device__ constexpr int smem_bytes_at(int mode, int slot_words, int bmt) {
    return smem_bytes(mode, slot_words) + a_region_bytes(bmt) - a_region_bytes(BM);
}
// The slot one column at ``rate`` needs: its 2 * rate words, plus two at an
// odd rate -- a 64-row half at an odd rate is 8 * rate bytes at an
// 8 * rate * t64-byte offset, 16-byte aligned only for even t64, and the
// producer copies the odd halves in 16-byte pieces from the aligned word pair
// before them (``issue_words``), so the slot holds those two words too.  The
// decode reads no word past the half (``decode_rows`` loads the next word
// only where a field reaches into it).
__host__ __device__ constexpr int slot_words_for_rate(int rate) {
    return 2 * rate + ((rate & 1) ? 2 : 0);
}
// A launch's slot: the larger of its pair's slots (``r_lo`` and, with a second
// run, ``r_lo + 1``), rounded up to a multiple of 4, at least 4 -- the host's
// ``routed_fused.slot_words_for_pair``.
__host__ __device__ constexpr int pair_slot_words(int r_lo, bool two) {
    const int lo = slot_words_for_rate(r_lo);
    const int hi = two ? slot_words_for_rate(r_lo + 1) : 0;
    const int need = (lo > hi ? lo : hi) > 4 ? (lo > hi ? lo : hi) : 4;
    return (need + 3) / 4 * 4;
}
// The dynamic shared memory a launch at ``slot_words``-word slots and
// ``bmt``-route superblocks takes.
// ``shared``: gate and up read one table, so the second table is omitted.
__host__ __device__ constexpr int launch_smem_bytes(int mode, int slot_words, int bmt = BM, bool paired = false,
                                                    bool shared = false) {
    const int second = (mode != 2 && shared) ? TABLE_BYTES : 0;
    if (paired) {
        // Paired is admitted only at the R4/BMT128 geometry. Keep the reserved
        // descriptor ring; only word/history and decoded stage multiplicity move.
        return (mode == 2 ? Layout<2, BM_WIDE, true>::OFF_W : Layout<0, BM_WIDE, true>::OFF_W + TABLE_BYTES)
             + STAGES * 2 * w_stage_ints(slot_words) * 4 - second;
    }
    return smem_bytes_at(mode, slot_words, bmt) - second;
}
// Runtime shape rule shared by the entry's live-device guard and dispatch.
// Three paired quanta per item are REQUIRED: wscale is read in the epilogue
// after the final EMPTY, so two pairs do not protect its next item-slot reuse.
[[maybe_unused]] __host__ __device__ constexpr bool paired_k32_scope(bool fp8, bool mma8, int mode,
        bool dense, bool split, int r_lo, bool two, int bmt, int K, long rows, int slot_words = 8) {
    return PAIRED_K32_BUILD && fp8 && mma8 && (mode == 0 || mode == 2)
        && !dense && !split && r_lo == 4 && !two && bmt == BM_WIDE
        && K >= 6 * BK && K % (2 * BK) == 0 && rows >= 512 && slot_words == pair_slot_words(4, false);
}
// Whether the launch of ``mode`` exists at ``bmt``-route superblocks in a
// library of the family (``fp8``) and instruction (``mma8``): BM everywhere;
// BM_WIDE in the E4M3 family for the one-table launch, and for gate/up too on
// the E4M3 instruction.  Where it exists it fits every rate the launch
// decodes (the kernel asserts it per pair).
[[maybe_unused]] __host__ __device__ constexpr bool has_width(bool fp8, bool mma8, int mode, int64_t bmt) {
    return bmt == BM || (bmt == BM_WIDE && fp8 && (mode == 2 || mma8));
}
// Whether the launch of ``mode`` decodes the pair (``r_lo``; ``two``: a second
// run at ``r_lo + 1``): rates in 1..ROUTED_RATE_MAX on the routed launches and
// 1..RATE_MAX on the dense one (``dense``), and the pair's slot fits the
// target's block at its word stages.  Every launch reaches every rate and pair
// of its range on sm_121: the two-table gate/up launch of the 16-bit libraries
// at two word stages for the pairs that read a rate-7 or rate-8 run, three
// elsewhere; the value family's dense launch at three up to rate 14 (80,144 B).
// Only these pairs are instantiated; the host refuses any other before a
// launch (``launch``), as ``routed_fused.fused_routed_window_supported`` and
// ``fused_dense_window_supported`` do first.
__host__ __device__ constexpr bool launch_decodes(int mode, int r_lo, bool two, bool dense = false) {
    return r_lo >= RATE_MIN && r_lo + (two ? 1 : 0) <= (dense ? RATE_MAX : ROUTED_RATE_MAX)
        && smem_bytes(mode, pair_slot_words(r_lo, two)) <= SM121_SMEM_OPTIN;
}
// The run pair a launch's ``tile_words`` fixes.  A 512-row tile holds 16 words
// per unit of column rate, so ``tile_words / 16`` is the sum of the column
// rates, ``K * r_lo + n_hi`` for a pair (r_lo; n_hi columns at r_lo + 1) with
// 0 <= n_hi < K: ``r_lo`` is the quotient and ``n_hi`` the remainder.  (Two
// runs need n_lo, n_hi > 0 -- ``routed_fused.run_pair`` -- and a pair's two
// rates are adjacent, so no other pair has the same sum.)  The kernel checks
// every expert's run table against the pair it was built for and traps on a
// mismatch.
struct PairKey { int r_lo; bool two; };
__host__ __device__ constexpr PairKey pair_of(int tile_words, int K) {
    return PairKey{tile_words / 16 / K, (tile_words / 16) % K != 0};
}
// The largest one-run rate the gate/up launch decodes: published as the
// library's GATE_UP_RATE_MAX, checked at load against
// ``max(routed_fused.ROUTED_LANE_RATES)``, so the rates the host admits on the
// routed-expert launch and the pairs this library instantiates cannot drift.
[[maybe_unused]] __host__ __device__ constexpr int gate_up_rate_max() {
    int r = RATE_MIN - 1;
    for (int x = RATE_MIN; x <= ROUTED_RATE_MAX; ++x)
        if (launch_decodes(0, x, false)) r = x;
    return r;
}

constexpr int BAR_FULL0 = 1;
constexpr int BAR_EMPTY0 = 3;
constexpr int BAR_PROD = 5;

__device__ __forceinline__ void bar_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int count) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
}
// The 8-byte copy is the tail of an odd-rate half whose first word is
// 16-byte aligned (t64 even): 2 * rate words is 2 mod 4 there.
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(s), "l"(gmem) : "memory");
}
// The 4-byte copy is the staged stream history's word (PREV_STAGED).
[[maybe_unused]] __device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void prefetch_l1(const void* gmem) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
template <bool F16>
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
    if constexpr (F16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
}
[[maybe_unused]] __device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
#else
    const __half2_raw halves = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    return uint32_t(halves.x) | (uint32_t(halves.y) << 16);
#endif
}
__device__ __forceinline__ uint16_t bf16_bits_rn(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) {
    return __uint_as_float(bits << 16);
}
// Preserve the ordinary FP32 order and signed zero. If an intermediate
// overflows, restart from both dots and apply all scales before narrowing.
__device__ __forceinline__ float scaled_fp8(float hi, float a, float w, float lo = 0.f,
                                            float b = 0.f, float route = 1.f) {
    float sum = __fmul_rn(hi, a);
    if ((lo != 0.f && b != 0.f) || !isfinite(lo) || !isfinite(b))
        sum = __fmaf_rn(lo, b, sum);
    const float y = __fmul_rn(sum, w);
    if (!isfinite(y) && isfinite(w) && isfinite(hi) && isfinite(a) && isfinite(lo) && isfinite(b))
        return float((double(hi) * a + double(lo) * b) * w * route);
    return __fmul_rn(y, route);
}

// -89 is the first BF16 gate for which expf(-g) overflows.
__device__ __forceinline__ __nv_bfloat16 swiglu_bf16(float g, float u) {
    if (g >= 18.f) return __float2bfloat16_rn(__fmul_rn(g, u));
    if (g <= -89.f && isfinite(g)) {
        if (g < -186.f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        float e = expf(__fmul_rn(g, 0.25f));
        float p = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(u, e), e), e), __fmul_rn(e, g));
        float ap = fabsf(p);
        if (ap < 0x1p-135f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        int low16 = int(__float_as_uint(p) & 0xffffu);
        if (ap >= 0x1p-126f && abs(low16 - 0x8000) > 128) return __float2bfloat16_rn(p);
        const double ed = exp(double(g));
        return __double2bfloat16((double(g) * u) * ed / (1.0 + ed));
    }
    return __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, 1.f + expf(-g)), u));
}

__device__ __forceinline__ uint16_t swiglu_bits(float gate, float up, float limit) {
    float g = bf16_bits_to_f32(bf16_bits_rn(gate));
    float u = bf16_bits_to_f32(bf16_bits_rn(up));
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
    return __bfloat16_as_ushort(swiglu_bf16(g, u));
}
// The B tile is [k][n] 16-bit with n contiguous (16 chunks of 16 B per k row).
// The swizzle keeps ldmatrix's eight k-rows of one logical chunk on eight bank
// groups and the decoder's eight chunks of one k-row on eight bank groups too.
[[maybe_unused]] __device__ __forceinline__ int bswz(int chunk, int k) {
    return (chunk & 8) | ((chunk ^ (k & 7) ^ ((chunk >> 3) << 1)) & 7);
}
// The A tile is [row][k] 16-bit with k contiguous (4 chunks of 16 B per row).
[[maybe_unused]] __device__ __forceinline__ int aswz(int chunk, int row) {
    return chunk ^ ((row >> 1) & 3);
}
// E4M3 MMA LAYOUT (FAMILY_MMA8).  ``m16n8k32.e4m3`` wants four consecutive k
// of one row (A) or one column (B) per register, and the decoder produces
// eight consecutive n of one k.  The B tile stays [k][n], one byte per weight
// (128 B per k row), and is read with the 16-bit TRANSPOSING ldmatrix: a
// thread then holds, for k rows (2q, 2q + 1) of each 8-row matrix, the byte
// pairs of n (2g, 2g + 1).  Two byte permutes split each pair of registers
// into an even-n and an odd-n fragment whose four k are {2q, 2q + 1, 2q + 8,
// 2q + 9} (+16 for the second register), so one 16-column group feeds two
// MMAs: the even one serves columns 16G + 2g, the odd one 16G + 2g + 1, and
// thread (g, q) ends up owning the four consecutive columns 16G + 4q .. + 3.
// The A tile is staged in the SAME k order -- logical k' = 4q + i is physical
// k = 2q + (i & 1) + 8 (i >> 1) within each 16-column half -- by four byte
// permutes per staging thread, so the MMA's K sum pairs every product exactly
// once.  B's 16-byte units are XOR-swizzled by ``b8swz`` of the k row: eight
// consecutive k rows land on eight distinct units (the transposing ldmatrix
// reads conflict-free) and rows (2p, 2p + 1) differ in unit bits 0 and 2, so a
// warp's 8-byte decode stores for four consecutive columns take the two
// wavefronts 256 bytes need, in both the down and the gate/up chunk maps.
// A rows are 32 B; their two 16-byte units swap every four rows.
__device__ __forceinline__ int b8swz(int k) {
    return ((k >> 1) & 3) ^ ((k & 1) * 5);
}
[[maybe_unused]] __device__ __forceinline__ int b8off(int chunk, int k) {     // chunk: eight n
    return ((((chunk >> 1) ^ b8swz(k)) & 7) << 4) | ((chunk & 1) << 3);
}
[[maybe_unused]] __device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4],
                                              const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
[[maybe_unused]] __device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7fc00000u : uint32_t(b) << 23);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && TESSERA_ROUTED_FUSED_MX_MMA
__device__ __forceinline__ void mma16832_e4m3_mx(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2], uint32_t sfb) {
    const uint32_t sfa = 0x7f7f7f7fu;
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}
#endif

// Four table bytes (each in a register's low byte) as one word, first lowest.
__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

// The run table, as the kernel reads it.  The wire's columns are sorted by
// (rate, column) into one or two contiguous runs of the PERMUTED column order
// (``kernel_window_gemv.repack_window_body``); the kernel keeps A and B in
// ORIGINAL column order and maps each original column to its run and its rank
// within the run.  ``runs`` is int32 [E, 8]: (r_lo, 0, n_lo, 0, r_hi, n_lo,
// n_hi, w_hi) with n_hi = 0 when the unit is one run.  ``bdesc`` is int32
// [E, K / 32, BDESC_INTS] per 32-column block: words 0..7 hold 32 bytes, the
// original in-block position of the block's low-rate columns in order, then
// of its high-rate columns; word 8 is the low-rate column count before the
// block, word 9 the block's low-rate column count.  Lane group ``m`` of a
// chunk decodes the block's m-th column in THAT order, so a warp's four
// columns share a rate except in the one warp straddling the two.
struct RunPair { int r_lo, n_lo, r_hi, n_hi, w_hi; };
struct ColMap {
    int rate;   // the column's rate: RL, or RL + 1 in a two-run unit's high run
    bool lo;    // the column is in the low-rate run (always, in a one-run unit)
    int cib;    // its original position within the block: the B-tile column
    int p;      // its permuted index (the run table's column order): init[p]
    int cw0;    // the first word of its chunk within a 512-row tile
};
__device__ __forceinline__ RunPair load_runs(const int32_t* runs, int e) {
    const int4 a = *reinterpret_cast<const int4*>(runs + (long)e * 8);
    const int4 b = *reinterpret_cast<const int4*>(runs + (long)e * 8 + 4);
    RunPair r;
    r.r_lo = a.x; r.n_lo = a.z; r.r_hi = b.x; r.n_hi = b.z; r.w_hi = b.w;
    return r;
}
// Column ``m`` of chunk ``kc`` for the pair (RL; TWO: a second run at RL + 1)
// with ``n_lo`` low-rate columns whose words end at ``w_hi``.
// ``blk`` is chunk kc's block descriptor, in global memory or in the
// descriptor ring (see Layout); a one-run unit never reads it.
template <int RL, bool TWO>
__device__ __forceinline__ ColMap col_map(const int32_t* blk, int n_lo, int w_hi, int kc, int m) {
    ColMap c;
    if constexpr (!TWO) {
        // A one-run unit (every q256 whose root is an integer rate, the
        // v42/v43 rate-4 stacks among them) has the identity descriptor --
        // block_desc lists all 32 columns as low-rate in in-block order, with
        // counts (kc * BK, BK) -- so its map is computed, not read, and with
        // the rate a compile-time constant it folds into the addressing.
        c.rate = RL;
        c.lo = true;
        c.cib = m;
        c.p = kc * BK + m;
        c.cw0 = c.p * 16 * RL;
    } else {
        const int cib = (blk[m >> 2] >> (8 * (m & 3))) & 0xFF;
        const int2 counts = *reinterpret_cast<const int2*>(blk + 8);   // (n_lo_before, cnt_lo)
        c.lo = m < counts.y;
        const int rank = c.lo ? counts.x + m : (kc * BK - counts.x) + (m - counts.y);
        c.rate = c.lo ? RL : RL + 1;
        c.cib = cib;
        c.p = c.lo ? rank : n_lo + rank;
        c.cw0 = c.lo ? rank * 16 * RL : w_hi + rank * 16 * (RL + 1);
    }
    return c;
}
// The words of one column's 64-row half at rate R into its word-stage slot, as
// 16-byte copies split between the two threads ``q`` of the column.  An odd
// rate's half starts on an 8-byte boundary when its index ``t64`` is odd (a
// column's words start 16-byte aligned; 8 * R * t64 is 8 mod 16 there): the
// copies then start at the aligned word pair before the half, which lands in
// the slot's first two words, and the decode reads the half from word 2
// (``odd_off``).  At even t64 the odd rate's last two words are an 8-byte tail.
template <int R>
__device__ __forceinline__ void copy_half(int32_t* dst, const int32_t* src, int t64, int q) {
    if constexpr ((R & 1) == 0) {
        constexpr int N16 = R / 2;                  // 2R words, 16-byte aligned
        #pragma unroll
        for (int k = 0; k < N16; k += 2)
            if (k + q < N16) cp_async16(dst + 4 * (k + q), src + 4 * (k + q));
    } else {
        if (t64 & 1) {
            constexpr int N16 = (R + 1) / 2;        // 2R + 2 words from the pair before the half
            const int32_t* s = src - 2;
            #pragma unroll
            for (int k = 0; k < N16; k += 2)
                if (k + q < N16) cp_async16(dst + 4 * (k + q), s + 4 * (k + q));
        } else {
            constexpr int N16 = (R - 1) / 2;        // 2R = 4 * N16 + 2 words: an 8-byte tail
            #pragma unroll
            for (int k = 0; k < N16; k += 2)
                if (k + q < N16) cp_async16(dst + 4 * (k + q), src + 4 * (k + q));
            if (q == (N16 & 1)) cp_async8(dst + 4 * N16, src + 4 * N16);
        }
    }
}

// Eight rows of one column of one half, from the half's word slot: the
// window state of row ``n`` is the last 14 bits of the column's MSB-first
// stream ending after row ``n``.  Lane ``j`` holds rows 8j..8j+7, whose bits
// start at stream bit ``8 * j * R`` of the half: word ``b`` of the slot, bit
// ``u`` into it.  The lane re-aligns an NZ-word window on ``u`` once (the 32
// stream bits before its first row, then its eight fields' 8 * R bits: three
// words up to rate 8, four at rates 9..12, five at 13 and 14), after which
// every row's field sits at a compile-time position; at rates 4, 8 and 12 ``u``
// is 0 and the window is the slot's words themselves -- the rate-4 path is
// exactly the original kernel's constant shifts.  ``prev`` is the word before
// the half's first word (the previous 64 rows, the previous tile's last word of
// the column, the cut's start state, or zero).
//
// Two forms of one window.  Rates 1..8 (NZ <= 3) keep the three named words
// ``Z0 | Z1 | Z2`` and the statements of the kernel that contract v49 attests,
// so every rate-1..8 instantiation compiles to that kernel's SASS: an array of
// NZ words moves ptxas's schedule in 21 of the E4M3 libraries' 244 kernels
// (tessera#750 item 4; the receipt is in
// docs/measurements/2026-09-30-t16-dense-rates-9-14.md).  Rates 9..14 read the
// NZ-word array ``Zw``.  One form can replace both once a same-session timing
// A/B shows the array form costs nothing at rates 1..8.
template <bool FP8, int R>
__device__ __forceinline__ void decode_rows(const int32_t* Wc, uint32_t prev, int j,
                                            const TabT* T, uint32_t (&packed)[4]) {
    constexpr bool ALIGNED = (8 * R) % 32 == 0;
    constexpr int NZ = 1 + (8 * R + 31) / 32;         // the window's words: 2 (R <= 4) .. 5 (R = 14)
    const int bits0 = 8 * j * R;
    const int b = bits0 >> 5;
    const uint32_t wm1 = (b > 0) ? (uint32_t)Wc[b - 1] : prev;
    const uint32_t w0 = (uint32_t)Wc[b];
    constexpr bool WIDE = 8 * R > 32;                 // rows reach past 32 bits: Z2 is read
    [[maybe_unused]] uint32_t Z0, Z1, Z2 = 0;         // rates 1..8
    [[maybe_unused]] uint32_t Zw[NZ > 3 ? NZ : 1];    // rates 9..14
    if constexpr (NZ <= 3) {
        if constexpr (ALIGNED) {
            Z0 = wm1;
            Z1 = w0;
            if constexpr (WIDE) Z2 = (uint32_t)Wc[b + 1];
        } else {
            const int u = bits0 & 31;                 // 1..31 here, 0 only for j = 0
            // The lane's eight fields end 8 * R bits after bits0; the next word
            // is read only where a field reaches into it, so the last lane of a
            // half never reads past the half's 2 * R words.
            const uint32_t w1 = (u + 8 * R > 32) ? (uint32_t)Wc[b + 1] : 0u;
            // the 32 stream bits starting u into (hi:lo), MSB-first; u = 0 gives hi
            Z0 = __funnelshift_rc(w0, wm1, 32 - u);
            Z1 = __funnelshift_rc(w1, w0, 32 - u);
            if constexpr (WIDE) {
                const uint32_t w2 = (u + 8 * R > 64) ? (uint32_t)Wc[b + 2] : 0u;
                Z2 = __funnelshift_rc(w2, w1, 32 - u);
            }
        }
    } else if constexpr (ALIGNED) {
        Zw[0] = wm1;
        Zw[1] = w0;
        #pragma unroll
        for (int k = 2; k < NZ; ++k) Zw[k] = (uint32_t)Wc[b + k - 1];
    } else {
        const int u = bits0 & 31;
        // w[k]: slot word b + k - 1 (w[0] the word before), read only where a
        // field reaches into it, as above.
        uint32_t w[NZ + 1];
        w[0] = wm1;
        w[1] = w0;
        #pragma unroll
        for (int k = 2; k <= NZ; ++k) w[k] = (u + 8 * R > 32 * (k - 1)) ? (uint32_t)Wc[b + k - 1] : 0u;
        #pragma unroll
        for (int k = 0; k < NZ; ++k) Zw[k] = __funnelshift_rc(w[k + 1], w[k], 32 - u);
    }
    [[maybe_unused]] uint32_t v8[8];                  // FAMILY_MMA8: the eight table bytes
    #pragma unroll
    for (int r = 0; r < 8; r += 2) {
        uint32_t s[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = (r + i + 1) * R;            // the field ends here, in the window
            const int k1 = (e - 1) >> 5;              // the field lies in window words k1, k1 + 1
            const int shift = 32 * (k1 + 1) - e;
            if constexpr (NZ <= 3) {
                const uint32_t lo = k1 ? Z2 : Z1;
                const uint32_t hi = k1 ? Z1 : Z0;
                s[i] = __funnelshift_r(lo, hi, shift) & 0x3FFFu;
            } else {
                s[i] = __funnelshift_r(Zw[k1 + 1], Zw[k1], shift) & 0x3FFFu;
            }
        }
        uint32_t t0 = T[s[0]], t1 = T[s[1]];
        if constexpr (FAMILY_MMA8) {
            v8[r] = t0;
            v8[r + 1] = t1;
        } else {
            packed[r >> 1] = t0 | (t1 << 16);
        }
    }
    if constexpr (FAMILY_MMA8) {
        // eight consecutive n of one k, one byte each: the B tile's 8-byte store
        packed[0] = pack4(v8[0], v8[1], v8[2], v8[3]);
        packed[1] = pack4(v8[4], v8[5], v8[6], v8[7]);
    }
}
// Both halves of a chunk (rates RA and RB, each compile-time) as ONE
// straight-line block, so the scheduler can issue the second half's word and
// table loads while the first half's are in flight.
template <bool FP8, int RA, int RB>
__device__ __forceinline__ void decode_two(const int32_t* const (&Wc)[2], const int32_t (&prev)[2], int j,
                                           const TabT* T0, const TabT* T1,
                                           uint32_t (&packed)[2][4]) {
    decode_rows<FP8, RA>(Wc[0], (uint32_t)prev[0], j, T0, packed[0]);
    decode_rows<FP8, RB>(Wc[1], (uint32_t)prev[1], j, T1, packed[1]);
}

// MULTI: a merged Linear's roles, one launch.  The roles share K, the run
// pair, ``tile_words`` and ``slot_words`` (a module is one rung), so their
// 128-row blocks are one list: role r owns blocks ``block0[r] ..`` of it, and
// every per-role plane is the role's own tensor.  Read with ``role_pick``
// (compile-time indices, so the table stays in parameter space).
constexpr int MAX_ROLES = 8;
struct DenseRoles {
    int n;                         // roles, 1 .. MAX_ROLES
    int block0[MAX_ROLES];         // the role's first 128-row block in the launch's list
    int rows[MAX_ROLES];           // the role's rows (its N)
    int col[MAX_ROLES];            // the role's first column of ``out`` (and of ``partial``)
    const int32_t* words[MAX_ROLES];
    const void* table[MAX_ROLES];
    const int32_t* init[MAX_ROLES];
    const int32_t* has_init[MAX_ROLES];
    const float* wscale[MAX_ROLES];
    const int32_t* runs[MAX_ROLES];
    const int32_t* bdesc[MAX_ROLES];
};

template <class T>
__device__ __forceinline__ T role_pick(const T (&a)[MAX_ROLES], int r) {
    T v = a[0];
    #pragma unroll
    for (int i = 1; i < MAX_ROLES; ++i)
        if (r == i) v = a[i];
    return v;
}

__host__ __device__ constexpr int64_t ceil_blocks(int64_t n, int64_t width) {
    return n / width + (n % width != 0);
}

// The device prefix can change on replay. Check its actual value before narrowing.
__device__ __forceinline__ int routed_items(int superblocks, int blocks) {
    const int64_t items = (int64_t)superblocks * blocks;
    if (superblocks < 0 || items > (int64_t)INT32_MAX - gridDim.x) __trap();
    return (int)items;
}

struct Params {
    const void* x;                 // [rows_x, K] bf16 (value) or e4m3 (fp8)
    const float* a_scale;          // [rows_x] fp32 (fp8) or nullptr
    const int32_t* words0;         // [E, words_stride] gate (mode 0/1) or down (mode 2)
    const int32_t* words1;         // [E, words_stride] up (mode 0/1) or nullptr
    const void* table0;            // [1 or E, or U indexed, 16384] TabT (16-bit, or E4M3 bytes on FAMILY_MMA8)
    const void* table1;
    const int32_t* init0;          // [E, K]
    const int32_t* init1;
    const int32_t* has_init0;      // [E]
    const int32_t* has_init1;
    const float* wscale0;          // [E, N]
    const float* wscale1;
    const int32_t* runs0;          // [E, 8] run pairs (see RunPair)
    const int32_t* runs1;
    const int32_t* bdesc0;         // [E, K / 32, BDESC_INTS] block descriptors (see col_map)
    const int32_t* bdesc1;
    long words_stride;
    int tile_words;
    int piece_major;               // 1: words are [tile][piece][column] (tessera#739)
    int slot_words;                // int32 words per (half, column) word-stage slot (see Layout)
    int K;
    int N;                         // rows per projection
    int E;
    const int32_t* offsets;        // [E + 1]
    const int32_t* flat_sorted;    // [P]
    const float* rw_sorted;        // [P]
    const int32_t* item_off;       // [E + 1] cumulative superblocks
    int32_t* counter;
    int n_blocks;                  // items per superblock
    int top_k;
    int a_row_mode;                // 0 token = flat / top_k, 1 sorted position, 2 flat
    int mul_weight;
    float limit;
    void* out;                     // bf16
    long out_stride;
    int inter;                     // I (mode 1: the up half's column offset)
    int rows_x;                    // DENSE: M, the rows of x (and of out)
    int k_split;                   // DENSE: S, the K-range splits per (n-block, superblock)
    int dense_sb_group;            // DENSE: consecutive superblocks per group
    float* partial;                // DENSE && SPLIT: fp32 [S, M, N] raw accumulators
    // ---- appended (tessera#750 WP2): the E4M3 libraries' dense launch (MULTI)
    // takes a module's roles in one launch.
    DenseRoles roles;              // MULTI: the module's roles (N = the module's total rows)
    unsigned long long* executed;
    // ---- appended (tessera#2560): the routed tables' expert strides, in
    // entries (0: one [1, 16384] table every expert reads; TABLE_ENTRIES: one
    // row per expert), and whether gate and up read one table (MODE 0/1).
    long table_stride0;
    long table_stride1;
    int gate_up_shared;
    const uint8_t* mx_scale0;
    const uint8_t* mx_scale1;
    long mx_stride0;
    long mx_stride1;
    int mx_scale_shift;
    const uint8_t* role_mx_scale[MAX_ROLES];
    // ---- appended (tessera#3212): an indexed table bank.  ``table_idx0``/``1``:
    // the int32 [E] row each expert reads, or nullptr (read by the stride above);
    // every row read is checked against ``table_rows0``/``1`` on the device.
    const int32_t* table_idx0;
    const int32_t* table_idx1;
    int table_rows0;
    int table_rows1;
};

[[maybe_unused]] __device__ __forceinline__ uint16_t dense_t2_bits(float2 dot, float hi, float lo, float weight,
                                                                   unsigned long long* executed, bool first_column) {
    if (first_column && executed) {
        atomicAdd(executed, 1ULL);
        atomicAdd(executed + 1, 1ULL);
    }
    return bf16_bits_rn(scaled_fp8(dot.x, hi, weight, dot.y, lo));
}

[[maybe_unused]] __device__ __forceinline__ float2 reduce_term_pair(const Params& p, long m, int n) {
    const auto partial = reinterpret_cast<const float2*>(p.partial);
    float2 sum = make_float2(0.f, 0.f);
    for (int s = 0; s < p.k_split; ++s) {
        const float2 v = __ldcg(partial + ((s * (long)p.rows_x + m) * p.N + n));
        sum.x += v.x;
        sum.y += v.y;
    }
    return sum;
}

// ``RL``, ``TWO``: the launch's run pair (``pair_of``) -- the low (or only)
// rate, and whether a second run at ``RL + 1`` exists.
// ``PM``: the resident words are the piece-major [tile][piece][column] order
// (tessera#739).  It is the bounded one-run rate-4 routed body only: an odd
// rate's 16-byte alignment depends on the piece index in a way the piece-major
// address (t64 * ncols + c) does not preserve, so the odd-rate copy path is
// deliberately not ported.
template <bool FP8, int MODE, bool DENSE, bool SPLIT, int RL, bool TWO, int BMT, bool PM = false, bool PAIRED = false, bool T2 = false, bool GROUPED = false, bool MX_SCALE = false>
__global__ void __launch_bounds__(THREADS, 1) routed_fused_kernel(const Params p) {
    static_assert(!MX_SCALE || (FAMILY_MMA8 && FP8 && !PM && !PAIRED));
    static_assert(!T2 || (FP8 && MODE == 2 && DENSE) || MX_SCALE);
    constexpr int LOGICAL_BMT = T2 ? BMT / 2 : BMT;
    static_assert(!DENSE || MODE == 2, "the dense case is the single-projection (down) mode");
    static_assert(!SPLIT || DENSE, "a K split is a dense scheduling device");
    // PM is only ever instantiated for the one-run rate-4 routed case; the
    // assert pins that so a future call cannot quietly read a wrong layout.
    // The piece-major reader is the one-run rate-4 ROUTED body: gate/up
    // (MODE 0/1) or the routed down (MODE 2, not the DENSE flag).  It is the
    // E4M3 MMA reader only.
    static_assert(!PM || (!TWO && RL == 4 && !DENSE && FAMILY_MMA8 && FP8),
                  "the piece-major reader is the E4M3 one-run rate-4 routed body only");
    // Paired is the LEGACY resident words only: the piece-major reader never
    // pairs, and the specialization is named only inside its matching
    // family/scope.
    static_assert(!PAIRED || (!PM && FP8 && FAMILY_MMA8 && !DENSE && !SPLIT
                  && (MODE == 0 || MODE == 2) && RL == 4 && !TWO && BMT == BM_WIDE),
                  "paired specialization is legacy words only, named only inside its matching family/scope");
    static_assert(launch_decodes(MODE, RL, TWO, DENSE), "only the pairs the launch decodes are instantiated");
    static_assert(has_width(FP8, FAMILY_MMA8, MODE, BMT) && !(SPLIT && BMT != BM),
                  "wide superblocks: the launches ``has_width`` names, unsplit");
    static_assert(launch_smem_bytes(MODE, pair_slot_words(RL, TWO), BMT, PAIRED) <= SM121_SMEM_OPTIN,
                  "the pair fits the target's block at this width");
    using L = Layout<MODE, BMT, PAIRED>;
    // The up table's offset in entries: the end of the word stages (Layout).
    constexpr int T1_OFF = (launch_smem_bytes(MODE, pair_slot_words(RL, TWO), BMT, PAIRED) - TABLE_BYTES) / ELEM_BYTES;
    static_assert(MODE == 2 || T1_OFF * ELEM_BYTES == L::OFF_W + (PAIRED ? STAGES * 2 : word_stages(MODE, pair_slot_words(RL, TWO)))
                  * w_stage_ints(pair_slot_words(RL, TWO)) * 4, "the up table starts where the word stages end");
    static_assert(T1_OFF * ELEM_BYTES % 16 == 0, "the up table takes 16-byte copies");
    constexpr int PREFETCH_DISTANCE = FAMILY_MMA8 ? A_PREFETCH
        : (!FAMILY_FP8 && !FAMILY_FP4 ? VALUE_A_PREFETCH : 0);
    // The activation ring (MMA8_A_RING): the routed two-run launches.
    constexpr bool A_RING = MMA8_A_RING && TWO && !DENSE;
    constexpr bool PREFETCH_A = PREFETCH_DISTANCE > 0 && !DENSE && !TWO && !A_RING;
    // The E4M3 libraries' dense launch: a module's roles in one launch
    // (``DenseRoles``).  The value family's dense launch and every routed
    // launch keep their code.
    constexpr bool MULTI = DENSE && FP8;
    // #793: only single-run MMA8 launches stage stream history.
    // Keep PREV_REGION_BYTES allocated so layout/ABI and bank mapping stay fixed.
    constexpr bool STAGE_PREV = PREV_STAGED && !TWO;
    // One A tile of BMT rows, and the consumers' rows: two warp rows of
    // BMT / 2, in MI blocks of 16.  E4M3: threads 0 .. 2 * BMT - 1 stage the
    // tile, two per row.
    constexpr int A_STAGE = BMT * BK * ELEM_BYTES;
    constexpr int WROWS = BMT / 2;
    constexpr int MI = WROWS / 16;
    static_assert(!FP8 || 2 * BMT <= PRODUCER_THREADS, "two producers per E4M3 A row");
    static_assert(FP8 || BMT == BM, "the value family stages 64 routes");
    extern __shared__ __align__(128) uint8_t smem[];
    TabT* tab = reinterpret_cast<TabT*>(smem + L::OFF_TABLES);
    uint8_t* Bs = smem + L::OFF_B;
    uint8_t* As = smem + L::OFF_A;
    uint8_t* Ar = As + STAGES * A_STAGE;    // the activation ring (A_RING only)
    int32_t* Ws = reinterpret_cast<int32_t*>(smem + L::OFF_W);
    int32_t* Ps = reinterpret_cast<int32_t*>(smem + L::OFF_PREV);   // STAGE_PREV only
    float* wsc = reinterpret_cast<float*>(smem + L::OFF_WSCALE);
    int32_t* desc = reinterpret_cast<int32_t*>(smem + L::OFF_DESC);
    int32_t* claim = reinterpret_cast<int32_t*>(smem + L::OFF_CLAIM);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nk = p.K / BK;
    const int dense_nsb = (int)ceil_blocks(p.rows_x, LOGICAL_BMT);    // DENSE: superblocks of x
    const int total_items = DENSE ? dense_nsb * p.k_split * p.n_blocks
                                  : routed_items(p.item_off[p.E], p.n_blocks);
    unsigned gc = 0;          // global chunk counter: the stage is gc & 1
                              // (paired: one quantum per ++gc, two K32 microsteps)
    unsigned item_idx = 0;    // the descriptor slot is item_idx & 1

    if (tid < PRODUCER_THREADS) {
        // ------------------------------------------------------------ producers
        const int m = tid >> 3;     // lane group: the chunk's m-th column in the block's
                                    // (low-rate, high-rate) order -- see col_map
        const int j = tid & 7;      // eight rows (8j..8j+7) within the half
        int last_t0 = -1, last_t1 = -1;   // the table rows (MULTI: the role) shared memory holds
        for (;;) {
            bar_sync(BAR_PROD, PRODUCER_THREADS);   // every producer is done with the last item's smem
            if (tid == 0) claim[0] = atomicAdd(p.counter, 1);
            bar_sync(BAR_PROD, PRODUCER_THREADS);
            const int item = claim[0];
            const int slot = item_idx & 1;
            if (item >= total_items) {
                // FULL(gc) reuses FULL(gc-2), just like an ordinary chunk.
                // The last real chunk waited only for EMPTY(gc-3); producers
                // may still be ahead of the consumers by two chunks (#855).
                if (gc >= 2) bar_sync(BAR_EMPTY0 + (gc & 1), THREADS);
                if (tid == 0) desc[slot * 8 + 0] = -1;
                __threadfence_block();
                bar_arrive(BAR_FULL0 + (gc & 1), THREADS);
                return;
            }
            // Routed items visit one expert at a time. Dense items keep the K split innermost.
            int e, nb, sb, pos0, mb, kc0, nkc, ks;
            if constexpr (DENSE) {
                if constexpr (GROUPED) {
                    dense_grouped_item(item, p.n_blocks, dense_nsb, p.k_split, p.dense_sb_group, nb, sb, ks);
                } else {
                    const int per_nb = dense_nsb * p.k_split;
                    nb = item / per_nb;
                    const int rem = item - nb * per_nb;
                    sb = rem / p.k_split;
                    ks = rem - sb * p.k_split;
                }
                e = 0;
                if constexpr (MULTI) {
                    // nb is the block in the launch's list: find its role
                    #pragma unroll
                    for (int r = 1; r < MAX_ROLES; ++r)
                        if (r < p.roles.n && nb >= p.roles.block0[r]) e = r;
                    nb -= role_pick(p.roles.block0, e);
                }
                pos0 = sb * LOGICAL_BMT;
                mb = min(LOGICAL_BMT, p.rows_x - pos0);
                kc0 = (int)(((long)ks * nk) / p.k_split);
                nkc = (int)(((long)(ks + 1) * nk) / p.k_split) - kc0;
            } else {
                const int sbg = item / p.n_blocks;
                int lo = 0, hi = p.E;
                while (hi - lo > 1) {
                    const int mid = lo + (hi - lo) / 2;
                    if (p.item_off[mid] <= sbg) lo = mid; else hi = mid;
                }
                e = lo;
                const int nsb = p.item_off[e + 1] - p.item_off[e];
                const int local = item - p.item_off[e] * p.n_blocks;
                nb = local / nsb;
                sb = local - nb * nsb;
                const int start = p.offsets[e];
                const int end = p.offsets[e + 1];
                pos0 = start + sb * LOGICAL_BMT;
                mb = min(LOGICAL_BMT, end - pos0);
                kc0 = 0;
                nkc = nk;
                ks = 0;
            }
            if (tid == 0) {
                desc[slot * 8 + 0] = e;
                desc[slot * 8 + 1] = nb;
                desc[slot * 8 + 2] = sb;
                desc[slot * 8 + 3] = pos0;
                desc[slot * 8 + 4] = mb;
                desc[slot * 8 + 5] = kc0;
                desc[slot * 8 + 6] = nkc;
                desc[slot * 8 + 7] = ks;
            }
            const int n0 = (MODE == 2) ? nb * BN : nb * HALF;
            // Row scales for the item's 128 B columns, in B-column order.
            if constexpr (!MX_SCALE) if (tid < BN) {
                const int c = tid;
                float v;
                if (MODE == 2) {
                    if constexpr (MULTI) {
                        v = (n0 + c < role_pick(p.roles.rows, e)) ? role_pick(p.roles.wscale, e)[n0 + c] : 0.f;
                    } else if constexpr (DENSE) {
                        // N-tail: a role's last block may hold fewer than BN
                        // rows; the columns past N are never stored.
                        v = (n0 + c < p.N) ? p.wscale0[(long)e * p.N + n0 + c] : 0.f;
                    } else {
                        v = p.wscale0[(long)e * p.N + n0 + c];
                    }
                } else {
                    const int q = c >> 5, r = c & 31;
                    const int h = r >> 4;
                    const float* ws = h ? p.wscale1 : p.wscale0;
                    v = ws[(long)e * p.N + n0 + q * 16 + (r & 15)];
                }
                wsc[slot * BN + c] = v;
            }
            // Load each table on this CTA's first item, and again only when the
            // row the item reads moves: the dense role's table (MULTI), the
            // expert's row of an indexed bank (tessera#3212), its own row, or the
            // one row every expert reads.  The device checks each indexed row
            // against its table, so the host never reads an index.
            // A grouped multi-role launch visits each role once per superblock group.
            // All producers passed the barrier after their last lookup. Consumers never read the tables.
            {
                constexpr int PER16 = 16 / ELEM_BYTES;   // table entries per 16-byte copy
                const int t0_row = MULTI ? e : p.table_idx0 ? p.table_idx0[e] : p.table_stride0 ? e : 0;
                if (!MULTI && unsigned(t0_row) >= unsigned(p.table_rows0)) __trap();
                if (t0_row != last_t0) {
                    const TabT* t0 = MULTI ? static_cast<const TabT*>(role_pick(p.roles.table, e))
                                           : static_cast<const TabT*>(p.table0) + (int64_t)t0_row * p.table_stride0;
                    for (int i = tid; i < TABLE_ENTRIES / PER16; i += PRODUCER_THREADS)
                        cp_async16(tab + i * PER16, t0 + i * PER16);
                    last_t0 = t0_row;
                }
                if (MODE != 2 && !p.gate_up_shared) {
                    const int t1_row = p.table_idx1 ? p.table_idx1[e] : p.table_stride1 ? e : 0;
                    if (unsigned(t1_row) >= unsigned(p.table_rows1)) __trap();
                    if (t1_row != last_t1) {
                        const TabT* t1 = static_cast<const TabT*>(p.table1) + (int64_t)t1_row * p.table_stride1;
                        for (int i = tid; i < TABLE_ENTRIES / PER16; i += PRODUCER_THREADS)
                            cp_async16(tab + T1_OFF + i * PER16, t1 + i * PER16);
                        last_t1 = t1_row;
                    }
                }
            }
            // Word geometry per half: half h decodes rows n_h0 .. n_h0 + 63 of
            // its projection (down: the two halves of one 128-row block; gate/up:
            // the same 64 intermediate rows of two projections).  A column's
            // words for the half start ``2 * rate * t64`` words into its chunk
            // of tile g (``t64`` = the half's 64-row index within the tile).
            const int32_t* tbase_h[2];
            int g_h[2], t64_h[2];
            const int32_t* init_h[2];
            int hasinit_h[2];
            RunPair rp_h[2];
            const int32_t* bdesc_h[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nh0 = (MODE == 2) ? n0 + HALF * h : n0;
                const int g = nh0 / TILE_ROWS;
                const int t = nh0 - g * TILE_ROWS;
                const bool second = (MODE != 2) && h == 1;
                g_h[h] = g;
                t64_h[h] = t / HALF;
                if constexpr (MULTI) {
                    tbase_h[h] = role_pick(p.roles.words, e) + (long)g * p.tile_words;
                    init_h[h] = role_pick(p.roles.init, e);
                    hasinit_h[h] = role_pick(p.roles.has_init, e)[0];
                    rp_h[h] = load_runs(role_pick(p.roles.runs, e), 0);
                    bdesc_h[h] = role_pick(p.roles.bdesc, e);
                } else {
                    // The tile origin is the same in both layouts: piece 0 starts
                    // at the tile, and piece k is an offset INSIDE it (a piece
                    // plane is tile_words / PIECES_PER_TILE long).  Only the three
                    // inner addresses below move, never this base.
                    tbase_h[h] = (second ? p.words1 : p.words0) + (long)e * p.words_stride
                                 + (long)g * p.tile_words;
                    init_h[h] = (second ? p.init1 : p.init0) + (long)e * p.K;
                    hasinit_h[h] = (second ? p.has_init1 : p.has_init0)[e];
                    rp_h[h] = load_runs(second ? p.runs1 : p.runs0, e);
                    bdesc_h[h] = (second ? p.bdesc1 : p.bdesc0) + (long)e * nk * BDESC_INTS;
                }
            }
            // The run pair must tile K and the wire's tile_words exactly, its
            // two rates must be adjacent (``grammar.rate_set``: a stack mixes
            // only the two bracketing its root; ``run_pair`` refuses any other
            // pair by name), and gate and up must carry ONE pair: the one this
            // kernel is instantiated for.  The Python owner checks the first
            // two per stack; the third needs no check of its own: equal
            // ``cols`` and equal ``tile_words`` (``fused_routed_window_supported``)
            // fix 16 * (K * r_lo + n_hi), with 0 <= n_hi < K, and so the whole
            // adjacent pair -- the one the host chose this instantiation from
            // (``pair_of``).  A mismatch here would address outside the
            // expert's words, so it traps rather than reads.
            if (tid == 0) {
                // A piece-major launch is only ever the one-run rate-4 case;
                // any other shape with the flag set is a caller bug, not a
                // decode to attempt.  (Routed only: DENSE never sets the flag.)
                if (PM && (TWO || RL != 4 || DENSE)) __trap();
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const RunPair& rp = rp_h[h];
                    if (rp.r_lo != RL || (rp.n_hi > 0) != TWO
                        || rp.n_lo + rp.n_hi != p.K
                        || 16 * (rp.n_lo * rp.r_lo + rp.n_hi * rp.r_hi) != p.tile_words
                        || rp.r_lo < RATE_MIN || rp.r_lo > RATE_MAX
                        || slot_words_for_rate(rp.r_lo) > p.slot_words
                        || (rp.n_hi > 0 && (rp.r_hi != rp.r_lo + 1 || rp.r_hi > RATE_MAX
                                            || rp.w_hi != 16 * rp.n_lo * rp.r_lo
                                            || slot_words_for_rate(rp.r_hi) > p.slot_words)))
                        __trap();
                }
                if (rp_h[1].r_lo != rp_h[0].r_lo || rp_h[1].n_lo != rp_h[0].n_lo || rp_h[1].n_hi != rp_h[0].n_hi)
                    __trap();
            }
            // The item's pair (both halves', checked above).
            const int n_lo = rp_h[0].n_lo;
            const int w_hi = rp_h[0].w_hi;
            // The A row this thread stages (-1: a zero row past the superblock).
            // E4M3: threads 0 .. 2 * BMT - 1, two per row; value family: every
            // producer, four per row.
            long arow = -1;
            {
                const int physical = FP8 ? (tid >> 1) : (tid >> 2);
                const int r = T2 ? (physical >> 4) * 8 + (physical & 7) : physical;
                if ((!FP8 || tid < 2 * BMT) && r < mb) {
                    const int pos = pos0 + r;
                    if constexpr (DENSE) {
                        arow = pos;
                        if constexpr (T2) arow += ((physical >> 3) & 1) * (long)p.rows_x;
                    } else {
                        const int flat = p.flat_sorted[pos];
                        arow = (p.a_row_mode == 1) ? pos : (p.a_row_mode == 0 ? flat / p.top_k : flat);
                        if constexpr (T2) arow += ((physical >> 3) & 1) * (long)p.rows_x;
                    }
                }
            }
            // The half this thread issues words for (threads 0..127; fixed per
            // item) -- selected once, so the per-half tables stay in registers
            // instead of becoming a runtime-indexed local array.
            const int ih = (tid >> 6) & 1;
            const int32_t* tbase_i = ih ? tbase_h[1] : tbase_h[0];
            const int t64_i = ih ? t64_h[1] : t64_h[0];
            // ... and where its stream history comes from (STAGE_PREV).
            const int g_i = ih ? g_h[1] : g_h[0];
            const int32_t* init_i = ih ? init_h[1] : init_h[0];
            const int hasinit_i = ih ? hasinit_h[1] : hasinit_h[0];
            auto load_a = [&](int kc, uint4& a) {
                if (arow >= 0) {
                    if constexpr (FP8) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(p.x) + arow * p.K + kc * BK + (tid & 1) * 16;
                        a = *reinterpret_cast<const uint4*>(src);
                    } else {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(p.x) + arow * p.K + kc * BK + (tid & 3) * 8;
                        a = *reinterpret_cast<const uint4*>(src);
                    }
                }
            };
            auto prefetch_a = [&](int kc) {
                if (arow >= 0) {
                    if constexpr (FP8)
                        prefetch_l1(reinterpret_cast<const uint8_t*>(p.x) + arow * p.K + kc * BK + (tid & 1) * 16);
                    else
                        prefetch_l1(reinterpret_cast<const uint16_t*>(p.x) + arow * p.K + kc * BK + (tid & 3) * 8);
                }
            };
            auto store_a = [&](int stage, const uint4& a) {
                uint8_t* A = As + stage * A_STAGE;
                if constexpr (FAMILY_MMA8) {
                    // E4M3 bytes as they are, in the MMA's k order (see E4M3
                    // MMA LAYOUT): word q of the 16-byte half holds physical k
                    // (2q, 2q + 1, 2q + 8, 2q + 9).
                    if (tid >= 2 * BMT) return;
                    const int row = tid >> 1;
                    const int c16 = tid & 1;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (arow >= 0) {
                        v.x = __byte_perm(a.x, a.z, 0x5410); v.y = __byte_perm(a.x, a.z, 0x7632);
                        v.z = __byte_perm(a.y, a.w, 0x5410); v.w = __byte_perm(a.y, a.w, 0x7632);
                    }
                    *reinterpret_cast<uint4*>(A + row * BK + ((c16 ^ ((row >> 2) & 1)) << 4)) = v;
                } else if constexpr (FP8) {
                    if (tid >= 2 * BMT) return;
                    const int row = tid >> 1;
                    const int c16 = tid & 1;
                    uint4 lo, hi;
                    if (arow >= 0) {
                        lo.x = e4m3x2_to_f16x2((uint16_t)(a.x & 0xFFFF)); lo.y = e4m3x2_to_f16x2((uint16_t)(a.x >> 16));
                        lo.z = e4m3x2_to_f16x2((uint16_t)(a.y & 0xFFFF)); lo.w = e4m3x2_to_f16x2((uint16_t)(a.y >> 16));
                        hi.x = e4m3x2_to_f16x2((uint16_t)(a.z & 0xFFFF)); hi.y = e4m3x2_to_f16x2((uint16_t)(a.z >> 16));
                        hi.z = e4m3x2_to_f16x2((uint16_t)(a.w & 0xFFFF)); hi.w = e4m3x2_to_f16x2((uint16_t)(a.w >> 16));
                    } else {
                        lo = make_uint4(0, 0, 0, 0); hi = lo;
                    }
                    *reinterpret_cast<uint4*>(A + row * (BK * 2) + (aswz(2 * c16, row) << 4)) = lo;
                    *reinterpret_cast<uint4*>(A + row * (BK * 2) + (aswz(2 * c16 + 1, row) << 4)) = hi;
                } else {
                    const int row = tid >> 2;
                    const int c = tid & 3;
                    const uint4 v = (arow >= 0) ? a : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(A + row * (BK * 2) + (aswz(c, row) << 4)) = v;
                }
            };

            // The item's chunk loop, for the kernel's run pair: ``RL`` the low
            // (or only) rate, ``TWO`` whether a second run at ``RL + 1``
            // exists.  The slot size, the copy pattern, the window shifts and --
            // for one run -- the column map are compile-time, so a uniform
            // stack decodes with the constant shifts and addressing of the v42
            // rate-4 kernel, and both halves' decodes are one straight-line
            // block (``decode_two``).  tessera#694: the first version switched
            // on the column's rate per half per chunk, and its rate-4 launches
            // ran 1.31x (down) to 1.49x (gate/up) slower than the v44 kernel's.
            // Until the pair became a kernel template parameter, one kernel
            // held every pair's loop behind a per-item switch, and a change to
            // the two-run loop moved the one-run loop's registers: the
            // column-map ring cost the rate-4 gate/up launch 11% more
            // instructions on its table lookups with its own source unchanged
            // (docs/measurements/2026-09-29-two-run-column-map.md).
            auto run = [&]() {
                constexpr int RH = RL + 1;                  // read only when TWO
                constexpr int SW = pair_slot_words(RL, TWO);
                constexpr int W_STAGE = w_stage_ints(SW);
                // The word stages this pair's launch cycles through
                // (``word_stages``): at WORD_STAGES a chunk's words are
                // issued two chunks ahead of its decode, at WORD_STAGES_MIN
                // one.
                constexpr int WS = word_stages(MODE, SW);
                auto word_slot = [&](int kc) {
                    if constexpr (PAIRED) return ((kc / 2) & 1) * 2 + (kc & 1);
                    else return kc % WS;
                };
                static_assert(WS == WORD_STAGES || WS == WORD_STAGES_MIN, "two or three word stages");
                // Chunk kc's block descriptor for half h: the expert's, in
                // global memory (``ring`` false: the first chunks, before the
                // ring's copies land), or its copy in the descriptor ring (see
                // Layout).  The ring's address is formed here, where it is
                // used, not held in a register for the whole chunk loop.
                auto blk_of = [&](int kc, int h, bool ring) -> const int32_t* {
                    if (ring)
                        return reinterpret_cast<const int32_t*>(smem + L::OFF_DRING)
                               + (kc % DRING_STAGES) * L::DRING_STAGE + ((MODE == 2) ? 0 : h) * BDESC_INTS;
                    return ((MODE != 2 && h) ? bdesc_h[1] : bdesc_h[0]) + (long)kc * BDESC_INTS;
                };
                // Chunk kc's descriptors into the ring: 16 bytes per thread,
                // from producer threads that issue no words.  A two-run unit
                // only (a one-run unit's map is computed).
                auto issue_desc = [&](int kc) {
                    if constexpr (TWO) {
                        const int t = tid - 128;
                        if (t >= 0 && t < 3 * L::PROJ) {
                            const int h = t >= 3, part = t - 3 * h;
                            const int32_t* src = (h ? bdesc_h[1] : bdesc_h[0]) + (long)kc * BDESC_INTS + 4 * part;
                            cp_async16(reinterpret_cast<int32_t*>(smem + L::OFF_DRING)
                                           + (kc % DRING_STAGES) * L::DRING_STAGE + h * BDESC_INTS + 4 * part, src);
                        }
                    }
                };
                // Chunk kc's 16 raw activation bytes of this thread's A row
                // into its own slot of the activation ring (A_RING; see
                // MMA8_A_RING), in the commit group of chunk kc's words.  The
                // slot is the words' stage, so it is free once this thread's
                // ``store_a`` of chunk kc - WS has read it.
                static_assert(!A_RING || WS == WORD_STAGES, "the activation ring rides three word stages");
                auto issue_a = [&](int kc) {
                    if constexpr (A_RING) {
                        if (arow >= 0)
                            cp_async16(Ar + (kc % WS) * A_STAGE + tid * 16,
                                       reinterpret_cast<const uint8_t*>(p.x) + arow * p.K + kc * BK + (tid & 1) * 16);
                    }
                };
                // The words of chunk kc for half ih, lane group mm (``copy_half``).
                // SW never exceeds the launch's slot (the trap check above), so
                // the stages fit the shared memory the host sized.
                auto issue_words = [&](int kc, bool ring) {
                    if (tid < 128) {
                        const int mm = (tid >> 1) & 31;
                        const int q = tid & 1;
                        const ColMap c = col_map<RL, TWO>(blk_of(kc, ih, ring), n_lo, w_hi, kc, mm);
                        // Legacy: a column's chunk starts at cw0 and its t64-th
                        // piece is 2*rate words in.  Piece-major: the piece
                        // planes are tile_words / PIECES_PER_TILE long, and the
                        // column's own words sit cw0 / PIECES_PER_TILE in.
                        const int32_t* src = PM
                            ? tbase_i + t64_i * (p.tile_words / PIECES_PER_TILE)
                                  + c.cw0 / PIECES_PER_TILE
                            : tbase_i + c.cw0 + 2 * c.rate * t64_i;
                        int32_t* dst = Ws + word_slot(kc) * W_STAGE + (ih * BK + mm) * SW;
                        if constexpr (TWO) {
                            if (c.lo) copy_half<RL>(dst, src, t64_i, q);
                            else copy_half<RH>(dst, src, t64_i, q);
                        } else {
                            copy_half<RL>(dst, src, t64_i, q);
                        }
                        // The staged stream history: the 32 bits before the
                        // half, in the same commit group as its words (see
                        // STAGE_PREV and ``load_prev``, whose cases these are).
                        if constexpr (STAGE_PREV) {
                            if (q == 1) {
                                int32_t* pd = Ps + word_slot(kc) * PREV_STAGE_INTS + ih * BK + mm;
                                if constexpr (PM) {
                                    // The word before the half in the piece
                                    // plane: the same column's previous piece's
                                    // last word; at t64 == 0 the previous tile's
                                    // piece 7, one plane stride below the first
                                    // piece (7*ps - tile_words == -ps).
                                    const int ps = p.tile_words / PIECES_PER_TILE;
                                    const int colbase = c.cw0 / PIECES_PER_TILE;
                                    if (t64_i > 0)
                                        cp_async4(pd, tbase_i + (t64_i - 1) * ps + colbase
                                                          + 2 * c.rate - 1);
                                    else if (g_i > 0)
                                        cp_async4(pd, tbase_i + colbase + 2 * c.rate - 1 - ps);
                                    else if (hasinit_i) cp_async4(pd, init_i + c.p);
                                    else *pd = 0;
                                } else {
                                    const int wr0 = 2 * c.rate * t64_i;
                                    const int32_t* wcol = tbase_i + c.cw0;
                                    if (wr0 > 0) cp_async4(pd, wcol + wr0 - 1);
                                    else if (g_i > 0) cp_async4(pd, wcol + 16 * c.rate - 1 - p.tile_words);
                                    else if (hasinit_i) cp_async4(pd, init_i + c.p);
                                    else *pd = 0;
                                }
                            }
                        }
                    }
                };
                // The 32 stream bits before the half's first word, for every row
                // group whose window starts inside that word (8 * j * rate < 32:
                // j = 0 at any rate, j <= 3 at rate 1, j = 1 at rates 2 and 3) --
                // a field's 14-bit window reaches up to 13 bits before it, and at
                // rate 1 the second group's does reach past the word (tessera#694:
                // loading it for j = 0 alone left rows 8..12 of every half after
                // the first reading a zero history at rate 1).  The chunk's column
                // map comes back too: the chunk's decode, one iteration later,
                // reads it instead of mapping the column again.  A two-run
                // chunk maps from the descriptor ring (``ring``; see its
                // schedule below).
                // With STAGE_PREV the word comes from its stage instead
                // (``issue_words``; read in the chunk body) and this maps the
                // columns only.
                auto load_prev = [&](int kc, int32_t (&pv)[2], ColMap (&cm)[2], bool ring) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        // MODE 2 reads one projection: both halves map alike.
                        cm[h] = (MODE == 2 && h == 1) ? cm[0] : col_map<RL, TWO>(blk_of(kc, h, ring), n_lo, w_hi, kc, m);
                        const ColMap& c = cm[h];
                        if (STAGE_PREV || 8 * j * c.rate >= 32) continue;
                        int32_t v;
                        if constexpr (PM) {
                            const int ps = p.tile_words / PIECES_PER_TILE;
                            const int colbase = c.cw0 / PIECES_PER_TILE;
                            const int t64 = t64_h[h];
                            if (t64 > 0) v = tbase_h[h][(t64 - 1) * ps + colbase + 2 * c.rate - 1];
                            else if (g_h[h] > 0) v = tbase_h[h][colbase + 2 * c.rate - 1 - ps];
                            else v = hasinit_h[h] ? init_h[h][c.p] : 0;
                        } else {
                            const int wr0 = 2 * c.rate * t64_h[h];
                            const int32_t* wcol = tbase_h[h] + c.cw0;
                            if (wr0 > 0) v = wcol[wr0 - 1];
                            else if (g_h[h] > 0) v = wcol[16 * c.rate - 1 - p.tile_words];
                            else v = hasinit_h[h] ? init_h[h][c.p] : 0;
                        }
                        pv[h] = v;
                    }
                };

                if constexpr (PAIRED) {
                    // One-run schedule: both K32 chunks' words and history in
                    // ONE commit group with the tables; the quantum loop's
                    // single wait retires it before the first decode.
                    issue_words(0, false);
                    issue_words(1, false);
                    cp_async_commit();  // tables + both K32 words/history, ONE group
                } else {
                    // The descriptor ring's schedule.  Chunks kc0 and kc0 + 1's
                    // descriptors are stored directly (read from global memory now;
                    // a producer barrier makes them visible), chunk kc0 + 2's copy
                    // joins group 0 (the tables and chunk kc0's words), chunk
                    // kc0 + 3's group 1 (chunk kc0 + 1's words), and the group
                    // iteration kc commits carries chunk kc + 2's words and chunk
                    // kc + 4's descriptors.  So chunk kc + 1's descriptors are
                    // visible to every producer from iteration kc's top (the
                    // map for ``load_prev(kc + 1)``) and chunk kc + 2's past that
                    // iteration's wait and barrier (``issue_words(kc + 2)``).  The
                    // copy of chunk kc + 4 overwrites chunk kc's slot only past
                    // iteration kc's barrier, which every reader of chunk kc's
                    // descriptors (``issue_words`` at iteration kc - 2,
                    // ``load_prev`` at kc - 1) passed after reading them.  The first
                    // two chunks' words map from the global descriptors.
                    //
                    // At WORD_STAGES_MIN group 1 carries no words, and the group
                    // iteration kc commits carries chunk kc + 1's words (and chunk
                    // kc + 4's descriptors); the iteration waits for every group,
                    // so the same visibility holds a fortiori: chunk kc + 1's
                    // descriptors, which ``issue_words(kc + 1)`` maps from, joined
                    // a group committed no later than iteration kc - 3 (group 0
                    // for kc0 + 2, group 1 for kc0 + 3; kc0 + 1's are stored
                    // directly), and the overwrite of chunk kc's slot still
                    // follows its last reader (``issue_words`` at iteration
                    // kc - 1, ``load_prev`` at kc - 1) across iteration kc's
                    // barrier.
                    if constexpr (TWO) {
                        const int t = tid - 128;
                        if (t >= 0 && t < 3 * L::PROJ) {
                            const int h = t >= 3, part = t - 3 * h;
                            const int32_t* src = (h ? bdesc_h[1] : bdesc_h[0]) + (long)kc0 * BDESC_INTS + 4 * part;
                            int32_t* dst = reinterpret_cast<int32_t*>(smem + L::OFF_DRING) + h * BDESC_INTS + 4 * part;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                if (c < nkc)
                                    *reinterpret_cast<int4*>(dst + ((kc0 + c) % DRING_STAGES) * L::DRING_STAGE) =
                                        *reinterpret_cast<const int4*>(src + c * BDESC_INTS);
                        }
                    }
                    issue_words(kc0, false);
                    issue_a(kc0);
                    if (nkc > 2) issue_desc(kc0 + 2);
                    cp_async_commit();                     // group 0
                    if constexpr (WS == WORD_STAGES) {
                        if (nkc > 1) { issue_words(kc0 + 1, false); issue_a(kc0 + 1); }
                    }
                    if (nkc > 3) issue_desc(kc0 + 3);
                    cp_async_commit();                     // group 1
                    if constexpr (TWO) bar_sync(BAR_PROD, PRODUCER_THREADS);   // chunks kc0, kc0 + 1's descriptors
                }
                int32_t prev_cur[2] = {0, 0}, prev_nxt[2] = {0, 0};
                ColMap cm_cur[2], cm_nxt[2];
                uint4 a_cur = make_uint4(0, 0, 0, 0), a_nxt = make_uint4(0, 0, 0, 0);
                load_prev(kc0, prev_cur, cm_cur, TWO);
                if constexpr (!A_RING) load_a(kc0, a_cur);
                if constexpr (PREFETCH_A) {
                    #pragma unroll
                    for (int d = 2; d < PREFETCH_DISTANCE; ++d)
                        if (d < nkc) prefetch_a(kc0 + d);
                }
                // Settle the first chunk's loads here, before the chunk loop.
                // They land in the registers the loop carries (``prev_cur``,
                // ``a_cur``), so without a use here ptxas guards those
                // registers with the loads' scoreboard on EVERY iteration, and
                // the next chunk's loads (``load_prev``/``load_a`` at the top
                // of the loop) share that scoreboard: the chunk's store and
                // decode then waited for the NEXT chunk's global loads, one
                // global latency per chunk.  XOR with a zero the compiler
                // cannot fold (``K`` is positive) consumes them here, and the
                // loop's only wait on those loads is at its end, where the next
                // chunk's values move into place, behind the chunk's own work.
                // Verified on the image's ptxas (CUDA 13.0.88); re-check the chunk
                // loop's scoreboard waits on a toolchain change.
                {
                    const int32_t zero = p.K >> 31;
                    if constexpr (!STAGE_PREV) { prev_cur[0] ^= zero; prev_cur[1] ^= zero; }
                    if constexpr (!A_RING) {
                        a_cur.x ^= (uint32_t)zero; a_cur.y ^= (uint32_t)zero;
                        a_cur.z ^= (uint32_t)zero; a_cur.w ^= (uint32_t)zero;
                    }
                }
                // Ordinary K32 decode/store, shared verbatim by both schedules.
                auto publish_micro = [&](int kc, int stage) {
                    store_a(stage, a_cur);
                    const int32_t* W = Ws + word_slot(kc) * W_STAGE;
                    uint8_t* B = Bs + stage * B_STAGE_BYTES;
                    const int32_t* Wc[2];
                    int chunk[2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int odd_off = ((cm_cur[h].rate & 1) & (t64_h[h] & 1)) << 1;   // see copy_half
                        Wc[h] = W + (h * BK + m) * SW + odd_off;
                        chunk[h] = (MODE == 2) ? (8 * h + j) : (4 * (j >> 1) + 2 * h + (j & 1));
                    }
                    // The chunk's stream history: from its stage (STAGE_PREV;
                    // zero for the row groups ``load_prev`` skips, as the
                    // carried registers held), or carried from ``load_prev``.
                    int32_t pv[2];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if constexpr (STAGE_PREV)
                            pv[h] = (8 * j * cm_cur[h].rate < 32) ? Ps[word_slot(kc) * PREV_STAGE_INTS + h * BK + m] : 0;
                        else
                            pv[h] = prev_cur[h];
                    }
                    const TabT* T0 = tab;
                    const TabT* T1 = tab + ((MODE == 2 || p.gate_up_shared) ? 0 : T1_OFF);
                    uint32_t packed[2][4];
                    if constexpr (!TWO) {
                        decode_two<FP8, RL, RL>(Wc, pv, j, T0, T1, packed);
                    } else if constexpr (MODE == 2) {
                        // one column in both halves: one rate
                        if (cm_cur[0].lo) decode_two<FP8, RL, RL>(Wc, pv, j, T0, T1, packed);
                        else decode_two<FP8, RH, RH>(Wc, pv, j, T0, T1, packed);
                    } else {
                        // gate and up share the pair, not the column order
                        const bool lo0 = cm_cur[0].lo, lo1 = cm_cur[1].lo;
                        if (lo0 && lo1) decode_two<FP8, RL, RL>(Wc, pv, j, T0, T1, packed);
                        else if (!lo0 && !lo1) decode_two<FP8, RH, RH>(Wc, pv, j, T0, T1, packed);
                        else if (lo0) decode_two<FP8, RL, RH>(Wc, pv, j, T0, T1, packed);
                        else decode_two<FP8, RH, RL>(Wc, pv, j, T0, T1, packed);
                    }
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int cib = cm_cur[h].cib;
                        if constexpr (FAMILY_MMA8)
                            *reinterpret_cast<uint2*>(B + cib * BN + b8off(chunk[h], cib)) =
                                make_uint2(packed[h][0], packed[h][1]);
                        else
                            *reinterpret_cast<uint4*>(B + cib * (BN * 2) + (bswz(chunk[h], cib) << 4)) =
                                make_uint4(packed[h][0], packed[h][1], packed[h][2], packed[h][3]);
                    }
                };
                auto advance_micro = [&]() {
                    if constexpr (!STAGE_PREV) { prev_cur[0] = prev_nxt[0]; prev_cur[1] = prev_nxt[1]; }
                    // False-positive #549-D (tessera#2451): value-initializing cm_nxt
                    // moves hot-loop SASS/registers across every routed_fused_kernel.
                    // Path proof that cm_nxt[0..1] are fully initialized before every
                    // advance_micro() call across all instantiations:
                    //  - load_prev unconditionally writes every field of cm[0] and cm[1]
                    //    (MODE==2 copies cm[0] to cm[1]) before its STAGE_PREV/rate skip.
                    //  - PAIRED: every iteration q>=0 unconditionally runs
                    //    load_prev(kc + 1, ..., cm_nxt, false) before both calls
                    //    (paired_k32_scope also enforces nkc = K/BK >= 6, even).
                    //  - !PAIRED: empty launches (total_items == 0) return before run();
                    //    host entries enforce K >= 4*BK (nk >= 4) and 1 <= k_split <= nk/2,
                    //    so every item has nkc = floor(((ks+1)*nk)/k_split) - floor((ks*nk)/k_split) >= 2
                    //    (routed/unsplit: nkc = nk >= 4; split dense, T2, GROUPED: nkc >= 2).
                    //    Hence ic = 0 always enters `if (ic + 1 < nkc)` and runs load_prev
                    //    across all three A_RING/TWO branches before advance_micro(); on the
                    //    final ic = nkc - 1 >= 1, cm_nxt still holds iteration ic - 1's valid
                    //    value and cm_cur is dead after loop exit.
#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__)
#pragma nv_diagnostic push
#pragma nv_diag_suppress 549
#endif
                    cm_cur[0] = cm_nxt[0]; cm_cur[1] = cm_nxt[1];
#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__)
#pragma nv_diagnostic pop
#endif
                    if constexpr (!A_RING) a_cur = a_nxt;
                };
                if constexpr (PAIRED) {
                    const int np = nkc / 2;
                    for (int q = 0; q < np; ++q, ++gc) {
                        const int kc = 2 * q;
                        // Preserve exactly one current/next register pipeline.
                        load_prev(kc + 1, prev_nxt, cm_nxt, false);
                        load_a(kc + 1, a_nxt);
                        if constexpr (PREFETCH_A) {
                            if (kc + A_PREFETCH < nkc) prefetch_a(kc + A_PREFETCH);
                        }
                        cp_async_wait<0>();
                        bar_sync(BAR_PROD, PRODUCER_THREADS);
                        // Pair q-1's producer reads retired at the barrier;
                        // pair q+1 reuses its word slot, never current pair q's.
                        if (q + 1 < np) {
                            issue_words(kc + 2, false);
                            issue_words(kc + 3, false);
                        }
                        cp_async_commit();  // ONE next pair, or a uniform empty group
                        const int stage = gc & 1;
                        if (gc >= 2) bar_sync(BAR_EMPTY0 + stage, THREADS);
                        publish_micro(kc, 2 * stage);
                        advance_micro();
                        if (kc + 2 < nkc) {
                            load_prev(kc + 2, prev_nxt, cm_nxt, false);
                            load_a(kc + 2, a_nxt);
                        }
                        if constexpr (PREFETCH_A) {
                            if (kc + 1 + A_PREFETCH < nkc) prefetch_a(kc + 1 + A_PREFETCH);
                        }
                        publish_micro(kc + 1, 2 * stage + 1);
                        advance_micro();
                        bar_arrive(BAR_FULL0 + stage, THREADS);
                    }
                    // Retire the final empty commit before the next item queues
                    // its LUT and words. Its BAR_PROD precedes all reuse.
                    cp_async_wait<0>();
                } else {
                    for (int ic = 0; ic < nkc; ++ic, ++gc) {
                        const int kc = kc0 + ic;
                        // The two orders are the measured ones: a one-run loop that
                        // issues the activation chunk first waits longer at M = 1.
                        if constexpr (A_RING) {
                            if (ic + 1 < nkc) load_prev(kc + 1, prev_nxt, cm_nxt, TWO);
                        } else if constexpr (TWO) {
                            if (ic + 1 < nkc) { load_a(kc + 1, a_nxt); load_prev(kc + 1, prev_nxt, cm_nxt, true); }
                        } else {
                            if (ic + 1 < nkc) { load_prev(kc + 1, prev_nxt, cm_nxt, false); load_a(kc + 1, a_nxt); }
                        }
                        if constexpr (PREFETCH_A) {
                            if (ic + PREFETCH_DISTANCE < nkc) prefetch_a(kc + PREFETCH_DISTANCE);
                        }
                        // Chunk kc's words (and the tables) have landed ...
                        if constexpr (WS == WORD_STAGES) cp_async_wait<1>();
                        else cp_async_wait<0>();
                        // A_RING: chunk kc's activation bytes landed with its words,
                        // and this thread copied them, so they are visible to it
                        // now; read here, the load's latency hides behind the barrier.
                        if constexpr (A_RING) {
                            if (arow >= 0) a_cur = *reinterpret_cast<const uint4*>(Ar + (kc % WS) * A_STAGE + tid * 16);
                        }
                        bar_sync(BAR_PROD, PRODUCER_THREADS);   // ... for every producer; chunk kc-1's stage is free
                        if constexpr (WS == WORD_STAGES) {
                            if (ic + 2 < nkc) { issue_words(kc + 2, TWO); issue_a(kc + 2); }
                        } else {
                            if (ic + 1 < nkc) issue_words(kc + 1, TWO);
                        }
                        if (ic + 4 < nkc) issue_desc(kc + 4);
                        cp_async_commit();
                        const int stage = gc & 1;
                        if (gc >= 2) bar_sync(BAR_EMPTY0 + stage, THREADS);
                        publish_micro(kc, stage);
                        bar_arrive(BAR_FULL0 + stage, THREADS);
                        advance_micro();
                    }
                }
            };
            // Every item of a launch carries the kernel's pair (one run table
            // per stack, gate and up alike; checked above).
            run();
            ++item_idx;
        }
    } else {
        // ------------------------------------------------------------ consumers
        const int cw = (tid - PRODUCER_THREADS) >> 5;
        const int mw = cw >> 2;      // WROWS rows
        const int nw = cw & 3;       // 32 B columns
        for (;;) {
            const int slot = item_idx & 1;
            int stage = gc & 1;
            bar_sync(BAR_FULL0 + stage, THREADS);
            const int e = desc[slot * 8 + 0];
            if (e < 0) return;
            const int nb = desc[slot * 8 + 1];
            const int pos0 = desc[slot * 8 + 3];
            const int mb = desc[slot * 8 + 4];
            const int nkc = desc[slot * 8 + 6];
            const int ks = desc[slot * 8 + 7];
            // MULTI: the item's role's rows and first output column; one role
            // at column 0 otherwise.
            int n_role = p.N, col0 = 0;
            if constexpr (MULTI) {
                n_role = role_pick(p.roles.rows, e);
                col0 = role_pick(p.roles.col, e);
            }
            // This warp's 16-row MMA blocks (16 routes for T1, 8 paired routes
            // for T2) that hold a live route.  On every superblock a block
            // wholly past ``mb`` is padding: its rows are never written (the
            // epilogue's ``r >= mb``), so its fragment loads and MMAs are
            // skipped, and a warp with no live block loads no B fragment.
            // ``mb`` is warp-uniform around ``mma.sync``; every live row sees
            // identical MMAs.  The barriers stay outside the skip.
            const int live = min(MI, max(0, (mb - (WROWS / (T2 ? 2 : 1)) * mw + (T2 ? 7 : 15)) >> (T2 ? 3 : 4)));
            float acc[MI][4][4];
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200 || !TESSERA_ROUTED_FUSED_MX_MMA
            float block_acc[MI][4][4] = {};
#endif
            const int kc0 = MX_SCALE && SPLIT ? desc[slot * 8 + 5] : 0;
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mi][nt][i] = 0.f;
            for (int ic = 0; ic < nkc / L::MICROS; ++ic, ++gc) {
                stage = gc & 1;
                if (ic > 0) bar_sync(BAR_FULL0 + stage, THREADS);
                if (live > 0) {
                    #pragma unroll
                    for (int u = 0; u < L::MICROS; ++u) {
                        const int micro = stage * L::MICROS + u;
                        const uint8_t* A = As + micro * A_STAGE;
                        const uint8_t* B = Bs + micro * B_STAGE_BYTES;
                        if constexpr (FAMILY_MMA8) {
                            // One k32 step (see E4M3 MMA LAYOUT).  acc[mi][2G + parity]:
                            // column group G's even-n (0) and odd-n (1) MMA.
                            uint32_t a[MI][4];
                            #pragma unroll
                            for (int mi = 0; mi < MI; ++mi) {
                                if (mi >= live) break;
                                const int row = WROWS * mw + 16 * mi + 8 * ((lane >> 3) & 1) + (lane & 7);
                                ldmatrix_x4(a[mi], A + row * BK + (((lane >> 4) ^ ((row >> 2) & 1)) << 4));
                            }
                            auto load_b = [&](int G, uint32_t (&be)[2], uint32_t (&bo)[2]) {
                                uint32_t X[4];
                                // lane l addresses row l of matrix l >> 3: k = lane
                                ldmatrix_x4_trans(X, B + lane * BN + ((((2 * nw + G) ^ b8swz(lane)) & 7) << 4));
                                be[0] = __byte_perm(X[0], X[1], 0x6420);
                                be[1] = __byte_perm(X[2], X[3], 0x6420);
                                bo[0] = __byte_perm(X[0], X[1], 0x7531);
                                bo[1] = __byte_perm(X[2], X[3], 0x7531);
                            };
                            if constexpr (MX_SCALE) {
                                const int kc = kc0 + ic * L::MICROS + u;
                                const int shift = p.mx_scale_shift, blk = kc >> shift;
                                #pragma unroll
                                for (int G = 0; G < 2; ++G) {
                                    uint32_t be[2], bo[2];
                                    load_b(G, be, bo);
                                    // G selects gate/up in a shared 16-row slice, or adjacent down slices.
                                    const int base = MODE == 2 ? nb * BN + 32 * nw + 16 * G : nb * HALF + 16 * nw;
                                    const uint8_t* plane;
                                    if constexpr (MULTI) plane = role_pick(p.role_mx_scale, e);
                                    else plane = MODE != 2 && G ? p.mx_scale1 + long(e) * p.mx_stride1
                                                               : p.mx_scale0 + long(e) * p.mx_stride0;
                                    auto scale = [&](int off) -> uint8_t {
                                        const int row = base + off;
                                        return row < n_role ? plane[long(row) * (nk >> shift) + blk] : 0x7f;
                                    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && TESSERA_ROUTED_FUSED_MX_MMA
                                    const int col = 2 * (lane >> 2);
                                    const uint32_t se = scale(col), so = scale(col + 1);
                                    #pragma unroll
                                    for (int mi = 0; mi < MI; ++mi) {
                                        if (mi >= live) break;
                                        mma16832_e4m3_mx(acc[mi][2 * G], a[mi], be, se);
                                        mma16832_e4m3_mx(acc[mi][2 * G + 1], a[mi], bo, so);
                                    }
#else
                                    #pragma unroll
                                    for (int mi = 0; mi < MI; ++mi) {
                                        if (mi >= live) break;
                                        mma16832_e4m3(block_acc[mi][2 * G], a[mi], be);
                                        mma16832_e4m3(block_acc[mi][2 * G + 1], a[mi], bo);
                                    }
                                    if (((kc + 1) & ((1 << shift) - 1)) == 0 || kc + 1 == kc0 + nkc) {
                                        #pragma unroll
                                        for (int c = 0; c < 4; ++c) {
                                            const float s = ue8m0_to_f32(scale(4 * (lane & 3) + c));
                                            const int nt = 2 * G + (c & 1);
                                            #pragma unroll
                                            for (int mi = 0; mi < MI; ++mi) {
                                                #pragma unroll
                                                for (int hr = 0; hr < 2; ++hr) {
                                                    const int j = 2 * hr + (c >> 1);
                                                    float& v = block_acc[mi][nt][j];
                                                    acc[mi][nt][j] = __fadd_rn(acc[mi][nt][j], __fmul_rn(v, s));
                                                    v = 0.f;
                                                }
                                            }
                                        }
                                    }
#endif
                                }
                            } else if constexpr (MMA8_GATE_UP_B_PREFETCH && MODE == 0 && !DENSE && !TWO && RL == 4) {
                                uint32_t be[2][2], bo[2][2];
                                #pragma unroll
                                for (int G = 0; G < 2; ++G) load_b(G, be[G], bo[G]);
                                #pragma unroll
                                for (int G = 0; G < 2; ++G) {
                                    #pragma unroll
                                    for (int mi = 0; mi < MI; ++mi) {
                                        if (mi >= live) break;
                                        mma16832_e4m3(acc[mi][2 * G], a[mi], be[G]);
                                        mma16832_e4m3(acc[mi][2 * G + 1], a[mi], bo[G]);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int G = 0; G < 2; ++G) {
                                    uint32_t be[2], bo[2];
                                    load_b(G, be, bo);
                                    #pragma unroll
                                    for (int mi = 0; mi < MI; ++mi) {
                                        if (mi >= live) break;
                                        mma16832_e4m3(acc[mi][2 * G], a[mi], be);
                                        mma16832_e4m3(acc[mi][2 * G + 1], a[mi], bo);
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int s = 0; s < BK / 16; ++s) {
                                uint32_t a[MI][4];
                                const int q = lane >> 3;
                                #pragma unroll
                                for (int mi = 0; mi < MI; ++mi) {
                                    if (mi >= live) break;
                                    const int row = WROWS * mw + 16 * mi + 8 * (q & 1) + (lane & 7);
                                    const int kch = 2 * s + (q >> 1);
                                    ldmatrix_x4(a[mi], A + row * (BK * 2) + (aswz(kch, row) << 4));
                                }
                                uint32_t b[4][2];
                                #pragma unroll
                                for (int pair = 0; pair < 2; ++pair) {
                                    const int rk = 16 * s + 8 * (q & 1) + (lane & 7);
                                    const int ch = 4 * nw + 2 * pair + (q >> 1);
                                    uint32_t r[4];
                                    ldmatrix_x4_trans(r, B + rk * (BN * 2) + (bswz(ch, rk) << 4));
                                    b[2 * pair][0] = r[0]; b[2 * pair][1] = r[1];
                                    b[2 * pair + 1][0] = r[2]; b[2 * pair + 1][1] = r[3];
                                }
                                #pragma unroll
                                for (int mi = 0; mi < MI; ++mi) {
                                    if (mi >= live) break;
                                    #pragma unroll
                                    for (int nt = 0; nt < 4; ++nt) mma16816<FP8>(acc[mi][nt], a[mi], b[nt]);
                                }
                            }
                        }
                    }  // original per-accumulator K32 order: u0, then u1
                }
                bar_arrive(BAR_EMPTY0 + stage, THREADS);
            }
            // ------------------------------------------------------ epilogue
            // A thread's columns in one row come in NSEG segments of SEGW
            // consecutive B columns: four pairs at 32 nw + 8 s + 2 q on the
            // f16 instruction, two quads at 32 nw + 16 s + 4 q on the E4M3
            // one (see E4M3 MMA LAYOUT).  ``accv(mi, s, c, hr)`` is element c
            // of segment s in row half hr.  Gate/up: the first NSEG / 2
            // segments are gate columns, the rest the up columns 16 on.
            constexpr int NSEG = FAMILY_MMA8 ? 2 : 4;
            constexpr int SEGW = FAMILY_MMA8 ? 4 : 2;
            static_assert(!DENSE || DENSE_ROW_QUANTUM % SEGW == 0,
                          "a dense store segment lies wholly inside the role or wholly past it");
            constexpr int SEGSTRIDE = FAMILY_MMA8 ? 16 : 8;
            const int q4 = lane & 3;
            auto accv = [&](int mi, int sg, int c, int hr) -> float {
                if constexpr (FAMILY_MMA8) return acc[mi][2 * sg + (c & 1)][2 * hr + (c >> 1)];
                else return acc[mi][sg][2 * hr + c];
            };
            // SEGW bf16 at a SEGW-aligned column, as SEGW / 2 four-byte
            // stores: both instructions need only the even row stride and
            // 4-byte base the host checks, so the two E4M3 libraries serve
            // the same output views.
            auto store_seg = [&](uint16_t* dst, const uint32_t (&w)[SEGW / 2]) {
                #pragma unroll
                for (int i = 0; i < SEGW / 2; ++i) reinterpret_cast<uint32_t*>(dst)[i] = w[i];
            };
            const int n0 = (MODE == 2) ? nb * BN : nb * HALF;
            uint16_t* out = reinterpret_cast<uint16_t*>(p.out);
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                #pragma unroll
                for (int hr = 0; hr < (T2 ? 1 : 2); ++hr) {
                    const int r = (WROWS * mw + 16 * mi) / (T2 ? 2 : 1) + 8 * hr + (lane >> 2);
                    if (r >= mb) continue;
                    const int pos = pos0 + r;
                    const int flat = DENSE ? pos : p.flat_sorted[pos];
                    float a_s = 1.f, rw = 1.f;
                    if constexpr (FP8 && !SPLIT) {
                        const long arow = DENSE ? (long)pos
                            : ((p.a_row_mode == 1) ? pos : (p.a_row_mode == 0 ? flat / p.top_k : flat));
                        a_s = p.a_scale[arow];
                    }
                    if (MODE == 2 && !DENSE && p.mul_weight) rw = p.rw_sorted[pos];
                    if constexpr (T2 && !DENSE) {
                        const long ar = p.a_row_mode == 1 ? pos : p.a_row_mode == 0 ? flat / p.top_k : flat;
                        const float low = p.a_scale[p.rows_x + ar];
                        #pragma unroll
                        for (int sg = 0; sg < (MODE == 0 ? 1 : 2); ++sg) {
                            uint32_t w[2] = {};
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                float y = scaled_fp8(accv(mi, sg, c, 0), a_s, 1.f, accv(mi, sg, c, 1), low, rw);
                                uint16_t bits;
                                if constexpr (MODE == 0)
                                    bits = swiglu_bits(y, scaled_fp8(accv(mi, 1, c, 0), a_s, 1.f,
                                                                    accv(mi, 1, c, 1), low), p.limit);
                                else bits = bf16_bits_rn(y);
                                w[c >> 1] |= uint32_t(bits) << (16 * (c & 1));
                            }
                            const long col = n0 + 4 * q4 + (MODE == 2 ? 32 * nw + 16 * sg : 16 * nw + long(sg) * p.inter);
                            store_seg(out + long(MODE == 0 ? pos : flat) * p.out_stride + col, w);
                        }
                    } else if constexpr (T2) {
                        #pragma unroll
                        for (int sg = 0; sg < NSEG; ++sg) {
                            const int cb = 32 * nw + SEGSTRIDE * sg + SEGW * q4;
                            if (n0 + cb >= n_role) continue;
                            const int col = col0 + n0 + cb;
                            uint32_t w[SEGW / 2] = {};
                            #pragma unroll
                            for (int c = 0; c < SEGW; ++c) {
                                const float2 dot = make_float2(accv(mi, sg, c, 0), accv(mi, sg, c, 1));
                                if constexpr (SPLIT) {
                                    reinterpret_cast<float2*>(p.partial)[((long)ks * p.rows_x + pos) * p.N + col + c] = dot;
                                } else {
                                    const auto bits = dense_t2_bits(dot, a_s, p.a_scale[(long)p.rows_x + pos],
                                                                    MX_SCALE ? 1.f : wsc[slot * BN + cb + c], p.executed, col + c == 0);
                                    w[c >> 1] |= uint32_t(bits) << (16 * (c & 1));
                                }
                            }
                            if constexpr (!SPLIT) store_seg(out + (long)pos * p.out_stride + col, w);
                        }
                    } else if constexpr (SPLIT) {
                        // The raw fp32 accumulator of this K range; the reduce
                        // kernel forms the sum in split order and applies the
                        // epilogue once.
                        float* part = p.partial + ((long)ks * p.rows_x + pos) * p.N + col0 + n0;
                        #pragma unroll
                        for (int sg = 0; sg < NSEG; ++sg) {
                            const int cb = 32 * nw + SEGSTRIDE * sg + SEGW * q4;
                            // N-tail (SPLIT is dense-only): N % SEGW == 0, so a
                            // segment is wholly inside the role or wholly past it.
                            if (n0 + cb >= n_role) continue;
                            if constexpr (SEGW == 4)
                                *reinterpret_cast<float4*>(part + cb) = make_float4(
                                    accv(mi, sg, 0, hr), accv(mi, sg, 1, hr), accv(mi, sg, 2, hr), accv(mi, sg, 3, hr));
                            else
                                *reinterpret_cast<float2*>(part + cb) = make_float2(accv(mi, sg, 0, hr), accv(mi, sg, 1, hr));
                        }
                    } else if constexpr (MODE == 0) {
                        // gate segment sg pairs with up segment sg + NSEG / 2 in the same registers
                        #pragma unroll
                        for (int sg = 0; sg < NSEG / 2; ++sg) {
                            const int cb = 32 * nw + SEGSTRIDE * sg + SEGW * q4;       // gate B column
                            uint32_t w[SEGW / 2] = {};
                            #pragma unroll
                            for (int c = 0; c < SEGW; ++c) {
                                float g = accv(mi, sg, c, hr);
                                float u = accv(mi, sg + NSEG / 2, c, hr);
                                if constexpr (FP8) {
                                    g = scaled_fp8(g, a_s, MX_SCALE ? 1.f : wsc[slot * BN + cb + c]);
                                    u = scaled_fp8(u, a_s, MX_SCALE ? 1.f : wsc[slot * BN + cb + 16 + c]);
                                } else {
                                    // the row scale on the fp32 accumulator, after the dot
                                    g = __fmul_rn(g, MX_SCALE ? 1.f : wsc[slot * BN + cb + c]);
                                    u = __fmul_rn(u, MX_SCALE ? 1.f : wsc[slot * BN + cb + 16 + c]);
                                }
                                // the bf16 GEMM output, widened for the fp32 activation
                                w[c >> 1] |= (uint32_t)swiglu_bits(g, u, p.limit) << (16 * (c & 1));
                            }
                            const long col = n0 + 16 * nw + SEGSTRIDE * sg + SEGW * q4;
                            store_seg(out + (long)pos * p.out_stride + col, w);
                        }
                    } else if constexpr (MODE == 1) {
                        #pragma unroll
                        for (int sg = 0; sg < NSEG; ++sg) {
                            const int cb = 32 * nw + SEGSTRIDE * sg + SEGW * q4;
                            const int h = sg / (NSEG / 2);
                            const int nl = 16 * nw + SEGSTRIDE * (sg % (NSEG / 2)) + SEGW * q4;
                            uint32_t w[SEGW / 2] = {};
                            #pragma unroll
                            for (int c = 0; c < SEGW; ++c) {
                                float y = accv(mi, sg, c, hr);
                                if constexpr (FP8) y = scaled_fp8(y, a_s, MX_SCALE ? 1.f : wsc[slot * BN + cb + c]);
                                else y = __fmul_rn(y, MX_SCALE ? 1.f : wsc[slot * BN + cb + c]);
                                w[c >> 1] |= (uint32_t)bf16_bits_rn(y) << (16 * (c & 1));
                            }
                            const long col = (long)h * p.inter + n0 + nl;
                            store_seg(out + (long)flat * p.out_stride + col, w);
                        }
                    } else {
                        #pragma unroll
                        for (int sg = 0; sg < NSEG; ++sg) {
                            const int cb = 32 * nw + SEGSTRIDE * sg + SEGW * q4;
                            if constexpr (DENSE) {
                                // N-tail: N % SEGW == 0, so a segment is
                                // wholly inside the role or wholly past it.
                                if (n0 + cb >= n_role) continue;
                            }
                            uint32_t w[SEGW / 2] = {};
                            #pragma unroll
                            for (int c = 0; c < SEGW; ++c) {
                                float y = accv(mi, sg, c, hr);
                                const float wscale = MX_SCALE ? 1.f : wsc[slot * BN + cb + c];
                                if constexpr (FP8) y = scaled_fp8(y, a_s, wscale, 0.f, 0.f, rw);
                                else y = __fmul_rn(__fmul_rn(y, wscale), rw);
                                w[c >> 1] |= (uint32_t)bf16_bits_rn(y) << (16 * (c & 1));
                            }
                            const long col = col0 + n0 + cb;
                            store_seg(out + (long)flat * p.out_stride + col, w);
                        }
                    }
                }
            }
            ++item_idx;
        }
    }
}

// out[t, :] = bf16( sum_{j < top_k} f32(routed[t * top_k + j, :]) ), fixed order.
__global__ void token_sum_kernel(const uint16_t* __restrict__ routed, uint16_t* __restrict__ out,
                                 long tokens, int top_k, long width) {
    const long vec = (long)blockIdx.x * blockDim.x + threadIdx.x;   // one 8-column vector
    const long vecs_per_row = width / 8;
    if (vec >= tokens * vecs_per_row) return;
    const long t = vec / vecs_per_row;
    const long c = (vec - t * vecs_per_row) * 8;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int j = 0; j < top_k; ++j) {
        const uint4 v = *reinterpret_cast<const uint4*>(routed + (t * top_k + j) * width + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += bf16_bits_to_f32(w[i] & 0xFFFFu);
            acc[2 * i + 1] += bf16_bits_to_f32(w[i] >> 16);
        }
    }
    uint4 o;
    o.x = bf16_bits_rn(acc[0]) | ((uint32_t)bf16_bits_rn(acc[1]) << 16);
    o.y = bf16_bits_rn(acc[2]) | ((uint32_t)bf16_bits_rn(acc[3]) << 16);
    o.z = bf16_bits_rn(acc[4]) | ((uint32_t)bf16_bits_rn(acc[5]) << 16);
    o.w = bf16_bits_rn(acc[6]) | ((uint32_t)bf16_bits_rn(acc[7]) << 16);
    *reinterpret_cast<uint4*>(out + t * width + c) = o;
}

// token_sum with the MoE runner's shared-expert add folded in
// (TESSERA_GLM53_FOLD_SHARED_ADD, tessera.serving.glm53_shared_fold):
// out[t, :] = bf16( f32(shared[t, :]) + f32(bf16( sum_{j < top_k} f32(routed[t * top_k + j, :]) )) ).
// The routed sum is rounded to bf16 exactly as token_sum_kernel stores it, then
// added the way ATen's bf16 ``shared + routed`` does: one fp32 add, rounded to
// nearest even by the same intrinsic.  Bitwise equal to token_sum_kernel
// followed by that add.
__global__ void token_sum_shared_kernel(const uint16_t* __restrict__ routed,
                                        const uint16_t* __restrict__ shared,
                                        uint16_t* __restrict__ out,
                                        long tokens, int top_k, long width) {
    const long vec = (long)blockIdx.x * blockDim.x + threadIdx.x;   // one 8-column vector
    const long vecs_per_row = width / 8;
    if (vec >= tokens * vecs_per_row) return;
    const long t = vec / vecs_per_row;
    const long c = (vec - t * vecs_per_row) * 8;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int j = 0; j < top_k; ++j) {
        const uint4 v = *reinterpret_cast<const uint4*>(routed + (t * top_k + j) * width + c);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] += bf16_bits_to_f32(w[i] & 0xFFFFu);
            acc[2 * i + 1] += bf16_bits_to_f32(w[i] >> 16);
        }
    }
    const uint4 sv = *reinterpret_cast<const uint4*>(shared + t * width + c);
    const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
    uint32_t ow[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = __fadd_rn(bf16_bits_to_f32(sw[i] & 0xFFFFu),
                                   bf16_bits_to_f32(bf16_bits_rn(acc[2 * i])));
        const float hi = __fadd_rn(bf16_bits_to_f32(sw[i] >> 16),
                                   bf16_bits_to_f32(bf16_bits_rn(acc[2 * i + 1])));
        ow[i] = bf16_bits_rn(lo) | ((uint32_t)bf16_bits_rn(hi) << 16);
    }
    uint4 o;
    o.x = ow[0];
    o.y = ow[1];
    o.z = ow[2];
    o.w = ow[3];
    *reinterpret_cast<uint4*>(out + t * width + c) = o;
}

// ---------------------------------------------------------------- route worklist
// One MoE layer's routing tables in one launch (tessera#2412), bit for bit
// ``routed_class_dispatch._routing_tables``: offsets, the stable expert sort of
// the routes, their fp32 weights in that order, every declared width's item
// prefix and the two zeroed claim counters.  One CTA.  Pass 1 counts each
// expert; one warp scans the offsets and one warp each width's prefix of
// ceil(count / bm).  Pass 2 takes the routes in chunks of one per thread, in
// route order: a route's place is its expert's offset, plus that expert's
// routes in earlier chunks (the cursor), in earlier warps of this chunk and in
// lower lanes of this warp (``__match_any_sync``).  That is the stable sort.
// Each thread loads its route of the next chunk before it places this one, so
// no global load waits between a chunk's two barriers (tessera#2550).
constexpr int WORKLIST_THREADS = 1024;
constexpr int WORKLIST_WARPS = WORKLIST_THREADS / 32;
constexpr int WORKLIST_WIDTHS_MAX = WORKLIST_WARPS - 1;    // warp 0 scans the offsets
constexpr unsigned WORKLIST_LANES = 0xffffffffu;
static_assert(WORKLIST_WARPS == 32, "an expert's warp counts are two 16-byte words");
// Shared memory: one byte per expert per warp (a warp holds at most 32 routes
// of one chunk), expert-major from offset 0 so an expert's row is 16-byte
// aligned, then count [E] and cursor [E + 1] ints.
__host__ __device__ constexpr int worklist_smem_bytes(int experts) {
    return WORKLIST_WARPS * experts + 4 * experts + 4 * (experts + 1);
}
// The dynamic shared memory a block takes on every target without an opt-in.
constexpr int WORKLIST_SMEM_DEFAULT = 48 * 1024;
constexpr int WORKLIST_EXPERTS_MAX = (WORKLIST_SMEM_DEFAULT - 4) / (8 + WORKLIST_WARPS);

struct WorklistWidths { int n; int bm[WORKLIST_WIDTHS_MAX]; };

// out[i] = sum of value(j < i) for i <= n, by the calling warp.
template <class F>
__device__ __forceinline__ void worklist_scan(int n, F value, int32_t* out) {
    const int lane = threadIdx.x & 31;
    const int per = (n + 31) / 32;
    const int lo = min(n, lane * per), hi = min(n, lo + per);
    int sum = 0;
    for (int i = lo; i < hi; ++i) sum += value(i);
    int incl = sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(WORKLIST_LANES, incl, d);
        if (lane >= d) incl += v;
    }
    int run = incl - sum;
    for (int i = lo; i < hi; ++i) {
        out[i] = run;
        run += value(i);
    }
    if (lane == 31) out[n] = incl;
}

// The weight's fp32 bits, as ``Tensor.to(torch.float32)`` gives them.
__device__ __forceinline__ uint32_t worklist_f32(float w) { return __float_as_uint(w); }
__device__ __forceinline__ uint32_t worklist_f32(__nv_bfloat16 w) {
    return (uint32_t)__bfloat16_as_ushort(w) << 16;
}
__device__ __forceinline__ uint32_t worklist_f32(__half w) { return __float_as_uint(__half2float(w)); }

// The routes of the warps below ``warp`` in one expert's row of warp counts.
__device__ __forceinline__ int worklist_before(const uint8_t* row, int warp) {
    const uint4 lo = reinterpret_cast<const uint4*>(row)[0], hi = reinterpret_cast<const uint4*>(row)[1];
    const uint32_t word[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    unsigned sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int below = min(max(warp - 4 * i, 0), 4);    // the bytes of word i that are warps below ``warp``
        sum = __dp4a(word[i] & (below == 4 ? 0xffffffffu : (1u << 8 * below) - 1u), 0x01010101u, sum);
    }
    return (int)sum;
}

template <class IdT, class WT>
__global__ void __launch_bounds__(WORKLIST_THREADS, 1) route_worklist_kernel(
        const IdT* __restrict__ ids, const WT* __restrict__ weights, int64_t P, int E, WorklistWidths widths,
        int32_t* __restrict__ offsets, int32_t* __restrict__ flat_sorted, uint32_t* __restrict__ rw_sorted,
        int32_t* __restrict__ item_off, int32_t* __restrict__ claims) {
    extern __shared__ __align__(128) uint8_t smem[];   // every kernel here declares it at 128
    uint8_t* warp_count = smem;                         // [E][WORKLIST_WARPS]
    int32_t* count = reinterpret_cast<int32_t*>(smem + WORKLIST_WARPS * E);
    int32_t* cursor = count + E;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // This thread's route of the first chunk: pass 1 counts it, pass 2 places it.
    IdT id = tid < P ? ids[tid] : IdT(-1);              // -1: a lane past the routes, no expert's peer
    WT wt = tid < P ? weights[tid] : WT{};
    for (int e = tid; e < E; e += WORKLIST_THREADS) count[e] = 0;
    for (int i = tid; i < WORKLIST_WARPS / 16 * E; i += WORKLIST_THREADS)
        reinterpret_cast<uint4*>(warp_count)[i] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 2) claims[tid] = 0;
    __syncthreads();
    auto tally = [&](int64_t e) {
        if (e < 0 || e >= E) __trap();   // an expert ID outside [0, E): fail closed before any table write
                                         // (a trap ends the context, so the claims zeroed above are never read)
        atomicAdd(&count[e], 1);
    };
    if (tid < P) tally((int64_t)id);
    for (int64_t r = tid + WORKLIST_THREADS; r < P; r += WORKLIST_THREADS) tally((int64_t)ids[r]);
    __syncthreads();
    if (warp == 0) {
        worklist_scan(E, [&](int e) { return count[e]; }, cursor);
    } else if (warp <= widths.n) {
        const int64_t bm = widths.bm[warp - 1];
        worklist_scan(E, [&](int e) { return (int)(((int64_t)count[e] + bm - 1) / bm); },
                      item_off + (int64_t)(warp - 1) * (E + 1));
    }
    __syncthreads();
    for (int e = tid; e <= E; e += WORKLIST_THREADS) offsets[e] = cursor[e];
    int held = -1;    // the expert whose count this lane wrote for its warp in the last chunk
    for (int64_t base = 0; base < P; base += WORKLIST_THREADS) {
        const int64_t r = base + tid, next = r + WORKLIST_THREADS;
        const IdT id_next = next < P ? ids[next] : IdT(-1);
        const WT wt_next = next < P ? weights[next] : WT{};
        const int e = (int)id;
        const unsigned peers = __match_any_sync(WORKLIST_LANES, e);
        const int leader = __ffs(peers) - 1;
        const int peers_n = __popc(peers);
        const bool leads = e >= 0 && lane == leader;
        // Every reader of the last chunk's count passed the barrier after it.
        // A lane of this warp may write the same byte now, so the clear goes first.
        if (held >= 0) warp_count[held * WORKLIST_WARPS + warp] = 0;
        __syncwarp();
        if (leads) warp_count[e * WORKLIST_WARPS + warp] = (uint8_t)peers_n;
        __syncthreads();
        int place = 0;
        if (leads) place = cursor[e] + worklist_before(warp_count + e * WORKLIST_WARPS, warp);
        place = __shfl_sync(WORKLIST_LANES, place, leader) + __popc(peers & ((1u << lane) - 1u));
        if (e >= 0) {
            flat_sorted[place] = (int32_t)r;
            rw_sorted[place] = worklist_f32(wt);
        }
        __syncthreads();
        // One leader per warp holding e; the sum is order-free.  The next chunk
        // reads the cursor after its first barrier.
        if (leads) atomicAdd(&cursor[e], peers_n);
        held = leads ? e : -1;
        id = id_next;
        wt = wt_next;
    }
}

int max_dynamic_smem_bytes(int device) {
    int v = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return v;
}

// Exact pair slots give each specialization one fixed shared-memory size.
template <auto kernel>
void opt_in_smem(int bytes) {
    static std::vector<std::once_flag> devices(c10::cuda::device_count());
    std::call_once(devices[c10::cuda::current_device()], [bytes] {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    });
}

template <bool FP8, int MODE, bool DENSE, bool SPLIT, int RL, bool TWO, int BMT, bool PM, bool PAIRED = false, bool T2 = false, bool GROUPED = false, bool MX_SCALE = false>
void launch_variant(const Params& p, int grid, cudaStream_t stream) {
    if constexpr (DENSE && !GROUPED) {
        if (p.dense_sb_group < ceil_blocks(p.rows_x, T2 ? BMT / 2 : BMT)) {
            launch_variant<FP8, MODE, DENSE, SPLIT, RL, TWO, BMT, PM, PAIRED, T2, true, MX_SCALE>(p, grid, stream);
            return;
        }
    }
    // One specialization serves shared and distinct gate/up tables, and the
    // attribute is set once per device: opt in at the two-table size.
    opt_in_smem<routed_fused_kernel<FP8, MODE, DENSE, SPLIT, RL, TWO, BMT, PM, PAIRED, T2, GROUPED, MX_SCALE>>(
        launch_smem_bytes(MODE, p.slot_words, BMT, PAIRED));
    const int smem = launch_smem_bytes(MODE, p.slot_words, BMT, PAIRED, p.gate_up_shared);
    routed_fused_kernel<FP8, MODE, DENSE, SPLIT, RL, TWO, BMT, PM, PAIRED, T2, GROUPED, MX_SCALE><<<grid, THREADS, smem, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool FP8, int MODE, bool DENSE, bool SPLIT, int RL, bool TWO, int BMT, bool PM = false, bool T2 = false, bool MX_SCALE = false>
void launch_pair(const Params& p, int grid, cudaStream_t stream) {
    // The paired schedule is admitted only inside its matching family/scope
    // and never on a piece-major launch (PM is compiled out above): a shape
    // the scope declines runs the ordinary specialization, unchanged.
    if constexpr (!MX_SCALE && !PM && PAIRED_K32_BUILD && FP8 && FAMILY_MMA8 && !DENSE && !SPLIT
                  && (MODE == 0 || MODE == 2) && RL == 4 && !TWO && BMT == BM_WIDE) {
        if (paired_k32_scope(FP8, FAMILY_MMA8, MODE, DENSE, SPLIT, RL, TWO, BMT, p.K, p.rows_x, p.slot_words)) {
            launch_variant<FP8, MODE, DENSE, SPLIT, RL, TWO, BMT, PM, true>(p, grid, stream);
            return;
        }
    }
    launch_variant<FP8, MODE, DENSE, SPLIT, RL, TWO, BMT, PM, false, T2, false, MX_SCALE>(p, grid, stream);
}

// The launch's run pair, from its ``tile_words`` (``pair_of``), picks the
// kernel instantiation.  A pair this launch does not decode
// (``launch_decodes``) is refused here, before any launch; the Python owner
// refuses it first (``fused_routed_window_supported``: the device's shared
// memory; ``run_pair``: adjacency).
template <bool FP8, int MODE, bool DENSE = false, bool SPLIT = false, int BMT = BM, bool T2 = false, bool MX_SCALE = false>
void launch(const Params& p, int grid, cudaStream_t stream) {
    const PairKey k = pair_of(p.tile_words, p.K);
    // One case per (r_lo, two); a two-run key is offset past every rate.
    constexpr int KEY_TWO = 16;
    static_assert(RATE_MAX < KEY_TWO, "one-run and two-run keys stay apart");
    // Piece-major is the E4M3 MMA one-run rate-4 ROUTED body (tessera#739):
    // gate/up MODE 0/1, or the routed down MODE 2 (DENSE is the separate dense
    // Linear flag, not MODE).  The guard is ``if constexpr`` so the PM
    // instantiation is never even named for another family or a dense launch;
    // a request there is refused, never silently decoded as legacy.
    TORCH_CHECK(!p.piece_major || (FAMILY_MMA8 && FP8),
                "the piece-major reader is the E4M3 MMA reader only");
    if constexpr (FAMILY_MMA8 && FP8 && !DENSE && !MX_SCALE) {
        if (p.piece_major) {
            TORCH_CHECK(!k.two && k.r_lo == 4,
                        "the piece-major reader is the one-run rate-4 routed body only");
            if constexpr (launch_decodes(MODE, 4, false, DENSE)) {
                launch_pair<FP8, MODE, false, SPLIT, 4, false, BMT, true>(p, grid, stream);
                return;
            }
            TORCH_CHECK(false, "no piece-major rate-4 launch for this mode/width");
        }
    }
    switch (k.two ? KEY_TWO + k.r_lo : k.r_lo) {
#define TESSERA_ROUTED_FUSED_PAIR(R, T)                                                        \
        case (T ? KEY_TWO : 0) + R:                                                            \
            if constexpr (launch_decodes(MODE, R, T, DENSE)) {                                 \
                launch_pair<FP8, MODE, DENSE, SPLIT, R, T, BMT, false, T2, MX_SCALE>(p, grid, stream);  \
                return;                                                                        \
            }                                                                                  \
            break;
        TESSERA_ROUTED_FUSED_PAIR(1, false) TESSERA_ROUTED_FUSED_PAIR(2, false)
        TESSERA_ROUTED_FUSED_PAIR(3, false) TESSERA_ROUTED_FUSED_PAIR(4, false)
        TESSERA_ROUTED_FUSED_PAIR(5, false) TESSERA_ROUTED_FUSED_PAIR(6, false)
        TESSERA_ROUTED_FUSED_PAIR(7, false) TESSERA_ROUTED_FUSED_PAIR(8, false)
        TESSERA_ROUTED_FUSED_PAIR(9, false) TESSERA_ROUTED_FUSED_PAIR(10, false)
        TESSERA_ROUTED_FUSED_PAIR(11, false) TESSERA_ROUTED_FUSED_PAIR(12, false)
        TESSERA_ROUTED_FUSED_PAIR(13, false) TESSERA_ROUTED_FUSED_PAIR(14, false)
        TESSERA_ROUTED_FUSED_PAIR(1, true) TESSERA_ROUTED_FUSED_PAIR(2, true)
        TESSERA_ROUTED_FUSED_PAIR(3, true) TESSERA_ROUTED_FUSED_PAIR(4, true)
        TESSERA_ROUTED_FUSED_PAIR(5, true) TESSERA_ROUTED_FUSED_PAIR(6, true)
        TESSERA_ROUTED_FUSED_PAIR(7, true) TESSERA_ROUTED_FUSED_PAIR(8, true)
        TESSERA_ROUTED_FUSED_PAIR(9, true) TESSERA_ROUTED_FUSED_PAIR(10, true)
        TESSERA_ROUTED_FUSED_PAIR(11, true) TESSERA_ROUTED_FUSED_PAIR(12, true)
        TESSERA_ROUTED_FUSED_PAIR(13, true)
#undef TESSERA_ROUTED_FUSED_PAIR
        default: break;
    }
    TORCH_CHECK(false, "the ", (MODE == 2 ? (DENSE ? "dense" : "down") : "gate/up"),
                " launch does not decode the run pair (r_lo ", k.r_lo, (k.two ? ", two runs" : ", one run"),
                ") that tile_words ", p.tile_words, " fixes at K ", p.K, "; rates ", RATE_MIN, "..",
                (DENSE ? RATE_MAX : ROUTED_RATE_MAX), ", and the pair's word slot must fit the block's shared memory");
}

constexpr int64_t CLAIM_MAX = std::numeric_limits<int32_t>::max();

void check_work(int64_t superblocks, int64_t splits, int64_t blocks, int64_t grid) {
    TORCH_CHECK(grid > 0 && grid <= CLAIM_MAX, "grid must be positive and fit int32");
    TORCH_CHECK(blocks > 0 && superblocks <= (CLAIM_MAX - grid) / blocks / splits,
                "work items and terminal grid claims must fit int32");
}

void check_wire(int64_t K, int64_t tile_words, int64_t slot_words, int max_rate) {
    TORCH_CHECK(K > 0 && K <= CLAIM_MAX && tile_words > 0 && tile_words <= CLAIM_MAX && tile_words % 16 == 0
                && tile_words / 16 >= K * RATE_MIN && tile_words / 16 <= K * max_rate,
                "tile_words must fit int32 and equal 16 * (sum of the column rates), rates ", RATE_MIN, "..", max_rate);
    const PairKey pair = pair_of((int)tile_words, (int)K);
    const int required = pair_slot_words(pair.r_lo, pair.two);
    TORCH_CHECK(slot_words == required, "slot_words must equal ", required, " for this run pair, got ", slot_words);
}

void check_alignment(const torch::Tensor& t, int bytes, const char* name) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0, name, " must be ", bytes, "-byte aligned");
}

using Operand = std::pair<const char*, const torch::Tensor&>;
using Operands = std::initializer_list<Operand>;

// Inputs are contiguous. A dense output can have space between its rows.
void check_disjoint(Operand writer, Operand input) {
    const auto& [name, a] = writer;
    const auto& [field, b] = input;
    if (!a.defined() || !b.defined() || !a.numel() || !b.numel()) return;
    uintptr_t first = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t start = reinterpret_cast<uintptr_t>(b.data_ptr());
    size_t width = a.nbytes();
    if (!a.is_contiguous()) {
        TORCH_CHECK(a.dim() == 2 && a.stride(1) == 1 && a.stride(0) >= a.size(1),
                    name, " must have contiguous, nonoverlapping rows");
        width = a.size(1) * a.element_size();
        const size_t pitch = a.stride(0) * a.element_size();
        if (start >= first + width) {
            const size_t row = 1 + (start - first - width) / pitch;
            if (row >= static_cast<size_t>(a.size(0))) return;
            first += row * pitch;
        }
    }
    TORCH_CHECK(first + width <= start || start + b.nbytes() <= first, name, " must not overlap ", field);
}

void check_buffers(c10::Device device, Operands writes, Operands reads) {
    for (auto operands : {reads, writes})
        for (const auto& [name, t] : operands) {
            if (!t.defined()) continue;  // Optional instrumentation and row globals.
            TORCH_CHECK(t.device() == device, name, " must be on device ", device);
            TORCH_CHECK(!t.is_neg(), name, " must not be a negative view");
        }
    for (auto w = writes.begin(); w != writes.end(); ++w) {
        for (const auto& input : reads) check_disjoint(*w, input);
        for (auto next = w + 1; next != writes.end(); ++next) check_disjoint(*w, *next);
    }
}

void check_counter(const torch::Tensor& counter) {
    TORCH_CHECK(counter.scalar_type() == torch::kInt32 && counter.numel() >= 1 && counter.is_contiguous(),
                "counter must be contiguous int32");
}

constexpr int REDUCE_THREADS = 256;

unsigned vector_grid(int64_t vectors) {
    const int64_t blocks = ceil_blocks(vectors, REDUCE_THREADS);
    TORCH_CHECK(blocks <= CLAIM_MAX, "reduction grid must fit int32");
    return (unsigned)blocks;
}

// Return the grid for the separate reduction. Empty work still makes its terminal claims.
unsigned check_dense_output(const torch::Tensor& out, const torch::Tensor& partial, const torch::Tensor& counter,
                            int64_t M, int64_t N, int64_t split, int64_t bm, int64_t blocks, int64_t grid, int terms = 1) {
    check_counter(counter);
    TORCH_CHECK(M <= CLAIM_MAX, "x rows must fit int32");
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == torch::kBFloat16
                && out.size(0) == M && out.size(1) == N && out.stride(1) == 1 && out.stride(0) >= N
                && out.stride(0) % 2 == 0, "out must be a bf16 [M, N] view with unit column stride and an even row stride");
    const int64_t nsb = ceil_blocks(M, bm);
    check_work(nsb, split, blocks, grid);
    check_alignment(out, split > 1 ? 8 : 4, "out");
    if (split == 1) return 0;
    check_alignment(partial, 16, "partial");
    TORCH_CHECK(partial.is_cuda() && partial.scalar_type() == torch::kFloat32 && partial.is_contiguous()
                && partial.numel() % split == 0 && partial.numel() / split == M * N * terms,
                "partial must be contiguous fp32 [S, M, N]");
    TORCH_CHECK(out.stride(0) % 4 == 0, "a split-K launch needs out's row stride to be a multiple of 4 elements");
    return vector_grid(M * (N / 4));
}

void check_routing(int64_t mode, const torch::Tensor& x, const torch::Tensor& offsets,
                   const torch::Tensor& flat_sorted, const torch::Tensor& rw_sorted, const torch::Tensor& item_off,
                   const torch::Tensor& counter, const torch::Tensor& out, int64_t E, int64_t N, int64_t top_k,
                   int64_t a_row_mode, int64_t blocks, int64_t grid) {
    const int64_t P = flat_sorted.numel();
    TORCH_CHECK((E > 0 || P == 0) && E <= CLAIM_MAX && P <= CLAIM_MAX && x.size(0) <= CLAIM_MAX,
                "expert count, route count and x rows must fit int32");
    TORCH_CHECK(offsets.numel() == E + 1 && offsets.scalar_type() == torch::kInt32 && offsets.is_contiguous(),
                "offsets must be int32 [E + 1]");
    TORCH_CHECK(item_off.numel() == E + 1 && item_off.scalar_type() == torch::kInt32 && item_off.is_contiguous(),
                "item_off must be int32 [E + 1]");
    TORCH_CHECK(flat_sorted.scalar_type() == torch::kInt32 && flat_sorted.is_contiguous(), "flat_sorted must be int32");
    TORCH_CHECK(rw_sorted.scalar_type() == torch::kFloat32 && rw_sorted.is_contiguous()
                && rw_sorted.numel() == flat_sorted.numel(), "rw_sorted must be fp32 [P]");
    check_counter(counter);
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(), "out must be contiguous bf16");
    TORCH_CHECK(a_row_mode >= 0 && a_row_mode <= 2, "a_row_mode must be 0, 1 or 2");
    TORCH_CHECK(top_k >= 0 && top_k <= CLAIM_MAX && (!P || top_k > 0), "top_k must be positive for nonempty routes");
    if (a_row_mode == 0 && top_k != 0) {
        TORCH_CHECK(P % top_k == 0 && x.size(0) == P / top_k, "x rows must equal P / top_k for token input");
    } else if (a_row_mode != 0) {
        TORCH_CHECK(x.size(0) == P, "x rows must equal P for sorted or flat input");
    }
    check_alignment(out, 4, "out");
    // Each absolute prefix superblock contains at least one of the P routes.
    check_work(P, 1, blocks, grid);
    if (mode == 0) {
        TORCH_CHECK(out.dim() == 2 && out.size(0) == P && out.size(1) == N, "mode 0 out must be [P, I]");
    } else if (mode == 1) {
        TORCH_CHECK(out.dim() == 3 && out.size(0) * out.size(1) == P && out.size(1) == top_k && out.size(2) == 2 * N,
                    "mode 1 out must be [T, top_k, 2I]");
    } else {
        TORCH_CHECK(out.dim() == 2 && out.size(0) == P && out.size(1) == N, "mode 2 out must be [P, H]");
    }
}

void check_words(const torch::Tensor& words, const char* name, int64_t need) {
    TORCH_CHECK(words.is_cuda() && words.scalar_type() == torch::kInt32 && words.dim() == 2
                && words.is_contiguous(), name, " must be a contiguous int32 [E, words_stride] CUDA tensor");
    check_alignment(words, 16, name);
    TORCH_CHECK(words.size(1) % 4 == 0, name, ": words_stride must be a multiple of 4 words");
    TORCH_CHECK(words.size(1) >= need, name, " words must hold the ", need, " words of each projection");
}
// The slot and shared-memory checks both host entries make.
[[maybe_unused]] void check_slot(int mode, int64_t slot_words, const torch::Tensor& on, int bmt, bool paired = false) {
    TORCH_CHECK(slot_words % 4 == 0 && slot_words >= 4 && slot_words <= SLOT_WORDS_MAX,
                "slot_words must be a multiple of 4 in [4, ", SLOT_WORDS_MAX, "]");
    const int need = launch_smem_bytes(mode, (int)slot_words, bmt, paired);
    const int have = max_dynamic_smem_bytes(on.device().index());
    TORCH_CHECK(need <= have, "the ", (mode == 2 ? "down/dense" : "gate/up"), " launch at ", slot_words,
                "-word slots and ", bmt, "-route superblocks needs ", need,
                " bytes of dynamic shared memory per block; device ",
                (int)on.device().index(), " allows ", have);
}

// DENSE && SPLIT: out[m, n] = epilogue( sum_{s < S} partial[s, m, n] ), the sum
// in fixed split order in fp32, then the same operation order as the unsplit
// epilogue: ``(acc * a_scale[m]) * w_scale[n]`` for the E4M3 family,
// ``acc * w_scale[n]`` for the BF16 family, one bf16 rounding.
template <bool FP8, bool MX_SCALE = false>
__global__ void dense_reduce_kernel(const float* __restrict__ partial, const float* __restrict__ a_scale,
                                    const float* __restrict__ wscale, uint16_t* __restrict__ out,
                                    long out_stride, int S, long M, long N) {
    const long quad = (long)blockIdx.x * blockDim.x + threadIdx.x;   // four consecutive columns
    const long quads_per_row = N / 4;
    if (quad >= M * quads_per_row) return;
    const long m = quad / quads_per_row;
    const long n = (quad - m * quads_per_row) * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < S; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(partial + ((long)s * M + m) * N + n);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float y[4] = {acc.x, acc.y, acc.z, acc.w};
    if constexpr (FP8) {
        const float a_s = a_scale[m];
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = scaled_fp8(y[i], a_s, MX_SCALE ? 1.f : wscale[n + i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(y[i], wscale[n + i]);
    }
    uint2 o;
    o.x = bf16_bits_rn(y[0]) | ((uint32_t)bf16_bits_rn(y[1]) << 16);
    o.y = bf16_bits_rn(y[2]) | ((uint32_t)bf16_bits_rn(y[3]) << 16);
    *reinterpret_cast<uint2*>(out + m * out_stride + n) = o;
}

#if TESSERA_ROUTED_FUSED_FP8
template<bool MX_SCALE = false>
__global__ void dense_reduce_t2_kernel(Params p) {
    const long quad = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (quad >= (long)p.rows_x * (p.N / 4)) return;
    const long m = quad / (p.N / 4);
    const int n = (quad % (p.N / 4)) * 4;
    uint2 result{};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const auto bits = dense_t2_bits(reduce_term_pair(p, m, n + c), p.a_scale[m], p.a_scale[p.rows_x + m],
                                        MX_SCALE ? 1.f : p.wscale0[n + c], p.executed, n + c == 0);
        (c < 2 ? result.x : result.y) |= uint32_t(bits) << (16 * (c & 1));
    }
    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(p.out) + m * p.out_stride + n) = result;
}
#endif

const int32_t* i32_ptr(const torch::Tensor& t) { return t.data_ptr<int32_t>(); }
const float* f32_ptr(const torch::Tensor& t) { return t.data_ptr<float>(); }
// The decode tables: int16 [E, 16384] (the 16-bit entry), or uint8 [E, 16384]
// (the E4M3 byte) on the E4M3 instruction.
#if !TESSERA_ROUTED_FUSED_FP4
constexpr c10::ScalarType TABLE_DTYPE = FAMILY_MMA8 ? torch::kUInt8 : torch::kInt16;
constexpr const char* TABLE_DTYPE_NAME = FAMILY_MMA8 ? "uint8" : "int16";
using TableIndex = std::optional<torch::Tensor>;
// A routed decode table: one row every expert reads, or one row per expert; or
// (tessera#3212) a bank of rows an int32 [E] index picks per expert.
void check_table(const torch::Tensor& table, int64_t E, const char* name, const TableIndex& index, const char* index_name) {
    TORCH_CHECK(table.dim() == 2 && (index ? table.size(0) >= 1 && table.size(0) <= CLAIM_MAX
                                           : table.size(0) == 1 || table.size(0) == E)
                && table.size(1) == TABLE_ENTRIES && table.scalar_type() == TABLE_DTYPE && table.is_contiguous(),
                name, " must be ", TABLE_DTYPE_NAME, index ? " [U, 16384], 1 <= U < 2^31" : " [1 or E, 16384]");
    check_alignment(table, 16, name);
    if (!index) return;
    TORCH_CHECK(index->is_cuda() && index->dim() == 1 && index->size(0) == E && index->scalar_type() == torch::kInt32
                && index->is_contiguous(), index_name, " must be a contiguous int32 [E] CUDA tensor");
    check_alignment(*index, 4, index_name);
}
// The tables a routed launch reads.  Gate and up hold one shared-memory table
// only when they read the same rows by the same index (MODE 0/1).
void set_tables(Params& p, bool two, int64_t E, const torch::Tensor& table0, const torch::Tensor& table1,
                const TableIndex& idx0, const TableIndex& idx1) {
    TORCH_CHECK(two || !idx1, "table_idx1 requires gate/up mode");
    check_table(table0, E, "table0", idx0, "table_idx0");
    if (two) check_table(table1, E, "table1", idx1, "table_idx1");
    p.table0 = table0.data_ptr();
    p.table1 = two ? table1.data_ptr() : nullptr;
    p.table_stride0 = table0.size(0) == 1 ? 0 : TABLE_ENTRIES;
    p.table_stride1 = two && table1.size(0) != 1 ? TABLE_ENTRIES : 0;
    p.table_idx0 = idx0 ? i32_ptr(*idx0) : nullptr;
    p.table_idx1 = two && idx1 ? i32_ptr(*idx1) : nullptr;
    p.table_rows0 = (int)table0.size(0);
    p.table_rows1 = two ? (int)table1.size(0) : 0;
    p.gate_up_shared = two && p.table1 == p.table0 && p.table_rows1 == p.table_rows0 && p.table_idx1 == p.table_idx0;
}
// The host checks each run and descriptor table before its vector loads.
// The kernel checks the run pair for each expert. The Python owner checks the stack.
void check_run_tables(const torch::Tensor& runs, const torch::Tensor& bdesc, int64_t E, int64_t K,
                      const char* runs_name, const char* bdesc_name) {
    TORCH_CHECK(runs.is_cuda() && runs.dim() == 2 && runs.size(0) == E && runs.size(1) == 8
                && runs.scalar_type() == torch::kInt32 && runs.is_contiguous(),
                runs_name, " must be int32 [E, 8]");
    check_alignment(runs, 16, runs_name);
    TORCH_CHECK(bdesc.is_cuda() && bdesc.dim() == 3 && bdesc.size(0) == E && bdesc.size(1) == K / BK
                && bdesc.size(2) == BDESC_INTS && bdesc.scalar_type() == torch::kInt32 && bdesc.is_contiguous(),
                bdesc_name, " must be int32 [E, K / ", BK, ", ", BDESC_INTS, "]");
    // The descriptor ring copies a chunk's descriptor in 16-byte pieces.
    check_alignment(bdesc, 16, bdesc_name);
}
#endif

#if TESSERA_ROUTED_FUSED_FP4
// ============================================================================
// THE E2M1 FAMILY
// ============================================================================
//
// WHAT IT COMPUTES.  The E2M1x2 window wire: each column k's MSB-first bit
// stream runs over TUPLES (tuple s is weight rows 2s and 2s + 1), ``rate``
// bits per tuple (the run table's one rate, or two adjacent rates, 1..8);
// the 14-bit window state of tuple s is the last 14 bits of the column's
// stream ending after it, and the unit's code table (``codes``, one byte per
// state) gives the tuple's two E2M1 codes, row 2s in the high nibble.  Weight
// (n, k) is ``e2m1(code) * ue4m3(lut[plane[n, k / half]]) * global``.
// Each row has one 4-bit LUT16 index per half = 16 << scale_shift columns.
// The activation is vLLM's ``scaled_fp4_quant`` output
// at the layer's static global ``gs`` (E2M1 codes plus one UE4M3 scale per 16
// columns, linear layout), so the block-scaled FP4 instruction
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
// forms sum_k e2m1(a) sfa e2m1(w) sfb exactly per 16-column group and
// accumulates in fp32, and the epilogue multiplies by the per-(expert, part)
// ``ratio = global / gs`` once in fp32 before the family's bf16 boundary.
//
// GEOMETRY.  A chunk is BK = 64 columns, one instruction's K.  A half is 64
// tuples (128 weight rows), 2 * rate words per column -- the other families'
// word geometry (``copy_half``, ``slot_words_for_rate``, ``pair_of``) at
// tuple granularity -- and an item is two halves: 128 gate rows plus the same
// 128 up rows (gate/up), or 256 rows (down, dense).  A producer thread decodes
// two tuples (four rows) at the 16 columns of one instruction scale slot, in ORIGINAL
// column order: one 32-bit window read per column serves both tuples, and the
// FP4 B fragment wants eight consecutive k of one row per register, which the
// thread assembles from its own bytes (``rows2``).  In a two-run table the 16
// columns can carry both rates, so the rate is read per column there; in a
// one-run table it is a compile-time constant.
//
// STREAM HISTORY.  Every word the chunk loop decodes from is in shared memory
// before its decode: the column's 32 stream bits before the half (the
// previous half's last word, the previous tile's last word of the column, the
// cut's start state, or zero) are staged by ``cp.async`` into the word before
// the half's slot, in the same commit group as the half's words, so no chunk
// waits on a global load of its history.
namespace fp4 {

// #875: default-off FP4 hypothesis, sharing only the L1 hint primitive.
#ifndef TESSERA_ROUTED_FUSED_FP4_A_PREFETCH
#define TESSERA_ROUTED_FUSED_FP4_A_PREFETCH 0
#endif
constexpr int A_PREFETCH = TESSERA_ROUTED_FUSED_FP4_A_PREFETCH;
static_assert(A_PREFETCH == 0 || A_PREFETCH == 4, "FP4 activation prefetch is 0 or 4");

constexpr int BM_T2 = BM / 2;
constexpr int BK = 64;                          // columns per chunk: one m16n8k64 step
constexpr int HALF_T = 64;                      // tuples per half
constexpr int HALF_ROWS = 2 * HALF_T;           // weight rows per half
constexpr int BN = 2 * HALF_ROWS;               // B rows per item
constexpr int TILE_TUPLES = TILE_ROWS;          // the wire's tile: 512 tuples, 16 * rate words per column
constexpr int TILE_WROWS = 2 * TILE_TUPLES;     // 1024 weight rows
// The routed and dense layouts cut their last tile to whole 128-tuple items (``rows_p``,
// tessera#2694): one item of BN rows, and an even piece count, so every
// column of the cut tile starts 16-byte aligned (``copy_half``).
constexpr int TAIL_TUPLES = 2 * HALF_T;
static_assert(TILE_TUPLES % TAIL_TUPLES == 0 && PIECES_PER_TILE == 8, "the cut tile is whole items of a tile");
constexpr int TABLE_BYTES = TABLE_ENTRIES;      // one code byte per window state
constexpr int B_ROW = BK / 2;                   // 32 bytes: one row's 64 E2M1 codes
constexpr int B_STAGE = BN * B_ROW;             // 8192
constexpr int SFB_STAGE = BN * 4;               // one UE4M3 scale per (row, 16 columns)
constexpr int A_ROW = BK / 2;
constexpr int A_SF = BK / 16;
// The A operand is copied (cp.async) two chunks ahead of its use into a ring
// of four slots: chunk c's slot is (c & 3), written only once the consumers
// have released chunk c - 4's B stage (``issue_a`` below).
constexpr int A_SLOTS = 4;
constexpr int A_SLOT = BM * (A_ROW + A_SF);     // 2304: 64 rows of codes, then their scales
constexpr int PLANE_STAGE = 4 * 2 * (HALF_ROWS / 2);   // 4 groups x 2 halves x 64 nibble bytes
constexpr int DESC_WORDS = 4;                   // per chunk per projection (``col_map4``)
// A column's word slot: SLOT_PAD words, the last of them the staged history
// word, then the half's words (16-byte aligned).  Sixteen columns (one instruction
// slot) share a group of slots followed by GROUP_PAD words, so the four
// groups a producer warp reads at once start eight banks apart.
constexpr int SLOT_PAD = 4;
constexpr int GROUP_PAD = 8;
constexpr int WSTAGES = WORD_STAGES;
__host__ __device__ constexpr int slot_stride(int sw) { return sw + SLOT_PAD; }
__host__ __device__ constexpr int group_ints(int sw) { return 16 * slot_stride(sw) + GROUP_PAD; }
__host__ __device__ constexpr int w_stage_ints(int sw) { return 2 * (BK / 16) * group_ints(sw); }

// The up code table follows the word stages, as in the LUT families'
// ``Layout``; a launch whose gate and up read one table omits it.
template <int MODE> struct Layout {
    static constexpr int PROJ = (MODE == 2) ? 1 : 2;
    static constexpr int OFF_TABLES = 0;
    static constexpr int OFF_B = OFF_TABLES + TABLE_BYTES;
    static constexpr int OFF_SFB = OFF_B + STAGES * B_STAGE;
    static constexpr int OFF_A = OFF_SFB + STAGES * SFB_STAGE;
    static constexpr int OFF_DESC = OFF_A + A_SLOTS * A_SLOT;
    static constexpr int OFF_CLAIM = OFF_DESC + DESC_INTS * 4;
    static constexpr int OFF_DRING = OFF_CLAIM + 16;
    static constexpr int DRING_STAGE = PROJ * DESC_WORDS;         // int32 per ring slot
    static constexpr int OFF_PLANE = OFF_DRING + DRING_STAGES * DRING_STAGE * 4;
    static constexpr int OFF_W = OFF_PLANE + WSTAGES * PLANE_STAGE;  // 45,776 (gate/up) / 45,712 (down)
    static_assert(OFF_A % 16 == 0 && OFF_DRING % 16 == 0 && OFF_PLANE % 16 == 0 && OFF_W % 16 == 0,
                  "the staged regions take 16-byte copies");
};
// The fixed part with every table: 62,160 (gate/up) / 45,712 (down).
__host__ __device__ constexpr int smem_fixed(int mode) {
    return mode == 2 ? Layout<2>::OFF_W : Layout<0>::OFF_W + TABLE_BYTES;
}
// ``shared``: gate and up read one code table, so the second is omitted.
__host__ __device__ constexpr int smem_bytes(int mode, int slot_words, bool shared = false) {
    return smem_fixed(mode) + WSTAGES * w_stage_ints(slot_words) * 4 - (mode != 2 && shared ? TABLE_BYTES : 0);
}
// Every pair of rates 1..8 fits sm_121's block at three word stages
// (93,648 B for gate/up at the 16-word slot of rates 7 and 8).
__host__ __device__ constexpr bool launch_decodes(int mode, int r_lo, bool two) {
    return r_lo >= RATE_MIN && r_lo + (two ? 1 : 0) <= RATE_MAX
        && smem_bytes(mode, pair_slot_words(r_lo, two)) <= SM121_SMEM_OPTIN;
}
static_assert(launch_decodes(0, RATE_MAX, false) && launch_decodes(0, RATE_MAX - 1, true),
              "the gate/up launch reaches every rate");

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem) : "memory");
}
// The block-scaled FP4 instruction, its operand layouts pinned bit-exact by
// experiments/t4_code/fp4_mma_layout.cu (lane = 4g + t):
//   A  a[r] nibble i: row g + 8 (r & 1), k = 8t + 32 (r >> 1) + i
//   B  b[r] nibble i: col g,              k = 8t + 32 r + i
//   D  d[j]:          row g + 8 (j >> 1), col 2t + (j & 1)
//   SFA byte b of lane (g, 0): row g, group b; of lane (g, 1): row g + 8
//   SFB byte b of lane (g, 0): col g, group b
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                        uint32_t sfa, uint32_t sfb) {
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}
// The B tile: row n (one weight row's 64 codes, k in nibble order, k even in
// the low nibble) is 32 bytes.  Rows sit four to a 128-byte line; a row's
// place in its line and its two 16-byte units are XOR-swizzled by the line,
// so the transposing-free ldmatrix over eight consecutive rows reads eight
// distinct bank quads, and a producer warp's 8-byte stores (eight rows four
// apart, each thread one quarter of a row) take the two wavefronts 256 bytes
// need.
__device__ __forceinline__ int b_row_off(int n) {
    const int line = n >> 2;
    return (line << 7) | ((((n & 3) ^ (line & 3))) << 5);
}
__device__ __forceinline__ int b_unit(int n, int kh) {
    return (kh ^ ((n >> 2) & 1)) << 4;
}
// The unit's 16-entry UE4M3 table in four registers (entry i in byte i & 3 of
// lut[i >> 2]); nibble -> its byte.
__device__ __forceinline__ uint32_t lut_byte(const uint4& lut, uint32_t nib) {
    const uint32_t lo = __byte_perm(lut.x, lut.y, nib & 7u);
    const uint32_t hi = __byte_perm(lut.z, lut.w, nib & 7u);
    return ((nib & 8u) ? hi : lo) & 0xFFu;
}
// Eight tuple bytes at k0 + i -> the B words of the tuple's two rows (row 2s:
// the high nibbles, row 2s + 1: the low ones), k0 + i in nibble i.
__device__ __forceinline__ void rows2(const uint32_t* b, uint32_t& row0, uint32_t& row1) {
    const uint32_t x = pack4(b[0], b[2], b[4], b[6]);   // byte j: k0 + 2j
    const uint32_t y = pack4(b[1], b[3], b[5], b[7]);   // byte j: k0 + 2j + 1
    row0 = ((x >> 4) & 0x0F0F0F0Fu) | (y & 0xF0F0F0F0u);
    row1 = (x & 0x0F0F0F0Fu) | ((y << 4) & 0xF0F0F0F0u);
}

// The per-chunk column map of the E2M1 family.  ``desc`` is int32 [E, K / 64,
// 4] per projection: (hi_mask[0..31], hi_mask[32..63], lo_before, 0) -- bit c
// of the 64-bit mask set when original column c of the chunk is in the high-
// rate run, and the low-rate column count of the chunks before.  Column c's
// rank within its run is its count of same-rate columns before it; a one-run
// unit's map is computed and never reads the descriptor.
struct ColMap4 { int rate; int p; int cw0; };
template <int RL, bool TWO>
__device__ __forceinline__ ColMap4 col_map4(const int32_t* d, int n_lo, int w_hi, int kc, int c) {
    ColMap4 m;
    if constexpr (!TWO) {
        m.rate = RL;
        m.p = kc * BK + c;
        m.cw0 = m.p * 16 * RL;
    } else {
        const uint32_t m0 = (uint32_t)d[0], m1 = (uint32_t)d[1];
        const int lo_before = d[2];
        const int cc = c & 31;
        const uint32_t word = (c < 32) ? m0 : m1;
        const int hi_in = __popc(word & ((1u << cc) - 1u)) + ((c < 32) ? 0 : __popc(m0));
        if ((word >> cc) & 1u) {
            const int rank = (kc * BK - lo_before) + hi_in;
            m.rate = RL + 1;
            m.p = n_lo + rank;
            m.cw0 = w_hi + rank * 16 * (RL + 1);
        } else {
            const int rank = lo_before + (c - hi_in);
            m.rate = RL;
            m.p = rank;
            m.cw0 = rank * 16 * RL;
        }
    }
    return m;
}

// Both terms in one launch of the shared register-resident quantizer.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_t2(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16,
                "x must be CUDA bf16 [M, K]");
    const auto m = x.size(0), k = x.size(1);
    TORCH_CHECK(m <= CLAIM_MAX && k > 0 && k <= CLAIM_MAX - 256 && k % BK == 0,
                "x rows must fit int32 and K must be a positive multiple of 64");
    const c10::cuda::CUDAGuard guard(x.device());
    x = x.resolve_neg().contiguous();
    auto q = torch::empty({2, m, k / 2}, x.options().dtype(torch::kUInt8));
    auto sf = torch::empty({2, m, k / 16}, q.options());
    auto a = torch::empty({2, m}, x.options().dtype(torch::kFloat32));
    if (m)
        tessera::nvfp4_quant::launch_quantize<false>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(),
            a.data_ptr<float>(), nullptr, nullptr, nullptr, (int)m, 1, (int)k, 2, x.get_device(),
            at::cuda::getCurrentCUDAStream());
    return {q, sf, a};
}

struct Params {
    const float* globals;          // T2 [2, rows_x]. Caller supplies per-term activation scales.
                                   // Full logical K for shared TP quantization, rank-local K for local BF16 input.
    unsigned long long* executed;  // optional stage counters, high then low
    const uint8_t* x;              // [rows_x, K / 2] E2M1 codes (scaled_fp4_quant), k even low
    const uint8_t* sfa;            // [rows_x, K / 16] UE4M3 group scales, linear
    const int32_t* words0;         // [E, words_stride] gate (mode 0/1) or down (mode 2)
    const int32_t* words1;         // [E, words_stride] up (mode 0/1) or nullptr
    const uint8_t* codes0;         // [E, 16384] tuple code bytes
    const uint8_t* codes1;
    const int32_t* init0;          // [E, K] start states in the run table's column order
    const int32_t* init1;
    const int32_t* has_init0;      // [E]
    const int32_t* has_init1;
    const uint8_t* plane0;         // [E, plane_stride] LUT16 nibble plane [K / (16 << scale_shift)][N], even row high
    const uint8_t* plane1;
    const uint8_t* lut0;           // [E, 16] UE4M3 entries
    const uint8_t* lut1;
    const float* ratio0;           // [E] unit global / activation global
    const float* ratio1;
    const int32_t* runs0;          // [E, 8] run pairs (see RunPair)
    const int32_t* runs1;
    const int32_t* desc0;          // [E, K / 64, 4] chunk descriptors (see col_map4)
    const int32_t* desc1;
    long words_stride;
    long plane_stride;
    int tile_words;
    int slot_words;
    int K;
    int N;                         // rows per projection
    int E;
    const int32_t* offsets;        // [E + 1]
    const int32_t* flat_sorted;    // [P]
    const float* rw_sorted;        // [P]
    const int32_t* item_off;       // [E + 1] cumulative 64-route superblocks
    int32_t* counter;
    int n_blocks;                  // items per superblock
    int top_k;
    int a_row_mode;                // 0 token = flat / top_k, 1 sorted position, 2 flat
    int mul_weight;
    float limit;
    void* out;                     // bf16
    long out_stride;
    int inter;                     // I (mode 1: the up half's column offset)
    int rows_x;                    // DENSE: M
    int k_split;                   // DENSE: S
    float* partial;                // DENSE && SPLIT: fp32 [S, M, N]
    // ---- appended (tessera#2560): the code tables' expert strides in bytes
    // (0: one [1, 16384] table every expert reads), and whether gate and up
    // read one table (MODE 0/1).
    long codes_stride0;
    long codes_stride1;
    int gate_up_shared;
    // ---- appended (tessera#2694): the tuples each expert's words hold, whole
    // TILE_TUPLES tiles and a last tile of whole TAIL_TUPLES items.
    int rows_p;
    int scale_shift;
};

__device__ __forceinline__ int input_row(int pos, int flat, const Params& p) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? flat / p.top_k : flat);
}

__device__ __forceinline__ double scaled_term(float dot, float weight, double inverse,
                                              unsigned long long* executed, int term, bool witness) {
    if (witness && executed) atomicAdd(executed + term, 1ULL);
    return __dmul_rn(__dmul_rn(double(dot), double(weight)), inverse);
}

__device__ __forceinline__ uint16_t paired_bits(float hi, float lo, float weight, double inv0, double inv1,
                                                double route, unsigned long long* executed, bool witness) {
    const double d0 = scaled_term(hi, weight, inv0, executed, 0, witness);
    const double d1 = scaled_term(lo, weight, inv1, executed, 1, witness);
    return __bfloat16_as_ushort(__double2bfloat16(__dmul_rn(__dadd_rn(d0, d1), route)));
}

template <int MODE, bool DENSE, bool SPLIT, int RL, bool TWO, bool T2, bool COARSE_SCALE = false>
__global__ void __launch_bounds__(THREADS, 1) routed_fused_fp4_kernel(const Params p) {
    static_assert(!DENSE || MODE == 2, "the dense case is the single-projection (down) mode");
    static_assert(!SPLIT || DENSE, "a K split is a dense scheduling device");
    static_assert(launch_decodes(MODE, RL, TWO), "only the pairs the launch decodes are instantiated");
    // A routed class launch reads only inputs written before the first class
    // launch and writes its own route rows, so the next class may start now
    // (programmatic dependent launch, tessera#2734). Block 0 waits at its exit
    // (below), so this grid completes only after the grid it depends on.
    if constexpr (!DENSE) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    using L = Layout<MODE>;
    constexpr bool PREFETCH_A = A_PREFETCH > 0 && !DENSE && !TWO;
    constexpr int SW = pair_slot_words(RL, TWO);
    constexpr int SS = slot_stride(SW);
    constexpr int GI = group_ints(SW);
    constexpr int W_STAGE = w_stage_ints(SW);
    // The up code table's byte offset: the end of the word stages (Layout).
    constexpr int T1_OFF = L::OFF_W + WSTAGES * W_STAGE * 4;
    static_assert(MODE == 2 || T1_OFF + TABLE_BYTES == smem_bytes(MODE, SW), "the up table ends the layout");
    static_assert(T1_OFF % 16 == 0, "the up table takes 16-byte copies");
    constexpr int WROWS = BM / 2;                  // rows per consumer warp row
    constexpr int MI = WROWS / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Bs = smem + L::OFF_B;
    uint8_t* Sfb = smem + L::OFF_SFB;
    uint8_t* As = smem + L::OFF_A;
    int32_t* Ws = reinterpret_cast<int32_t*>(smem + L::OFF_W);
    uint8_t* Pl = smem + L::OFF_PLANE;
    int32_t* ring = reinterpret_cast<int32_t*>(smem + L::OFF_DRING);
    int32_t* desc = reinterpret_cast<int32_t*>(smem + L::OFF_DESC);
    int32_t* claim = reinterpret_cast<int32_t*>(smem + L::OFF_CLAIM);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nk = p.K / BK;
    constexpr int logical_rows = T2 ? BM_T2 : BM;
    const int dense_nsb = (int)ceil_blocks(p.rows_x, logical_rows);
    const int total_items = DENSE ? dense_nsb * p.k_split * p.n_blocks : routed_items(p.item_off[p.E], p.n_blocks);
    unsigned gc = 0;          // global chunk counter: the B stage is gc & 1, the A slot gc & 3
    unsigned item_idx = 0;    // the descriptor slot is item_idx & 1

    if (tid < PRODUCER_THREADS) {
        // ------------------------------------------------------------ producers
        // Decode role: warp w decodes half dh = w >> 2, tuple pairs s2 =
        // 8 (w & 3) .. + 7 (lane & 7), at the 16 columns of instruction slot kg =
        // lane >> 3.  Copy role: thread (ih, icol, iq) issues column icol's
        // half-ih words (two threads per column) and, for iq = 1, its history.
        const int w = tid >> 5;
        const int dh = w >> 2;
        const int kg = lane >> 3;
        const int s2 = 8 * (w & 3) + (lane & 7);
        const int ih = tid >> 7;
        const int icol = (tid >> 1) & (BK - 1);
        const int iq = tid & 1;
        int last_e = -1;
        for (;;) {
            bar_sync(BAR_PROD, PRODUCER_THREADS);   // every producer is done with the last item's smem
            if (tid == 0) claim[0] = atomicAdd(p.counter, 1);
            bar_sync(BAR_PROD, PRODUCER_THREADS);
            const int item = claim[0];
            const int slot = item_idx & 1;
            if (item >= total_items) {
                // Drain this reused FULL phase before publishing termination,
                // as the value/E4M3 persistent producer does (#855).
                if (gc >= 2) bar_sync(BAR_EMPTY0 + (gc & 1), THREADS);
                if (tid == 0) desc[slot * 8 + 0] = -1;
                __threadfence_block();
                bar_arrive(BAR_FULL0 + (gc & 1), THREADS);
                // PTX griddepcontrol: a dependent of a grid that issues
                // launch_dependents uses wait, which returns once the grids it
                // depends on have completed and their memory is visible. One
                // thread of block 0 waits after its last item, so class c
                // completes after class c - 1, and a normal launch after the
                // last class orders after every class (tessera#2734). In a
                // launch with no programmatic dependency it returns at once.
                if constexpr (!DENSE) {
                    if (tid == 0 && blockIdx.x == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
                }
                return;
            }
            int e, nb, sb, pos0, mb, kc0, nkc, ks;
            if constexpr (DENSE) {
                const int per_nb = dense_nsb * p.k_split;
                nb = item / per_nb;
                const int rem = item - nb * per_nb;
                sb = rem / p.k_split;
                ks = rem - sb * p.k_split;
                e = 0;
                pos0 = sb * logical_rows;
                mb = min(logical_rows, p.rows_x - pos0);
                kc0 = (int)(((long)ks * nk) / p.k_split);
                nkc = (int)(((long)(ks + 1) * nk) / p.k_split) - kc0;
            } else {
                const int sbg = item / p.n_blocks;
                int lo = 0, hi = p.E;
                while (hi - lo > 1) {
                    const int mid = lo + (hi - lo) / 2;
                    if (p.item_off[mid] <= sbg) lo = mid; else hi = mid;
                }
                e = lo;
                const int nsb = p.item_off[e + 1] - p.item_off[e];
                const int local = item - p.item_off[e] * p.n_blocks;
                nb = local / nsb;
                sb = local - nb * nsb;
                pos0 = p.offsets[e] + sb * logical_rows;
                mb = min(logical_rows, p.offsets[e + 1] - pos0);
                kc0 = 0;
                nkc = nk;
                ks = 0;
            }
            if (tid == 0) {
                desc[slot * 8 + 0] = e;
                desc[slot * 8 + 1] = nb;
                desc[slot * 8 + 2] = sb;
                desc[slot * 8 + 3] = pos0;
                desc[slot * 8 + 4] = mb;
                desc[slot * 8 + 5] = kc0;
                desc[slot * 8 + 6] = nkc;
                desc[slot * 8 + 7] = ks;
            }
            // Each code table, 16 KB: on the CTA's first item, and on an
            // expert change when that table has one row per expert.
            {
                const bool moved = e != last_e;
                if (last_e < 0 || (moved && p.codes_stride0 != 0)) {
                    const uint8_t* t0 = p.codes0 + e * p.codes_stride0;
                    for (int i = tid; i < TABLE_BYTES / 16; i += PRODUCER_THREADS)
                        cp_async16(smem + L::OFF_TABLES + 16 * i, t0 + 16 * i);
                }
                if (MODE != 2 && !p.gate_up_shared && (last_e < 0 || (moved && p.codes_stride1 != 0))) {
                    const uint8_t* t1 = p.codes1 + e * p.codes_stride1;
                    for (int i = tid; i < TABLE_BYTES / 16; i += PRODUCER_THREADS)
                        cp_async16(smem + T1_OFF + 16 * i, t1 + 16 * i);
                }
                last_e = e;
            }
            // Half h reads rows nh0 .. nh0 + 127 of its projection (down: the
            // two halves of one 256-row block; gate/up: the same 128 rows of
            // two projections): tile g, 64-tuple index t64 within it.
            const int n0 = (MODE == 2) ? nb * BN : nb * HALF_ROWS;
            const int32_t* tbase_h[2];
            int g_h[2], t64_h[2], pieces_h[2];
            const int32_t* init_h[2];
            int hasinit_h[2];
            RunPair rp_h[2];
            const int32_t* desc_h[2];
            const uint8_t* plane_h[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nh0 = (MODE == 2) ? n0 + HALF_ROWS * h : n0;
                const bool second = (MODE != 2) && h == 1;
                const int g = nh0 / TILE_WROWS;
                g_h[h] = g;
                t64_h[h] = (nh0 - g * TILE_WROWS) / HALF_ROWS;
                // Tile g's pieces: PIECES_PER_TILE, or fewer in a cut last tile.
                pieces_h[h] = min(PIECES_PER_TILE, (p.rows_p - g * TILE_TUPLES) / HALF_T);
                tbase_h[h] = (second ? p.words1 : p.words0) + (long)e * p.words_stride + (long)g * p.tile_words;
                init_h[h] = (second ? p.init1 : p.init0) + (long)e * p.K;
                hasinit_h[h] = (second ? p.has_init1 : p.has_init0)[e];
                rp_h[h] = load_runs(second ? p.runs1 : p.runs0, e);
                desc_h[h] = (second ? p.desc1 : p.desc0) + (long)e * nk * DESC_WORDS;
                plane_h[h] = (second ? p.plane1 : p.plane0) + (long)e * p.plane_stride + (nh0 >> 1);
            }
            // The run pair must tile K and tile_words, its rates adjacent, and
            // gate and up must carry one pair -- the instantiation's (see the
            // other families' check; ``pair_of``).  A mismatch would address
            // outside the expert's words, so it traps rather than reads.
            if (tid == 0) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const RunPair& rp = rp_h[h];
                    if (rp.r_lo != RL || (rp.n_hi > 0) != TWO
                        || rp.n_lo + rp.n_hi != p.K
                        || 16 * (rp.n_lo * rp.r_lo + rp.n_hi * rp.r_hi) != p.tile_words
                        || rp.r_lo < RATE_MIN || rp.r_lo > RATE_MAX
                        || slot_words_for_rate(rp.r_lo) > SW
                        || (rp.n_hi > 0 && (rp.r_hi != rp.r_lo + 1 || rp.r_hi > RATE_MAX
                                            || rp.w_hi != 16 * rp.n_lo * rp.r_lo
                                            || slot_words_for_rate(rp.r_hi) > SW)))
                        __trap();
                }
                if (rp_h[1].r_lo != rp_h[0].r_lo || rp_h[1].n_lo != rp_h[0].n_lo || rp_h[1].n_hi != rp_h[0].n_hi)
                    __trap();
            }
            const int n_lo = rp_h[0].n_lo;
            const int w_hi = rp_h[0].w_hi;
            // The A rows this thread copies: threads 0..127 one 16-byte half of
            // row tid >> 1's codes, threads 128..191 row tid - 128's scales.
            // A row past the superblock is not copied: its accumulator row is
            // never stored, and rows of the instruction are independent.
            long arow = -1;
            {
                const int physical = (tid < 128) ? (tid >> 1) : (tid - 128);
                const int r = T2 ? 8 * (physical >> 4) + (physical & 7) : physical;
                if (tid < 192 && r < mb) {
                    const int pos = pos0 + r;
                    if constexpr (DENSE) {
                        arow = pos;
                    } else {
                        const int flat = p.flat_sorted[pos];
                        arow = input_row(pos, flat, p);
                    }
                    if constexpr (T2) arow += ((physical >> 3) & 1) * (long)p.rows_x;
                }
            }
            // The copy role's half, selected once so the per-half values stay
            // in registers.
            const int32_t* tbase_i = ih ? tbase_h[1] : tbase_h[0];
            const int t64_i = ih ? t64_h[1] : t64_h[0];
            const int g_i = ih ? g_h[1] : g_h[0];
            const int pieces_i = ih ? pieces_h[1] : pieces_h[0];
            const int32_t* init_i = ih ? init_h[1] : init_h[0];
            const int hasinit_i = ih ? hasinit_h[1] : hasinit_h[0];
            // The decode role's half: its table, its LUT (16 bytes, once per
            // item) and its odd-rate slot offsets.
            const int t64_d = dh ? t64_h[1] : t64_h[0];
            const uint4 lut = *reinterpret_cast<const uint4*>(
                ((MODE != 2 && dh) ? p.lut1 : p.lut0) + (long)e * 16);
            // The plane copies use up to 32 threads. Group tid >> 3, half
            // (tid >> 2) & 1, 16-byte part tid & 3 of that half's 64 bytes.
            const uint8_t* plane_src = nullptr;
            if constexpr (!COARSE_SCALE) {
                if (tid < 32) {
                    const int grp = tid >> 3, hh = (tid >> 2) & 1;
                    plane_src = (hh ? plane_h[1] : plane_h[0]) + (long)grp * (p.N >> 1) + 16 * (tid & 3);
                    // A dense projection's rows may end inside the item's block
                    // (the host admits N % 32 == 0).  A 16-byte part holds 32 rows;
                    // one wholly past N is not read (the last group's would run
                    // off the plane), so those B rows keep a stale scale, and no
                    // output row reads them: the epilogue writes rows below N only.
                    if (DENSE && n0 + HALF_ROWS * hh + 32 * (tid & 3) >= p.N) plane_src = nullptr;
                }
            } else {
                const int s = p.scale_shift;
                const int plane_threads = 32 >> (s < 2 ? s : 2);
                if (tid < plane_threads) {
                    const int grp = tid >> 3, hh = (tid >> 2) & 1;
                    plane_src = (hh ? plane_h[1] : plane_h[0]) + (long)grp * (p.N >> 1) + 16 * (tid & 3);
                    if (DENSE && n0 + HALF_ROWS * hh + 32 * (tid & 3) >= p.N) plane_src = nullptr;
                }
            }

            auto run = [&]() {
                auto dsc_of = [&](int kc, int h, bool from_ring) -> const int32_t* {
                    if (from_ring)
                        return ring + (kc % DRING_STAGES) * L::DRING_STAGE + ((MODE == 2) ? 0 : h) * DESC_WORDS;
                    return ((MODE != 2 && h) ? desc_h[1] : desc_h[0]) + (long)kc * DESC_WORDS;
                };
                // Chunk kc's descriptors into the ring (two-run units only).
                auto issue_desc = [&](int kc) {
                    if constexpr (TWO) {
                        const int t = tid - 32;
                        if (t >= 0 && t < L::PROJ)
                            cp_async16(ring + (kc % DRING_STAGES) * L::DRING_STAGE + t * DESC_WORDS,
                                       (t ? desc_h[1] : desc_h[0]) + (long)kc * DESC_WORDS);
                    }
                };
                // Chunk kc's words, stream history and scale-plane nibbles into
                // word stage kc % WSTAGES.
                auto issue_words = [&](int kc, bool from_ring) {
                    const ColMap4 c = col_map4<RL, TWO>(dsc_of(kc, ih, from_ring), n_lo, w_hi, kc, icol);
                    // A column holds 2 * rate words per piece of its tile.  cw0 is a
                    // multiple of 16, so the shift is exact and the product is at most cw0.
                    const int32_t* col = tbase_i + (c.cw0 >> 3) * pieces_i;
                    int32_t* slotp = Ws + (kc % WSTAGES) * W_STAGE + (ih * (BK / 16) + (icol >> 4)) * GI
                                     + (icol & 15) * SS;
                    const int wr0 = 2 * c.rate * t64_i;
                    if constexpr (TWO) {
                        if (c.rate == RL) copy_half<RL>(slotp + SLOT_PAD, col + wr0, t64_i, iq);
                        else copy_half<RL + 1>(slotp + SLOT_PAD, col + wr0, t64_i, iq);
                    } else {
                        copy_half<RL>(slotp + SLOT_PAD, col + wr0, t64_i, iq);
                    }
                    if (iq) {
                        const int32_t* hs = nullptr;
                        if (wr0 > 0) hs = col + wr0 - 1;
                        else if (g_i > 0) hs = tbase_i + c.cw0 + 16 * c.rate - 1 - p.tile_words;
                        else if (hasinit_i) hs = init_i + c.p;
                        if (hs) cp_async4(slotp + SLOT_PAD - 1, hs);
                        else slotp[SLOT_PAD - 1] = 0;
                    }
                    if constexpr (!COARSE_SCALE) {
                        if (tid < 32 && (!DENSE || plane_src != nullptr))
                            cp_async16(Pl + (kc % WSTAGES) * PLANE_STAGE + 16 * tid, plane_src + (long)kc * 2 * p.N);
                    } else {
                        const int s = p.scale_shift;
                        const int plane_threads = 32 >> (s < 2 ? s : 2);
                        if (tid < plane_threads && (!DENSE || plane_src != nullptr)) {
                            // K128 and K256 share one group across two or four chunks.
                            const int64_t off = s <= 2 ? int64_t(kc) * ((int64_t(2) * p.N) >> s)
                                                      : int64_t(kc >> (s - 2)) * (p.N >> 1);
                            cp_async16(Pl + (kc % WSTAGES) * PLANE_STAGE + 16 * tid, plane_src + off);
                        }
                    }
                };
                // Chunk kc's A codes and scales into A slot ``aslot``.
                auto issue_a = [&](int kc, int aslot) {
                    if (arow < 0) return;
                    uint8_t* A = As + aslot * A_SLOT;
                    if (tid < 128) {
                        const int row = tid >> 1, part = tid & 1;
                        cp_async16(A + row * A_ROW + ((part ^ ((row >> 2) & 1)) << 4),
                                   p.x + arow * (long)(p.K >> 1) + kc * A_ROW + 16 * part);
                    } else {
                        cp_async4(A + BM * A_ROW + (tid - 128) * A_SF, p.sfa + arow * (long)(p.K >> 4) + kc * A_SF);
                    }
                };
                // Exactly issue_a's packed-code / linear-UE4M3 addresses.
                // Callers bound kc to this item's chunks; arow excludes every
                // partial-superblock tail. These hints write no data, retain no
                // pointer beyond the launch, and do not change cp.async timing.
                auto prefetch_a = [&](int kc) {
                    if (arow < 0) return;
                    if (tid < 128)
                        prefetch_l1(p.x + arow * (long)(p.K >> 1) + kc * A_ROW + 16 * (tid & 1));
                    else
                        prefetch_l1(p.sfa + arow * (long)(p.K >> 4) + kc * A_SF);
                };
                // Chunk kc's decode into B stage ``stage``: two tuples (rows
                // 4 s2 .. + 3 of half dh) at the 16 columns of group kg, from
                // table ``TOFF`` (a compile-time offset: the lookups address
                // shared memory with an immediate).
                auto decode = [&](auto toff, int kc, int stage, uint32_t m16) {
                    constexpr int TOFF = decltype(toff)::value;
                    const uint8_t* T = smem + L::OFF_TABLES + TOFF;
                    const int32_t* area = Ws + (kc % WSTAGES) * W_STAGE + (dh * (BK / 16) + kg) * GI + SLOT_PAD;
                    uint32_t bt[2][16];
                    if constexpr (!TWO) {
                        // A one-run stack: the window's word and shift are this
                        // thread's constants (see ``states2`` in the oracle's
                        // header): tuples 2 s2 and 2 s2 + 1 end at stream bits
                        // (2 s2 + 1) R and (2 s2 + 2) R of the half, so one
                        // 32-bit read from bit (2 s2 + 1) R - 14 serves both.
                        // At the half's last pair (s2 = 31) the read's low
                        // 32 - 14 - R bits reach one word past the half:
                        // a word this chunk's copy did not write (the
                        // slot's spare words, the next slot's pad or the
                        // group's), inside the stage, and its bits are
                        // shifted out.
                        constexpr int SH1 = 32 - WINDOW_BITS - RL;
                        const int oo = ((RL & 1) & (t64_d & 1)) << 1;       // see copy_half
                        const int x0 = (2 * s2 + 1) * RL + 32 - WINDOW_BITS;
                        const int32_t* Wt = area + oo + (x0 >> 5);
                        const int sh = x0 & 31;
                        #pragma unroll
                        for (int cc = 0; cc < 16; ++cc) {
                            const uint32_t z = __funnelshift_l((uint32_t)Wt[cc * SS], (uint32_t)Wt[cc * SS - 1], sh);
                            bt[0][cc] = T[z >> (32 - WINDOW_BITS)];
                            bt[1][cc] = T[(z >> SH1) & (TABLE_ENTRIES - 1)];
                        }
                    } else {
                        const int t_odd = t64_d & 1;
                        #pragma unroll
                        for (int cc = 0; cc < 16; ++cc) {
                            const int hi = (m16 >> cc) & 1;
                            const int rate = RL + hi;
                            const int oo = ((rate & 1) & t_odd) << 1;
                            const int x0 = (2 * s2 + 1) * rate + 32 - WINDOW_BITS + 32 * oo;
                            const int32_t* W = area + cc * SS + (x0 >> 5);
                            const uint32_t z = __funnelshift_l((uint32_t)W[0], (uint32_t)W[-1], x0 & 31);
                            bt[0][cc] = T[z >> (32 - WINDOW_BITS)];
                            bt[1][cc] = T[(z >> (32 - WINDOW_BITS - rate)) & (TABLE_ENTRIES - 1)];
                        }
                    }
                    uint8_t* B = Bs + stage * B_STAGE;
                    uint8_t* SF = Sfb + stage * SFB_STAGE;
                    // The rows' B-tile positions: gate/up interleaves gate and
                    // up by 32 rows, so each consumer warp's 64 B rows hold 32
                    // gate rows and the same 32 up rows (the SwiGLU pairs them
                    // in registers); down/dense keeps row order.
                    auto brow_of = [&](int nl) -> int {
                        return (MODE == 2) ? HALF_ROWS * dh + nl : 64 * (nl >> 5) + 32 * dh + (nl & 31);
                    };
                    const int kh = kg >> 1;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t r0[2], r1[2];
                        rows2(&bt[u][0], r0[0], r1[0]);
                        rows2(&bt[u][8], r0[1], r1[1]);
                        const int n_a = brow_of(4 * s2 + 2 * u);
                        const int n_b = brow_of(4 * s2 + 2 * u + 1);
                        *reinterpret_cast<uint2*>(B + b_row_off(n_a) + b_unit(n_a, kh) + 8 * (kg & 1)) =
                            make_uint2(r0[0], r0[1]);
                        *reinterpret_cast<uint2*>(B + b_row_off(n_b) + b_unit(n_b, kh) + 8 * (kg & 1)) =
                            make_uint2(r1[0], r1[1]);
                    }
                    // The four rows' scales for instruction slot kg
                    // (row 4 s2 in the high nibble of the first byte), through
                    // the unit's UE4M3 table.
                    if constexpr (!COARSE_SCALE) {
                        const uint32_t pn = *reinterpret_cast<const uint16_t*>(
                            Pl + (kc % WSTAGES) * PLANE_STAGE + (kg * 2 + dh) * (HALF_ROWS / 2) + 2 * s2);
                        SF[brow_of(4 * s2 + 0) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 4) & 15u);
                        SF[brow_of(4 * s2 + 1) * 4 + kg] = (uint8_t)lut_byte(lut, pn & 15u);
                        SF[brow_of(4 * s2 + 2) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 12) & 15u);
                        SF[brow_of(4 * s2 + 3) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 8) & 15u);
                    } else {
                        const int sg = kg >> p.scale_shift;
                        const uint32_t pn = *reinterpret_cast<const uint16_t*>(
                            Pl + (kc % WSTAGES) * PLANE_STAGE + (sg * 2 + dh) * (HALF_ROWS / 2) + 2 * s2);
                        SF[brow_of(4 * s2 + 0) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 4) & 15u);
                        SF[brow_of(4 * s2 + 1) * 4 + kg] = (uint8_t)lut_byte(lut, pn & 15u);
                        SF[brow_of(4 * s2 + 2) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 12) & 15u);
                        SF[brow_of(4 * s2 + 3) * 4 + kg] = (uint8_t)lut_byte(lut, (pn >> 8) & 15u);
                    }
                };
                auto decode_chunk = [&](int kc, int stage, uint32_t m16) {
                    if (MODE != 2 && dh && !p.gate_up_shared)
                        decode(std::integral_constant<int, T1_OFF - L::OFF_TABLES>{}, kc, stage, m16);
                    else
                        decode(std::integral_constant<int, 0>{}, kc, stage, m16);
                };
                // The decode's 16 columns' high-rate bits (two-run units): the
                // decode half's projection's mask, group kg.
                auto mask_of = [&](int kc) -> uint32_t {
                    if constexpr (TWO) {
                        const int32_t* d = dsc_of(kc, dh, true);
                        return ((uint32_t)d[kg >> 1] >> (16 * (kg & 1))) & 0xFFFFu;
                    } else {
                        return 0u;
                    }
                };

                // The schedule (the other families' descriptor-ring schedule,
                // at three word stages): chunks kc0 and kc0 + 1's descriptors
                // are stored directly and their words map from the global
                // descriptors; group 0 carries chunk kc0's words, history,
                // plane and A and chunk kc0 + 2's descriptors, group 1 chunk
                // kc0 + 1's and kc0 + 3's, and the group iteration kc commits
                // carries chunk kc + 2's and kc + 4's.  The A slots of chunks
                // kc0 and kc0 + 1 are those of chunks gc - 4 and gc - 3, which
                // the consumers released before the producers' last EMPTY wait.
                if constexpr (TWO) {
                    const int t = tid - 32;
                    if (t >= 0 && t < L::PROJ) {
                        const int32_t* src = (t ? desc_h[1] : desc_h[0]) + (long)kc0 * DESC_WORDS;
                        #pragma unroll
                        for (int c = 0; c < 2; ++c)
                            if (c < nkc)
                                *reinterpret_cast<int4*>(ring + ((kc0 + c) % DRING_STAGES) * L::DRING_STAGE
                                                         + t * DESC_WORDS) =
                                    *reinterpret_cast<const int4*>(src + c * DESC_WORDS);
                    }
                }
                issue_words(kc0, false);
                issue_a(kc0, gc & 3);
                if (nkc > 2) issue_desc(kc0 + 2);
                cp_async_commit();                     // group 0
                if (nkc > 1) { issue_words(kc0 + 1, false); issue_a(kc0 + 1, (gc + 1) & 3); }
                if (nkc > 3) issue_desc(kc0 + 3);
                cp_async_commit();                     // group 1
                if constexpr (TWO) bar_sync(BAR_PROD, PRODUCER_THREADS);   // chunks kc0, kc0 + 1's descriptors
                uint32_t m_cur = mask_of(kc0), m_nxt = 0;
                if constexpr (PREFETCH_A) {
                    #pragma unroll
                    for (int d = 2; d < A_PREFETCH; ++d)
                        if (d < nkc) prefetch_a(kc0 + d);
                }
                for (int ic = 0; ic < nkc; ++ic, ++gc) {
                    const int kc = kc0 + ic;
                    if (ic + 1 < nkc) m_nxt = mask_of(kc + 1);
                    if constexpr (PREFETCH_A) {
                        if (ic + A_PREFETCH < nkc) prefetch_a(kc + A_PREFETCH);
                    }
                    cp_async_wait<1>();                // chunk kc's group has landed ...
                    bar_sync(BAR_PROD, PRODUCER_THREADS);   // ... for every producer; stage (kc - 1) is free
                    if (ic + 2 < nkc) issue_words(kc + 2, TWO);
                    if (ic + 4 < nkc) issue_desc(kc + 4);
                    const int stage = gc & 1;
                    if (gc >= 2) bar_sync(BAR_EMPTY0 + stage, THREADS);   // chunk gc - 2 consumed
                    if (ic + 2 < nkc) issue_a(kc + 2, (gc + 2) & 3);     // chunk gc - 2's A slot
                    cp_async_commit();
                    decode_chunk(kc, stage, m_cur);
                    bar_arrive(BAR_FULL0 + stage, THREADS);
                    m_cur = m_nxt;
                }
            };
            run();
            ++item_idx;
        }
    } else {
        // ------------------------------------------------------------ consumers
        // Warp (mw, nw): A rows 32 mw .. + 31 of the superblock, B rows 64 nw
        // .. + 63 of the item (gate/up: 32 gate rows then the same 32 up rows).
        const int cw = (tid - PRODUCER_THREADS) >> 5;
        const int mw = cw >> 2;
        const int nw = cw & 3;
        for (;;) {
            const int slot = item_idx & 1;
            int stage = gc & 1;
            bar_sync(BAR_FULL0 + stage, THREADS);
            const int e = desc[slot * 8 + 0];
            if (e < 0) return;
            const int nb = desc[slot * 8 + 1];
            const int pos0 = desc[slot * 8 + 3];
            const int mb = desc[slot * 8 + 4];
            const int nkc = desc[slot * 8 + 6];
            const int ks = desc[slot * 8 + 7];
            // This warp's 16-row blocks that hold a route; a block wholly past
            // ``mb`` is never stored, so its loads and MMAs are skipped (the
            // branch is warp-uniform, and a live row sees the same MMAs).
            const int live = min(MI, max(0, ((T2 ? 2 * mb : mb) - WROWS * mw + 15) >> 4));
            float acc[MI][8][4] = {};
            for (int ic = 0; ic < nkc; ++ic, ++gc) {
                stage = gc & 1;
                if (ic > 0) bar_sync(BAR_FULL0 + stage, THREADS);
                if (live > 0) {
                    const uint8_t* A = As + (gc & 3) * A_SLOT;
                    const uint8_t* B = Bs + stage * B_STAGE;
                    const uint8_t* SF = Sfb + stage * SFB_STAGE;
                    uint32_t a[MI][4], sfa[MI];
                    #pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        if (mi >= live) break;
                        const int row = WROWS * mw + 16 * mi + 8 * ((lane >> 3) & 1) + (lane & 7);
                        ldmatrix_x4(a[mi], A + row * A_ROW + (((lane >> 4) ^ ((row >> 2) & 1)) << 4));
                        sfa[mi] = *reinterpret_cast<const uint32_t*>(
                            A + BM * A_ROW + (WROWS * mw + 16 * mi + (lane >> 2) + 8 * (lane & 1)) * A_SF);
                    }
                    #pragma unroll
                    for (int tp = 0; tp < 4; ++tp) {
                        // rows 64 nw + 16 tp .. + 15: matrices (rows 0-7, k 0-31),
                        // (0-7, 32-63), (8-15, 0-31), (8-15, 32-63)
                        const int mt = lane >> 3;
                        const int n = 64 * nw + 16 * tp + (lane & 7) + 8 * (mt >> 1);
                        uint32_t r[4];
                        ldmatrix_x4(r, B + b_row_off(n) + b_unit(n, mt & 1));
                        const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SF + (64 * nw + 16 * tp + (lane >> 2)) * 4);
                        const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SF + (64 * nw + 16 * tp + 8 + (lane >> 2)) * 4);
                        const uint32_t b0[2] = {r[0], r[1]};
                        const uint32_t b1[2] = {r[2], r[3]};
                        #pragma unroll
                        for (int mi = 0; mi < MI; ++mi) {
                            if (mi >= live) break;
                            mma_fp4(acc[mi][2 * tp], a[mi], b0, sfa[mi], s0);
                            mma_fp4(acc[mi][2 * tp + 1], a[mi], b1, sfa[mi], s1);
                        }
                    }
                }
                bar_arrive(BAR_EMPTY0 + stage, THREADS);
            }
            // ------------------------------------------------------ epilogue
            // acc[mi][t][2 hr + c]: A row 32 mw + 16 mi + 8 hr + (lane >> 2),
            // B row 64 nw + 8 t + 2 (lane & 3) + c.  Gate/up: tile t < 4 is gate
            // row 32 nw + 8 t + ..., tile t + 4 the same up row.
            const int q4 = lane & 3;
            const float rat0 = p.ratio0[e];
            const float rat1 = (MODE == 2) ? rat0 : p.ratio1[e];
            uint16_t* out = reinterpret_cast<uint16_t*>(p.out);
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                #pragma unroll
                for (int hr = 0; hr < (T2 ? 1 : 2); ++hr) {
                    const int r = (WROWS * mw + 16 * mi) / (T2 ? 2 : 1) + 8 * hr + (lane >> 2);
                    if (r >= mb) continue;
                    const int pos = pos0 + r;
                    const int flat = DENSE ? pos : p.flat_sorted[pos];
                    if constexpr (T2 && SPLIT) {
                        float2* part = reinterpret_cast<float2*>(p.partial) + ((long)ks * p.rows_x + pos) * p.N;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            long col = (long)nb * BN + 64 * nw + 8 * t + 2 * q4;
                            if (col >= p.N) continue;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                part[col + c] = make_float2(acc[mi][t][c], acc[mi][t][2 + c]);
                        }
                    } else if constexpr (T2) {
                        const int ar = DENSE ? pos : input_row(pos, flat, p);
                        double inv0 = __drcp_rn(double(p.globals[ar]));
                        double inv1 = __drcp_rn(double(p.globals[(long)p.rows_x + ar]));
                        double rw = 1.;
                        if constexpr (MODE == 2)
                            rw = !DENSE && p.mul_weight ? p.rw_sorted[pos] : 1.;
                        // Select one register fragment at a time. Unrolling its FP64 epilogue spills on SM121.
                        #pragma unroll 1
                        for (int t = 0; t < (MODE == 0 ? 4 : 8); ++t) {
                            float4 dots{}, up{};
                            #pragma unroll
                            for (int tile = 0; tile < (MODE == 0 ? 4 : 8); ++tile) {
                                if (t == tile) {
                                    dots = make_float4(acc[mi][tile][0], acc[mi][tile][1],
                                                       acc[mi][tile][2], acc[mi][tile][3]);
                                    if constexpr (MODE == 0)
                                        up = make_float4(acc[mi][tile + 4][0], acc[mi][tile + 4][1],
                                                         acc[mi][tile + 4][2], acc[mi][tile + 4][3]);
                                }
                            }
                            long col = MODE == 2 ? (long)nb * BN + 64 * nw + 8 * t + 2 * q4
                                : (long)(t >> 2) * p.inter + (long)nb * HALF_ROWS + 32 * nw + 8 * (t & 3) + 2 * q4;
                            if (DENSE && col >= p.N) continue;
                            uint32_t pair = 0;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                uint16_t y = paired_bits(c ? dots.y : dots.x, c ? dots.w : dots.z,
                                    t < 4 ? rat0 : rat1, inv0, inv1, rw, p.executed, col == 0 && c == 0);
                                if constexpr (MODE == 0) {
                                    uint16_t u = paired_bits(c ? up.y : up.x, c ? up.w : up.z,
                                                             rat1, inv0, inv1, 1., nullptr, false);
                                    y = swiglu_bits(bf16_bits_to_f32(y), bf16_bits_to_f32(u), p.limit);
                                }
                                pair |= uint32_t(y) << (16 * c);
                            }
                            long row = MODE == 0 ? pos : flat;
                            *reinterpret_cast<uint32_t*>(out + row * p.out_stride + col) = pair;
                        }
                    } else if constexpr (SPLIT) {
                        float* part = p.partial + ((long)ks * p.rows_x + pos) * p.N + nb * BN;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (nb * BN + 64 * nw + 8 * t >= p.N) continue;   // past a dense N % 256
                            *reinterpret_cast<float2*>(part + 64 * nw + 8 * t + 2 * q4) =
                                make_float2(acc[mi][t][2 * hr], acc[mi][t][2 * hr + 1]);
                        }
                    } else if constexpr (MODE == 0) {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            uint32_t wv = 0;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const float g = __fmul_rn(acc[mi][t][2 * hr + c], rat0);
                                const float u = __fmul_rn(acc[mi][t + 4][2 * hr + c], rat1);
                                wv |= (uint32_t)swiglu_bits(g, u, p.limit) << (16 * c);
                            }
                            const long col = (long)nb * HALF_ROWS + 32 * nw + 8 * t + 2 * q4;
                            *reinterpret_cast<uint32_t*>(out + (long)pos * p.out_stride + col) = wv;
                        }
                    } else if constexpr (MODE == 1) {
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const float rat = (t < 4) ? rat0 : rat1;
                            uint32_t wv = 0;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                wv |= (uint32_t)bf16_bits_rn(__fmul_rn(acc[mi][t][2 * hr + c], rat)) << (16 * c);
                            const long col = (long)(t >> 2) * p.inter + (long)nb * HALF_ROWS + 32 * nw
                                             + 8 * (t & 3) + 2 * q4;
                            *reinterpret_cast<uint32_t*>(out + (long)flat * p.out_stride + col) = wv;
                        }
                    } else {
                        const float rw = (!DENSE && p.mul_weight) ? p.rw_sorted[pos] : 1.f;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            uint32_t wv = 0;
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                float y = __fmul_rn(acc[mi][t][2 * hr + c], rat0);
                                if (!DENSE && p.mul_weight) y = __fmul_rn(y, rw);
                                wv |= (uint32_t)bf16_bits_rn(y) << (16 * c);
                            }
                            const long col = (long)nb * BN + 64 * nw + 8 * t + 2 * q4;
                            if (DENSE && col >= p.N) continue;                // past a dense N % 256
                            *reinterpret_cast<uint32_t*>(out + (long)flat * p.out_stride + col) = wv;
                        }
                    }
                }
            }
            ++item_idx;
        }
    }
}

// DENSE && SPLIT: out[m, n] = bf16( (sum_{s < S} partial[s, m, n]) * ratio ),
// the sum in fixed split order in fp32, then the unsplit epilogue's one fp32
// multiply and one rounding.
__global__ void dense_reduce_fp4_kernel(const float* __restrict__ partial, const float* __restrict__ ratio,
                                        uint16_t* __restrict__ out, long out_stride, int S, long M, long N) {
    const long quad = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long quads_per_row = N / 4;
    if (quad >= M * quads_per_row) return;
    const long m = quad / quads_per_row;
    const long n = (quad - m * quads_per_row) * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < S; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(partial + ((long)s * M + m) * N + n);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    const float r = ratio[0];
    uint2 o;
    o.x = bf16_bits_rn(__fmul_rn(acc.x, r)) | ((uint32_t)bf16_bits_rn(__fmul_rn(acc.y, r)) << 16);
    o.y = bf16_bits_rn(__fmul_rn(acc.z, r)) | ((uint32_t)bf16_bits_rn(__fmul_rn(acc.w, r)) << 16);
    *reinterpret_cast<uint2*>(out + m * out_stride + n) = o;
}

__global__ void dense_reduce_t2(Params p) {
    const long quad = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (quad >= (long)p.rows_x * (p.N / 4)) return;
    const long m = quad / (p.N / 4), n = quad * 4 - m * p.N;
    const double inv0 = __drcp_rn(double(p.globals[m]));
    const double inv1 = __drcp_rn(double(p.globals[p.rows_x + m]));
    auto partial = reinterpret_cast<const float2*>(p.partial);
    auto out = static_cast<uint16_t*>(p.out);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float2 acc = make_float2(0, 0);
        for (int s = 0; s < p.k_split; ++s) {
            float2 v = partial[((long)s * p.rows_x + m) * p.N + n + c];
            acc.x += v.x;
            acc.y += v.y;
        }
        out[m * p.out_stride + n + c] = paired_bits(acc.x, acc.y, p.ratio0[0], inv0, inv1, 1.,
                                                     p.executed, n + c == 0);
    }
}

template <int MODE, bool DENSE, bool SPLIT, int RL, bool TWO>
void launch_pair(const Params& p, int grid, cudaStream_t stream, bool two_terms = false, bool pdl = false) {
    const int smem = smem_bytes(MODE, p.slot_words, p.gate_up_shared);
    auto submit = [&](auto terms, auto coarse) {
        constexpr bool t2 = decltype(terms)::value;
        constexpr bool coarse_scale = decltype(coarse)::value;
        // Opt in at the two-table size, as the LUT launcher does.
        opt_in_smem<routed_fused_fp4_kernel<MODE, DENSE, SPLIT, RL, TWO, t2, coarse_scale>>(smem_bytes(MODE, p.slot_words));
        if (!pdl) {
            routed_fused_fp4_kernel<MODE, DENSE, SPLIT, RL, TWO, t2, coarse_scale><<<grid, THREADS, smem, stream>>>(p);
            return;
        }
        // Start while the previous class launch runs (tessera#2734).
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(grid);
        config.blockDim = dim3(THREADS);
        config.dynamicSmemBytes = smem;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config, routed_fused_fp4_kernel<MODE, DENSE, SPLIT, RL, TWO, t2, coarse_scale>, p));
    };
    auto dispatch = [&](auto terms) {
        if (p.scale_shift == 0) submit(terms, std::false_type{});
        else submit(terms, std::true_type{});
    };
    if (two_terms) dispatch(std::true_type{}); else dispatch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MODE, bool DENSE = false, bool SPLIT = false, bool T2 = false>
void launch(const Params& p, int grid, cudaStream_t stream, bool pdl = false) {
    const PairKey k = pair_of(p.tile_words, p.K);
    switch (k.two ? RATE_MAX + k.r_lo : k.r_lo) {
#define TESSERA_ROUTED_FUSED_FP4_PAIR(R, T)                                                    \
        case (T ? RATE_MAX : 0) + R:                                                           \
            if constexpr (launch_decodes(MODE, R, T)) {                                        \
                launch_pair<MODE, DENSE, SPLIT, R, T>(p, grid, stream, T2, pdl);                   \
                return;                                                                        \
            }                                                                                  \
            break;
        TESSERA_ROUTED_FUSED_FP4_PAIR(1, false) TESSERA_ROUTED_FUSED_FP4_PAIR(2, false)
        TESSERA_ROUTED_FUSED_FP4_PAIR(3, false) TESSERA_ROUTED_FUSED_FP4_PAIR(4, false)
        TESSERA_ROUTED_FUSED_FP4_PAIR(5, false) TESSERA_ROUTED_FUSED_FP4_PAIR(6, false)
        TESSERA_ROUTED_FUSED_FP4_PAIR(7, false) TESSERA_ROUTED_FUSED_FP4_PAIR(8, false)
        TESSERA_ROUTED_FUSED_FP4_PAIR(1, true) TESSERA_ROUTED_FUSED_FP4_PAIR(2, true)
        TESSERA_ROUTED_FUSED_FP4_PAIR(3, true) TESSERA_ROUTED_FUSED_FP4_PAIR(4, true)
        TESSERA_ROUTED_FUSED_FP4_PAIR(5, true) TESSERA_ROUTED_FUSED_FP4_PAIR(6, true)
        TESSERA_ROUTED_FUSED_FP4_PAIR(7, true)
#undef TESSERA_ROUTED_FUSED_FP4_PAIR
        default: break;
    }
    TORCH_CHECK(false, "the E2M1 ", (MODE == 2 ? "down/dense" : "gate/up"), " launch does not decode the run pair (r_lo ",
                k.r_lo, (k.two ? ", two runs" : ", one run"), ") that tile_words ", p.tile_words, " fixes at K ", p.K);
}

constexpr int MAX_SCALE_SHIFT = 4;

int64_t scale_plane_bytes(int64_t K, int64_t N, int64_t scale_shift, const char* name) {
    TORCH_CHECK(scale_shift >= 0 && scale_shift <= MAX_SCALE_SHIFT, name, ": scale_shift must be in [0, 4], got ", scale_shift);
    const int64_t scale_k = int64_t(16) << scale_shift;
    TORCH_CHECK(K % scale_k == 0, name, ": K ", K, " must be a multiple of scale_group_k ", scale_k);
    return (N / 2) * (K >> (4 + scale_shift));
}

// The tensors one projection passes, checked by shape, dtype and alignment.
void check_projection(const torch::Tensor& words, const torch::Tensor& codes, const torch::Tensor& init,
                      const torch::Tensor& has_init, const torch::Tensor& plane, const torch::Tensor& lut,
                      const torch::Tensor& ratio, const torch::Tensor& runs, const torch::Tensor& dsc,
                      int64_t E, int64_t K, int64_t N, int64_t tile_words, int64_t rows_p, int64_t scale_shift, const char* name) {
    // rows_p tuples: whole tiles, then whole items up to N's last tuple and at most its whole tile.
    TORCH_CHECK(rows_p > 0 && rows_p % TAIL_TUPLES == 0 && 2 * rows_p >= N
                && rows_p <= ceil_blocks(N / 2, TILE_TUPLES) * TILE_TUPLES, name, ": rows_p ", rows_p,
                " must be a multiple of ", TAIL_TUPLES, " tuples holding the ", N / 2, " of the rows, within their last ",
                TILE_TUPLES, "-tuple tile");
    check_words(words, name, rows_p / TAIL_TUPLES * (tile_words / (TILE_TUPLES / TAIL_TUPLES)));
    TORCH_CHECK(words.size(0) == E, name, ": words must be [E, W]");
    TORCH_CHECK(codes.is_cuda() && codes.dim() == 2 && (codes.size(0) == 1 || codes.size(0) == E)
                && codes.size(1) == TABLE_BYTES && codes.scalar_type() == torch::kUInt8 && codes.is_contiguous()
                && reinterpret_cast<uintptr_t>(codes.data_ptr()) % 16 == 0,
                name, ": codes must be a 16-byte aligned uint8 [1 or E, ", TABLE_BYTES, "]");
    TORCH_CHECK(init.dim() == 2 && init.size(0) == E && init.size(1) == K && init.scalar_type() == torch::kInt32
                && init.is_contiguous(), name, ": init must be int32 [E, K]");
    TORCH_CHECK(has_init.numel() == E && has_init.is_contiguous() && has_init.scalar_type() == torch::kInt32,
                name, ": has_init must be contiguous int32 [E]");
    const int64_t expected_plane = scale_plane_bytes(K, N, scale_shift, name);
    TORCH_CHECK(plane.is_cuda() && plane.dim() == 2 && plane.size(0) == E && plane.scalar_type() == torch::kUInt8
                && plane.is_contiguous() && plane.size(1) == expected_plane && plane.size(1) % 16 == 0
                && reinterpret_cast<uintptr_t>(plane.data_ptr()) % 16 == 0,
                name, ": plane must be a 16-byte aligned uint8 [E, ", expected_plane, "]");
    TORCH_CHECK(lut.is_cuda() && lut.dim() == 2 && lut.size(0) == E && lut.size(1) == 16
                && lut.scalar_type() == torch::kUInt8 && lut.is_contiguous()
                && reinterpret_cast<uintptr_t>(lut.data_ptr()) % 16 == 0, name, ": lut must be uint8 [E, 16]");
    TORCH_CHECK(ratio.is_cuda() && ratio.numel() == E && ratio.scalar_type() == torch::kFloat32 && ratio.is_contiguous(),
                name, ": ratio must be fp32 [E]");
    TORCH_CHECK(runs.is_cuda() && runs.dim() == 2 && runs.size(0) == E && runs.size(1) == 8
                && runs.scalar_type() == torch::kInt32 && runs.is_contiguous(), name, ": runs must be int32 [E, 8]");
    check_alignment(runs, 16, "runs");
    TORCH_CHECK(dsc.is_cuda() && dsc.dim() == 3 && dsc.size(0) == E && dsc.size(1) == K / BK
                && dsc.size(2) == DESC_WORDS && dsc.scalar_type() == torch::kInt32 && dsc.is_contiguous()
                && reinterpret_cast<uintptr_t>(dsc.data_ptr()) % 16 == 0,
                name, ": desc must be a 16-byte aligned int32 [E, K / ", BK, ", ", DESC_WORDS, "]");
}
// The activation: codes uint8 [rows, K / 2] (16-byte aligned rows) and scales
// uint8 [rows, K / 16], both contiguous.
void check_activation(const torch::Tensor& x, const torch::Tensor& sfa) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kUInt8 && x.is_contiguous()
                && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "x must be the contiguous, 16-byte aligned uint8 [rows, K / 2] E2M1 codes");
    TORCH_CHECK(x.size(1) <= CLAIM_MAX / 2, "K must fit int32");
    const int64_t K = 2 * x.size(1);
    TORCH_CHECK(K % BK == 0 && K >= 4 * BK, "K must be a multiple of ", BK, " and at least ", 4 * BK);
    TORCH_CHECK(sfa.is_cuda() && sfa.dim() == 2 && sfa.size(0) == x.size(0) && sfa.size(1) == K / 16
                && sfa.scalar_type() == torch::kUInt8 && sfa.is_contiguous()
                && reinterpret_cast<uintptr_t>(sfa.data_ptr()) % 4 == 0,
                "sfa must be the contiguous uint8 [rows, K / 16] UE4M3 scales (linear layout)");
}
void check_fp4_slot(int mode, int64_t slot_words, const torch::Tensor& on) {
    TORCH_CHECK(slot_words % 4 == 0 && slot_words >= 4 && slot_words <= SLOT_WORDS_MAX,
                "slot_words must be a multiple of 4 in [4, ", SLOT_WORDS_MAX, "]");
    const int need = smem_bytes(mode, (int)slot_words);
    const int have = max_dynamic_smem_bytes(on.device().index());
    TORCH_CHECK(need <= have, "the E2M1 ", (mode == 2 ? "down/dense" : "gate/up"), " launch at ", slot_words,
                "-word slots needs ", need, " bytes of dynamic shared memory per block; device ",
                (int)on.device().index(), " allows ", have);
}

struct TermInputs {
    torch::Tensor globals;
    std::optional<torch::Tensor> counts;

    torch::Tensor first(const torch::Tensor& operand, const char* name) const {
        if (!globals.defined()) return operand;
        TORCH_CHECK(operand.dim() == 3 && operand.size(0) == 2 && operand.is_contiguous(),
                    name, " must be contiguous [2, M, width]");
        return operand.select(0, 0);
    }

    torch::Tensor counters(int rows, int stages) const {
        if (globals.defined()) {
            TORCH_CHECK(globals.dim() == 2 && globals.size(0) == 2 && globals.size(1) == rows
                        && globals.is_contiguous() && globals.scalar_type() == torch::kFloat32,
                        "globals must be contiguous fp32 [2, M]");
        }
        if (!counts) return {};
        TORCH_CHECK(counts->dim() == 1 && counts->numel() == stages * 2 && counts->is_contiguous()
                    && counts->scalar_type() == torch::kInt64, "counters must be contiguous int64 [", stages * 2, "]");
        return *counts;
    }
};

}  // namespace fp4
#endif  // TESSERA_ROUTED_FUSED_FP4

// ============================================================================
// THE VOCABULARY GATHER (tessera#2434)
// ============================================================================
//
// BF16 rows ``ids`` of one dense role, read from the planes its dense launch
// reads, so a tied vocabulary keeps one allocation.  Thread (token, j) decodes
// one weight: the column map is the dense launch's (``col_map``, ``col_map4``)
// at a runtime rate, and the window state is the last 14 bits of the column's
// stream ending after the row (the E2M1 family: the tuple), preceded by the
// previous tile's last word, the cut's start state, or zero.  The value is the
// table entry times the row scale, rounded to BF16. If an E2M1 scale
// overflows, apply the global factor last.  An ID outside [0, N) writes a zero row and reads no plane; a run
// pair or column rank that would address outside the role writes zeros, so the
// launch never traps.  The descriptor bytes are a block permutation by
// construction (``block_desc``, ``chunk_desc``).  One launch, no host synchronisation, graph-capturable.
#if TESSERA_ROUTED_FUSED_FP4
constexpr int GATHER_BK = fp4::BK, GATHER_DESC = fp4::DESC_WORDS;
#else
constexpr int GATHER_BK = BK, GATHER_DESC = BDESC_INTS;
#endif
constexpr int GATHER_THREADS = 256;

struct GatherParams {
    const void* ids;
    uint16_t* out;                  // bf16 [tokens, K]
    int64_t tokens, words;          // words: the role's int32 word count
    int N, K, tile_words;
    bool ids64;
    const int32_t *w, *init, *has_init, *runs, *desc;
    const void* table;              // the dense launch's table; E2M1: the code bytes
    const float* scale;             // fp32 [N] row scale; E2M1: the fp32 [1] weight global
    const uint8_t *plane, *lut;     // MX or E2M1 plane. Only E2M1 uses the LUT.
    int scale_shift;
};

struct GatherMap { int rate, p, col; int64_t cw0; };

__device__ __forceinline__ bool gather_map(const GatherParams& g, int j, GatherMap& c) {
    const int4 a = *reinterpret_cast<const int4*>(g.runs), b = *reinterpret_cast<const int4*>(g.runs + 4);
    const int r_lo = a.x, n_lo = a.z, r_hi = b.x, n_hi = b.z, w_hi = b.w;
    if (r_lo < RATE_MIN || r_lo + (n_hi > 0) > RATE_MAX || n_lo < 0 || n_hi < 0 || n_lo + n_hi != g.K
        || 16 * (int64_t(n_lo) * r_lo + int64_t(n_hi) * r_hi) != g.tile_words
        || (n_hi > 0 && (r_hi != r_lo + 1 || w_hi != 16 * int64_t(n_lo) * r_lo))) return false;
    const int kc = j / GATHER_BK, m = j % GATHER_BK;
    bool lo = true;
    int rank = j;
    c.col = j;
    if (n_hi > 0) {
        const int32_t* d = g.desc + int64_t(kc) * GATHER_DESC;
#if TESSERA_ROUTED_FUSED_FP4
        const uint32_t m0 = (uint32_t)d[0], word = m < 32 ? m0 : (uint32_t)d[1];
        const int hi_in = __popc(word & ((1u << (m & 31)) - 1u)) + (m < 32 ? 0 : __popc(m0));
        lo = !((word >> (m & 31)) & 1u);
        rank = lo ? d[2] + (m - hi_in) : kc * GATHER_BK - d[2] + hi_in;
#else
        const int cib = (d[m >> 2] >> (8 * (m & 3))) & 0xFF;
        if (cib >= GATHER_BK) return false;
        c.col = kc * GATHER_BK + cib;
        lo = m < d[9];
        rank = lo ? d[8] + m : kc * GATHER_BK - d[8] + (m - d[9]);
#endif
    }
    if (rank < 0 || rank >= (lo ? n_lo : n_hi)) return false;
    c.rate = lo ? r_lo : r_hi;
    c.p = lo ? rank : n_lo + rank;
    c.cw0 = lo ? int64_t(rank) * 16 * r_lo : w_hi + int64_t(rank) * 16 * r_hi;
    return true;
}

// The window state of step ``s`` (a row; E2M1: a tuple) in the mapped column.
__device__ __forceinline__ bool gather_state(const GatherParams& g, const GatherMap& c, int s, uint32_t& state) {
    const int tile = s / TILE_ROWS, t = s % TILE_ROWS;
    if (c.cw0 + 16 * c.rate > g.tile_words || int64_t(tile + 1) * g.tile_words > g.words) return false;
    const int32_t* col = g.w + int64_t(tile) * g.tile_words + c.cw0;
    const int e = (t + 1) * c.rate, wb = (e - 1) >> 5;
    const uint32_t before = wb > 0 ? (uint32_t)col[wb - 1]
                          : tile > 0 ? (uint32_t)col[16 * c.rate - 1 - g.tile_words]
                          : g.has_init[0] ? (uint32_t)g.init[c.p] : 0u;
    state = uint32_t(((uint64_t(before) << 32) | (uint32_t)col[wb]) >> (32 * (wb + 1) - e)) & (TABLE_ENTRIES - 1);
    return true;
}

__device__ __forceinline__ float gather_e4m3(uint32_t byte) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)byte, __NV_E4M3)));
}

// Weight (n, column c.col) as BF16 bits, or false when the planes cannot hold it.
__device__ __forceinline__ bool gather_weight(const GatherParams& g, int n, int j, int& col, uint16_t& bits) {
    GatherMap c;
    uint32_t state;
#if TESSERA_ROUTED_FUSED_FP4
    if (!gather_map(g, j, c) || !gather_state(g, c, n >> 1, state)) return false;
    const uint32_t code = static_cast<const uint8_t*>(g.table)[state];
    const uint32_t nib = (n & 1) ? code & 15u : code >> 4, e = (nib >> 1) & 3u, mant = nib & 1u;
    const float mag = e ? __uint_as_float(((e + 126u) << 23) | (mant << 22)) : 0.5f * float(mant);
    const uint32_t sb = g.plane[int64_t(c.col >> (4 + g.scale_shift)) * (g.N >> 1) + (n >> 1)];
    const float value = (nib & 8u) ? -mag : mag;
    const float group = gather_e4m3(g.lut[(n & 1) ? sb & 15u : sb >> 4]);
    const float scale = __fmul_rn(group, g.scale[0]);
    // The E2M1 times UE4M3 product is exact in FP32.
    const float result = isinf(scale) ? __fmul_rn(__fmul_rn(value, group), g.scale[0])
                                      : __fmul_rn(value, scale);
#else
    if (!gather_map(g, j, c) || !gather_state(g, c, n, state)) return false;
    float value;
    if constexpr (FAMILY_MMA8) value = gather_e4m3(static_cast<const uint8_t*>(g.table)[state]);
    else if constexpr (FAMILY_FP8) value = __half2float(__ushort_as_half(static_cast<const uint16_t*>(g.table)[state]));
    else value = bf16_bits_to_f32(static_cast<const uint16_t*>(g.table)[state]);
    const int shift = 5 + g.scale_shift;
    const float scale = FAMILY_MMA8 && g.plane
        ? ue8m0_to_f32(g.plane[int64_t(n) * (g.K >> shift) + (c.col >> shift)]) : g.scale[n];
    const float result = __fmul_rn(value, scale);
#endif
    col = c.col;
    bits = bf16_bits_rn(result);
    return true;
}

__global__ void __launch_bounds__(GATHER_THREADS) dense_gather_kernel(const GatherParams g) {
    const uint64_t items = uint64_t(g.tokens) * unsigned(g.K);
    for (uint64_t item = uint64_t(blockIdx.x) * GATHER_THREADS + threadIdx.x; item < items;
         item += uint64_t(gridDim.x) * GATHER_THREADS) {
        const int64_t token = int64_t(item / unsigned(g.K));
        const int j = int(item % unsigned(g.K));
        const int64_t id = g.ids64 ? static_cast<const int64_t*>(g.ids)[token] : static_cast<const int32_t*>(g.ids)[token];
        int col = j;
        uint16_t bits = 0;
        if (id >= 0 && id < g.N && !gather_weight(g, int(id), j, col, bits)) col = j, bits = 0;
        g.out[token * g.K + col] = bits;
    }
}

// The host half: every ID, output and plane the kernel reads or writes by raw
// pointer, refused by name before any launch (also at zero tokens).
GatherParams gather_params(const torch::Tensor& ids, const torch::Tensor& out, const torch::Tensor& words,
                           const torch::Tensor& init, const torch::Tensor& has_init, const torch::Tensor& runs,
                           const torch::Tensor& desc, int64_t N, int64_t tile_words, int64_t steps) {
    TORCH_CHECK(ids.is_cuda() && ids.dim() == 1 && ids.is_contiguous()
                && (ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64),
                "gather ids must be contiguous int32 or int64 [tokens] on a CUDA device");
    const int64_t K = init.dim() == 2 ? init.size(1) : 0;
    TORCH_CHECK(N > 0 && N <= CLAIM_MAX && K > 0 && K <= CLAIM_MAX && K % GATHER_BK == 0,
                "gather needs positive int32 rows and columns in whole ", GATHER_BK, "-column chunks");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.dim() == 2
                && out.size(0) == ids.size(0) && out.size(1) == K, "gather out must be contiguous bf16 [tokens, K]");
    TORCH_CHECK(words.dim() == 2 && words.size(0) == 1 && words.scalar_type() == torch::kInt32 && words.is_contiguous()
                && tile_words > 0 && tile_words <= CLAIM_MAX && words.size(1) >= ceil_blocks(steps, TILE_ROWS) * tile_words,
                "gather words must be contiguous int32 [1, W] holding every ", TILE_ROWS, "-step tile");
    TORCH_CHECK(init.size(0) == 1 && init.scalar_type() == torch::kInt32 && init.is_contiguous(),
                "gather init must be contiguous int32 [1, K]");
    TORCH_CHECK(has_init.numel() == 1 && has_init.scalar_type() == torch::kInt32 && has_init.is_contiguous(),
                "gather has_init must be int32 [1]");
    TORCH_CHECK(runs.dim() == 2 && runs.size(0) == 1 && runs.size(1) == 8 && runs.scalar_type() == torch::kInt32
                && runs.is_contiguous(), "gather runs must be int32 [1, 8]");
    check_alignment(runs, 16, "runs");
    TORCH_CHECK(desc.dim() == 3 && desc.size(0) == 1 && desc.size(1) == K / GATHER_BK && desc.size(2) == GATHER_DESC
                && desc.scalar_type() == torch::kInt32 && desc.is_contiguous(),
                "gather desc must be int32 [1, K / ", GATHER_BK, ", ", GATHER_DESC, "]");
    TORCH_CHECK(ids.size(0) <= std::numeric_limits<int64_t>::max() / K, "gather output must fit int64");
    GatherParams g{};
    g.ids = ids.data_ptr();
    g.out = reinterpret_cast<uint16_t*>(out.data_ptr());
    g.tokens = ids.size(0);
    g.words = words.numel();
    g.N = (int)N;
    g.K = (int)K;
    g.tile_words = (int)tile_words;
    g.ids64 = ids.scalar_type() == torch::kInt64;
    g.w = i32_ptr(words);
    g.init = i32_ptr(init);
    g.has_init = i32_ptr(has_init);
    g.runs = i32_ptr(runs);
    g.desc = i32_ptr(desc);
    return g;
}

void gather_launch(const GatherParams& g, const torch::Tensor& out) {
    if (!g.tokens) return;
    const c10::cuda::CUDAGuard guard(out.device());
    const int64_t blocks = std::min<int64_t>(ceil_blocks(g.tokens * g.K, GATHER_THREADS), CLAIM_MAX);
    dense_gather_kernel<<<(unsigned)blocks, GATHER_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

#if TESSERA_ROUTED_FUSED_FP4
// BF16 rows ``ids`` of one dense E2M1 role (``dense_forward_fp4``'s planes) and its weight global.
void dense_gather_fp4(int64_t scale_shift, torch::Tensor ids, torch::Tensor out, torch::Tensor words, torch::Tensor codes,
                      torch::Tensor init, torch::Tensor has_init, torch::Tensor plane, torch::Tensor lut,
                      torch::Tensor weight_global, torch::Tensor runs, torch::Tensor desc,
                      int64_t N, int64_t tile_words) {
    GatherParams g = gather_params(ids, out, words, init, has_init, runs, desc, N, tile_words, N / 2);
    TORCH_CHECK(N % 2 == 0, "gather rows must hold whole E2M1 tuples");
    TORCH_CHECK(codes.dim() == 2 && codes.size(0) == 1 && codes.size(1) == fp4::TABLE_BYTES
                && codes.scalar_type() == torch::kUInt8 && codes.is_contiguous(), "gather codes must be uint8 [1, 16384]");
    const int64_t expected_plane = fp4::scale_plane_bytes(g.K, N, scale_shift, "gather");
    TORCH_CHECK(plane.dim() == 2 && plane.size(0) == 1 && plane.scalar_type() == torch::kUInt8 && plane.is_contiguous()
                && plane.size(1) == expected_plane, "gather plane must be contiguous uint8 [1, ", expected_plane, "]");
    TORCH_CHECK(lut.numel() == 16 && lut.scalar_type() == torch::kUInt8 && lut.is_contiguous(), "gather lut must be uint8 [1, 16]");
    TORCH_CHECK(weight_global.numel() == 1 && weight_global.scalar_type() == torch::kFloat32
                && weight_global.is_contiguous(), "gather weight_global must be fp32 [1]");
    check_buffers(ids.device(), {{"out", out}},
                  {{"ids", ids}, {"words", words}, {"codes", codes}, {"init", init}, {"has_init", has_init},
                   {"plane", plane}, {"lut", lut}, {"weight_global", weight_global}, {"runs", runs}, {"desc", desc}});
    g.table = codes.data_ptr();
    g.plane = plane.data_ptr<uint8_t>();
    g.scale_shift = (int)scale_shift;
    g.lut = lut.data_ptr<uint8_t>();
    g.scale = f32_ptr(weight_global);
    gather_launch(g, out);
}
#else
int64_t mx_blocks(int64_t k, int64_t shift) {
    TORCH_CHECK(shift >= MX_MIN_SCALE_SHIFT && shift <= MX_MAX_SCALE_SHIFT,
                "MX scale_shift ", shift, MX_HARDWARE_MMA ? " requires scale_group_k 32, 64, 128 or 256 on Blackwell"
                                                          : " requires scale_group_k 128 or 256 on sm_89/sm_90");
    TORCH_CHECK(k % (BK << shift) == 0, "MX scale_group_k must divide K");
    return k >> (5 + shift);
}

void check_mx(const torch::Tensor& plane, int64_t e, int64_t n, int64_t blocks, const char* name) {
    TORCH_CHECK(plane.scalar_type() == torch::kUInt8 && plane.is_contiguous() && !plane.is_neg() &&
                (plane.sizes() == at::IntArrayRef({e, n, blocks}) ||
                 plane.sizes() == at::IntArrayRef({e, n * blocks})),
                name, " requires contiguous uint8 [E,N,K_blocks] or [E,N*K_blocks]");
}

template<bool MX_SCALE>
void dense_gather(int64_t scale_shift, torch::Tensor ids, torch::Tensor out, torch::Tensor words, torch::Tensor table,
                  torch::Tensor init, torch::Tensor has_init, torch::Tensor wscale, torch::Tensor runs,
                  torch::Tensor bdesc, int64_t N, int64_t tile_words) {
    GatherParams g = gather_params(ids, out, words, init, has_init, runs, bdesc, N, tile_words, N);
    TORCH_CHECK(table.dim() == 2 && table.size(0) == 1 && table.size(1) == TABLE_ENTRIES
                && table.scalar_type() == TABLE_DTYPE && table.is_contiguous(),
                "gather table must be ", TABLE_DTYPE_NAME, " [1, ", TABLE_ENTRIES, "]");
    if constexpr (MX_SCALE) {
        const auto blocks = mx_blocks(g.K, scale_shift);
        TORCH_CHECK(wscale.sizes() == at::IntArrayRef({N, blocks}) && wscale.scalar_type() == torch::kUInt8 &&
                    wscale.is_contiguous(), "gather mx_scale must be contiguous uint8 [N,K_blocks]");
        g.plane = wscale.data_ptr<uint8_t>();
        g.scale_shift = int(scale_shift);
    } else TORCH_CHECK(wscale.numel() == N && wscale.scalar_type() == torch::kFloat32 && wscale.is_contiguous(),
                "gather wscale must be contiguous fp32 [1, N]");
    check_buffers(ids.device(), {{"out", out}},
                  {{"ids", ids}, {"words", words}, {"table", table}, {"init", init}, {"has_init", has_init},
                   {"wscale", wscale}, {"runs", runs}, {"bdesc", bdesc}});
    g.table = table.data_ptr();
    if constexpr (!MX_SCALE) g.scale = f32_ptr(wscale);
    gather_launch(g, out);
}
#endif

#if !TESSERA_ROUTED_FUSED_FP4
// One launch of the persistent kernel.  ``mode``: 0 gate/up + SwiGLU (out is
// the sorted [routes, I] activation), 1 gate/up preserved (out is [T, top_k,
// 2I] by route), 2 down (out is [routes, H] by route, bf16-rounded, weighted).
template<bool MX_SCALE, bool T2 = false>
void routed_fused_forward(
    int64_t scale_shift, TableIndex table_idx0, TableIndex table_idx1, int64_t mode, bool fp8,
    torch::Tensor x, torch::Tensor a_scale,
    torch::Tensor words0, torch::Tensor words1,
    torch::Tensor table0, torch::Tensor table1,
    torch::Tensor init0, torch::Tensor init1,
    torch::Tensor has_init0, torch::Tensor has_init1,
    torch::Tensor wscale0, torch::Tensor wscale1,
    torch::Tensor runs0, torch::Tensor runs1,
    torch::Tensor bdesc0, torch::Tensor bdesc1,
    int64_t tile_words, int64_t slot_words,
    bool piece_major,
    torch::Tensor offsets, torch::Tensor flat_sorted, torch::Tensor rw_sorted,
    torch::Tensor item_off, torch::Tensor counter,
    int64_t top_k, int64_t a_row_mode, bool mul_weight, double limit,
    torch::Tensor out, int64_t grid, int64_t bm) {
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode must be 0, 1 or 2");
    if constexpr (MX_SCALE) {
        TORCH_CHECK(!piece_major, "MX requires legacy words. The piece_major layout is unsupported.");
        // The wide routed T2 epilogue spills registers on sm_121a.
        TORCH_CHECK(bm == (T2 ? BM / 2 : BM) || (!T2 && MX_HARDWARE_MMA && bm == BM_WIDE),
                    "routed MX needs bm=32 for T2, or bm=64 for T1 (also 128 on Blackwell)");
        if constexpr (T2) bm *= 2;
    }
    // ``bm``: the routes per superblock ``item_off`` counts (the prefix sum of
    // ceil(routes_e / bm)); BM_WIDE only where the library has that launch.
    TORCH_CHECK(has_width(FAMILY_FP8, FAMILY_MMA8, (int)mode, (int)bm) && bm == (int)bm, "bm ", bm, " has no ",
                (mode == 2 ? "down" : "gate/up"), " launch in this library (", BM, " everywhere; ", BM_WIDE,
                " for the E4M3 family's down/dense launch, and its gate/up launch on the E4M3 instruction)");
    TORCH_CHECK(x.is_cuda() && x.dim() == (T2 ? 3 : 2) && x.is_contiguous(),
                T2 ? "x must be contiguous CUDA [2,M,K]" : "x must be a contiguous 2-D CUDA tensor");
    if constexpr (T2)
        TORCH_CHECK(x.size(0) == 2 && a_scale.sizes() == x.sizes().slice(0, 2), "expected x [2,M,K], a_scale [2,M]");
    check_alignment(x, 16, "x");
    const int64_t K = x.size(-1);
    TORCH_CHECK(K % BK == 0 && K >= 4 * BK, "K must be a multiple of ", BK, " and at least ", 4 * BK);
    const int64_t nblocks = MX_SCALE ? mx_blocks(K, scale_shift) : 1;
    TORCH_CHECK(wscale0.dim() == 2 || (MX_SCALE && wscale0.dim() == 3),
                MX_SCALE ? "mx_scale0 needs [E,N,K_blocks] or [E,N*K_blocks]" : "wscale0 must be fp32 [E, N]");
    check_run_tables(runs0, bdesc0, wscale0.size(0), K, "runs0", "bdesc0");
    if (mode != 2) check_run_tables(runs1, bdesc1, wscale0.size(0), K, "runs1", "bdesc1");
    if (fp8) {
        TORCH_CHECK(x.scalar_type() == torch::kFloat8_e4m3fn, "the E4M3 family takes an e4m3 x");
        TORCH_CHECK(a_scale.is_cuda() && a_scale.scalar_type() == torch::kFloat32
                    && a_scale.is_contiguous() && a_scale.numel() == (T2 ? 2 : 1) * x.size(-2),
                    "a_scale must be fp32 [rows_x]");
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "the value family takes a bf16 x");
    }
    const bool two = mode != 2;
    const int64_t E = wscale0.size(0);
    const int64_t N = MX_SCALE ? out.size(-1) / (mode == 1 ? 2 : 1) : wscale0.size(1);
    if constexpr (MX_SCALE) check_mx(wscale0, E, N, nblocks, "mx_scale0");
    TORCH_CHECK(N > 0 && N <= CLAIM_MAX, "wscale0 must be [E, N] with positive int32 N");
    check_wire(K, tile_words, slot_words, ROUTED_RATE_MAX);
    check_words(words0, "words0", ceil_blocks(N, TILE_ROWS) * tile_words);
    TORCH_CHECK(words0.size(0) == E, "words0 must be int32 [E, W]");
    TORCH_CHECK(init0.dim() == 2 && init0.size(0) == E && init0.size(1) == K
                && init0.scalar_type() == torch::kInt32 && init0.is_contiguous(), "init0 must be int32 [E, K]");
    TORCH_CHECK(has_init0.numel() == E && has_init0.is_contiguous() && has_init0.scalar_type() == torch::kInt32,
                "has_init0 must be contiguous int32 [E]");
    if constexpr (!MX_SCALE) TORCH_CHECK(wscale0.scalar_type() == torch::kFloat32 && wscale0.is_contiguous(), "wscale0 must be fp32 [E, N]");
    if (two) {
        check_words(words1, "words1", ceil_blocks(N, TILE_ROWS) * tile_words);
        TORCH_CHECK(words1.sizes() == words0.sizes(),
                    "words1 must match words0");
        TORCH_CHECK(init1.sizes() == init0.sizes() && init1.scalar_type() == torch::kInt32 && init1.is_contiguous(),
                    "init1 must match init0");
        TORCH_CHECK(has_init1.numel() == E && has_init1.is_contiguous() && has_init1.scalar_type() == torch::kInt32,
                    "has_init1 must be contiguous int32 [E]");
        if constexpr (MX_SCALE) check_mx(wscale1, E, N, nblocks, "mx_scale1");
        else TORCH_CHECK(wscale1.sizes() == wscale0.sizes() && wscale1.scalar_type() == torch::kFloat32 && wscale1.is_contiguous(),
                    "wscale1 must match wscale0");
        TORCH_CHECK(N % HALF == 0, "the intermediate size must be a multiple of ", HALF);
    } else {
        TORCH_CHECK(N % BN == 0, "the down rows must be a multiple of ", BN);
    }
    const int64_t blocks = two ? N / HALF : N / BN;
    check_routing(mode, T2 ? x[0] : x, offsets, flat_sorted, rw_sorted, item_off, counter, out, E, N, top_k,
                  a_row_mode, blocks, grid);
    const torch::Tensor idx0 = table_idx0.value_or(torch::Tensor()), idx1 = table_idx1.value_or(torch::Tensor());
    check_buffers(x.device(), {{"out", out}, {"counter", counter}},
        {{"x", x}, {"a_scale", a_scale}, {"words0", words0}, {"words1", words1},
         {"table0", table0}, {"table1", table1}, {"table_idx0", idx0}, {"table_idx1", idx1},
         {"init0", init0}, {"init1", init1},
         {"has_init0", has_init0}, {"has_init1", has_init1}, {"wscale0", wscale0}, {"wscale1", wscale1},
         {"runs0", runs0}, {"runs1", runs1}, {"bdesc0", bdesc0}, {"bdesc1", bdesc1},
         {"offsets", offsets}, {"flat_sorted", flat_sorted}, {"rw_sorted", rw_sorted}, {"item_off", item_off}});

    Params p{};
    p.x = x.data_ptr();
    p.a_scale = fp8 ? f32_ptr(a_scale) : nullptr;
    p.words0 = i32_ptr(words0);
    p.words1 = two ? i32_ptr(words1) : nullptr;
    set_tables(p, two, E, table0, table1, table_idx0, table_idx1);
    p.init0 = i32_ptr(init0);
    p.init1 = two ? i32_ptr(init1) : nullptr;
    p.has_init0 = i32_ptr(has_init0);
    p.has_init1 = two ? i32_ptr(has_init1) : nullptr;
    p.mx_scale_shift = int(scale_shift);
    if constexpr (MX_SCALE) {
        p.mx_scale0 = wscale0.data_ptr<uint8_t>();
        p.mx_scale1 = two ? wscale1.data_ptr<uint8_t>() : nullptr;
        p.mx_stride0 = p.mx_stride1 = N * nblocks;
    } else {
        p.wscale0 = f32_ptr(wscale0);
        p.wscale1 = two ? f32_ptr(wscale1) : nullptr;
    }
    p.runs0 = i32_ptr(runs0);
    p.runs1 = two ? i32_ptr(runs1) : nullptr;
    p.bdesc0 = i32_ptr(bdesc0);
    p.bdesc1 = two ? i32_ptr(bdesc1) : nullptr;
    p.words_stride = words0.size(1);
    p.tile_words = (int)tile_words;
    p.piece_major = piece_major ? 1 : 0;
    // Paired admission at the entry: legacy resident words only -- a
    // piece-major launch is never admitted (PMdecline); a shape the scope
    // declines runs the ordinary kernel (legacyfalse default keeps every
    // existing launch on its current specialization).
    const PairKey schedule_pair = pair_of((int)tile_words, (int)K);
    const bool paired = !MX_SCALE && !piece_major
        && paired_k32_scope(FAMILY_FP8, FAMILY_MMA8, (int)mode, false, false,
                            schedule_pair.r_lo, schedule_pair.two, (int)bm, (int)K, x.size(0),
                            (int)slot_words);
    check_slot((int)mode, slot_words, x, (int)bm, paired);
    p.slot_words = (int)slot_words;
    p.K = (int)K;
    p.N = (int)N;
    p.E = (int)E;
    p.offsets = i32_ptr(offsets);
    p.flat_sorted = i32_ptr(flat_sorted);
    p.rw_sorted = f32_ptr(rw_sorted);
    p.item_off = i32_ptr(item_off);
    p.counter = counter.data_ptr<int32_t>();
    p.n_blocks = (int)blocks;
    p.top_k = (int)top_k;
    p.a_row_mode = (int)a_row_mode;
    p.mul_weight = mul_weight ? 1 : 0;
    p.limit = std::isfinite(limit) ? (float)limit : std::numeric_limits<float>::infinity();
    p.out = out.data_ptr();
    p.out_stride = out.size(-1);
    p.inter = (int)N;
    p.rows_x = (int)x.size(-2);
    p.k_split = 1;
    p.partial = nullptr;

    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int g = (int)grid;
    TORCH_CHECK(fp8 == FAMILY_FP8, "this library serves the ", FAMILY_FP8 ? "E4M3" : "value",
                " family only; the other family's library is a separate native extension");
    auto submit = [&](auto width) {
        constexpr int B = decltype(width)::value;
        if constexpr (has_width(FAMILY_FP8, FAMILY_MMA8, 0, B)) {
            if (mode == 0) return launch<FAMILY_FP8, 0, false, false, B, T2, MX_SCALE>(p, g, stream);
            if (mode == 1) return launch<FAMILY_FP8, 1, false, false, B, T2, MX_SCALE>(p, g, stream);
        }
        launch<FAMILY_FP8, 2, false, false, B, T2, MX_SCALE>(p, g, stream);
    };
    if (bm == BM) submit(std::integral_constant<int, BM>{});
    else if constexpr (has_width(FAMILY_FP8, FAMILY_MMA8, 2, BM_WIDE) && (!MX_SCALE || (MX_HARDWARE_MMA && !T2)))
        submit(std::integral_constant<int, BM_WIDE>{});
}

// The dense launch: the roles of a dense Linear (route m = row m, no weight)
// into ``out``, a ``[M, sum(N_r)]`` view whose rows may be strided, role r at
// column ``sum(N_<r)``.  ``k_split`` > 1 accumulates each split's K range into
// ``partial`` ([S, M, sum(N_r)] fp32), and ``dense_reduce_kernel`` reduces it
// after the launch (one role), in split order from 0.f.  More than one role
// needs the E4M3 libraries' launch (``DenseRoles``).  The caller zeroes
// ``counter`` in-stream before the call.
template<bool T2, bool MX_SCALE>
void dense_launch(
    int64_t scale_shift, bool fp8, const torch::Tensor& x, const torch::Tensor& a_scale,
    c10::ArrayRef<torch::Tensor> words, c10::ArrayRef<torch::Tensor> tables,
    c10::ArrayRef<torch::Tensor> inits, c10::ArrayRef<torch::Tensor> has_inits,
    c10::ArrayRef<torch::Tensor> wscales, c10::ArrayRef<torch::Tensor> runs,
    c10::ArrayRef<torch::Tensor> bdescs, int64_t tile_words, int64_t slot_words, const torch::Tensor& counter,
    int64_t k_split, const torch::Tensor& partial, const torch::Tensor& out, int64_t grid, int64_t bm,
    const torch::Tensor& executed = {}, bool zero_counter = false) {
    TORCH_CHECK(fp8 == FAMILY_FP8, "this library serves the ", FAMILY_FP8 ? "E4M3" : "value",
                " family only; the other family's library is a separate native extension");
    TORCH_CHECK(x.is_cuda() && x.dim() == (T2 ? 3 : 2) && x.is_contiguous(),
                T2 ? "x must be contiguous CUDA [2, M, K]" : "x must be a contiguous 2-D CUDA tensor");
    const int64_t M = x.size(-2);
    if constexpr (T2) {
        TORCH_CHECK(x.size(0) == 2 && a_scale.dim() == 2 && a_scale.size(0) == 2 && a_scale.size(1) == M,
                    "expected x [2, M, K] and a_scale [2, M]");
        TORCH_CHECK(!executed.defined() || (executed.dim() == 1 && executed.numel() == 2 &&
                    executed.is_contiguous() && executed.scalar_type() == torch::kInt64), "executed must be contiguous int64 [2]");
    }
    check_alignment(x, 16, "x");
    const int64_t K = x.size(-1);
    TORCH_CHECK(K % BK == 0 && K >= 4 * BK, "K must be a multiple of ", BK, " and at least ", 4 * BK);
    const int R = (int)words.size();
    TORCH_CHECK(R >= 1 && R <= MAX_ROLES, "a dense launch takes 1 .. ", MAX_ROLES, " roles, not ", R);
    TORCH_CHECK((int)tables.size() == R && (int)inits.size() == R && (int)has_inits.size() == R
                && (int)wscales.size() == R && (int)runs.size() == R && (int)bdescs.size() == R,
                "every role plane takes one tensor per role");
    TORCH_CHECK(R == 1 || FAMILY_FP8, "more than one role per launch is the E4M3 libraries' dense launch");
    if (fp8) {
        TORCH_CHECK(x.scalar_type() == torch::kFloat8_e4m3fn, "the E4M3 family takes an e4m3 x");
        TORCH_CHECK(a_scale.is_cuda() && a_scale.scalar_type() == torch::kFloat32
                    && a_scale.is_contiguous() && a_scale.numel() == (T2 ? 2 : 1) * M,
                    T2 ? "a_scale must be fp32 [2, M]" : "a_scale must be fp32 [M]");
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "the value family takes a bf16 x");
    }
    check_wire(K, tile_words, slot_words, RATE_MAX);
    Params p{};
    p.mx_scale_shift = int(scale_shift);
    const int64_t blocks = MX_SCALE ? mx_blocks(K, scale_shift) : 1;
    DenseRoles roles{};
    roles.n = R;
    int64_t n_total = 0;
    int blocks_total = 0;
    const Operands writes = {{"out", out}, {"counter", counter}, {"partial", partial}, {"executed", executed}};
    check_buffers(x.device(), writes, {{"x", x}, {"a_scale", a_scale}});
    for (int r = 0; r < R; ++r) {
        check_buffers(x.device(), writes, {{"words", words[r]}, {"table", tables[r]}, {"init", inits[r]},
                      {"has_init", has_inits[r]}, {"wscale", wscales[r]}, {"runs", runs[r]}, {"bdesc", bdescs[r]}});
        check_run_tables(runs[r], bdescs[r], 1, K, "runs", "bdesc");
        const torch::Tensor& ws = wscales[r];
        if constexpr (MX_SCALE) {
            TORCH_CHECK(ws.dim() == 2 && ws.size(1) == blocks && ws.scalar_type() == torch::kUInt8 &&
                        ws.is_contiguous(), "mx_scale must be contiguous uint8 [N,K_blocks]");
            p.role_mx_scale[r] = ws.data_ptr<uint8_t>();
        } else {
            TORCH_CHECK(ws.dim() == 2 && ws.size(0) == 1 && ws.scalar_type() == torch::kFloat32
                        && ws.is_contiguous(), "wscale must be fp32 [1, N]");
            roles.wscale[r] = f32_ptr(ws);
        }
        const int64_t N = ws.size(MX_SCALE ? 0 : 1);
        if constexpr (MX_SCALE) {
            TORCH_CHECK(N > 0 && N % DENSE_ROW_QUANTUM == 0 && (r + 1 < R || N == out.size(-1) - n_total),
                        "mx_scale rows must match the dense output and be a multiple of ", DENSE_ROW_QUANTUM);
        }
        // N-tail: the last block may hold fewer than BN rows.  The epilogue
        // stores and the split reduce write DENSE_ROW_QUANTUM columns at a
        // time, so N is a multiple of it and a store is wholly inside the role
        // or wholly past it.
        TORCH_CHECK(N % DENSE_ROW_QUANTUM == 0 && N > 0, "the role's rows must be a multiple of ",
                    DENSE_ROW_QUANTUM);
        const torch::Tensor& w = words[r];
        check_words(w, "words", ceil_blocks(N, TILE_ROWS) * tile_words);
        TORCH_CHECK(w.size(0) == 1, "words must be int32 [1, W]");
        TORCH_CHECK(N <= CLAIM_MAX - n_total, "dense output columns must fit int32");
        const int nb = (int)ceil_blocks(N, BN);
        const torch::Tensor& t = tables[r];
        check_alignment(t, 16, "table");
        TORCH_CHECK(t.dim() == 2 && t.size(0) == 1 && t.size(1) == TABLE_ENTRIES
                    && t.scalar_type() == TABLE_DTYPE && t.is_contiguous(),
                    "table must be ", TABLE_DTYPE_NAME, " [1, 16384]");
        TORCH_CHECK(inits[r].dim() == 2 && inits[r].size(0) == 1 && inits[r].size(1) == K
                    && inits[r].scalar_type() == torch::kInt32 && inits[r].is_contiguous(),
                    "init must be int32 [1, K]");
        TORCH_CHECK(has_inits[r].numel() == 1 && has_inits[r].scalar_type() == torch::kInt32,
                    "has_init must be int32 [1]");
        roles.block0[r] = blocks_total;
        roles.rows[r] = (int)N;
        roles.col[r] = (int)n_total;
        roles.words[r] = i32_ptr(w);
        roles.table[r] = t.data_ptr();
        roles.init[r] = i32_ptr(inits[r]);
        roles.has_init[r] = i32_ptr(has_inits[r]);
        roles.runs[r] = i32_ptr(runs[r]);
        roles.bdesc[r] = i32_ptr(bdescs[r]);
        n_total += N;
        blocks_total += nb;
    }
    const int nk = (int)(K / BK);
    // The producers write item i + 2's descriptor into item i's slot once
    // item i + 1's last chunk has waited EMPTY on the chunk two before it;
    // the consumers read item i's slot before they release its first chunk
    // (the split epilogue writes the raw partial from registers and reads no
    // slot).  Items i and i + 1 of three chunks or more between them order
    // the two, so every item keeps two chunks: floor(nk / S) >= 2, the E2M1
    // launch's bound on the same protocol (tessera#805).
    TORCH_CHECK(k_split >= 1 && k_split <= nk / 2, "k_split must be in [1, K / ", 2 * BK,
                "]: every split item keeps two K chunks, so no descriptor slot is rewritten before it is read");
    TORCH_CHECK(has_width(FAMILY_FP8, FAMILY_MMA8, 2, bm) && (bm == BM || k_split == 1), "bm ", bm,
                ": the dense launch takes ", BM, "-row superblocks, or ", BM_WIDE,
                " unsplit in the E4M3 family's library");
    TORCH_CHECK(k_split == 1 || R == 1, "a split reduced after the launch takes one role");
    const unsigned reduce_grid = check_dense_output(out, partial, counter, M, n_total, k_split, T2 ? bm / 2 : bm, blocks_total, grid, T2 ? 2 : 1);
    if constexpr (T2) {
        TORCH_CHECK(k_split == 1 || (partial.dim() == 4 && partial.size(0) == k_split &&
                    partial.size(1) == M && partial.size(2) == n_total && partial.size(3) == 2),
                    "two-term partial must have shape [S, M, N, 2]");
    }
    TORCH_CHECK(!MX_SCALE || MX_HARDWARE_MMA || bm == BM, "sm_89/sm_90 MX requires bm=64");
    check_slot(2, slot_words, x, (int)bm);

    p.x = x.data_ptr();
    p.a_scale = fp8 ? f32_ptr(a_scale) : nullptr;
    p.words0 = roles.words[0];
    p.words1 = nullptr;
    p.table0 = roles.table[0];
    p.table1 = nullptr;
    p.table_rows0 = 1;   // the one role's table (MULTI reads each role's own)
    p.init0 = roles.init[0];
    p.init1 = nullptr;
    p.has_init0 = roles.has_init[0];
    p.has_init1 = nullptr;
    p.mx_scale0 = p.role_mx_scale[0];
    p.mx_stride0 = n_total * blocks;
    p.wscale0 = roles.wscale[0];
    p.wscale1 = nullptr;
    p.runs0 = roles.runs[0];
    p.runs1 = nullptr;
    p.bdesc0 = roles.bdesc[0];
    p.bdesc1 = nullptr;
    p.words_stride = words[0].size(1);
    p.tile_words = (int)tile_words;
    p.slot_words = (int)slot_words;
    p.K = (int)K;
    p.N = (int)n_total;
    p.E = 1;
    p.offsets = nullptr;
    p.flat_sorted = nullptr;
    p.rw_sorted = nullptr;
    p.item_off = nullptr;
    p.counter = counter.data_ptr<int32_t>();
    p.n_blocks = blocks_total;
    constexpr int terms = T2 ? 2 : 1;
    p.dense_sb_group = dense_sb_group_size(M, bm / terms, K * terms * x.element_size(),
                                          BN * tile_words * sizeof(int32_t) / TILE_ROWS,
                                          at::cuda::getDeviceProperties(x.get_device())->l2CacheSize);
    p.top_k = 1;
    p.a_row_mode = 2;
    p.mul_weight = 0;
    p.limit = std::numeric_limits<float>::infinity();
    p.out = out.data_ptr();
    p.out_stride = out.stride(0);
    p.inter = (int)n_total;
    p.rows_x = (int)M;
    p.k_split = (int)k_split;
    p.partial = k_split > 1 ? partial.data_ptr<float>() : nullptr;
    p.roles = roles;
    if constexpr (T2) {
        if (executed.defined()) p.executed = reinterpret_cast<unsigned long long*>(executed.data_ptr<int64_t>());
        if (M == 0) return;
        if (zero_counter) counter.zero_();
    }

    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int g = (int)grid;
    if (k_split > 1) {
        launch<FAMILY_FP8, 2, true, true, BM, T2, MX_SCALE>(p, g, stream);
        if (reduce_grid) {
#if TESSERA_ROUTED_FUSED_FP8
            if constexpr (T2) dense_reduce_t2_kernel<MX_SCALE><<<reduce_grid, REDUCE_THREADS, 0, stream>>>(p);
            else
#endif
            dense_reduce_kernel<FAMILY_FP8, MX_SCALE><<<reduce_grid, REDUCE_THREADS, 0, stream>>>(
                p.partial, p.a_scale, p.wscale0, reinterpret_cast<uint16_t*>(p.out), p.out_stride,
                (int)k_split, M, n_total);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else if (bm == BM) {
        launch<FAMILY_FP8, 2, true, false, BM, T2, MX_SCALE>(p, g, stream);
    } else if constexpr (has_width(FAMILY_FP8, FAMILY_MMA8, 2, BM_WIDE) && (!MX_SCALE || MX_HARDWARE_MMA)) {
        launch<FAMILY_FP8, 2, true, false, BM_WIDE, T2, MX_SCALE>(p, g, stream);
    }
}

// One role, the split reduced after the launch: the entry every library has
// published since the dense case entered (tessera#640 follow-up).
template<bool MX_SCALE>
void dense_forward(
    int64_t scale_shift, bool fp8, torch::Tensor x, torch::Tensor a_scale,
    torch::Tensor words, torch::Tensor table, torch::Tensor init, torch::Tensor has_init,
    torch::Tensor wscale, torch::Tensor runs, torch::Tensor bdesc, int64_t tile_words,
    int64_t slot_words, torch::Tensor counter, int64_t k_split, torch::Tensor partial, torch::Tensor out, int64_t grid,
    int64_t bm) {
    dense_launch<false, MX_SCALE>(scale_shift, fp8, x, a_scale, c10::ArrayRef<torch::Tensor>(&words, 1),
                 c10::ArrayRef<torch::Tensor>(&table, 1), c10::ArrayRef<torch::Tensor>(&init, 1),
                 c10::ArrayRef<torch::Tensor>(&has_init, 1), c10::ArrayRef<torch::Tensor>(&wscale, 1),
                 c10::ArrayRef<torch::Tensor>(&runs, 1), c10::ArrayRef<torch::Tensor>(&bdesc, 1),
                 tile_words, slot_words, counter, k_split, partial, out, grid, bm);
}

#if TESSERA_ROUTED_FUSED_FP8
std::tuple<at::Tensor, at::Tensor> quantize_t2_packed(const at::Tensor& x, bool pad) {
    if (x.dim() != 2 || x.size(0) != 0) return tessera_two_term_fp8_quant::packed(x, pad);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.size(1) > 0,
                "empty x must be contiguous CUDA [0, K] with positive K");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
                "expected BF16, FP16 or FP32 dtype");
    return {at::zeros({2, int(pad), x.size(1)}, x.options().dtype(at::kFloat8_e4m3fn)),
            at::empty({2, 0}, x.options().dtype(at::kFloat))};
}

// Instantiate CHANNEL T2 last at binding, as in the original library. With NVCC 13
// the first entry in the cubin gets a different register schedule.
template<class Planes>
void dense_forward_roles_t2(
    torch::Tensor x, torch::Tensor scale, Planes words, Planes tables, Planes inits, Planes has_inits,
    Planes wscales, Planes runs, Planes bdescs, int64_t tile_words, int64_t slot_words,
    torch::Tensor counter, int64_t split, torch::Tensor partial, torch::Tensor out, int64_t grid,
    int64_t bm, std::optional<torch::Tensor> executed, bool zero_counter) {
    dense_launch<true, false>(-1, true, x, scale, words, tables, inits, has_inits, wscales, runs, bdescs, tile_words,
                       slot_words, counter, split, partial, out, grid, bm,
                       executed.value_or(torch::Tensor()), zero_counter);
}
#if TESSERA_ROUTED_FUSED_MMA8
void dense_forward_t2_mx(
    int64_t shift, torch::Tensor x, torch::Tensor scale, std::vector<torch::Tensor> words, std::vector<torch::Tensor> tables,
    std::vector<torch::Tensor> inits, std::vector<torch::Tensor> has_inits, std::vector<torch::Tensor> wscales,
    std::vector<torch::Tensor> runs, std::vector<torch::Tensor> bdescs, int64_t tile_words, int64_t slot_words,
    torch::Tensor counter, int64_t split, torch::Tensor partial, torch::Tensor out, int64_t grid,
    int64_t bm, std::optional<torch::Tensor> executed, bool zero_counter) {
    dense_launch<true, true>(shift, true, x, scale, words, tables, inits, has_inits, wscales, runs, bdescs, tile_words,
                             slot_words, counter, split, partial, out, grid, bm, executed.value_or(torch::Tensor()), zero_counter);
}
#endif
#endif
#else  // TESSERA_ROUTED_FUSED_FP4

// The E2M1 family's launch (``fp4`` above).  ``mode`` as in the other
// families; ``x``/``sfa`` the activation's E2M1 codes and UE4M3 group scales
// (``scaled_fp4_quant`` at the layer's static global); per projection the
// window words, the code table, the start states, the LUT16 scale plane, its
// UE4M3 table, the ratio ``unit global / activation global`` and the run and
// chunk tables; ``N`` the projection's rows (the intermediate size for
// gate/up, the hidden size for down).
template <typename... Extra>
void routed_fused_forward_fp4(
    int64_t scale_shift, int64_t mode, torch::Tensor x, torch::Tensor sfa,
    torch::Tensor words0, torch::Tensor words1,
    torch::Tensor codes0, torch::Tensor codes1,
    torch::Tensor init0, torch::Tensor init1,
    torch::Tensor has_init0, torch::Tensor has_init1,
    torch::Tensor plane0, torch::Tensor plane1,
    torch::Tensor lut0, torch::Tensor lut1,
    torch::Tensor ratio0, torch::Tensor ratio1,
    torch::Tensor runs0, torch::Tensor runs1,
    torch::Tensor desc0, torch::Tensor desc1,
    int64_t N, int64_t tile_words, int64_t slot_words, int64_t rows_p,
    torch::Tensor offsets, torch::Tensor flat_sorted, torch::Tensor rw_sorted,
    torch::Tensor item_off, torch::Tensor counter,
    int64_t top_k, int64_t a_row_mode, bool mul_weight, double limit,
    torch::Tensor out, int64_t grid, bool pdl, Extra... extra) {
    constexpr bool T2 = sizeof...(Extra) != 0;
    fp4::TermInputs terms{extra...};
    auto hi = terms.first(x, "packed");
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode must be 0, 1 or 2");
    fp4::check_activation(hi, terms.first(sfa, "sfa"));
    const int64_t K = 2 * hi.size(1);
    const bool two = mode != 2;
    const int64_t E = words0.size(0);
    check_wire(K, tile_words, slot_words, RATE_MAX);
    TORCH_CHECK(N > 0 && N <= CLAIM_MAX && N % (two ? fp4::HALF_ROWS : fp4::BN) == 0, "the ", (two ? "intermediate" : "down"),
                " rows must be a positive multiple of ", (two ? fp4::HALF_ROWS : fp4::BN));
    fp4::check_projection(words0, codes0, init0, has_init0, plane0, lut0, ratio0, runs0, desc0, E, K, N, tile_words,
                          rows_p, scale_shift, "projection 0");
    if (two) {
        fp4::check_projection(words1, codes1, init1, has_init1, plane1, lut1, ratio1, runs1, desc1, E, K, N, tile_words,
                              rows_p, scale_shift, "projection 1");
        TORCH_CHECK(words1.sizes() == words0.sizes() && plane1.sizes() == plane0.sizes(),
                    "gate and up must carry one word and plane layout");
        TORCH_CHECK(codes1.data_ptr() != codes0.data_ptr() || codes1.sizes() == codes0.sizes(),
                    "codes1 shares codes0's storage with another shape");
    }
    const bool shared = two && codes1.data_ptr() == codes0.data_ptr();
    const int64_t blocks = two ? N / fp4::HALF_ROWS : N / fp4::BN;
    check_routing(mode, hi, offsets, flat_sorted, rw_sorted, item_off, counter, out, E, N, top_k,
                  a_row_mode, blocks, grid);
    auto executed = terms.counters(hi.size(0), 2);
    check_buffers(x.device(), {{"out", out}, {"counter", counter}, {"counters", executed}},
        {{"x", x}, {"globals", terms.globals}, {"sfa", sfa}, {"words0", words0}, {"words1", words1},
         {"codes0", codes0}, {"codes1", codes1}, {"init0", init0}, {"init1", init1},
         {"has_init0", has_init0}, {"has_init1", has_init1}, {"plane0", plane0}, {"plane1", plane1},
         {"lut0", lut0}, {"lut1", lut1}, {"ratio0", ratio0}, {"ratio1", ratio1},
         {"runs0", runs0}, {"runs1", runs1}, {"desc0", desc0}, {"desc1", desc1},
         {"offsets", offsets}, {"flat_sorted", flat_sorted}, {"rw_sorted", rw_sorted}, {"item_off", item_off}});
    fp4::check_fp4_slot((int)mode, slot_words, x);

    fp4::Params p{};
    if constexpr (T2) p.globals = f32_ptr(terms.globals);
    if (executed.defined()) p.executed = reinterpret_cast<unsigned long long*>(executed.data_ptr<int64_t>());
    p.x = x.data_ptr<uint8_t>();
    p.sfa = sfa.data_ptr<uint8_t>();
    p.words0 = i32_ptr(words0);
    p.words1 = two ? i32_ptr(words1) : nullptr;
    p.codes0 = codes0.data_ptr<uint8_t>();
    p.codes1 = two ? codes1.data_ptr<uint8_t>() : nullptr;
    p.codes_stride0 = codes0.size(0) == 1 ? 0 : fp4::TABLE_BYTES;
    p.codes_stride1 = two && codes1.size(0) != 1 ? fp4::TABLE_BYTES : 0;
    p.gate_up_shared = shared;
    p.init0 = i32_ptr(init0);
    p.init1 = two ? i32_ptr(init1) : nullptr;
    p.has_init0 = i32_ptr(has_init0);
    p.has_init1 = two ? i32_ptr(has_init1) : nullptr;
    p.plane0 = plane0.data_ptr<uint8_t>();
    p.plane1 = two ? plane1.data_ptr<uint8_t>() : nullptr;
    p.lut0 = lut0.data_ptr<uint8_t>();
    p.lut1 = two ? lut1.data_ptr<uint8_t>() : nullptr;
    p.ratio0 = f32_ptr(ratio0);
    p.ratio1 = two ? f32_ptr(ratio1) : nullptr;
    p.runs0 = i32_ptr(runs0);
    p.runs1 = two ? i32_ptr(runs1) : nullptr;
    p.desc0 = i32_ptr(desc0);
    p.desc1 = two ? i32_ptr(desc1) : nullptr;
    p.words_stride = words0.size(1);
    p.plane_stride = plane0.size(1);
    p.tile_words = (int)tile_words;
    p.slot_words = (int)slot_words;
    p.K = (int)K;
    p.N = (int)N;
    p.E = (int)E;
    p.offsets = i32_ptr(offsets);
    p.flat_sorted = i32_ptr(flat_sorted);
    p.rw_sorted = f32_ptr(rw_sorted);
    p.item_off = i32_ptr(item_off);
    p.counter = counter.data_ptr<int32_t>();
    p.n_blocks = (int)blocks;
    p.top_k = (int)top_k;
    p.a_row_mode = (int)a_row_mode;
    p.mul_weight = mul_weight ? 1 : 0;
    p.limit = std::isfinite(limit) ? (float)limit : std::numeric_limits<float>::infinity();
    p.out = out.data_ptr();
    p.out_stride = out.size(-1);
    p.inter = (int)N;
    p.rows_x = (int)hi.size(0);
    p.rows_p = (int)rows_p;
    p.scale_shift = (int)scale_shift;
    if (p.executed && mode == 2) p.executed += 2;
    p.k_split = 1;
    p.partial = nullptr;

    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int g = (int)grid;
    if (mode == 0) fp4::launch<0, false, false, T2>(p, g, stream, pdl);
    else if (mode == 1) fp4::launch<1, false, false, T2>(p, g, stream, pdl);
    else fp4::launch<2, false, false, T2>(p, g, stream, pdl);
}

// The E2M1 family's dense launch: one role of a dense Linear (E = 1, route m
// = row m, no weight), as ``dense_forward`` in the other families, with the
// activation's codes and scales and the unit's ratio in place of the scale
// vectors.
template <typename... Extra>
void dense_forward_fp4(
    int64_t scale_shift, torch::Tensor x, torch::Tensor sfa,
    torch::Tensor words, torch::Tensor codes, torch::Tensor init, torch::Tensor has_init,
    torch::Tensor plane, torch::Tensor lut, torch::Tensor ratio, torch::Tensor runs, torch::Tensor dsc,
    int64_t N, int64_t tile_words, int64_t slot_words, torch::Tensor counter, int64_t k_split,
    torch::Tensor partial, torch::Tensor out, int64_t grid, Extra... extra) {
    constexpr bool T2 = sizeof...(Extra) != 0;
    fp4::TermInputs terms{extra...};
    auto hi = terms.first(x, "packed");
    fp4::check_activation(hi, terms.first(sfa, "sfa"));
    const int64_t M = hi.size(0);
    const int64_t K = 2 * hi.size(1);
    // Rows need not fill the last 256-row block: the launch decodes the whole
    // block from the role's words, which hold whole blocks, and writes rows
    // below N only.  A multiple of 32 keeps the plane's 16-byte parts whole.
    check_wire(K, tile_words, slot_words, RATE_MAX);
    TORCH_CHECK(N > 0 && N <= CLAIM_MAX && N % 32 == 0, "the role's rows must be a positive multiple of 32");
    // The role's extent is its word count (``held_rows``); check_projection judges it.
    const int64_t held = words.dim() == 2 ? words.size(1) : 0;
    const int64_t rows_p = held * fp4::TILE_TUPLES / tile_words;
    TORCH_CHECK(rows_p * tile_words == held * fp4::TILE_TUPLES, "the role's ", held, " words are not whole tuples at ",
                tile_words, " words per ", fp4::TILE_TUPLES, " tuples");
    fp4::check_projection(words, codes, init, has_init, plane, lut, ratio, runs, dsc, 1, K, N, tile_words, rows_p,
                          scale_shift, "the role");
    auto executed = terms.counters(M, 1);
    check_buffers(x.device(), {{"out", out}, {"counter", counter}, {"partial", partial}, {"counters", executed}},
                  {{"x", x}, {"globals", terms.globals}, {"sfa", sfa}, {"words", words}, {"codes", codes}, {"init", init}, {"has_init", has_init},
                   {"plane", plane}, {"lut", lut}, {"ratio", ratio}, {"runs", runs}, {"desc", dsc}});
    const int nk = (int)(K / fp4::BK);
    // The producers write item i + 2's descriptor into item i's slot once
    // item i + 1's last chunk has waited EMPTY on the chunk two before it;
    // the consumers read item i's slot before they release its first chunk.
    // Items i and i + 1 of three chunks or more between them order the two,
    // so every item keeps two chunks: floor(nk / S) >= 2.
    TORCH_CHECK(k_split >= 1 && k_split <= nk / 2, "k_split must be in [1, K / ", 2 * fp4::BK,
                "]: every split item keeps two K chunks, so no descriptor slot is rewritten before it is read");
    const int blocks = (int)ceil_blocks(N, fp4::BN);
    const unsigned reduce_grid = check_dense_output(out, partial, counter, M, N, k_split, T2 ? fp4::BM_T2 : BM,
                                                   blocks, grid, T2 ? 2 : 1);
    fp4::check_fp4_slot(2, slot_words, x);

    fp4::Params p{};
    if constexpr (T2) p.globals = f32_ptr(terms.globals);
    if (executed.defined()) p.executed = reinterpret_cast<unsigned long long*>(executed.data_ptr<int64_t>());
    p.x = x.data_ptr<uint8_t>();
    p.sfa = sfa.data_ptr<uint8_t>();
    p.words0 = i32_ptr(words);
    p.codes0 = codes.data_ptr<uint8_t>();
    p.init0 = i32_ptr(init);
    p.has_init0 = i32_ptr(has_init);
    p.plane0 = plane.data_ptr<uint8_t>();
    p.lut0 = lut.data_ptr<uint8_t>();
    p.ratio0 = f32_ptr(ratio);
    p.runs0 = i32_ptr(runs);
    p.desc0 = i32_ptr(dsc);
    p.words_stride = words.size(1);
    p.plane_stride = plane.size(1);
    p.tile_words = (int)tile_words;
    p.slot_words = (int)slot_words;
    p.K = (int)K;
    p.N = (int)N;
    p.E = 1;
    p.counter = counter.data_ptr<int32_t>();
    p.n_blocks = blocks;
    p.top_k = 1;
    p.a_row_mode = 2;
    p.mul_weight = 0;
    p.limit = std::numeric_limits<float>::infinity();
    p.out = out.data_ptr();
    p.out_stride = out.stride(0);
    p.inter = (int)N;
    p.rows_x = (int)M;
    p.rows_p = (int)rows_p;
    p.scale_shift = (int)scale_shift;
    p.k_split = (int)k_split;
    p.partial = k_split > 1 ? partial.data_ptr<float>() : nullptr;

    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int g = (int)grid;
    if (k_split > 1) {
        fp4::launch<2, true, true, T2>(p, g, stream);
        if (reduce_grid) {
            if constexpr (T2) fp4::dense_reduce_t2<<<reduce_grid, REDUCE_THREADS, 0, stream>>>(p);
            else fp4::dense_reduce_fp4_kernel<<<reduce_grid, REDUCE_THREADS, 0, stream>>>(
                p.partial, p.ratio0, reinterpret_cast<uint16_t*>(p.out), p.out_stride, (int)k_split, M, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else {
        fp4::launch<2, true, false, T2>(p, g, stream);
    }
}
#endif  // TESSERA_ROUTED_FUSED_FP4

// The routing tables of one MoE layer (route_worklist_kernel).  Returns
// ``ints`` -- offsets [E + 1], flat_sorted [P], one item prefix [E + 1] per
// width in ``widths`` order, then the two claim counters (0: gate/up, 1:
// down), zeroed -- and rw_sorted, fp32 [P].
std::tuple<torch::Tensor, torch::Tensor> route_worklist(torch::Tensor ids, torch::Tensor weights,
                                                         int64_t experts, std::vector<int64_t> widths) {
    TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous()
                && (ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64),
                "expert_ids must be contiguous int32 or int64 CUDA [T, top_k]");
    TORCH_CHECK(weights.device() == ids.device() && weights.sizes() == ids.sizes() && weights.is_contiguous()
                && (weights.scalar_type() == torch::kFloat32 || weights.scalar_type() == torch::kBFloat16
                    || weights.scalar_type() == torch::kFloat16),
                "routing_weights must be contiguous fp32, bf16 or fp16 [T, top_k] on expert_ids' device");
    TORCH_CHECK(!ids.is_neg() && !weights.is_neg(), "routing tensors must not be negative views");
    TORCH_CHECK(experts >= 1 && experts <= WORKLIST_EXPERTS_MAX, "the route worklist serves 1 .. ",
                WORKLIST_EXPERTS_MAX, " experts in ", WORKLIST_SMEM_DEFAULT, " bytes of shared memory, not ", experts);
    TORCH_CHECK(widths.size() <= (size_t)WORKLIST_WIDTHS_MAX, "the route worklist derives at most ",
                WORKLIST_WIDTHS_MAX, " widths");
    const int64_t P = ids.numel();
    TORCH_CHECK(P <= CLAIM_MAX, "the route count must fit int32");
    WorklistWidths w{};
    w.n = (int)widths.size();
    for (int i = 0; i < w.n; ++i) {
        TORCH_CHECK(widths[i] >= 1 && widths[i] <= CLAIM_MAX, "a superblock width must be a positive int32");
        w.bm[i] = (int)widths[i];
    }
    const int64_t E1 = experts + 1;
    auto ints = at::empty({E1 + P + w.n * E1 + 2}, ids.options().dtype(torch::kInt32));
    auto rw = at::empty({P}, ids.options().dtype(torch::kFloat32));
    int32_t* base = ints.data_ptr<int32_t>();
    const c10::cuda::CUDAGuard guard(ids.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int smem = worklist_smem_bytes((int)experts);
    auto run = [&](auto id, auto weight) {
        using IdT = decltype(id);
        using WT = decltype(weight);
        route_worklist_kernel<IdT, WT><<<1, WORKLIST_THREADS, smem, stream>>>(
            reinterpret_cast<const IdT*>(ids.data_ptr()), reinterpret_cast<const WT*>(weights.data_ptr()),
            P, (int)experts, w, base, base + E1, reinterpret_cast<uint32_t*>(rw.data_ptr<float>()),
            base + E1 + P, base + E1 + P + w.n * E1);
    };
    auto by_weight = [&](auto id) {
        switch (weights.scalar_type()) {
            case torch::kFloat32: run(id, float{}); break;
            case torch::kBFloat16: run(id, __nv_bfloat16{}); break;
            default: run(id, __half{}); break;
        }
    };
    if (ids.scalar_type() == torch::kInt32) by_weight(int32_t{});
    else by_weight(int64_t{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ints, rw};
}


torch::Tensor token_sum_input(Operand input, const torch::Tensor& out) {
    const auto& [name, tensor] = input;
    check_disjoint({"out", out}, input);
    auto values = tensor.resolve_neg();
    TORCH_CHECK(values.is_contiguous(), name, " must be contiguous");
    check_alignment(values, 16, name);
    return values;
}

torch::Tensor check_token_sum(const torch::Tensor& routed, const torch::Tensor& out, int64_t top_k) {
    TORCH_CHECK(routed.is_cuda() && routed.dim() == 2 && routed.scalar_type() == torch::kBFloat16
                && routed.is_contiguous(), "routed must be contiguous bf16 [P, H]");
    TORCH_CHECK(out.is_cuda() && out.device() == routed.device()
                && out.dim() == 2 && out.scalar_type() == torch::kBFloat16 && out.is_contiguous()
                && out.size(1) == routed.size(1) && top_k >= 0 && top_k <= CLAIM_MAX
                && (top_k == 0 ? routed.size(0) == 0
                               : routed.size(0) % top_k == 0 && routed.size(0) / top_k == out.size(0)),
                "out must be contiguous bf16 [T, H] on routed's CUDA device with T * top_k == P");
    TORCH_CHECK(routed.size(1) % 8 == 0, "H must be a multiple of 8");
    TORCH_CHECK(!out.is_neg(), "out must not be a negative view");
    check_alignment(out, 16, "out");
    return token_sum_input({"routed", routed}, out);
}

void token_sum(torch::Tensor routed, torch::Tensor out, int64_t top_k) {
    routed = check_token_sum(routed, out, top_k);
    const long tokens = out.size(0);
    const long width = out.size(1);
    const long vecs = tokens * (width / 8);
    if (vecs == 0) return;
    const c10::cuda::CUDAGuard guard(routed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    token_sum_kernel<<<vector_grid(vecs), REDUCE_THREADS, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(routed.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()),
        tokens, (int)top_k, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// token_sum with the MoE runner's shared-expert output added as the sum is
// stored (token_sum_shared_kernel).  ``shared`` is bf16 [T, H] like ``out``.
void token_sum_shared(torch::Tensor routed, torch::Tensor shared, torch::Tensor out, int64_t top_k) {
    routed = check_token_sum(routed, out, top_k);
    TORCH_CHECK(shared.is_cuda() && shared.device() == routed.device() && shared.dim() == 2
                && shared.scalar_type() == torch::kBFloat16 && shared.is_contiguous()
                && shared.sizes() == out.sizes(), "shared must be contiguous bf16 [T, H] on routed's device");
    shared = token_sum_input({"shared", shared}, out);
    const long tokens = out.size(0);
    const long width = out.size(1);
    const long vecs = tokens * (width / 8);
    if (vecs == 0) return;
    const c10::cuda::CUDAGuard guard(routed.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    token_sum_shared_kernel<<<vector_grid(vecs), REDUCE_THREADS, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(routed.data_ptr()),
        reinterpret_cast<const uint16_t*>(shared.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), tokens, (int)top_k, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#if TESSERA_ROUTED_FUSED_FP4
// Keep the existing positional arguments of both T1 and T2. Only scale_shift has a default.
template <typename... Args>
void bind_fp4(pybind11::module_& m, const char* name, void (*entry)(int64_t, Args...)) {
    m.def(name, [entry](Args... args, int64_t scale_shift) {
        entry(scale_shift, std::move(args)...);
    }, (static_cast<void>(sizeof(Args)), pybind11::arg())..., pybind11::arg("scale_shift") = 0);
}
#endif

#if !TESSERA_ROUTED_FUSED_FP4
template<typename... Args>
auto bind_channel(void (*entry)(int64_t, Args...)) {
    return [entry](Args... args) { entry(-1, std::move(args)...); };
}
template<typename... Args>
void bind_mx(pybind11::module_& m, const char* name, void (*entry)(int64_t, Args...)) {
    m.def(name, [entry](Args... args, int64_t shift) {
        entry(shift, std::move(args)...);
    }, (static_cast<void>(sizeof(Args)), pybind11::arg())..., pybind11::arg("scale_shift"));
}
// The routed entries keep their positional arguments (MX: then scale_shift) and
// take the table indices (tessera#3212) by keyword, None when read by expert.
template<bool MX, typename... Args>
void bind_routed(pybind11::module_& m, const char* name, void (*entry)(int64_t, TableIndex, TableIndex, Args...)) {
    if constexpr (MX)
        m.def(name, [entry](Args... args, int64_t shift, TableIndex idx0, TableIndex idx1) {
            entry(shift, std::move(idx0), std::move(idx1), std::move(args)...);
        }, (static_cast<void>(sizeof(Args)), pybind11::arg())..., pybind11::arg("scale_shift"),
           pybind11::arg("table_idx0") = pybind11::none(), pybind11::arg("table_idx1") = pybind11::none());
    else
        m.def(name, [entry](Args... args, TableIndex idx0, TableIndex idx1) {
            entry(-1, std::move(idx0), std::move(idx1), std::move(args)...);
        }, (static_cast<void>(sizeof(Args)), pybind11::arg())...,
           pybind11::arg("table_idx0") = pybind11::none(), pybind11::arg("table_idx1") = pybind11::none());
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("token_sum", &token_sum);
    m.def("token_sum_shared", &token_sum_shared);
    m.def("route_worklist", &route_worklist);
    m.attr("WORKLIST_EXPERTS_MAX") = WORKLIST_EXPERTS_MAX;
#if !TESSERA_ROUTED_FUSED_FP4
    bind_routed<false>(m, "routed_fused_forward", &routed_fused_forward<false>);
    m.def("dense_forward", bind_channel(&dense_forward<false>));
    m.def("dense_gather", bind_channel(&dense_gather<false>));
#if TESSERA_ROUTED_FUSED_MMA8
    bind_routed<true>(m, "routed_fused_forward_mx", &routed_fused_forward<true>);
    bind_routed<true>(m, "routed_fused_forward_t2_mx", &routed_fused_forward<true, true>);
    bind_mx(m, "dense_forward_mx", &dense_forward<true>);
    bind_mx(m, "dense_forward_t2_mx", &dense_forward_t2_mx);
    bind_mx(m, "dense_gather_mx", &dense_gather<true>);
    m.attr("MX_SCALE_SUPPORTED") = true;
    m.attr("MX_HARDWARE_MMA") = MX_HARDWARE_MMA;
    m.attr("MX_MIN_SCALE_SHIFT") = MX_MIN_SCALE_SHIFT;
    m.attr("MX_MAX_SCALE_SHIFT") = MX_MAX_SCALE_SHIFT;
#endif
    m.def("dense_sb_group_size", [](int rows, int logical_rows, int row_bytes, int64_t weight_bytes, int l2_bytes) {
        TORCH_CHECK(rows >= 0 && logical_rows > 0 && row_bytes > 0 && weight_bytes >= 0, "invalid dense schedule dimensions");
        return dense_sb_group_size(rows, logical_rows, row_bytes, weight_bytes, l2_bytes);
    });
#if TESSERA_ROUTED_FUSED_FP8
    m.attr("BM_T2") = BM / 2;
    m.def("dense_forward_roles_t2", &dense_forward_roles_t2<std::vector<torch::Tensor>>);
    m.def("quantize_t2_packed", &quantize_t2_packed,
          pybind11::arg("x"), pybind11::arg("pad_zero_row") = false);
#endif
    m.attr("MAX_ROLES") = MAX_ROLES;
    m.attr("STAGES") = STAGES;
    m.attr("BM") = BM;
    m.attr("BN") = BN;
    m.attr("HALF") = HALF;
    m.attr("BK") = BK;
    m.attr("DENSE_ROW_QUANTUM") = DENSE_ROW_QUANTUM;
    m.attr("RATE_MIN") = RATE_MIN;
    m.attr("RATE_MAX") = RATE_MAX;
    m.attr("ROUTED_RATE_MAX") = ROUTED_RATE_MAX;
    m.attr("SLOT_WORDS_MAX") = SLOT_WORDS_MAX;
    m.attr("WORD_STAGES") = WORD_STAGES;
    m.attr("WORD_STAGES_MIN") = WORD_STAGES_MIN;
    m.attr("MMA8_GATE_UP_B_PREFETCH") = MMA8_GATE_UP_B_PREFETCH;
    m.attr("MMA8_A_RING") = MMA8_A_RING;
    m.attr("GATE_UP_RATE_MAX") = gate_up_rate_max();
    m.attr("SMEM_FIXED_GATE_UP") = smem_fixed(0);
    m.attr("SMEM_FIXED_DOWN") = smem_fixed(2);
    m.attr("SHARED_TABLE_LAYOUT") = 1;   // routed_fused.SHARED_TABLE_LAYOUT (tessera#2560)
    m.attr("INDEXED_TABLE_LAYOUT") = 1;  // routed_fused.INDEXED_TABLE_LAYOUT (tessera#3212)
    m.attr("BM_WIDE") = BM_WIDE;
    m.attr("HAS_WIDE_GATE_UP") = has_width(FAMILY_FP8, FAMILY_MMA8, 0, BM_WIDE);
    m.attr("HAS_WIDE_DOWN") = has_width(FAMILY_FP8, FAMILY_MMA8, 2, BM_WIDE);
    m.attr("A_REGION_BYTES_WIDE") = a_region_bytes(BM_WIDE);
    m.attr("PAIRED_K32_BUILD") = PAIRED_K32_BUILD;
    m.def("paired_k32_scope", &paired_k32_scope);
    m.def("launch_smem_bytes", [](int64_t mode, int64_t slot_words, int64_t bm, bool paired, bool shared) {
              TORCH_CHECK(!paired || (FAMILY_MMA8 && (mode == 0 || mode == 2) && slot_words == 8 && bm == BM_WIDE),
                          "paired shared memory requires E4M3 MMA, mode0/2, R4 slot8, BMT128");
              return (int64_t)launch_smem_bytes((int)mode, (int)slot_words, (int)bm, paired, shared); },
          pybind11::arg("mode"), pybind11::arg("slot_words"), pybind11::arg("bm"), pybind11::arg("paired") = false,
          pybind11::arg("shared") = false,
          "dynamic shared memory for the original or paired launch at the declared geometry; shared: gate and up read one table");
    m.attr("BDESC_INTS") = BDESC_INTS;
    m.attr("WINDOW_BITS") = WINDOW_BITS;
    m.def("smem_bytes", [](int64_t mode, int64_t slot_words) { return (int64_t)smem_bytes((int)mode, (int)slot_words); },
          "dynamic shared memory the launch of ``mode`` needs at ``slot_words``-word slots");
    m.def("word_stages", [](int64_t mode, int64_t slot_words) { return (int64_t)word_stages((int)mode, (int)slot_words); },
          "word stages the launch of ``mode`` cycles through at ``slot_words``-word slots");
    m.def("max_dynamic_smem_bytes", [](int64_t device) { return (int64_t)max_dynamic_smem_bytes((int)device); },
          "cudaDevAttrMaxSharedMemoryPerBlockOptin of the device");
    m.attr("THREADS") = THREADS;
    m.attr("FAMILY_FP8") = FAMILY_FP8;
    m.attr("FAMILY_MMA8") = FAMILY_MMA8;
    m.attr("VALUE_A_PREFETCH") = VALUE_A_PREFETCH;
#else
    // The E2M1 family's library: its own entries and geometry.
    m.attr("BM_T2") = fp4::BM_T2;
    m.def("quantize_t2", &fp4::quantize_t2);
    bind_fp4(m, "routed_fused_forward_fp4", &routed_fused_forward_fp4<>);
    bind_fp4(m, "routed_fused_forward_fp4_t2", &routed_fused_forward_fp4<torch::Tensor, std::optional<torch::Tensor>>);
    bind_fp4(m, "dense_forward_fp4", &dense_forward_fp4<>);
    bind_fp4(m, "dense_gather_fp4", &dense_gather_fp4);
    bind_fp4(m, "dense_forward_fp4_t2", &dense_forward_fp4<torch::Tensor, std::optional<torch::Tensor>>);
    m.attr("BM") = BM;
    m.attr("BN") = fp4::BN;
    m.attr("HALF_ROWS") = fp4::HALF_ROWS;
    m.attr("TAIL_TUPLES") = fp4::TAIL_TUPLES;
    m.attr("MAX_SCALE_SHIFT") = fp4::MAX_SCALE_SHIFT;
    // The routed launch takes a programmatic-dependent-launch flag (tessera#2734).
    m.attr("ROUTED_PDL") = true;
    m.attr("BK") = fp4::BK;
    m.attr("A_PREFETCH") = fp4::A_PREFETCH;
    m.attr("RATE_MIN") = RATE_MIN;
    m.attr("RATE_MAX") = RATE_MAX;
    m.attr("SLOT_WORDS_MAX") = SLOT_WORDS_MAX;
    m.attr("WORD_STAGES") = fp4::WSTAGES;
    m.attr("DESC_WORDS") = fp4::DESC_WORDS;
    m.attr("WINDOW_BITS") = WINDOW_BITS;
    m.attr("SMEM_FIXED_GATE_UP") = fp4::smem_fixed(0);
    m.attr("SMEM_FIXED_DOWN") = fp4::smem_fixed(2);
    m.attr("SHARED_TABLE_LAYOUT") = 1;   // routed_fused.SHARED_TABLE_LAYOUT (tessera#2560)
    m.def("smem_bytes", [](int64_t mode, int64_t slot_words, bool shared) {
              return (int64_t)fp4::smem_bytes((int)mode, (int)slot_words, shared); },
          pybind11::arg("mode"), pybind11::arg("slot_words"), pybind11::arg("shared") = false,
          "dynamic shared memory the launch of ``mode`` needs at ``slot_words``-word slots; shared: gate and up read one table");
    m.def("launch_decodes", [](int64_t mode, int64_t r_lo, bool two) {
              return fp4::launch_decodes((int)mode, (int)r_lo, two); },
          "whether the launch of ``mode`` instantiates the run pair (r_lo; two: a second run at r_lo + 1)");
    m.def("max_dynamic_smem_bytes", [](int64_t device) { return (int64_t)max_dynamic_smem_bytes((int)device); },
          "cudaDevAttrMaxSharedMemoryPerBlockOptin of the device");
    m.attr("THREADS") = THREADS;
    m.attr("FAMILY_FP8") = FAMILY_FP8;
    m.attr("FAMILY_MMA8") = FAMILY_MMA8;
    m.attr("FAMILY_FP4") = FAMILY_FP4;
#endif
}
