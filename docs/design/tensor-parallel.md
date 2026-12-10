# Tensor parallelism: one artifact, any TP degree

**Status:** the Tessera-side mechanism is built and tested (schema minor 4,
`slicing.slice_unit`, 2026-09-02), and so is the serving plugin's per-rank
loader, including the gate that decides which axis each route may be cut on
(2026-09-02, #7). **Update 2026-09-15 (contract v29):** the two-box TP=2 gate
has run. The contract publishes `max_world_size: 2` for all three families,
each unit naming a world-size receipt: two two-rank serves of the GLM-5.3-Flash
4-layer stub, one route trace per rank, and a KL against a single-rank arm,
graded `route_only`
(`docs/measurements/tessera-glm53-a4-stub-tp2-world-size-2026-09-15.md`,
tessera#514). Beside it the contract publishes `loader_axes`, which is what the
loader *does*, and `kv_head_replication`. **Update 2026-09-17:** the A4 stub's
4.26x median excess over the BF16 control in that KL is re-drawn quantization
noise, not error the sharded path adds: against the BF16 reference the A4 stub's
KL is the same at TP1 and TP2 (ratio 1.0017, 95% CI [0.990, 1.014]), and the
share of the TP2 delta that is added error is 0.7% (CI [-1.6%, +3.0%])
(`docs/measurements/tessera-glm53-a4-stub-tp2-excess-resolved-2026-09-17.md`).
The text below was written before that serve and is kept as the design record.

## The claim

A Tessera artifact is **tensor-parallel by construction**. The exporter writes
one whole unit per Linear and never learns the TP degree; every rank cuts
exactly its own shard out of those bytes at load, in either serving residency
mode, with no re-encoding and no per-degree artifact.

This replaces what the project used to do, which was to encode one artifact per
TP degree — the `partA`/`partB` half-artifacts a two-box GLM serve was built
from. Those are not a product: they double the build, they cannot be re-served
at a different degree, and they make "the checkpoint" a function of the cluster
it was built for.

## Why it works

A Tessera unit is one Linear's weight `[rows=N, cols=K]`, and every plane it
carries is indexed by something a rectangle restricts cleanly:

| plane | indexed by | slices along |
|---|---|---|
| BODY, COMPLETION | one stream per column, position down the column | rows and columns |
| SCALE_BASE (per 32), SCALE_REFINE (per 16) | `(row * cols + col) // block` | rows freely, columns on a block |
| DIAG_SV — also the CHANNEL plane's row scale | output channel | rows |
| DIAG_SU | input channel | columns |
| RELEASE | position, ordered within a superblock | see below |
| ALPHABET, DESCENDANT, the LUT table, the global | whole unit | carried across |

Exactly one thing is not a restriction. A column's body is a bit stream that
the decoder enters at row 0 from a **pinned zero** trellis state — `encode.py`
pins it for both bodies, "exactly as the decoder assumes". Entered at row `r0`
it must start from whatever the rows above left in the register. So the state
is stored, one word per column, on a new plane:

* **WINDOW body** — the state is the last `window_bits` bits of the column's
  stream before the cut, so `state_t = ((state_{t−1} << R) | bits_t) mod 2^L`
  continues unbroken.
* **TCQ body** — the state is the convolutional register before the
  super-symbol the cut lands on: `sum_{k=1..memory} select_{−k} << (memory−k)`,
  newest bit at the top, exactly `ConvCode.step`'s convention.

Both are computed with the decoder's own replay over a **bounded tail** —
`ceil(L / R)` positions fill a window, `memory + 1` super-symbols fill a
register — so a cut costs O(1) in the rows above it, not O(rows).

At `row_offset == 0` there is nothing to store: the plane is absent, the pinned
zero applies, and the bytes are the bytes the exporter wrote. Every artifact
ever written is therefore byte-identical across this schema minor, and the
identity slice of any unit is that unit. `tests/test_slice_unit.py` holds that
against hashes recorded from the tree at 3d419e7.

### The RELEASE plane restricts because the placement is a threshold

S9 releases, within each superblock, the `n` positions of largest decoded
`|value|`, ties broken by ascending position. That is a *threshold* set: there
is a cutoff in the total order such that a position is released exactly when it
sits above it. Intersecting a threshold set with any subset `S` leaves the
elements of `S` above the same cutoff — which is the top `|S ∩ released|` of
`S`, in the same order. So a shard's released set is a legal S9 placement for
the shard, at the counts the restriction gives, and the decoded magnitudes it
ranks by are the parent's own (the shard's body replays to the same codes and
its scale field is the parent's restricted).

The counts, though, are *not* the release quota of the shard's total, and no
quota reproduces them — so a shard writes the RELEASE descriptor with
`PER_SUPERBLOCK` granularity and its counts on the wire, where a whole unit
writes one total and lets the reader respread it. And because the placement is
defined *within* a superblock, a released unit cuts columns only on superblock
boundaries.

## Granularity: where a cut may fall

`slicing.shard_granularity(unit_or_manifest) -> (row_granularity,
col_granularity)` and `slicing.can_shard(unit, tp, axis)`. Both are derived from
the checks `slice_unit` applies, not asserted beside them.

**Rows.** `arity * span`.

* `arity` because a cut must land on a trellis step, and a step covers `arity`
  weight rows (2 on a k-tuple grid).
* `span` because the stored labels of a span-L super-symbol are read together
  and position 0's label is *derived* from them — so entering a super-symbol
  halfway carries a **label phase** no state can express. At a super-symbol
  boundary there is no residual phase, and the convolutional register is the
  whole of the carried state. The window body is always span 1.
* Never raised. A row that is *not* a whole number of scale blocks used to
  raise it, so that a run of rows closed the straddling block; but the block
  planes are indexed `(row * cols + col) // block`, and when a block spans two
  rows no rectangle of the unit is a run of the plane — not even the whole of
  it. `slice_unit` refuses every cut of such a unit and `can_shard` refuses the
  unit, from one predicate (`_block_straddles_rows`), rather than reporting a
  granularity that would not have sliced (tessera#235). No *encoder* produces
  one, and since tessera#260 no *writer* accepts one:
  `encode._pack_scales` and `build_unit_artifact` refuse an S6b width that is
  not a whole number of 32-weight groups from one
  `grammar.require_scale_groups` (tessera#57), and the writer refuses the
  weaker `half`-group rule on the other block plane (tessera#56). A cutter is
  handed an `EncodedUnit` and not an artifact, though, and one restricted by
  hand passes no writer at all, which is why the cutter is asked about it.

**Columns.** The scale plane's block, raised by the rate schedule's column
period (`shard_geometry.column_period`).

| scale plane | column granularity | why |
|---|---|---|
| CHANNEL (E4M3 / FP8 route) | **1** | one scale per output row; no column structure at all |
| LUT (NVFP4 route) | 16 | one nibble per 16 weights along the row |
| S6B | 32 | a base byte per 32, a nibble per 16 |
| ...with releases | ×→ 256 | the superblock: S9's placement is per superblock |
| ...with a canonical Bresenham mix | ×→ q | the root's denominator `q` (a divisor of 256): the schedule repeats with period `q`, and a window on multiples of `q` is the canonical schedule of its own width, so its quota is exact (tessera#2912) |
| ...with an importance-placed mix | ×→ 256 | the superblock: tessera#2727 keeps the quota only per complete superblock |

The served FP8 route is therefore the cheapest thing in the format to shard:
column granularity 1, row granularity 1.

A mixed schedule is checked by arithmetic, never by the boundary rule that is
supposed to imply it: `slice_unit` refuses a cut whose rates do not sum to
`root × width` exactly.

**Rotation is refused.** An `R_in`-only unit's rotation blocks are a
blockwise-Hadamard structure a cut would break silently — the block is the
largest power of two dividing the unit's width, capped at 128
(`diagonals.rotation_block_for`), and is derived, not stored. Nothing ships rotation — it
measured dead at 1.003x on the GLM experts, whose inputs are already Gaussian —
so this costs nothing, but a silent slice of a rotated unit would be garbage.

## The loader contract

What the serving plugin implements, per rank, per module. `slice_unit` accepts
a `ParsedUnit` and takes the code, superblock, arity, parent shape and parent
digest off it, so the whole contract is one call.

```python
parsed = parse_unit_artifact(blob, device=device)   # or the streamed reader
# Everything below is the LAYER's statement, read off the layer vLLM hands
# create_weights (tp_rank/tp_size, input_size/output_size, and for
# QKVParallelLinear num_kv_head_replicas); nothing is inferred from the tile.
# The global shape against the tile names the axis: equal -> served whole
# (ReplicatedLinear); output_size == sum(out_partitions) * tp -> output cut;
# input_size == in_size_per_partition * tp -> input cut; anything else refused.
replicas = num_kv_head_replicas if member in ("k", "v") else 1   # 1 unless declared
shards = tp // replicas                        # distinct shards of this member
assert member_rows == out_partition * shards   # or the wire is not this layer's module
lo = (rank // replicas) * out_partition
shard = slice_unit(parsed, rows=(lo, lo + out_partition))   # column-parallel Linear
lo = rank * in_size_per_partition                           # the input axis IS even
shard = slice_unit(parsed, cols=(lo, lo + in_size_per_partition))  # row-parallel
```

| vLLM layer | what is split | the call | note |
|---|---|---|---|
| `ColumnParallelLinear` | output features = **rows** | `rows=(lo, hi)` | |
| `QKVParallelLinear`, `MergedColumnParallelLinear` | output features, per member | one `slice_unit` per fused member | the fused container (`fused.py`) is framing: each member is its own unit and is sliced on its own rows. q/k/v shard by **heads**, so the row range is the member's own head range, not an even split of the container — and under GQA with `num_kv_heads < tp` vLLM replicates KV heads, so two ranks can ask for the *same* k/v rows. `slice_unit` takes any contiguous range, so an overlap is ordinary; it is not an error to detect. **`plan_shard` agrees since #32:** it takes `output_partition_sizes` and the declared roles as **lists**, gives every member its own `RoleShard(lo, hi, shards)`, and asks `can_shard` with the member's own `shards` — `tp // num_kv_head_replicas`, which is the layer's `num_kv_heads`, not `tp`. Since tessera#303 that replication is **read off the layer** (`layer_replicas`), never inferred from a role holding fewer shards than ranks, and the member's rows on the wire must equal `out_partition × shards` exactly — a wire holding one rank's tile of a ColumnParallel member is refused by name, not served whole on every rank. It never reads the two lists' **sums** as agreement: the lengths, and wherever the output is whole the per-member extents, are compared before any branch, so a container stacked `[4, 8, 4]` against a layer that reads `[8, 4, 4]` is refused by member name rather than served as a whole module (tessera#234) |
| `RowParallelLinear` (`o_proj`, `down_proj`) | input features = **columns** | `cols=(lo, hi)` | |
| `FusedMoE` with expert parallelism | whole experts | no slicing | EP moves units, it does not cut them |
| `FusedMoE` with tensor parallelism inside an expert | as the dense cases | `rows=` for w1/w3, `cols=` for w2 | |

Before cutting, ask `can_shard(unit, tp, axis)` with `axis` in
`{"row", "column"}` — `"row"` for a column-parallel Linear, `"column"` for a
row-parallel one. It answers with the same rule `slice_unit` enforces, and a
`False` is a real refusal, not a preference. Both `can_shard` and
`shard_granularity` accept an `EncodedUnit`, a `ParsedUnit` (taking the
superblock and arity off the parse, which is what a loader holds) or a bare
`Manifest` (what a reader holding only the header has). PrismaQuant's
`check_serving_shape` is to consume the same pair; nothing consumes it yet
(see *What remains*).

**Both residency modes.** Slicing is a layout operation on planes, so it is
mode-agnostic:

* *Resident* — parse the unit, slice, then hand the shard to the materialiser
  the route wants: `stock.materialize_stock` for the NVFP4 triple or the
  per-channel FP8 pair, `decode.materialize_fp8` for the pair directly, or
  `decode.reconstruct_unit` for the dequantised tile. Each returns the
  parent's own output restricted to the shard — including the packed-nibble
  and per-16-scale layouts, which are a second layout over the same values and
  are tested on shards on both axes. The parent's planes are dropped after the
  cut.
* *Streamed* — parse the unit, slice, keep the **shard's** planes resident and
  decode per forward. The shard is an ordinary unit, so the streamed decoder
  needs no new path; what it needs is to carry the shard's `initial_state`,
  which it does automatically because every decode entry point
  (`decode_codes_mixed`, `replay_body`, `replay_window`, `materialize_fp8`,
  `stock.materialize_stock`) reads it off the unit.

A rank cuts **its own** shard only. That is what makes the cost O(1) in the
TP degree per rank; see the receipt for the measured numbers.

**Provenance.** Every shard's manifest carries `row_offset`, `col_offset`, the
parent's shape and the parent manifest's digest, so two ranks holding two
shards can prove they came from one artifact without either holding the other's
bytes. The parent is always the *original* -- the whole unit the exporter
wrote -- so a shard of a shard carries the same extent and digest as its
parent with its offsets composed, and writes the record a direct cut would
(tessera#140 fixed a writer that named the immediate parent's extent under
the original's offsets). The encoder profile id is *unchanged* by slicing: a
shard is decoded by the same trellis over the same grid at the same span. A
shard is not a different encoding. Neither is the `encoder_fixture_id` — which
names the encoder that *produced* the bytes, and a cut produces none — so the
serving loader's `_reparse_shard` forwards the parent's explicitly, `None`
included, instead of letting `build_unit_artifact` stamp this build's
(tessera#236).

## Kernel implications

A sliced unit is an ordinary unit whose column streams begin with an explicit
initial state. **A kernel must take that state as an input rather than hardcode
zero.**

* The **window lane** already does, by accident of a good design: `lane_planes.
  pack_window_planes` prepends `window_bits` pad bits to each column, and the
  pad *is* `state_{−1}`. Writing the shard's stored state there instead of
  zeros makes the kernel's first window read — at bit `(t+1)·R` for `t = 0` —
  produce `(init << R | bits_0) mod 2^L`, which is the recursion's own first
  step. **No kernel change at all.** `test_slice_unit` runs
  `tessera_gemv_window` on tp=2 shards and matches the reference decode.
* The **span-2 trellis lane** refuses a shard. Its `SELECT_PAD` is the same
  opportunity, but the eight pad bits feed a window whose bit order
  `build_span2_luts` reverses, and threading the state through that reversal is
  unwritten and untested. `pack_unit_for_kernel` therefore fails closed with a
  message naming the row offset. Packing a shard against the pinned zero would
  decode to plausible wrong weights in silence, which is the one outcome this
  codebase exists to prevent. Since 2026-09-02 the *serving* refusal arrives
  earlier and in the operator's vocabulary: `ROUTE_TP_AXES` marks the NVFP4
  route's row axis `refused`, so `create_weights` says so with the
  `tensor_parallel_size` and the layer kind before a blob is read. The packer's
  refusal stays as the backstop for any other caller.

* The **Triton parsed path**, `kernel_window.prepare_from_parsed`, threads the
  state as a separate kernel argument (`prepare_window_unit(..., initial=)`)
  over a *zero* pad. It read `getattr(unit, "initial_window", None)` until the
  2026-09-02 math audit — an attribute nothing defines, so it was always `None`
  and every parsed shard was prepared against the pinned zero. Fixed to
  `initial_state`, the name `slicing.SlicedUnit` uses and the field the
  INITIAL_STATE plane parses into.
* The **BF16 route** (`bf16_route.prepare_bf16_unit`) now passes the state into
  `pack_window_planes`, and the streamed decoder reads it back out of the pad
  through `window_pad_state`. Costs no resident byte: the pad bits were being
  written as zeros anyway.
* The **window GEMV** (`kernel_window_gemv`) **refuses** a shard.
  `csrc/window_gemv.cu:17,23` states that the pad is not stored and that lane 0
  of tile 0 reads its history from a zero it supplies itself, so taking a start
  state is a kernel change rather than a packing change. `prepare_from_parsed`
  and `prepare_value_unit` raise, naming the two lanes that do serve a shard.

**One body format, two incompatible state mechanisms — do not cross them.**
`pack_unit_for_kernel` / `tessera_gemv_window` carry `state_{−1}` **in the plane
pad**; `kernel_window.prepare_window_unit` packs a **zero pad** and passes
`initial` as a **separate argument**. Both are correct today because no caller
mixes them, but a plane built by the first and fed to the second with a nonzero
`initial` double-counts the state. A third mechanism would be one too many.

Any future kernel that reads the BODY plane directly inherits the same
obligation: take the state, or refuse a unit that carries one. Three of the four
consumers above did neither until they were audited, and every one of them
passed its tests, because a whole unit's start state is zero and that is what
the tests exercised.

## Cost

Measured in `docs/measurements/tessera-tp-slicing-2026-09-02.md`. In summary:

* the INITIAL_STATE plane is `(tp − 1) × state_bits / rows` bpp on a row cut
  (rank 0 carries none) and **nothing at all** on a column cut — 0.0034 bpp,
  0.08% of the wire, for a GLM-5.3-Flash expert `w1` at tp=2, and 0.03–0.6%
  across the GLM expert shapes at tp ∈ {2,4,8};
* a rank's own cut is 36% of the parse it follows and 44% of the decode, and
  is O(1) in the rows above it: on a 12288-row unit the last rank's cut is
  14.7 ms at tp=2 and 14.7 ms at tp=16, where replaying the whole prefix cost
  15.1 ms and 21.3 ms;
* *materialising* a shard as its own artifact costs more than the state plane,
  because the per-unit ALPHABET table (2^L bytes for a window body) is
  duplicated per shard. That cost is a *transient* on the serving path, not a
  resident one: the plugin's loader does round-trip each shard through bytes
  (`_reparse_shard`, below), because only the wire carries a released unit's
  restricted per-superblock counts — but the blob and its duplicated table are
  freed as soon as the parse returns, and what the rank holds afterwards is one
  shard-sized parse. Nothing is duplicated on disk: there is still one artifact
  per unit, and every rank reads the same one.

## Routed MoE topologies: what the research owner accepts, and what it refuses

Everything above is the dense Linear story. A routed expert stack is a different
object: its wire stride is the maximum over every expert's blob, so a rank that
holds a subset of experts cannot check it. That single fact decides most of the
table below.

Read at `src/tessera/serving/moe_route.py` on master.

**The ordinary expert route reads the live tensor-parallel coordinates.**
Without a `research_selected_moe` declaration, the constructor sets `_tp_size`
to `int(moe.moe_parallel_config.tp_size)` and `_tp_rank` to
`int(moe.moe_parallel_config.tp_rank)`; it does not pin them to one and zero
(`TesseraMoEMethod.__init__` in `moe_route.py`). The compact native window
lane uses those coordinates for rank-local loading; the materialising FP8
branch is the fallback when that lane is unavailable. The research parallel
refusal below runs only for an explicit research declaration. Reading the live
coordinates does not by itself qualify a multi-rank serve.

**The research selected owner declares its own degree, and the checkpoint seals
it.** `expected_tensor_parallel_size` is a `research_selected_moe` field
restricted to exactly 1 or 2 (`ResearchSelectedMoeConfig.__post_init__`), and
`_require_research_parallel_contract` refuses a live `tp_size` that disagrees.
A TP1 checkpoint therefore cannot be served at TP2, and a
TP2 checkpoint cannot be served at TP1. Both are the same encoded bytes with a
different declaration, so covering both degrees costs two exports. That is a
deliberate property of a sealed declaration, not an oversight.

### Refused, with the reason

| Topology or setting | Where it is refused | Why |
|---|---|---|
| `tp_size != expected_tensor_parallel_size` | `_require_research_parallel_contract` | The declaration is the contract; a rank cut the export did not plan is not served. |
| `expected_tensor_parallel_size` outside {1, 2} | `ResearchSelectedMoeConfig.__post_init__` | Only these two degrees have a slicer path. |
| Expert parallelism, `ep_size != 1` or `use_ep` not `False` | `_require_research_parallel_contract`, and again in `create_weights` when a rank holds fewer experts than the sidecar declares | The wire stride is the maximum over every expert's blob, so a rank holding a subset cannot check the invariant. Expert parallelism needs its own contract and its own evidence, not a relaxation of this one. |
| EPLB, `enable_eplb` not `False` | `_require_research_parallel_contract`, and `supports_eplb` returns `False` | EPLB adds redundant physical experts, so the parameter holds more rows than the sidecar declares and the stride has no expert to check. |
| `dp_size`, `pcp_size` or `sp_size` other than 1 | `_require_research_parallel_contract` | No measured path; the guard takes exact integers, so a float or bool that compares equal is refused too. |
| `tp_rank` outside `[0, expected_tp)` | `_require_research_parallel_contract` | A rank index the export did not plan. |
| Deferred finalize, `defer_moe_finalize` | `_require_research_parallel_contract` | The combination is unmeasured. |
| At TP2, `skip_final_all_reduce` | `_require_research_parallel_contract` | A column-cut stack needs exactly the stock final reduction to reassemble the single-rank output. |
| An intermediate size that does not divide by the declared degree, or runtime padding | `create_weights` | The sidecar's geometry is the contract; a padded or off-contract cut is refused rather than loaded. |
| Streamed mode | `build_tessera_moe_method` | A streamed expert stack would decode E x 2 containers inside every forward. That is a different kernel story with no measurement behind it. |
| CUDA graphs, anything but `enforce_eager` | the `enforce_eager` check at construction | The research owner has eager evidence only. |
| A non-gated MoE, `is_act_and_mul` false | the gated check at construction | Its `w13` is one shard rather than the gate and up pair the sidecar's groups describe. |
| Any FP8 MoE backend other than stock TRITON, or a monolithic experts class | the backend check at construction | The selected expert mapping covers stock TRITON FP8 only. |

### What "attested" means here, and what it does not

`runtime_contract.json` at contract 22 publishes `max_world_size` 1 for all three
declared units, `TESSERA_E2M1_K2`, `TESSERA_E4M3_K1` and `TESSERA_BF16_K1`. The
contract says in its own `units_note` that this is an attestation bound, the
largest world size a served receipt covers, and that a serve above it is
unattested rather than refused. So a TP2 serve of the E4M3 window route is
allowed to be attempted by the loader and is not covered by any receipt, which
is the honest reading of both halves.

Two consequences worth stating plainly:

* A TP2 serve of a routed checkpoint is also the first multi-rank serve of that
  checkpoint's dense E4M3 Linears. Their `loader_axes` are `sharded` on both
  axes, so the loader will attempt the cut, but nothing in the contract attests
  a multi-rank serve of them either.
* `TESSERA_E2M1_K2` has `row` status `refused`, so that family cannot be row
  sharded on any rank. Combined with the absence of a `routed_moe` lane cell for
  it, an E2M1 expert stack has no TP2 path at all today, whatever the
  declaration says.

## What remains

* ~~**The serving plugin's per-rank loader**~~ — **built 2026-09-02.**
  `tessera.serving.sharding._shard_unit_for_rank` asks `can_shard` (refusing
  with the granularity), calls `slice_unit`, and re-derives the parsed view by
  writing the shard and reading it back, so the route downstream holds a
  `ParsedUnit` whose manifest describes the rows this rank actually has — the
  shard record, the restricted release counts and all. `shard_parsed_roles` cuts
  fused roles independently on the row axis, each to the range `plan_shard`
  derived from that member's own `output_partition_sizes` entry and the
  layer's declared `num_kv_head_replicas` — so a KV role vLLM replicates is
  cut into `tp // replicas` (= `num_kv_heads`) shards rather than `tp` of
  them, and two ranks holding the same rows is planned rather than refused
  (#32). The plan is the layer's contract, not the tile's shape: `plan_shard`
  takes the layer's own TP coordinates and global `input_size`/`output_size`,
  and a wire the size of one rank's tile is refused rather than handed back
  as a replicated module (tessera#303).
  Unit-tested at tp=2 on both axes and both shipping wires against the parent's
  own decoded slice, and at tp=4 over 2 shards for the replicated case
  (`tests/test_serving_sharding.py`); the E4M3/window route threads the start
  state into `prepare_window`'s pad. What is still missing is the served gate,
  below; nothing here has run on two ranks.
* ~~**The plugin's TP gate**~~ — **built 2026-09-02 (#7).** The loader was
  reachable and the config gate in front of it was not: `TesseraConfig` refused
  every `tensor_parallel_size > 1` at method construction, with a message
  saying `slicing.slice_unit` was not in the build. It was — the seam above
  calls it. The gate is now two gates that answer two questions:
  `sharding.require_a_cutter` refuses a TP group in a build with **no** slicer
  (kept rather than deleted: a build without one must refuse rather than hand
  every rank the whole unit), and `sharding.require_axis_supported` refuses the
  one **axis** a route's decoders cannot start from, at `create_weights`, where
  `plan_shard` has just named it. The per-axis answer is one table,
  `sharding.ROUTE_TP_AXES`: `TESSERA_FP8` cuts both axes, `TESSERA_NVFP4` cuts
  columns only. `runtime_contract.json` publishes that table as
  `tensor_parallel.units[].loader_axes` and `contract.validate_serving_contract`
  refuses a document that disagrees with it, so the published claim and the
  executed behaviour are one artifact.
  **The NVFP4 row cut is refused on every rank, including rank 0**, whose shard
  starts at row 0, carries no INITIAL_STATE plane and would in fact pack:
  refusing only where it bites would leave rank 0 building a layer while its
  peers raised, and a group whose ranks disagree about whether a module exists
  hangs on its first collective instead of failing.
* **A served two-box TP=2 gate** — the artifact serving correctly on two ranks,
  KL-vs-BF16 against the same artifact served on one. Until that runs, the
  claim here is "the bytes slice exactly, and the loader will attempt a cut",
  which is what the tests show, and not "the model serves tensor-parallel".
  Concretely, a TP=2 serve must still confirm four things no unit test reaches:
  that the two ranks' `create_weights` agree on the axis and neither hangs the
  group; that the per-rank census names one Tessera route per declared Linear
  on **both** ranks (a rank silently falling back would look like a slightly
  worse model); that the all-reduce of a column-cut `down_proj`/`o_proj`
  reassembles the single-rank output, measured as KL-vs-BF16 against the
  one-rank arm on the same bytes; and that an E4M3 row cut — the axis only the
  window body can start — is right *in the serve*, not only in
  `materialize_fp8`'s byte check at load. Only after that does
  `max_world_size` move off 1, per family and per axis, and it moves for the
  family the serve covered and no other.
* **The span-2 kernel lane's start state** — B1's, if the trellis lane is ever
  wanted under TP. The window lane, which is the shipping E4M3 wire, is done.
* **A cluster-side shape check** — PrismaQuant's `check_serving_shape` should
  call `can_shard` at admission so an allocation that cannot be sharded at the
  declared TP degree is refused at build time, not at load.
