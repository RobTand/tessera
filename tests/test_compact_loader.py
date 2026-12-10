"""The compact loader (``tessera.compact_prep``) against the materialising reader.

Two contracts, in the two halves this file is split along:

* **CPU -- metadata and refusals.**  ``parse_unit_metadata`` must accept
  exactly the bytes ``parse_unit_artifact`` accepts and refuse exactly the
  bytes it refuses, with the same words.  The legacy corpus is the shipped
  wire population (span-1/span-2 TCQ, LUT/S6b/CHANNEL planes, a row shard
  with INITIAL_STATE, a RELEASE unit, a diagonals unit), and the mutations
  walk truncations and byte flips through the header, the manifest and the
  plane region.

* **GPU -- the rank-local planes.**  ``prepare_span2_compact`` must be
  byte-equal to ``lane_planes.prepare_span2_planes`` on the shard
  ``sharding.shard_parsed_roles`` produces -- every key, ``torch.equal`` --
  whole unit and TP2/TP4 row and column cuts; and
  ``prepare_window_compact`` must be byte-equal to
  ``kernel_window_gemv.repack_window_body``'s tile-word layout with the
  sliced CHANNEL row scale, carrying the row cut's incoming window history as
  ``initial_state`` int32[cols] in original column order.

The actual A4 expert wires (``a4_export`` root) exercise the shipping
geometry when this box carries the checkpoint; the encoded units exercise the
same cuts everywhere else.  ``no multiple-of-16 rule`` is asserted directly:
M in {9, 15, 17} builds a window unit when the caller supplies the plan.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import box_artifacts

from tessera.errors import GrammarError
from tessera.unit_artifact import parse_compact_wire

cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the compact plane packers are CUDA paths")

LEGACY = Path(__file__).resolve().parent / "data" / "legacy"
CORPUS = sorted(LEGACY.glob("*.tessera"))

A4_TENSOR = "model.language_model.layers.3.mlp.experts.0.{projection}.wire"


# ---------------------------------------------------------------------------
# CPU: metadata parity and identical refusals
# ---------------------------------------------------------------------------


def _facts_from_parsed(parsed) -> dict:
    geometry = parsed.manifest.geometry
    root = int(parsed.manifest.branch.root_q256)
    return {
        "grid": parsed.grid.name,
        "body": parsed.body.name,
        "plane": parsed.manifest.scale_plane.kind.name,
        "q256": root // parsed.grid.arity,
        "rows": int(geometry.rows),
        "columns": int(geometry.columns),
        "span": int(parsed.manifest.span),
    }


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.stem)
def test_metadata_agrees_with_the_materialising_reader(path):
    """The compact reader's facts are the reference reader's facts, on every
    shipped legacy wire -- including the shard's INITIAL_STATE and the
    RELEASE unit's override count."""
    from tessera.unit_artifact import parse_unit_artifact, parse_unit_metadata

    blob = path.read_bytes()
    parsed = parse_unit_artifact(blob)
    metadata = parse_unit_metadata(blob)
    assert metadata.manifest.manifest_digest() == parsed.manifest.manifest_digest()
    assert metadata.role_facts() == _facts_from_parsed(parsed)
    assert metadata.rates == tuple(int(r) for r in parsed.unit.rates)
    assert metadata.n_released == int(parsed.unit.release_index.numel())
    if parsed.manifest.shard is not None and parsed.manifest.shard.has_initial_state:
        assert metadata.shard_state is not None
        assert torch.equal(metadata.shard_state, parsed.unit.initial_state)
    else:
        assert metadata.shard_state is None
    if parsed.body.name == "TCQ":
        assert metadata.completion_limit == parsed.unit.completion_limit


def _refusal(fn, blob):
    try:
        fn(blob)
    except Exception as exc:  # noqa: BLE001 -- the refusal IS the value
        return (type(exc).__name__, str(exc))
    return None


def _mutations(blob: bytes):
    """Truncations through every region and flips at the first, middle and
    last plane bytes, plus manifest and header bytes."""
    out = []
    for cut in (0, 8, 12, 24, 25, len(blob) // 2, len(blob) - 1):
        if cut < len(blob):
            out.append(blob[:cut])
    for offset in (0, 12, 20, 28, len(blob) // 2, len(blob) - 1):
        mutated = bytearray(blob)
        mutated[offset] ^= 0x01
        out.append(bytes(mutated))
    return out


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.stem)
def test_mutated_wires_are_refused_identically(path):
    """One validation path: whatever the reference reader says about a
    mutated wire -- accept or refuse, and in what words -- the compact reader
    says exactly the same."""
    from tessera.unit_artifact import parse_unit_artifact, parse_unit_metadata

    blob = path.read_bytes()
    for mutated in _mutations(blob):
        got = _refusal(parse_unit_metadata, mutated)
        want = _refusal(parse_unit_artifact, mutated)
        assert got == want, (len(mutated), got, want)


def _legacy(name: str) -> bytes:
    return (LEGACY / name).read_bytes()


@pytest.mark.parametrize(
    "name, message",
    [
        # A RELEASE unit: the span-2 lane reads no RELEASE plane.
        ("e2m1-768-release256-256c.tessera", "released positions"),
        # A diagonals unit: the rank-1 pair is outside the dot product.
        ("e2m1-256-cfull-lut-diag-256c.tessera", "carries diagonals"),
        # A span-1 unit: not this path's body.
        ("e2m1-256-cfull-s6b-512c.tessera", ""),
    ],
)
def test_compact_span2_refusals_are_the_packers(name, message):
    """The compact span-2 path refuses the same units, in the same words,
    before any device work -- so the refusal is testable without a GPU."""
    from tessera.compact_prep import prepare_span2_compact
    from tessera.unit_artifact import parse_unit_artifact

    blob = _legacy(name)
    parsed = parse_unit_artifact(blob)
    wire = parse_compact_wire(blob, device="cpu")
    with pytest.raises(GrammarError) as info:
        prepare_span2_compact(wire, device="cpu")
    if message:
        assert message in str(info.value)
        return
    # The span-1 S6b unit: the body check owns it, whatever the lane.
    assert "span-2" in str(info.value) or "span 1" in str(info.value)


def test_compact_span2_refusal_matches_the_packer_on_the_release_unit():
    """The exact sentence ``prepare_span2_planes`` raises for the RELEASE
    unit, from the compact path's own call."""
    from tessera import lane_planes as lp
    from tessera.compact_prep import prepare_span2_compact

    blob = _legacy("e2m1-768-release256-256c.tessera")
    wire = parse_compact_wire(blob, device="cpu")
    with pytest.raises(GrammarError) as compact:
        prepare_span2_compact(wire, device="cpu")
    with pytest.raises(GrammarError) as packed:
        lp.require_no_post_decode_transforms(
            release_positions=wire.metadata.release_positions,
            diagonals=wire.metadata.has_diagonals, rotation=wire.metadata.rotation)
    assert str(compact.value) == str(packed.value)


# ---------------------------------------------------------------------------
# GPU: span-2 packed planes, byte-equal to the materialising packer
# ---------------------------------------------------------------------------


def _row_plan(rows, columns, rank, tp, name="w"):
    from tessera.serving.sharding import plan_shard

    return plan_shard("m", roles=[(name, rows)], columns=columns,
                      out_partitions=[rows // tp], in_size=columns,
                      tp_rank=rank, tp_size=tp, input_size=columns, output_size=rows)


def _col_plan(rows, columns, rank, tp, name="w"):
    from tessera.serving.sharding import plan_shard

    return plan_shard("m", roles=[(name, rows)], columns=columns,
                      out_partitions=[rows], in_size=columns // tp,
                      tp_rank=rank, tp_size=tp, input_size=columns, output_size=rows)


def _old_span2(blob, plan, name, device="cuda"):
    from tessera.lane_planes import prepare_span2_planes
    from tessera.serving.sharding import shard_parsed_roles
    from tessera.unit_artifact import parse_unit_artifact

    parsed = parse_unit_artifact(blob, device=device)
    roles = shard_parsed_roles([(name, parsed)], plan)
    return prepare_span2_planes(roles[0][1], device=device)


def _assert_planes_equal(got: dict, want: dict):
    # The compact loader carries one field the reference packer does not name:
    # ``code_nibbles``, the ``(label, point) -> two E2M1 nibbles`` table the A4
    # kernels read.  It is DERIVED from ``subset_nibbles`` -- the reference's
    # own table -- so it is held to that derivation explicitly below rather
    # than being dropped from the comparison or required of the reference.
    assert set(want) <= set(got), sorted(set(want) - set(got))
    assert set(got) - set(want) == {"code_nibbles"}, sorted(set(got) - set(want))
    for key, value in want.items():
        if torch.is_tensor(value):
            assert torch.equal(got[key], value), key
        else:
            assert got[key] == value, key
    # ``build_subset_nibbles``' layout is ``(label * points + point) * arity +
    # a``; the code table packs the pair's two rows low-row-first into one byte.
    # Written out here so the expectation is not the function under test.
    sub = want["subset_nibbles"].to(torch.int64).reshape(4, -1, 2)
    expected = (sub[:, :, 0] | (sub[:, :, 1] << 4)).reshape(-1).to(torch.uint8)
    assert torch.equal(got["code_nibbles"], expected), "code_nibbles"


def _cut_kwargs(plan):
    from tessera.serving.sharding import AXIS_ROWS

    role = plan.roles[0]
    if plan.axis == AXIS_ROWS:
        return {"rows": (role.lo, role.hi)}
    return {"cols": (role.lo, role.hi)}


@cuda
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("axis", ["row", "column"])
def test_encoded_span2_unit_matches_the_packer_at_every_rank(axis, tp):
    """A freshly encoded E2M1x2 unit (q256 896, the shipping rung): every
    rank's compact planes equal ``prepare_span2_planes`` on the shard the
    route would have cut."""
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.compact_prep import prepare_span2_compact
    from tessera.export import encode_linear_planes

    rows, cols = 128, 512
    torch.manual_seed(1000 + tp)
    weight = (torch.randn(rows, cols, device="cuda") * 0.02).contiguous()
    exported, _unit, _forests = encode_linear_planes(
        weight, grid=tuple_grid(E2M1_GRID, 2), q256=896, name="compact-me",
        verify=False)
    blob = exported.blob
    wire = parse_compact_wire(blob, device="cuda", name="w")
    for rank in range(tp):
        plan = (_row_plan if axis == "row" else _col_plan)(rows, cols, rank, tp)
        got = prepare_span2_compact(wire, device="cuda", **_cut_kwargs(plan))
        want = _old_span2(blob, plan, "w")
        _assert_planes_equal(got, want)


def _old_whole(blob, name, device="cuda"):
    from tessera.lane_planes import prepare_span2_planes
    from tessera.unit_artifact import parse_unit_artifact

    return prepare_span2_planes(parse_unit_artifact(blob, device=device), device=device)


@pytest.fixture(scope="module")
def span2_blob():
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.export import encode_linear_planes

    rows, cols = 128, 512
    torch.manual_seed(7)
    weight = (torch.randn(rows, cols, device="cuda") * 0.02).contiguous()
    exported, _unit, _forests = encode_linear_planes(
        weight, grid=tuple_grid(E2M1_GRID, 2), q256=896, name="compact-me",
        verify=False)
    return exported.blob


@cuda
def test_encoded_span2_unit_matches_the_packer_whole(span2_blob):
    from tessera.compact_prep import prepare_span2_compact

    wire = parse_compact_wire(span2_blob, device="cuda", name="w")
    expected = _old_whole(span2_blob, "w")
    _assert_planes_equal(prepare_span2_compact(wire), expected)

    def slot(name, size, dtype):
        return torch.empty(size, dtype=dtype, device="cuda")

    direct = prepare_span2_compact(wire, out_factory=slot, scratch={})
    direct["lut_bytes"] = direct["lut_bytes"].view(torch.uint8)
    _assert_planes_equal(direct, expected)


@cuda
@pytest.mark.parametrize("field", ["label", "point", "nibbles", "lut_bytes", "label_lut", "code_nibbles"])
def test_span2_factory_refuses_before_writing_any_slot(span2_blob, field):
    from tessera.compact_prep import prepare_span2_compact

    wire = parse_compact_wire(span2_blob, device="cuda", name="w")
    slots = {}

    def factory(name, size, dtype):
        slot = torch.empty(size, device="cuda", dtype=dtype)
        slot.view(torch.uint8).fill_(73)
        slots[name] = slot
        return slot._neg_view() if name == field else slot

    with pytest.raises(GrammarError, match=field + ".*neg"):
        prepare_span2_compact(wire, out_factory=factory)
    assert field in slots
    assert all((slot.view(torch.uint8) == 73).all() for slot in slots.values())


def _a4_wire_blob(projection: str) -> bytes:
    """One actual expert wire out of the routed A4 export."""
    index_path = box_artifacts.skip_now("a4_export", "model.safetensors.index.json")
    weight_map = json.loads(Path(index_path).read_text())["weight_map"]
    tensor = A4_TENSOR.format(projection=projection)
    shard = box_artifacts.skip_now("a4_export", weight_map[tensor])
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt") as handle:
        return bytes(handle.get_tensor(tensor).detach().cpu().numpy().tobytes())


@cuda
@pytest.mark.parametrize(
    "projection, rows, columns, axis",
    [
        ("gate_proj", 2048, 4096, "row"),
        ("up_proj", 2048, 4096, "row"),
        ("down_proj", 4096, 2048, "column"),
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_actual_a4_wire_tp2_both_rank_shapes_are_byte_equal(
        projection, rows, columns, axis, rank):
    """The shipping A4 expert container, both TP2 rank shapes: the compact
    planes are the materialising packer's, byte for byte, and the wire's role
    facts are the sidecar's declaration.

    ``w13`` is cut on rows (1024 of 2048 per rank, each projection), ``w2``
    on columns (1024 of 2048); rank 1's row cut carries the trellis register
    in the select pad and is only equal if the packed-tail replay produced the
    parent's own state.
    """
    from tessera.compact_prep import prepare_span2_compact
    from tessera.fused import parse_fused

    blob = _a4_wire_blob(projection)
    members = parse_fused(blob)
    assert len(members) == 1 and members[0].name == projection
    wire = parse_compact_wire(members[0].blob, device="cuda", name=projection)
    assert wire.role_facts == {
        "grid": "E2M1x2", "body": "TCQ", "plane": "LUT", "q256": 896,
        "rows": rows, "columns": columns, "span": 2,
    }
    plan = (_row_plan if axis == "row" else _col_plan)(
        rows, columns, rank, 2, name=projection)
    got = prepare_span2_compact(wire, device="cuda", **_cut_kwargs(plan))
    want = _old_span2(members[0].blob, plan, projection)
    _assert_planes_equal(got, want)
    role = plan.roles[0]
    if axis == "row":
        assert got["rows"] == role.hi - role.lo
        assert got["cols"] == columns
    else:
        assert got["cols"] == role.hi - role.lo


# --- the documented tile-word layout, for every rate ------------------------
#
# ``kernel_window_gemv.repack_window_body`` groups codes into bytes (8 // rate)
# and so only expresses rates dividing 8; the documented layout is the bit
# stream itself -- a column's 512-code tile is 512 * rate bits = 16 * rate
# int32 words, MSB-first -- which is what the window GEMM reads and is exact
# for every integer rate.  These two helpers are the independent oracles: one
# packs the recipe bit by bit, the other reads the persisted words back as
# states, and neither shares arithmetic with the loader's kernel or with the
# byte-grouping packer.


def _bitpack_words(body, rates, tile_rows=512):
    """The documented tile-word layout packed bit by bit.

    Independent of the loader's GPU kernel and of
    ``kernel_window_gemv.repack_window_body`` (whose byte grouping only admits
    rates dividing 8).  Returns ``(words, tile_words, n_tiles, rows_p, perm,
    runs)``.
    """
    rows, cols = body.shape
    rates = tuple(int(r) for r in rates)
    order = sorted(range(cols), key=lambda c: (rates[c], c))
    rows_p = -(-rows // tile_rows) * tile_rows
    n_tiles = rows_p // tile_rows
    weights = (1 << torch.arange(31, -1, -1)).to(torch.int64)
    parts, runs, col0, word0 = [], [], 0, 0
    for rate in sorted(set(rates)):
        which = [c for c in order if rates[c] == rate]
        n = len(which)
        codes = body[:, torch.tensor(which, dtype=torch.long)].to(torch.int64)
        bits = ((codes[:, :, None] >> torch.arange(rate - 1, -1, -1))
                & 1).permute(1, 0, 2)                       # [n, rows, rate]
        if rows_p != rows:
            bits = torch.cat(
                [bits, torch.zeros(n, rows_p - rows, rate, dtype=torch.int64)], 1)
        bits = bits.reshape(n, n_tiles, tile_rows * rate)
        words = (bits.reshape(n, n_tiles, tile_rows * rate // 32, 32)
                 * weights).sum(-1)
        parts.append(words.permute(1, 0, 2).reshape(n_tiles, n * 16 * rate))
        runs.append((rate, col0, n, word0))
        col0 += n
        word0 += n * 16 * rate
    flat = torch.cat(parts, dim=1).reshape(-1)
    words = ((flat + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)
    return (words, word0, n_tiles, rows_p,
            torch.tensor(order, dtype=torch.int32),
            torch.tensor(runs, dtype=torch.int32).reshape(-1, 4))


def _states_from_words(rep, window_bits, tile_rows=512):
    """Every (row, column) state read back from the persisted words.

    A column's stream is its chunks' words concatenated MSB-first (bit 31 of
    a word is the earliest bit), and the state of row ``n`` is the last
    ``L`` bits ending at ``(n + 1) * rate``, zero-padded before the stream.
    The addressing is the documented layout's, not the kernel's.
    """
    words = rep.words.detach().cpu()
    rows, cols = int(rep.rows), int(rep.cols)
    out = torch.zeros(rows, cols, dtype=torch.int64)
    for rate, col0, n, word0 in rep.runs.tolist():
        by_original = rep.perm.detach().cpu()[col0:col0 + n].tolist()
        for j, col in enumerate(by_original):
            base = word0 + j * 16 * rate
            for row in range(rows):
                q = (row + 1) * rate
                state = 0
                for b in range(window_bits):
                    p = q - window_bits + b
                    if p < 0:
                        continue
                    tile, bit_in = divmod(p, tile_rows * rate)
                    word = int(words[tile * int(rep.tile_words) + base + (bit_in >> 5)])
                    state |= ((word >> (31 - (bit_in & 31))) & 1) << (window_bits - 1 - b)
                out[row, col] = state
    return out


@cuda
@pytest.mark.parametrize("q256", [768, 1280, 1536, 1792, 2048, 896])
def test_window_compact_layout_is_general_over_rates(q256):
    """Rates 3, 5, 6, 7, 8 and the mixed 3.5 rung: the compact repack is the
    documented bitstream layout for every rate -- not just those dividing 8 --
    and the persisted words decode to the state definition.

    ``repack_window_body`` is also compared wherever its byte grouping is
    defined (rates 1, 2, 4), so the general path is pinned to the old one on
    the population they share.
    """
    from tessera.alphabet import BF16_GRID
    from tessera.compact_prep import prepare_window_compact
    from tessera.kernel_window_gemv import reference_states
    from tessera.unit_artifact import parse_unit_artifact

    rows, cols = 96, 64
    blob = _encoded_window(rows, cols, BF16_GRID, seed=90 + q256, q256=q256)
    parsed = parse_unit_artifact(blob, device="cuda")
    body = parsed.unit.body_bits.detach().cpu()
    rates = tuple(int(r) for r in parsed.unit.rates)
    if q256 == 896:
        assert len(set(rates)) > 1, rates          # the mixed rung, not a typo
    wire = parse_compact_wire(blob, device="cuda", name="w")
    unit = prepare_window_compact(wire, device="cuda", family="value")
    got_words, tile_words, n_tiles, rows_p, perm, runs = _bitpack_words(body, rates)
    assert int(unit.rep.tile_words) == tile_words
    assert int(unit.rep.n_tiles) == n_tiles
    assert int(unit.rep.rows_p) == rows_p
    assert torch.equal(unit.rep.perm.cpu(), perm)
    assert torch.equal(unit.rep.runs.cpu(), runs)
    assert torch.equal(unit.rep.words.cpu(), got_words), "words"
    states = _states_from_words(unit.rep, int(unit.window_bits))
    assert torch.equal(states, reference_states(body, rates, int(unit.window_bits))), "states"
    if all(r in (1, 2, 4) for r in rates):
        from tessera.kernel_window_gemv import repack_window_body

        old = repack_window_body(body, rates)
        assert torch.equal(unit.rep.words.cpu(), old.words.cpu()), "old packer"


@cuda
@pytest.mark.parametrize("cut", [None, (1, 2)], ids=["whole", "tp2-rank1-rows"])
def test_window_compact_scratch_repack_reuses_one_buffer(cut):
    """tessera#724: with the loader's caller-owned scratch, a repeated
    ``prepare_window_compact`` on a mixed-rate unit makes no large-pool
    request.  That means no per-unit destination, no per-rate-group part and
    no per-group sum, and the words match the no-scratch path byte for byte.

    Under the runtime's ``max_split_size_mb=20`` load context, each of those
    fresh ~2 MB requests could leave a dead 20 MiB slab.  On the GLM T8R serve
    one did, per projection callback, for a whole q832 stack: 16.5 GB per
    rank.  The unit is GLM's gate projection, 2048 x 4096, so the words are
    above the caching allocator's 1 MiB small-pool bound whole and on a TP2
    rank, as they are on the serve.  Requests at or below that bound come
    from 2 MiB small-pool segments and cannot open a 20 MiB slab.
    """
    from tessera.alphabet import BF16_GRID
    from tessera.compact_prep import prepare_window_compact

    small_pool_bound = 1 << 20  # c10 CUDACachingAllocator kSmallSize
    rows, cols = 2048, 4096
    blob = _encoded_window(rows, cols, BF16_GRID, seed=724, q256=896)
    wire = parse_compact_wire(blob, device="cuda", name="w")
    assert len(set(wire.metadata.rates)) > 1, "a mixed-rate unit: two rate groups"
    kwargs = {}
    if cut is not None:
        rank, tp = cut
        kwargs = _cut_kwargs(_row_plan(rows, cols, rank, tp))
    want = prepare_window_compact(wire, device="cuda", family="value", **kwargs)
    scratch = {}
    first = prepare_window_compact(wire, device="cuda", family="value",
                                   scratch=scratch, **kwargs)
    assert torch.equal(first.rep.words, want.rep.words), "first scratch call"
    first_ptr = first.rep.words.data_ptr()
    size = first.rep.words.numel() * first.rep.words.element_size()
    assert size > small_pool_bound, f"the words ({size} B) must be a large-pool request"
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=100_000)
    try:
        second = prepare_window_compact(wire, device="cuda", family="value",
                                        scratch=scratch, **kwargs)
        torch.cuda.synchronize()
        snapshot = torch.cuda.memory._snapshot()
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
    fresh = [event["size"] for trace in snapshot["device_traces"] for event in trace
             if event["action"] == "alloc" and event["size"] > small_pool_bound]
    assert fresh == [], (
        f"the repeated call made {len(fresh)} large-pool request(s) (words "
        f"{size} B): {fresh}")
    assert torch.equal(second.rep.words, want.rep.words), "second scratch call"
    assert second.rep.words.data_ptr() == first_ptr, "one reused destination"
    assert torch.equal(second.rep.runs, want.rep.runs)
    assert torch.equal(second.rep.perm, want.rep.perm)
    assert torch.equal(second.initial_state, want.initial_state)


def _bf16_r7_wire(tensor: str) -> bytes:
    shard = box_artifacts.skip_now(
        "shared_runs", "bf16/qwen0.6b-bf16-r7-plugin/model.safetensors")
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt") as handle:
        return bytes(handle.get_tensor(tensor).detach().cpu().numpy().tobytes())


@cuda
@pytest.mark.parametrize(
    "tensor, rows, columns",
    [
        ("model.layers.0.mlp.down_proj.wire_bytes", 1024, 3072),
        ("model.layers.0.self_attn.o_proj.wire_bytes", 1024, 2048),
    ],
)
def test_actual_bf16_r7_wire_tp2_cuts_tile_and_history(tensor, rows, columns):
    """The actual BF16 R7 checkpoint (q256 1792, rate 7 -- outside the old
    packer's roster): TP2 row and column cuts produce the documented layout,
    and rank 1's row cut carries the sliced unit's own register.

    The oracle is ``_bitpack_words`` on the sliced reference body (rate 7 has
    no ``repack_window_body``), and the history oracle is
    ``slicing.slice_unit``'s ``initial_state`` -- computed by the reference
    reader, not by this loader.
    """
    from tessera.compact_prep import prepare_window_compact
    from tessera.fused import parse_fused
    from tessera.serving.sharding import shard_parsed_roles
    from tessera.unit_artifact import parse_unit_artifact

    blob = _bf16_r7_wire(tensor)
    member = parse_fused(blob)[0]
    parsed = parse_unit_artifact(member.blob, device="cuda")
    assert parsed.unit.window_bits == 14
    assert set(parsed.unit.rates) == {7}, sorted(set(parsed.unit.rates))
    wire = parse_compact_wire(member.blob, device="cuda", name=member.name)
    for rank in (0, 1):
        for axis in ("row", "column"):
            plan = (_row_plan if axis == "row" else _col_plan)(rows, columns, rank, 2, name="w")
            shard = shard_parsed_roles([("w", parsed)], plan)[0][1]
            cut = _cut_kwargs(plan)
            unit = prepare_window_compact(wire, device="cuda", family="value", **cut)
            body = shard.unit.body_bits.detach().cpu()
            rates = tuple(int(r) for r in shard.unit.rates)
            want_words, tile_words, _n, _rp, perm, runs = _bitpack_words(body, rates)
            assert int(unit.rep.tile_words) == tile_words, (tensor, rank, axis)
            assert torch.equal(unit.rep.perm.cpu(), perm), (tensor, rank, axis)
            assert torch.equal(unit.rep.runs.cpu(), runs), (tensor, rank, axis)
            assert torch.equal(unit.rep.words.cpu(), want_words), (tensor, rank, axis, "words")
            expected = shard.unit.initial_state
            if expected is None:
                assert not bool(unit.initial_state.any())
            else:
                assert torch.equal(unit.initial_state, expected.to(torch.int32)), (tensor, rank, axis)
            assert int(unit.row_offset) == int(shard.unit.row_offset)


# ---------------------------------------------------------------------------
# GPU: window tile-word layout straight from the packed BODY
# ---------------------------------------------------------------------------


def _encoded_window(rows, cols, grid, seed, q256=1024):
    from tessera.export import encode_linear_planes

    torch.manual_seed(seed)
    weight = (torch.randn(rows, cols, device="cuda") * 0.02).contiguous()
    exported, _unit, _forests = encode_linear_planes(
        weight, grid=grid, q256=q256, name="window-compact", verify=False)
    return exported.blob


def _sliced_window(blob, plan, name, device="cuda"):
    """The old reader's shard: the unit the route would have cut."""
    from tessera.serving.sharding import shard_parsed_roles
    from tessera.unit_artifact import parse_unit_artifact

    parsed = parse_unit_artifact(blob, device=device)
    if plan is None:
        return parsed
    return shard_parsed_roles([(name, parsed)], plan)[0][1]


def _assert_repack_equal(got, want):
    for field in ("tile_words", "n_tiles", "rows", "cols", "rows_p"):
        assert int(getattr(got, field)) == int(getattr(want, field)), field
    assert torch.equal(got.words, want.words), "words"
    assert torch.equal(got.perm, want.perm), "perm"
    assert torch.equal(got.runs, want.runs), "runs"
    assert got.rates == want.rates, "rates"


def _reference_window_repack(shard):
    from tessera.kernel_window_gemv import repack_window_body

    return repack_window_body(shard.unit.body_bits,
                              tuple(int(r) for r in shard.unit.rates))


@cuda
@pytest.mark.parametrize("family, grid_name", [("e4m3", "E4M3"), ("value", "BF16")])
def test_window_compact_whole_unit_is_the_repacked_layout(family, grid_name):
    """Whole unit: the loader's ``WindowGemvUnit`` equals the reference
    repack (words/perm/runs), carries the sliced row scale, the route's table
    and an explicit zero start state -- none of it through an expanded codes
    tensor."""
    from tessera import kernel_window_gemv as kg
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.bf16_route import window_table_values
    from tessera.compact_prep import prepare_window_compact
    from tessera.unit_artifact import parse_unit_artifact

    rows, cols = 128, 512
    grid = E4M3_GRID if grid_name == "E4M3" else BF16_GRID
    blob = _encoded_window(rows, cols, grid, seed=31)
    parsed = parse_unit_artifact(blob, device="cuda")
    wire = parse_compact_wire(blob, device="cuda", name="w")
    unit = prepare_window_compact(wire, device="cuda", family=family)
    _assert_repack_equal(unit.rep, _reference_window_repack(parsed))
    assert int(unit.rows) == rows and int(unit.cols) == cols
    assert unit.initial_state is not None
    assert unit.initial_state.dtype is torch.int32
    assert int(unit.initial_state.numel()) == cols
    assert not bool(unit.initial_state.any()), "a whole unit starts from zero"
    assert int(unit.row_offset) == 0
    assert not bool(unit.permuted_start_state().any()), "zero start, permuted"
    assert torch.equal(
        unit.scale,
        (parsed.unit.scale_rows.float()
         * float(parsed.unit.scale_global)).reshape(-1).contiguous())
    # The table is the route's own: ``native[codes]`` for E4M3, the grid's
    # values for BF16, over the ALPHABET plane's codes.
    if family == "e4m3":
        native = torch.tensor(grid.native, dtype=torch.uint8, device="cuda")
        want = native.view(torch.float8_e4m3fn).float()[
            parsed.unit.window_codes.long()]
        assert torch.equal(unit.table, want.to(unit.table.dtype))
        assert torch.equal(unit.codes_of_state, parsed.unit.window_codes.to(torch.uint8))
        assert torch.equal(unit.native, native)
        assert unit.family == "e4m3"
    else:
        want = window_table_values(parsed.unit.window_codes, parsed.grid)
        assert torch.equal(unit.table, want.to(unit.table.dtype))
        assert unit.codes_of_state is None and unit.native is None
        assert unit.family == "value"


@cuda
@pytest.mark.parametrize("family, grid_name", [("e4m3", "E4M3"), ("value", "BF16")])
def test_window_compact_matches_the_packaged_unit_preparers(family, grid_name):
    """The whole-unit bundle against the lane's own preparers
    (``prepare_from_parsed`` / ``prepare_value_unit``), when the packaged
    window extension builds here."""
    from tessera import kernel_window_gemv as kg
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.bf16_route import window_table_values
    from tessera.compact_prep import prepare_window_compact
    from tessera.unit_artifact import parse_unit_artifact

    try:
        kg._ext()
    except Exception as exc:  # noqa: BLE001 -- the build result IS the capability
        pytest.skip(f"the packaged window GEMV extension did not build here: {exc}")
    rows, cols = 128, 512
    grid = E4M3_GRID if grid_name == "E4M3" else BF16_GRID
    blob = _encoded_window(rows, cols, grid, seed=32)
    parsed = parse_unit_artifact(blob, device="cuda")
    wire = parse_compact_wire(blob, device="cuda", name="w")
    unit = prepare_window_compact(wire, device="cuda", family=family)
    if family == "e4m3":
        old = kg.prepare_from_parsed(parsed)
    else:
        values = window_table_values(parsed.unit.window_codes, parsed.grid)
        old = kg.prepare_value_unit(
            parsed.unit.body_bits, tuple(int(r) for r in parsed.unit.rates),
            int(parsed.unit.window_bits), values,
            scale=(parsed.unit.scale_rows.float()
                   * float(parsed.unit.scale_global)).reshape(-1).contiguous(),
            table_dtype=torch.bfloat16)
    _assert_repack_equal(unit.rep, old.rep)
    assert torch.equal(unit.table, old.table)
    assert torch.equal(unit.scale, old.scale)
    assert int(unit.row_offset) == 0 and not bool(unit.initial_state.any())


@cuda
@pytest.mark.parametrize("family, grid_name, q256, tp", [
    ("e4m3", "E4M3", 1024, 2), ("value", "BF16", 1024, 2),
    # A Bresenham mix of rates 1 and 2 (root 5/4) cut on its period, narrower than
    # a superblock.  This lane serves rates 1, 2 and 4 only.
    ("e4m3", "E4M3", 320, 4), ("e4m3", "E4M3", 320, 8)])
@pytest.mark.parametrize("axis", ["row", "column"])
def test_window_compact_tp_cuts_match_the_reference_repack(family, grid_name, q256, tp, axis):
    """Every rank: the tile-word body equals ``repack_window_body`` on the
    sliced unit, the row scale is the sliced one, and the row cut's
    ``initial_state`` is the shard's own register -- rank 1 is nonzero."""
    from tessera.alphabet import BF16_GRID, E4M3_GRID
    from tessera.compact_prep import prepare_window_compact

    rows, cols = 256, 512
    grid = E4M3_GRID if grid_name == "E4M3" else BF16_GRID
    blob = _encoded_window(rows, cols, grid, seed=41 + (family == "value"), q256=q256)
    wire = parse_compact_wire(blob, device="cuda", name="w")
    for rank in range(tp):
        plan = (_row_plan if axis == "row" else _col_plan)(rows, cols, rank, tp)
        shard = _sliced_window(blob, plan, "w")
        unit = prepare_window_compact(
            wire, device="cuda", family=family, **_cut_kwargs(plan))
        _assert_repack_equal(unit.rep, _reference_window_repack(shard))
        assert torch.equal(unit.scale, (
            shard.unit.scale_rows.float()
            * float(shard.unit.scale_global)).reshape(-1).contiguous()), "scale"
        expected = shard.unit.initial_state
        if expected is None:
            assert not bool(unit.initial_state.any()), "no history means zeros"
        else:
            assert torch.equal(unit.initial_state, expected.to(torch.int32)), "state"
            # The kernel reads history through the repack's column order; the
            # accessor is silent about the base state's dtype, so compare it
            # against the shard's register permuted by the same reference perm.
            assert torch.equal(
                unit.permuted_start_state(),
                expected.index_select(0, unit.rep.perm.long()).to(torch.int32)), "permuted state"
            if bool(expected.any()):
                assert bool(unit.initial_state.any()), "the inherited register is real"
        assert int(unit.row_offset) == int(shard.unit.row_offset)


@cuda
@pytest.mark.parametrize("M", [9, 15, 17])
def test_window_compact_carries_no_multiple_of_16_rule(M):
    """The loader holds no M ladder: M in {9, 15, 17} builds a unit when the
    caller supplies the plan, and the bundle carries the history fields the
    GEMM's tail rows read."""
    from tessera import kernel_window_gemv as kg
    from tessera.alphabet import E4M3_GRID
    from tessera.compact_prep import prepare_window_compact

    blob = _encoded_window(128, 512, E4M3_GRID, seed=57)
    wire = parse_compact_wire(blob, device="cuda", name="w")
    unit = prepare_window_compact(wire, device="cuda", family="e4m3",
                                  plan=kg.Plan(), M=M)
    assert int(unit.rep.cols) == 512
    assert unit.initial_state is not None and unit.initial_state.dtype is torch.int32
    assert int(unit.row_offset) == 0


@cuda
def test_window_compact_row_cut_requires_history_at_construction():
    """A ``WindowGemvUnit`` with a nonzero row offset and no start state is
    refused where it is built: no consumer can decode a cut from zero."""
    from tessera import kernel_window_gemv as kg

    rep = kg.Repacked(
        words=torch.zeros(16, dtype=torch.int32, device="cuda"),
        tile_words=4, n_tiles=1, rows=16, cols=1, rows_p=512,
        perm=torch.zeros(1, dtype=torch.int32, device="cuda"),
        runs=torch.tensor([[4, 0, 1, 0]], dtype=torch.int32, device="cuda"),
        rates=(4,),
    )
    with pytest.raises(GrammarError, match="carries no start state"):
        kg.WindowGemvUnit(
            rep=rep, table=torch.zeros(1 << 4, device="cuda"),
            scale=torch.ones(16, device="cuda"), window_bits=4,
            plan=kg.Plan(), family="value", initial_state=None, row_offset=16)
    with pytest.raises(GrammarError, match="int32"):
        kg.WindowGemvUnit(
            rep=rep, table=torch.zeros(1 << 4, device="cuda"),
            scale=torch.ones(16, device="cuda"), window_bits=4,
            plan=kg.Plan(), family="value",
            initial_state=torch.zeros(1, dtype=torch.int64, device="cuda"),
            row_offset=16)
    with pytest.raises(GrammarError, match="one register per column"):
        kg.WindowGemvUnit(
            rep=rep, table=torch.zeros(1 << 4, device="cuda"),
            scale=torch.ones(16, device="cuda"), window_bits=4,
            plan=kg.Plan(), family="value",
            initial_state=torch.zeros(2, dtype=torch.int32, device="cuda"),
            row_offset=16)


@cuda
def test_window_compact_refuses_a_non_channel_plane_by_name():
    """The packaged window unit is the CHANNEL plane; a LUT-plane window unit
    (research lane) is refused by the plane's name, not silently served."""
    from tessera.compact_prep import prepare_window_compact

    blob = _legacy("e2m1x2-640-window-lut-256c.tessera")
    wire = parse_compact_wire(blob, device="cuda", name="w")
    with pytest.raises(GrammarError, match="CHANNEL"):
        prepare_window_compact(wire, device="cuda")


def test_mis_sized_destination_is_a_grammar_error():
    from tessera import kernel_wire as kw

    plane = torch.zeros(4, dtype=torch.uint8)
    with pytest.raises(GrammarError, match="label: destination is 3"):
        kw.pack_span2_label_cuda(plane, cols=1, groups_per_col=4, col0=0, col_bits=8,
                                 pair0=0, per=3, label_off=1, device=plane.device, out=plane[:3])


def test_window_scratch_refuses_negative_destination_before_staging():
    from tessera.compact_prep import _repack_destination

    backing = torch.full((8,), 73, dtype=torch.uint8)
    scratch = {"window_repack": backing._neg_view()}
    with pytest.raises(GrammarError, match="window_repack.*neg"):
        _repack_destination(8, "cpu", scratch)
    assert backing.tolist() == [73] * 8


def test_compact_plane_staging_checks_scratch_before_copy():
    from tessera.compact_prep import _plane_u8

    backing = torch.full((4,), 73, dtype=torch.uint8)
    with pytest.raises(GrammarError, match="body.*neg"):
        _plane_u8(bytes([1, 2, 3, 4]), "cpu", {"body": backing._neg_view()}, "body")
    assert backing.tolist() == [73] * 4


@pytest.mark.parametrize("field", ["body", "scale_refine"])
def test_compact_staging_preserves_cached_reversal(field):
    from tessera.compact_prep import _plane_u8

    rev = torch.arange(7, -1, -1)
    byte = torch.zeros(64, dtype=torch.uint8)
    scratch = {"plane_words": (byte, byte.clone(), rev), field: rev.view(torch.uint8)[8:16]}
    with pytest.raises(GrammarError, match=f"{field} overlaps rev"):
        _plane_u8(bytes(8), "cpu", scratch, field)
    assert rev.tolist() == list(range(7, -1, -1))


def test_supplied_word_buffer_has_both_slack_words_before_an_empty_pack():
    from tessera.kernel_wire import pack_span2_select_cuda, plane_words

    plane = torch.zeros(16, dtype=torch.uint8)
    words = plane_words(plane)
    args = dict(cols=0, groups_per_col=0, col0=0, col_bits=64, pair0=0, per=3, device="cpu")
    assert pack_span2_select_cuda(plane, words=words, **args).tolist() == [0] * 8
    with pytest.raises(GrammarError, match="words"):
        pack_span2_select_cuda(plane, words=words[:-1], **args)
