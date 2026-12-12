"""The CPU fragment wire preserves routed E4M3 code bits and stream history."""
from __future__ import annotations

import json
from itertools import accumulate

import pytest
import torch

from tessera import fragment_rates, fragment_wire
from tessera.decode import replay_window
from tessera.errors import GrammarError
from tessera.wire import pack_body


def test_history_lanes_for_fragment_rates():
    assert fragment_wire.FRAGMENT_RATES == fragment_rates.FRAGMENT_RATES == (2, 3, 4, 5)
    assert [fragment_wire.history_lanes(r) for r in fragment_rates.FRAGMENT_RATES] == [12, 8, 8, 8]
    assert [fragment_rates.history_lanes(r) for r in fragment_rates.FRAGMENT_RATES] == [12, 8, 8, 8]


@pytest.mark.parametrize("rate", [-1, 0, 1, 6, True, False, 2.0])
def test_history_lanes_refuses_unsupported_rates(rate):
    with pytest.raises(ValueError, match=f"unsupported fragment rate {rate},"):
        fragment_rates.history_lanes(rate)
    with pytest.raises(GrammarError, match=f"unsupported fragment rate {rate},"):
        fragment_wire.history_lanes(rate)


def _case(group, steps, rows=259, seed=71):
    rates = tuple(rate for rate in steps for _ in range(32))
    generator = torch.Generator().manual_seed(seed)
    count = 2 if group == "gate_up" else 1
    bodies = [torch.stack([torch.randint(1 << r, (rows,), generator=generator)
                           for r in rates], 1) for _ in range(count)]
    tables = torch.randint(256, (count, 1 << 14), generator=generator, dtype=torch.int64)
    tables[(tables & 127) == 127] = 126
    return bodies, rates, tables.to(torch.uint8)


def _reference(bodies, rates, tables, states=None):
    outputs = []
    for p, body in enumerate(bodies):
        out = torch.empty(body.shape, dtype=torch.uint8)
        for rate in sorted(set(rates)):
            columns = torch.tensor([j for j, r in enumerate(rates) if r == rate])
            initial = None if states is None else states[p, columns]
            state = replay_window(body[:, columns], 14, rate, initial)
            out[:, columns] = tables[p][state]
        outputs.append(out)
    return torch.cat(outputs)


@pytest.mark.parametrize("group", ["gate_up", "down"])
@pytest.mark.parametrize("steps", [(2, 2), (3, 3), (4, 4), (5, 5), (4, 3) * 2, (5, 4) * 2,
                                   (3, 2, 2, 2) * 2, (3, 2) * 2, (3, 2, 3, 3) * 2])
def test_fragment_bytes_equal_window_replay(group, steps):
    bodies, rates, tables = _case(group, steps)
    packed = fragment_wire.repack_fragment(
        tuple(pack_body(b, rates) for b in bodies), rates, rows=bodies[0].shape[0],
        cols=len(rates), projection_group=group, word_offset=3072)
    assert torch.equal(fragment_wire.decode_fragment(packed, tables), _reference(bodies, rates, tables))
    expected_perm = sorted(range(len(steps)), key=steps.__getitem__)
    assert packed.perm.dtype == torch.int16
    assert packed.perm.tolist() == expected_perm
    assert packed.expert_offsets.tolist() == [3072, 3072 + packed.words.numel()]
    groups = 1 if group == "gate_up" else 2
    slot_rates = sorted(steps)[::groups]
    assert packed.rates.tolist() == slot_rates
    ends = list(accumulate((fragment_wire.history_lanes(r) * r for r in slot_rates), initial=3072))
    assert packed.history_offsets.tolist() == ends[:-1]
    assert packed.unit_offsets.shape == (3, len(steps) // groups, 8)
    assert packed.unit_offsets[0, 0, 0] == ends[-1]
    assert packed.expert_offsets[-1] == ends[-1] + 3 * 8 * 32 * sum(slot_rates)


def test_fragment_scratch_fits_one_tile():
    from torch.utils._python_dispatch import TorchDispatchMode

    codes = torch.zeros((2, 512, 64), dtype=torch.int16)

    class CheckScratch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.nbytes <= 2 * 128 * 64 * 8
            return result

    with CheckScratch():
        packed = fragment_wire.repack_codes(codes, (5,) * 64, projection_group="gate_up")
    assert not packed.words.any()


def _field(words, lane, bit, width, stride):
    word, offset = divmod(bit, 32)
    value = int(words[word * stride + lane]) & 0xFFFFFFFF
    if offset + width <= 32:
        return (value >> (32 - offset - width)) & ((1 << width) - 1)
    value = (value << 32) | (int(words[(word + 1) * stride + lane]) & 0xFFFFFFFF)
    return (value >> (64 - offset - width)) & ((1 << width) - 1)


@pytest.mark.parametrize("group", ["gate_up", "down"])
@pytest.mark.parametrize("rate", fragment_wire.FRAGMENT_RATES)
def test_fragment_pairs_follow_the_mma_lane_map(group, rate):
    steps = (rate,) if group == "gate_up" else (rate, rate)
    bodies, rates, _tables = _case(group, steps, rows=256)
    packed = fragment_wire.repack_fragment(
        tuple(pack_body(b, rates) for b in bodies), rates, rows=256, cols=len(rates), projection_group=group)
    warps = 8
    for tile in range(2):
        for warp in range(warps):
            words = packed.words[int(packed.unit_offsets[tile, 0, warp]):]
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                for slot in range(2):
                    p = slot if group == "gate_up" else 0
                    row = 128 * tile + 16 * warp + 2 * g
                    for j in range(8):
                        column = (32 * slot if group == "down" else 0) + 8 * t + j
                        bit = (slot * 8 + j) * 2 * rate
                        pair = _field(words, lane, bit, 2 * rate, 32)
                        assert pair == (int(bodies[p][row, column]) << rate) | int(bodies[p][row + 1, column])


@pytest.mark.parametrize("group", ["gate_up", "down"])
@pytest.mark.parametrize("cut", [0, 1, 129])
def test_tp_cut_history_preserves_nonzero_parent_state(group, cut):
    bodies, rates, tables = _case(group, (2, 5, 3, 4) * 2, rows=cut + 131)
    initial = torch.randint(1 << 14, (len(bodies), len(rates)), generator=torch.Generator().manual_seed(14))
    initial[:, :14] = 1 << torch.arange(14)
    states = initial.clone()
    for p, body in enumerate(bodies):
        for rate in sorted(set(rates)):
            columns = torch.tensor([j for j, r in enumerate(rates) if r == rate])
            if cut:
                states[p, columns] = replay_window(body[:cut, columns], 14, rate, initial[p, columns])[-1]
    local = [body[cut:] for body in bodies]
    packed = fragment_wire.repack_fragment(
        tuple(pack_body(b, rates) for b in local), rates, rows=131, cols=len(rates),
        projection_group=group, initial_state=initial, start_state=states)
    expected = _reference(bodies, rates, tables, initial).reshape(len(bodies), cut + 131, -1)[:, cut:].reshape(-1, len(rates))
    assert torch.equal(fragment_wire.decode_fragment(packed, tables), expected)
    assert not hasattr(packed, "initial_state")
    groups = 1 if group == "gate_up" else 2
    originals = packed.perm.reshape(-1, groups).tolist()
    for s, columns in enumerate(originals):
        rate = rates[columns[0] * 32]
        words = packed.words[int(packed.history_offsets[s]):]
        lanes = fragment_wire.history_lanes(rate)
        for lane in range(lanes):
            g, t = lane >> 2, lane & 3
            for slot in range(2):
                p = slot if group == "gate_up" else 0
                original = columns[0 if group == "gate_up" else slot]
                for j in range(8):
                    pair = _field(words, lane, (slot * 8 + j) * 2 * rate, 2 * rate, lanes)
                    state = int(states[p, original * 32 + 8 * t + j])
                    assert pair == (state >> ((lanes // 4 - 1 - g) * 2 * rate)) & ((1 << (2 * rate)) - 1)


@pytest.mark.parametrize(("bad_rates", "reason"), [
    ((3, 4) * 32, "rate changes inside k-step 0"),
    ((3,) * 32 + (6,) * 32, "rate 6 .* at k-step 1"),
    ((3,) * 32 + (4,) * 32, "even 32-column group count at each rate"),
])
def test_fragment_refuses_unservable_rate_geometry(bad_rates, reason):
    with pytest.raises(GrammarError, match=reason):
        fragment_wire.repack_fragment(pack_body(torch.zeros((128, 64), dtype=torch.int64), bad_rates),
                                      bad_rates, rows=128, cols=64, projection_group="down")


@pytest.mark.parametrize("group", ["gate_up", "down"])
def test_real_glm53_export_matches_window_replay(group):
    import box_artifacts
    from safetensors import safe_open
    from tessera.fused import parse_fused
    from tessera.planes import PlaneKind
    from tessera.unit_artifact import parse_unit_metadata
    from tessera.wire import unpack_body

    relative = "moe/glm53-a8-bf16menu-20260930/hf-staging-a8s"
    index = box_artifacts.skip_now("shared_runs", relative, "model.safetensors.index.json")
    mapping = json.loads(index.read_text())["weight_map"]
    projections = ("gate_proj", "up_proj") if group == "gate_up" else ("down_proj",)
    bodies, planes, tables, states = [], [], [], []
    for projection in projections:
        key = f"model.language_model.layers.3.mlp.experts.0.{projection}.wire"
        shard = box_artifacts.skip_now("shared_runs", relative, mapping[key])
        with safe_open(str(shard), framework="pt") as handle:
            blob = bytes(handle.get_tensor(key).tolist())
        member, = parse_fused(blob)
        metadata = parse_unit_metadata(member.blob)
        assert metadata.grid.name == "E4M3" and metadata.manifest.window_bits == 14
        rates = tuple(metadata.rates)
        body = unpack_body(metadata.chunks[PlaneKind.BODY], rates, metadata.rows)
        # The first 259 rows include two tile boundaries and a partial tile.
        bodies.append(body[:259])
        planes.append(pack_body(body[:259], rates))
        native = torch.tensor(metadata.grid.native, dtype=torch.uint8)
        from tessera.unit_artifact import _window_table

        codes = _window_table(metadata.chunks, metadata.grid, 14)
        tables.append(native[codes.long()])
        states.append(torch.zeros(metadata.columns, dtype=torch.int32) if metadata.shard_state is None else metadata.shard_state.int())
    tables, states = torch.stack(tables), torch.stack(states)
    packed = fragment_wire.repack_fragment(tuple(planes), rates, rows=259, cols=len(rates),
                                           projection_group=group, initial_state=states)
    assert torch.equal(fragment_wire.decode_fragment(packed, tables), _reference(bodies, rates, tables, states))
