"""The CPU fragment wire preserves routed E4M3 code bits and stream history."""
from __future__ import annotations

import json
from itertools import accumulate

import pytest
import torch

from tessera.decode import replay_window
from tessera.errors import GrammarError
from tessera.wire import pack_body


def _api():
    from tessera.fragment_wire import decode_fragment, repack_fragment

    return repack_fragment, decode_fragment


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
    repack, decode = _api()
    bodies, rates, tables = _case(group, steps)
    packed = repack(tuple(pack_body(b, rates) for b in bodies), rates,
                    rows=bodies[0].shape[0], cols=len(rates), projection_group=group,
                    word_offset=3072)
    assert torch.equal(decode(packed, tables), _reference(bodies, rates, tables))
    expected_perm = sorted(range(len(steps)), key=steps.__getitem__)
    assert packed.perm.dtype == torch.int16
    assert packed.perm.tolist() == expected_perm
    assert packed.expert_offsets.tolist() == [3072, 3072 + packed.words.numel()]
    groups = 1 if group == "gate_up" else 2
    slot_rates = sorted(steps)[::groups]
    assert packed.rates.tolist() == slot_rates
    ends = list(accumulate(((12 if r == 2 else 8) * r for r in slot_rates), initial=3072))
    assert packed.history_offsets.tolist() == ends[:-1]
    assert packed.unit_offsets.shape == (3, len(steps) // groups, 8)
    assert packed.unit_offsets[0, 0, 0] == ends[-1]
    assert packed.expert_offsets[-1] == ends[-1] + 3 * 8 * 32 * sum(slot_rates)


def _field(words, lane, bit, width, stride):
    word, offset = divmod(bit, 32)
    value = int(words[word * stride + lane]) & 0xFFFFFFFF
    if offset + width <= 32:
        return (value >> (32 - offset - width)) & ((1 << width) - 1)
    value = (value << 32) | (int(words[(word + 1) * stride + lane]) & 0xFFFFFFFF)
    return (value >> (64 - offset - width)) & ((1 << width) - 1)


@pytest.mark.parametrize("group", ["gate_up", "down"])
@pytest.mark.parametrize("rate", [2, 3, 4, 5])
def test_fragment_pairs_follow_the_mma_lane_map(group, rate):
    repack, _decode = _api()
    steps = (rate,) if group == "gate_up" else (rate, rate)
    bodies, rates, _tables = _case(group, steps, rows=256)
    packed = repack(tuple(pack_body(b, rates) for b in bodies), rates,
                    rows=256, cols=len(rates), projection_group=group)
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
    repack, decode = _api()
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
    packed = repack(tuple(pack_body(b, rates) for b in local), rates,
                    rows=131, cols=len(rates), projection_group=group,
                    initial_state=initial, start_state=states)
    expected = _reference(bodies, rates, tables, initial).reshape(len(bodies), cut + 131, -1)[:, cut:].reshape(-1, len(rates))
    assert torch.equal(decode(packed, tables), expected)
    assert not hasattr(packed, "initial_state")
    groups = 1 if group == "gate_up" else 2
    originals = packed.perm.reshape(-1, groups).tolist()
    for s, columns in enumerate(originals):
        rate = rates[columns[0] * 32]
        words = packed.words[int(packed.history_offsets[s]):]
        lanes = 12 if rate == 2 else 8
        for lane in range(lanes):
            g, t = lane >> 2, lane & 3
            for slot in range(2):
                p = slot if group == "gate_up" else 0
                original = columns[0 if group == "gate_up" else slot]
                for j in range(8):
                    pair = _field(words, lane, (slot * 8 + j) * 2 * rate, 2 * rate, lanes)
                    state = int(states[p, original * 32 + 8 * t + j])
                    assert pair == (state >> ((lanes // 4 - 1 - g) * 2 * rate)) & ((1 << (2 * rate)) - 1)


@pytest.mark.parametrize("bad_rates", [(3, 4) * 32, (6,) * 64, (3,) * 32 + (4,) * 32])
def test_fragment_refuses_unservable_rate_geometry(bad_rates):
    repack, _decode = _api()
    with pytest.raises(GrammarError, match="rate"):
        repack((pack_body(torch.zeros((128, 64), dtype=torch.int64), bad_rates),),
               bad_rates, rows=128, cols=64, projection_group="down")


@pytest.mark.parametrize("group", ["gate_up", "down"])
def test_real_glm53_export_matches_window_replay(group):
    repack, decode = _api()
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
    packed = repack(tuple(planes), rates, rows=259, cols=len(rates),
                    projection_group=group, initial_state=states)
    assert torch.equal(decode(packed, tables), _reference(bodies, rates, tables, states))

MASTER_FRAGMENT_WIRE = '"""CPU fragment-order BODY repack for routed T-8 units.\n\nThe disk BODY remains a per-column MSB-first stream. This module does not\nselect a kernel, change a rate schedule, or apply row scales.\n"""\nfrom __future__ import annotations\n\nfrom dataclasses import dataclass\nfrom typing import Literal\n\nimport numpy as np\nimport torch\n\nfrom .errors import GrammarError\nfrom .wire import unpack_body\n\n__all__ = ["FragmentWire", "repack_codes", "repack_fragment", "decode_fragment"]\n\n_TILE_ROWS = 128\n_KSTEP = 32\n_WINDOW = 14\n\n\n@dataclass(frozen=True)\nclass FragmentWire:\n    """One expert and one projection group in a shared word address space.\n\n    ``words`` contains this expert\'s words only, as native int32 bit patterns.\n    ``expert_offsets`` contains its absolute start and end word offsets.\n    ``history_offsets[s]`` and ``unit_offsets[T, s, w]`` use that same base.\n    Gate/up uses ``perm[s]`` for its original 32-column group. Down uses\n    ``perm[s * 2 + p]`` for group p of unit k-step s.\n    ``rates[s]`` gives the shared rate of that unit k-step.\n\n    A history unit stores only lanes 24..31, at word ``i * 8 + L - 24``.\n    A data unit stores all lanes, at word ``i * 32 + L``.\n    """\n\n    words: torch.Tensor\n    perm: torch.Tensor\n    rates: torch.Tensor\n    history_offsets: torch.Tensor\n    unit_offsets: torch.Tensor\n    expert_offsets: torch.Tensor\n    rows: int\n    cols: int\n    projection_group: Literal["gate_up", "down"]\n\n\ndef _unpack(words: np.ndarray, rate: int, lanes: int) -> np.ndarray:\n    lane_words = words.reshape(rate, lanes).T.astype(">u4")\n    bits = np.unpackbits(np.frombuffer(lane_words.tobytes(), dtype=np.uint8), bitorder="big")\n    bits = bits.reshape(lanes, 16, 2, rate)\n    weights = 1 << np.arange(rate - 1, -1, -1, dtype=np.uint16)\n    fields = (bits * weights).sum(axis=3, dtype=np.uint16)\n    return fields.reshape(lanes // 4, 4, 2, 8, 2).transpose(2, 0, 4, 1, 3).reshape(2, lanes // 2, 32)\n\n\ndef _start_state(state: torch.Tensor | None, projections: int, cols: int, device) -> torch.Tensor:\n    if state is None:\n        return torch.zeros((projections, cols), dtype=torch.int64, device=device)\n    if state.dtype not in (torch.int16, torch.int32, torch.int64):\n        raise GrammarError("start state needs an integer tensor")\n    if state.shape != (projections, cols) and not (projections == 1 and state.shape == (cols,)):\n        raise GrammarError(f"start state needs shape [{projections}, {cols}]")\n    values = state.reshape(projections, cols).to(device=device, dtype=torch.int64)\n    if bool((values < 0).any()) or bool((values >= 1 << _WINDOW).any()):\n        raise GrammarError("start state does not fit the 14-bit window")\n    return values\n\n\ndef _step_rates(rates, cols: int, groups: int) -> list:\n    if len(rates) != cols:\n        raise GrammarError(f"{len(rates)} rates for {cols} fragment columns")\n    step_rates = []\n    for start in range(0, cols, _KSTEP):\n        rate = rates[start]\n        if rate not in (3, 4):\n            raise GrammarError(f"rate {rate} is not R3 or R4 at k-step {start // _KSTEP}")\n        if any(r != rate for r in rates[start:start + _KSTEP]):\n            raise GrammarError(f"rate changes inside k-step {start // _KSTEP}")\n        step_rates.append(rate)\n    return step_rates\n\n\ndef _lane_words(fields: torch.Tensor, rate: int) -> torch.Tensor:\n    """int64 fields ``[..., lanes, 32]`` in pair order ``(p, j, row)`` -> int32 words ``[..., R, lanes]``:\n    pair ``q = p * 8 + j`` holds rows ``2g`` then ``2g + 1`` at bit ``q * 2R`` of the MSB-first lane stream."""\n    shifts = torch.arange(rate - 1, -1, -1, device=fields.device)\n    bits = ((fields.unsqueeze(-1) >> shifts) & 1).flatten(-2)                 # [..., lane, 32R]\n    bits = bits.reshape(*bits.shape[:-1], rate, 32)\n    words = (bits << torch.arange(31, -1, -1, device=fields.device)).sum(-1)  # [..., lane, R]\n    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)\n    return words.movedim(-1, -2)\n\n\ndef repack_codes(\n    codes: torch.Tensor,\n    rates: tuple[int, ...],\n    *,\n    projection_group: Literal["gate_up", "down"],\n    start_state: torch.Tensor | None = None,\n    word_offset: int = 0,\n) -> FragmentWire:\n    """The fragment repack of ``codes`` ``[projections, rows, cols]`` (BODY codes, original column\n    order), on the codes\' device.  :func:`repack_fragment` is this after its BODY unpack."""\n    if projection_group not in ("gate_up", "down"):\n        raise GrammarError(f"projection_group {projection_group!r} is not gate_up or down")\n    groups = 1 if projection_group == "gate_up" else 2\n    projections = 2 if projection_group == "gate_up" else 1\n    if codes.dim() != 3 or codes.shape[0] != projections:\n        raise GrammarError(f"{projection_group} needs {projections} BODY planes")\n    _, rows, cols = codes.shape\n    if rows <= 0 or cols <= 0 or cols % (_KSTEP * groups):\n        raise GrammarError(f"fragment rows must be positive and cols must be a positive multiple of {32 * groups}")\n    if cols // _KSTEP > torch.iinfo(torch.int16).max + 1:\n        raise GrammarError("k-step permutation does not fit int16")\n    if word_offset < 0:\n        raise GrammarError("word_offset must be nonnegative")\n    step_rates = _step_rates(rates, cols, groups)\n    device = codes.device\n    state = _start_state(start_state, projections, cols, device)\n    permutation = sorted(range(len(step_rates)), key=step_rates.__getitem__)\n    originals = torch.tensor(permutation, dtype=torch.int64).reshape(-1, groups)\n    sorted_rates = [step_rates[int(pair[0])] for pair in originals]\n    if any(step_rates[int(original)] != rate\n           for pair, rate in zip(originals, sorted_rates) for original in pair):\n        raise GrammarError("down needs an even 32-column group count at each rate")\n    n_tiles = (rows + _TILE_ROWS - 1) // _TILE_ROWS\n    rows_p = n_tiles * _TILE_ROWS\n    padded = torch.zeros((projections, rows_p, cols), dtype=torch.int64, device=device)\n    padded[:, :rows] = codes.to(torch.int64)\n    lane = torch.arange(_KSTEP, device=device)\n    history, tiles, history_offsets, unit_offsets = [], [], [], []\n    hcursor = 0\n    tcursor = 0\n    slot = 0\n    for rate in sorted(set(sorted_rates)):\n        n = sorted_rates.count(rate)\n        seg = originals[slot:slot + n].to(device)                              # [n, groups]\n        # fields[slot, p, row, column]: gate/up p = projection; down p = group of the pair\n        if projections == 2:\n            cols_idx = (seg[:, 0:1] * _KSTEP + lane).reshape(-1)\n            f = padded[:, :, cols_idx].reshape(2, rows_p, n, _KSTEP).permute(2, 0, 1, 3)\n            st = state[:, cols_idx].reshape(2, n, _KSTEP).permute(1, 0, 2)\n        else:\n            cols_idx = (seg.unsqueeze(-1) * _KSTEP + lane).reshape(-1)\n            f = padded[0][:, cols_idx].reshape(rows_p, n, 2, _KSTEP).permute(1, 2, 0, 3)\n            st = state[0, cols_idx].reshape(n, 2, _KSTEP)\n        # [slot, p, T, warp, g, row, t, j] -> [T, slot, warp, lane (g, t), field (p, j, row)]\n        f = f.reshape(n, 2, n_tiles, 8, 8, 2, 4, 8).permute(2, 0, 3, 4, 6, 1, 7, 5).reshape(n_tiles, n, 8, 32, 32)\n        tiles.append(_lane_words(f, rate).reshape(n_tiles, -1))\n        # history rows -4..-1 = the last four fields of the incoming state, lanes (6, t), (7, t)\n        tail = torch.stack([(st >> (k * rate)) & ((1 << rate) - 1) for k in (3, 2, 1, 0)], 2)   # [n, p, 4, 32]\n        tail = tail.reshape(n, 2, 2, 2, 4, 8).permute(0, 2, 4, 1, 5, 3).reshape(n, 8, 32)\n        history.append(_lane_words(tail, rate).reshape(-1))\n        for s in range(n):\n            history_offsets.append(hcursor + s * 8 * rate)\n        unit_offsets.append((tcursor, n, rate))\n        hcursor += n * 8 * rate\n        tcursor += n * 8 * 32 * rate\n        slot += n\n    history_words, tile_words = hcursor, tcursor\n    words = torch.cat([torch.cat(history), torch.cat(tiles, 1).reshape(-1)])\n    base = word_offset + history_words\n    units = torch.empty((n_tiles, len(sorted_rates), 8), dtype=torch.int64)\n    slot = 0\n    for start, n, rate in unit_offsets:\n        within = start + (torch.arange(n) * 8 * 32 * rate)[:, None] + torch.arange(8)[None, :] * 32 * rate\n        units[:, slot:slot + n] = base + torch.arange(n_tiles)[:, None, None] * tile_words + within\n        slot += n\n    return FragmentWire(\n        words=words, perm=torch.tensor(permutation, dtype=torch.int16),\n        rates=torch.tensor(sorted_rates, dtype=torch.int32),\n        history_offsets=torch.tensor(history_offsets, dtype=torch.int64) + word_offset, unit_offsets=units,\n        expert_offsets=torch.tensor([word_offset, word_offset + words.numel()], dtype=torch.int64),\n        rows=rows, cols=cols, projection_group=projection_group,\n    )\n\n\ndef repack_fragment(\n    body_planes: tuple[bytes, ...] | bytes,\n    rates: tuple[int, ...],\n    *,\n    rows: int,\n    cols: int,\n    projection_group: Literal["gate_up", "down"],\n    initial_state: torch.Tensor | None = None,\n    start_state: torch.Tensor | None = None,\n    word_offset: int = 0,\n) -> FragmentWire:\n    """Repack disk BODY planes for one expert and one projection group.\n\n    ``rows`` is the row count of each projection. Gate and up use two planes,\n    in that order, with the same per-column ``rates``. Down uses one plane.\n    Each 32-column group must have one rate, either R3 or R4.\n    The permutation sorts groups by rate and keeps their order within a rate.\n    Down pairs successive sorted groups of the same rate. Each rate must\n    therefore have an even group count. Down has cols / 64 unit k-steps.\n\n    ``initial_state`` gives each column\'s state before local row zero.\n    ``start_state`` takes precedence when the caller supplies a TP-cut state.\n    Both use original column order and shape [projections, cols].\n    The caller must cut the BODY planes before this call.\n\n    Each 128-row tile has eight units per k-step. A down unit holds the same\n    16 rows of two 32-column groups. Gate/up holds the same 16 rows of two\n    projections. Final tile padding contains zero codes. History precedes tile 0.\n    ``word_offset`` is the expert\'s absolute base in a shared word buffer.\n    """\n    if projection_group not in ("gate_up", "down"):\n        raise GrammarError(f"projection_group {projection_group!r} is not gate_up or down")\n    groups = 1 if projection_group == "gate_up" else 2\n    if rows <= 0 or cols <= 0 or cols % (_KSTEP * groups):\n        raise GrammarError(f"fragment rows must be positive and cols must be a positive multiple of {32 * groups}")\n    _step_rates(rates, cols, groups)\n    projections = 2 if projection_group == "gate_up" else 1\n    planes = (body_planes,) if isinstance(body_planes, bytes) else body_planes\n    if len(planes) != projections:\n        raise GrammarError(f"{projection_group} needs {projections} BODY planes")\n    codes = torch.stack([unpack_body(plane, rates, rows, device="cpu") for plane in planes])\n    return repack_codes(codes, rates, projection_group=projection_group,\n                        start_state=start_state if start_state is not None else initial_state,\n                        word_offset=word_offset)\n\n\ndef decode_fragment(fragment: FragmentWire, tables: torch.Tensor) -> torch.Tensor:\n    """Decode fragment words to E4M3 bytes in original column order.\n\n    ``tables`` holds native E4M3 bytes indexed by the 14-bit window state.\n    Its shape is [2, 16384] for gate/up or [1, 16384] for down.\n    The output shape is [projections * rows, cols], with gate before up.\n    The decode reads its start state from history words, not a separate tensor.\n    Row scales belong to the kernel epilogue and do not change these bytes.\n    """\n    projections = 2 if fragment.projection_group == "gate_up" else 1\n    if tables.device.type != "cpu" or tables.dtype != torch.uint8:\n        raise GrammarError("fragment tables need CPU uint8 E4M3 bytes")\n    if tables.shape != (projections, 1 << _WINDOW):\n        raise GrammarError(f"fragment tables need shape [{projections}, {1 << _WINDOW}]")\n    words = fragment.words.numpy()\n    base = int(fragment.expert_offsets[0])\n    output = np.empty((projections, fragment.rows, fragment.cols), dtype=np.uint8)\n    table = tables.numpy()\n    groups = 1 if projections == 2 else 2\n    originals = fragment.perm.reshape(-1, groups).tolist()\n    for slot, pair in enumerate(originals):\n        rate = int(fragment.rates[slot])\n        offset = int(fragment.history_offsets[slot]) - base\n        history = _unpack(words[offset:offset + 8 * rate], rate, 8)\n        state = np.zeros((2, 32), dtype=np.int64)\n        for row in range(4):\n            state = (state << rate) | history[:, row]\n        for tile in range(fragment.unit_offsets.shape[0]):\n            for warp in range(fragment.unit_offsets.shape[2]):\n                offset = int(fragment.unit_offsets[tile, slot, warp]) - base\n                fields = _unpack(words[offset:offset + 32 * rate], rate, 32)\n                first_row = tile * 128 + warp * 16\n                for row in range(min(16, fragment.rows - first_row)):\n                    state = ((state << rate) | fields[:, row]) & ((1 << _WINDOW) - 1)\n                    for p in range(2):\n                        projection = p if projections == 2 else 0\n                        original = pair[0 if projections == 2 else p]\n                        columns = slice(original * 32, (original + 1) * 32)\n                        output[projection, first_row + row, columns] = table[projection, state[p]]\n    return torch.from_numpy(output.reshape(projections * fragment.rows, fragment.cols))\n'

@pytest.mark.parametrize("steps", [(3, 3), (4, 4), (4, 3, 4, 3)])
@pytest.mark.parametrize("group", ["gate_up", "down"])
def test_bytes_match_master(group, steps):
    import sys
    from dataclasses import fields
    from types import ModuleType

    from tessera import fragment_wire

    legacy = ModuleType("tessera._master_fragment_wire")
    legacy.__package__ = "tessera"
    sys.modules[legacy.__name__] = legacy
    try:
        exec(MASTER_FRAGMENT_WIRE, legacy.__dict__)
    finally:
        del sys.modules[legacy.__name__]
    bodies, rates, tables = _case(group, steps)
    planes = tuple(pack_body(b, rates) for b in bodies)
    states = torch.randint(1 << 14, (len(bodies), len(rates)), generator=torch.Generator().manual_seed(127))
    for start in (None, states):
        kwargs = dict(rows=bodies[0].shape[0], cols=len(rates), projection_group=group,
                      start_state=start, word_offset=3072)
        before = legacy.repack_fragment(planes, rates, **kwargs)
        now = fragment_wire.repack_fragment(planes, rates, **kwargs)
        assert [f.name for f in fields(now)] == [f.name for f in fields(before)]
        for field in fields(before):
            a, b = getattr(before, field.name), getattr(now, field.name)
            if isinstance(a, torch.Tensor):
                assert (a.shape, a.dtype) == (b.shape, b.dtype), field.name
                assert a.numpy().tobytes() == b.numpy().tobytes(), field.name
            else:
                assert a == b, field.name
        assert torch.equal(legacy.decode_fragment(before, tables), fragment_wire.decode_fragment(now, tables))
