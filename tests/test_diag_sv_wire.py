"""Check row factors against the encoder, the decoder and the compact reader."""

from dataclasses import replace
import hashlib
import importlib
import struct
import sys

import pytest
import torch

from artifact_fixtures import make_artifact
from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID
from tessera.compact_prep import prepare_window_compact
from tessera.container import MX_SCHEMA_MINOR, parse, parse_head, plane_ranges, serialize
from tessera.decode import reconstruct_unit
from tessera.diag_sv_wire import read_wire_diag_sv, rewrite_wire_diag_sv
from tessera.encode import encode_unit
from tessera.errors import SchemaError, TruncationError
from tessera.fused_frame import pack_fused, parse_fused
from tessera.manifest import BodyKind, RotationState, ScalePlane, ScalePlaneKind, ShardOrigin
from tessera.mcw1 import encode_mcw1
from tessera.planes import PlaneKind
from tessera.shared_alphabet import hydrate_shared_alphabet, strip_shared_alphabet
from tessera.unit_artifact import build_unit_artifact
from tessera.unit_codec import parse_compact_wire, parse_unit_artifact, window_table_bytes
from tessera.wire_recipes import wire_recipe

ROWS, COLS = 8, 64
SV = PlaneKind.DIAG_SV


def _encode(kind, grid=E4M3_GRID, *, fitted=False, rotation=RotationState.NONE, alignment=1,
            window_source="gaussian"):
    weights = torch.randn(ROWS, COLS, generator=torch.Generator().manual_seed(14))
    rate = 2 if grid is E2M1_GRID else 4
    recipe = wire_recipe(grid, rate * 256)
    channel = kind is ScalePlaneKind.CHANNEL
    unit = encode_unit(weights, grid, (rate,) * COLS, None, body=BodyKind.WINDOW,
                       window_bits=recipe.window_bits if channel else 8,
                       channel_sigma=recipe.channel_sigma if channel else None,
                       scale_plane=kind, scale_refit=0, completion=0,
                       with_diagonals=fitted, rotation=rotation, window_source=window_source)
    return unit, build_unit_artifact(unit, "w", grid, rate * 256, None, fixture_id=None,
                                     alignment_bytes=alignment)[2]


@pytest.fixture(scope="module")
def channel():
    return _encode(ScalePlaneKind.CHANNEL)[1]


def _decode(blob):
    parsed = parse_unit_artifact(blob)
    return reconstruct_unit(parsed.unit, parsed.forests, parsed.code)


def _check_scaling(blob, expected):
    sv = read_wire_diag_sv(blob)
    assert sv.device.type == "cpu" and sv.dtype is torch.float16 and sv.is_contiguous()
    assert torch.equal(sv, expected)
    assert rewrite_wire_diag_sv(blob, sv) is blob
    factors = torch.tensor([0.5, 2.0] * (ROWS // 2))
    new = (sv.float() * factors).half()
    out = rewrite_wire_diag_sv(blob, new)
    assert len(out) == len(blob) and torch.equal(read_wire_diag_sv(out), new)
    assert torch.equal(_decode(out), factors[:, None] * _decode(blob))
    before, after = parse(blob), parse(out)
    (_, start, size, _), = [r for r in plane_ranges(before.manifest, before.terminal) if r[0].kind is SV]
    region = before.plane_region
    assert after.plane_region == region[:start] + struct.pack(f"<{ROWS}e", *new) + region[start + size:]
    assert rewrite_wire_diag_sv(out, sv) == blob
    return out, new


@pytest.mark.parametrize("grid", [BF16_GRID, E4M3_GRID], ids=["bf16", "e4m3"])
def test_channel_inline_and_shared(grid):
    unit, blob = _encode(ScalePlaneKind.CHANNEL, grid)
    out, new = _check_scaling(blob, unit.scale_rows)
    compact = prepare_window_compact(parse_compact_wire(out, "cpu"), device="cpu")
    assert torch.equal(compact.scale, new.float() * unit.scale_global)
    stripped, key, table = strip_shared_alphabet(blob)
    assert parse_head(stripped).schema_minor == 9
    assert torch.equal(read_wire_diag_sv(stripped), unit.scale_rows)
    changed = rewrite_wire_diag_sv(stripped, new)
    manifest = parse(changed).manifest
    assert len(changed) == len(stripped) and manifest.shared_alphabet_sha256.hex() == key
    assert manifest.encoder_profile_id == parse(blob).manifest.encoder_profile_id
    inline = hydrate_shared_alphabet(changed, {key: table}, window_table_bytes)
    assert inline == out and torch.equal(_decode(inline), _decode(out))


def test_channel_minor_11_inline_and_shared():
    """https://github.com/RobTand/tessera/issues/3178: a Student-t unit names its source at
    minor 11, and its row words read and rewrite in place there, inline and shared."""
    unit, blob = _encode(ScalePlaneKind.CHANNEL, window_source="student_t5")
    out, new = _check_scaling(blob, unit.scale_rows)
    stripped, key, table = strip_shared_alphabet(blob)
    for wire in (blob, out, stripped):
        head = parse_head(wire)
        assert (head.schema_minor, head.manifest.reach.window_source) == (11, "student_t5")
    assert torch.equal(read_wire_diag_sv(stripped), unit.scale_rows)
    changed = rewrite_wire_diag_sv(stripped, new)
    assert len(changed) == len(stripped) and parse_head(changed).schema_minor == 11
    assert hydrate_shared_alphabet(changed, {key: table}, window_table_bytes) == out


def test_channel_release_allows_only_identical_row_words():
    weights = torch.randn(ROWS, COLS, generator=torch.Generator().manual_seed(14))
    unit = encode_unit(weights, E2M1_GRID, (2,) * COLS, None, body=BodyKind.WINDOW, window_bits=8,
                       scale_plane=ScalePlaneKind.CHANNEL, released_positions=1, scale_refit=0, completion=0)
    _, _, blob = build_unit_artifact(unit, "w", E2M1_GRID, 512, None, fixture_id=None)
    sv = read_wire_diag_sv(blob)
    assert torch.equal(sv, unit.scale_rows)
    assert rewrite_wire_diag_sv(blob, sv) is blob
    row = parse_unit_artifact(blob).unit.release_index.item() // COLS
    sv[row] = torch.finfo(sv.dtype).tiny
    with pytest.raises(ValueError, match="RELEASE"):
        rewrite_wire_diag_sv(blob, sv)


@pytest.mark.parametrize("kind", [ScalePlaneKind.S6B, ScalePlaneKind.LUT])
@pytest.mark.parametrize("rotation", [RotationState.NONE, RotationState.R_IN_ONLY])
def test_fitted_pair(kind, rotation):
    unit, blob = _encode(kind, E2M1_GRID, fitted=True, rotation=rotation)
    _check_scaling(blob, unit.diagonals.sv)
    with pytest.raises(ValueError, match="DIAG_SV"):
        rewrite_wire_diag_sv(blob, torch.zeros_like(unit.diagonals.sv))


@pytest.mark.parametrize("kind", [ScalePlaneKind.S6B, ScalePlaneKind.LUT, ScalePlaneKind.MX])
def test_absent(kind):
    _, blob = _encode(kind, E4M3_GRID if kind is ScalePlaneKind.MX else E2M1_GRID)
    assert read_wire_diag_sv(blob) is None
    with pytest.raises(ValueError, match=f"{kind.name}.*no DIAG_SV"):
        rewrite_wire_diag_sv(blob, torch.ones(ROWS, dtype=torch.float16))


def _refused(blob, error, message):
    with pytest.raises(error, match=message):
        read_wire_diag_sv(blob)
    with pytest.raises(error, match=message):
        rewrite_wire_diag_sv(blob, torch.ones(ROWS, dtype=torch.float16))


def test_mcw1():
    _refused(encode_mcw1(torch.ones(2, 64), k=3, kind=0, alpha=1.0), ValueError, "MCW1")
    _refused(b"MCW1...", ValueError, "MCW1")


@pytest.mark.parametrize("names", [("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")])
def test_fused_members(channel, names):
    raw = pack_fused([(name, ROWS, channel) for name in names])
    _refused(raw, ValueError, "TSRFUSE1.*parse_fused")
    members = parse_fused(raw)
    new = [read_wire_diag_sv(m.blob) * (i + 2) for i, m in enumerate(members)]
    out = pack_fused([(m.name, m.rows, rewrite_wire_diag_sv(m.blob, sv)) for m, sv in zip(members, new)])
    assert len(out) == len(raw)
    for m, sv in zip(parse_fused(out), new, strict=True):
        assert torch.equal(read_wire_diag_sv(m.blob), sv)


def _fill(blob, **words):
    """Set constant FP16 planes, with valid digests even for invalid factors."""
    art = parse(blob)
    region, planes = bytearray(art.plane_region), []
    for p, start, size, _ in plane_ranges(art.manifest, art.terminal):
        if p.kind.name in words:
            chunk = struct.pack("<e", words[p.kind.name]) * p.element_count
            region[start:start + size] = chunk
            p = replace(p, content_digest=hashlib.sha256(chunk).digest())
        planes.append(p)
    terminals = tuple(replace(t, payload_digest=hashlib.sha256(region[:t.exact_bytes]).digest())
                      for t in art.manifest.terminals)
    return serialize(replace(art.manifest, planes=tuple(planes), terminals=terminals,
                             payload_digest=hashlib.sha256(region).digest()), bytes(region))


def test_every_terminal_digest():
    blob = _fill(make_artifact()[2], DIAG_SU=1, DIAG_SV=1)
    out = rewrite_wire_diag_sv(blob, torch.full((ROWS,), 2., dtype=torch.float16))
    art = parse(out)
    assert len(out) == len(blob)
    for terminal in art.manifest.terminals:
        prefix = out[:art.side_bytes + terminal.exact_bytes]
        assert parse(prefix).terminal == terminal
        if len(prefix) < len(out):
            _refused(prefix, ValueError, "truncated")


def test_malformed_planes(channel):
    zeros = _fill(channel, DIAG_SV=0)
    with pytest.raises(ValueError, match="DIAG_SV"):
        read_wire_diag_sv(zeros)
    with pytest.raises(ValueError, match="DIAG_SV"):
        rewrite_wire_diag_sv(zeros, torch.zeros(ROWS, dtype=torch.float16))
    _refused(_fill(make_artifact()[2], DIAG_SV=1), ValueError, "DIAG_SU")
    _refused(_encode(ScalePlaneKind.CHANNEL, alignment=32)[1], SchemaError, "DIAG_SV")
    art = parse(channel)
    for kind in (ScalePlaneKind.S6B, ScalePlaneKind.MX):
        blob = serialize(replace(art.manifest, scale_plane=ScalePlane(kind)), art.plane_region)
        _refused(blob, SchemaError, "DIAG_SV")
    planes = tuple(replace(p, counts=(ROWS + 1,)) if p.kind is SV else p for p in art.manifest.planes)
    _refused(serialize(replace(art.manifest, planes=planes), art.plane_region), SchemaError, "DIAG_SV")


def test_framing(channel):
    _refused(list(channel), TypeError, "bytes")
    _refused(channel[:-1], TruncationError, "terminal")
    _refused(channel[:-1] + bytes([channel[-1] ^ 1]), SchemaError, "digest")
    art = parse(channel)
    oversized = bytearray(channel)
    struct.pack_into("<I", oversized, 20, len(art.plane_region) + 1)
    _refused(oversized, SchemaError, "header")
    shard = ShardOrigin(0, 0, ROWS * 2, COLS, art.manifest.manifest_digest())
    _refused(serialize(replace(art.manifest, shard=shard), art.plane_region), ValueError, "sharded")
    higher = bytearray(channel)
    struct.pack_into("<H", higher, 10, MX_SCHEMA_MINOR)
    sv = read_wire_diag_sv(higher)
    assert rewrite_wire_diag_sv(higher, sv) == higher
    with pytest.raises(SchemaError, match="non-canonical schema minor"):
        rewrite_wire_diag_sv(higher, sv * 2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 0., -0., -1.])
def test_invalid_channel_word(channel, bad):
    sv = read_wire_diag_sv(channel)
    sv[0] = bad
    with pytest.raises(ValueError, match="DIAG_SV.*1 "):
        rewrite_wire_diag_sv(channel, sv)


def test_dtype_shape_and_views(channel):
    sv = read_wire_diag_sv(channel)
    with pytest.raises(TypeError, match="Tensor"):
        rewrite_wire_diag_sv(channel, sv.tolist())
    for bad in (sv.float(), sv.double(), sv.bfloat16(), sv[1:], sv[:, None], torch._neg_view(sv)):
        with pytest.raises(ValueError, match="DIAG_SV"):
            rewrite_wire_diag_sv(channel, bad)
    ones = torch.ones_like(sv)
    assert torch.equal(read_wire_diag_sv(rewrite_wire_diag_sv(channel, torch._neg_view(-ones))), ones)
    view = torch.ones(ROWS * 2, dtype=torch.float16)[1::2]
    view[0] = 2. ** -24
    assert torch.equal(read_wire_diag_sv(rewrite_wire_diag_sv(channel, view)), view)


@pytest.mark.parametrize("wrap", [bytearray, memoryview])
def test_owned_words_and_bytes(channel, wrap):
    source = wrap(bytearray(channel))
    sv = read_wire_diag_sv(source)
    assert type(rewrite_wire_diag_sv(source, sv)) is bytes
    sv.mul_(2)
    out = rewrite_wire_diag_sv(source, sv)
    assert type(out) is bytes and source == channel and torch.equal(read_wire_diag_sv(out), sv)


def test_without_numpy(channel, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    wire = importlib.reload(sys.modules["tessera.diag_sv_wire"])
    sv = wire.read_wire_diag_sv(channel) * 2
    assert torch.equal(wire.read_wire_diag_sv(wire.rewrite_wire_diag_sv(channel, sv)), sv)
