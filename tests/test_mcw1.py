"""MCW1 v1.4 (WIRE.md, Council-Fable lock): container, byte formulas, int32 codec, encoder, decoder, slicer.

The wire tests need only the standard library, so the bytes lane runs them. The codec tests get torch
and ``tessera.mcw1`` from fixtures and skip where torch is absent. The oracle below is a line-by-line
port of ``council-fable-max/ref/mcw1_block.h`` and ``mcw1_ref.c`` plus the Lean ``select``
(``ModCarry/IntegerDecoder.lean``); it shares no code with ``tessera.mcw1``.
"""

import os
import struct
import subprocess
import sys

import pytest

from tessera import mcw1_wire as wire
from tessera.errors import GrammarError, SchemaError


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(scope="module")
def mc(torch):
    from tessera import mcw1

    return mcw1


@pytest.fixture(scope="module")
def block(torch):
    from tessera import mcw1_block

    return mcw1_block


# ---------------------------------------------------------------------------------------------- oracle
def ref_synth(L, k):
    m = k >> 1
    mask = (1 << m) - 1
    u = [(L >> (m * i)) & mask for i in range(8)]
    if k & 1:
        h = L >> (8 * m)
        u[0] += (h & 1) << m
        u[1] += ((h >> 1) & 1) << m
        u[3] += ((h >> 2) & 1) << m
        u[6] += ((h >> 3) & 1) << m
    R = [u[0]] + [u[0] + 2 * u[i] for i in range(1, 7)] + [u[0] - 2 * sum(u[1:7]) + 4 * u[7]]
    if not k & 1:
        return R, m + 1
    S = [0] * 8
    for j in range(0, 8, 2):
        S[j], S[j + 1] = R[j] + R[j + 1], R[j] - R[j + 1]
    return S, m + 2


def ref_residual_ref(S, B):
    half, full = 1 << (B - 1), 1 << B
    e, d = [[0] * 8, [0] * 8], [0, 0]
    for c in range(2):
        par, best, j = 0, -1, 0
        for i in range(8):
            f = (S[i] >> B) if c else ((S[i] + half) >> B)
            e[c][i] = S[i] - f * full - (half if c else 0)
            par ^= f & 1
            if abs(e[c][i]) > best:
                best, j = abs(e[c][i]), i
        if par:
            e[c][j] += -full if e[c][j] >= 0 else full
        d[c] = sum(v * v for v in e[c])
    return e[int(d[1] < d[0] or (d[1] == d[0] and e[1][0] > e[0][0]))]


def ref_residual(S, B):
    half, full, sh = 1 << (B - 1), 1 << B, 32 - B
    e, total, amax, amin, par1, neg, jmax, jmin = [], 0, -1, full, 0, 0, 0, 0
    for i in range(8):
        v = (S[i] << sh) & 0xFFFFFFFF
        v = (v - (1 << 32) if v >> 31 else v) >> sh
        e.append(v)
        total += abs(v)
        if abs(v) > amax:
            amax, jmax = abs(v), i
        if abs(v) < amin:
            amin, jmin = abs(v), i
        par1 ^= S[i] >> B
        neg ^= v < 0
    par1 &= 1
    par0 = par1 ^ neg
    delta = 2 * full - total + (2 * amin if par1 else 0) - (2 * (half - amax) if par0 else 0)
    sign = [1 if v >= 0 else -1 for v in e]
    v0 = [e[i] - full * sign[i] if (par0 and i == jmax) else e[i] for i in range(8)]
    v1 = [e[i] + half * sign[i] if (par1 and i == jmin) else e[i] - half * sign[i] for i in range(8)]
    return v1 if delta < 0 or (delta == 0 and v1[0] > v0[0]) else v0


def lean_select(S, B):
    """``ModCarry.MCW1.select s d`` with ``d = 2**(B-1)``: Int ``/`` by a positive divisor floors."""
    d = 1 << (B - 1)

    def lane(s, h):
        return (s + (1 - h) * d) // (2 * d)

    def trial(h):
        v = [2 * lane(s, h) + h for s in S]
        if sum(lane(s, h) for s in S) % 2:
            e = [s - d * x for s, x in zip(S, v)]
            j = max(range(8), key=lambda i: (abs(e[i]), -i))
            v[j] += -2 if e[j] < 0 else 2
        return [s - d * x for s, x in zip(S, v)]

    a, b = trial(0), trial(1)
    sa, sb = sum(x * x for x in a), sum(x * x for x in b)
    return b if sb < sa or (sb == sa and b[0] > a[0]) else a


def ref_decode(L, k, residual=ref_residual):
    S, B = ref_synth(L, k)
    r = residual(S, B)
    if not k & 1:
        return r
    n = [0] * 8
    for j in range(0, 8, 2):
        n[j], n[j + 1] = (r[j] + r[j + 1]) >> 1, (r[j] - r[j + 1]) >> 1
    return n


def ref_add_carry(n, c2, k):
    s, n = 1 << (k >> 1), list(n)
    for j in range(0, 8, 2):
        p, q = (c2[j] + c2[j + 1], c2[j] - c2[j + 1]) if k & 1 else (c2[j], c2[j + 1])
        n[j] += p * s
        n[j + 1] += q * s
    return n


def ref_encode(y2, k):
    m = k >> 1
    mask, total = (1 << m) - 1, sum(y2)
    u = [y2[0]] + [(y2[i] - y2[0]) >> 1 for i in range(1, 7)] + [(total - 8 * y2[0]) >> 2]
    L = 0
    for i in range(8):
        L |= (u[i] & mask) << (m * i)
    if k & 1:
        t = [(v >> m) & 1 for v in u]
        L |= (t[0] | (t[1] ^ t[4] ^ t[5]) << 1 | (t[2] ^ t[3] ^ t[4] ^ t[5]) << 2 | (t[2] ^ t[4] ^ t[6]) << 3) << (8 * m)
    n, ok, c2, s = ref_decode(L, k), True, [0] * 8, m + (k & 1)
    for j in range(0, 8, 2):
        a, b = y2[j] - n[j], y2[j + 1] - n[j + 1]
        p, q = (a + b, a - b) if k & 1 else (a, b)
        ok = ok and not ((p | q) & ((1 << s) - 1))
        c2[j], c2[j + 1] = p >> s, q >> s
    return L, c2, ok


def _p8(*v):
    return sum(x << (3 * i) for i, x in enumerate(v))


_TI = (_p8(0, 0, 0, 0, 0, 0, 0, 1) | _p8(1, 1, 1, 1, 1, 2, 2, 2) << 24,
       _p8(2, 2, 3, 3, 3, 3, 4, 4) | _p8(4, 5, 5, 6, 0, 0, 0, 0) << 24)
_TJ = (_p8(1, 2, 3, 4, 5, 6, 7, 2) | _p8(3, 4, 5, 6, 7, 3, 4, 5) << 24,
       _p8(6, 7, 4, 5, 6, 7, 5, 6) | _p8(7, 6, 7, 7, 0, 0, 0, 0) << 24)


def ref_root(code):
    if code < 112:
        p = code >> 2
        i, j = (_TI[p >= 16] >> 3 * (p & 15)) & 7, (_TJ[p >= 16] >> 3 * (p & 15)) & 7
        c2 = [0] * 8
        c2[i], c2[j] = -2 if code & 1 else 2, -2 if code & 2 else 2
        return c2
    s, par, c2 = code - 112, 0, []
    for t in range(7):
        par ^= (s >> t) & 1
        c2.append(-1 if (s >> t) & 1 else 1)
    return c2 + [-1 if par else 1]


def ref_bf16_bits(u):
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16


def ref_row(data, row):
    """``mcw1_row`` of ``mcw1_ref.c`` with u32 word offsets; it reads the header by byte offset."""
    D, = struct.unpack_from("<I", data, 16)
    kind, (split, k_hot, k_cold), (cold,) = data[21], struct.unpack_from("<IBB", data, 32), struct.unpack_from(
        "<Q", data, 40)
    (stride_hot,), (stride_cold,) = struct.unpack_from("<I", data, 28), struct.unpack_from("<I", data, 120)
    scales, labels, hdr, blob = struct.unpack_from("<Q8xQ8xQ8xQ", data, 48)
    k = k_hot if row < split else k_cold
    lab = labels + (row * stride_hot if row < split else cold + (row - split) * stride_cold)
    nb, bits = D // 8, 4 * k
    ntile = (nb + 255) // 256
    scale, = struct.unpack_from("<e", data, scales + 2 * row)
    out = []
    for t in range(ntile):
        nbt, seg, m, rank, esc = min(nb - 256 * t, 256), None, 0, 0, 0
        words = (nbt + 31) // 32
        if kind:
            a, b = struct.unpack_from("<II", data, hdr + 4 * (row * ntile + t))
            if b > a:
                seg = blob + 4 * a
                m = sum(bin(v).count("1") for v in struct.unpack_from(f"<{words}I", data, seg))
        for block in range(nbt):
            bit = (256 * t + block) * bits
            L = (int.from_bytes(data[lab + (bit >> 3):lab + (bit >> 3) + 9], "little") >> (bit & 7)) & ((1 << bits) - 1)
            n = ref_decode(L, k)
            if seg is not None and (struct.unpack_from("<I", data, seg + 4 * (block >> 5))[0] >> (block & 31)) & 1:
                code = data[seg + 4 * words + rank]
                rank += 1
                if code < 240:
                    c2 = ref_root(code)
                else:
                    c2 = struct.unpack_from("8b", data, seg + 4 * words + m + 8 * esc)
                    esc += 1
                n = ref_add_carry(n, c2, k)
            # exact in float64 and in float32: an FP16 scale times |n| <= 8191 (A4)
            out += [ref_bf16_bits(struct.unpack("<I", struct.pack("<f", scale * v * 0.5))[0]) for v in n]
    return out


def bits(torch, w):
    return (w.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()


def e8_y2(torch, gen, shape, span):
    """``2Y`` for E8 points ``Y`` with basis coefficients in ``[-span, span]`` (``synth_point`` in mcw1_ref.c)."""
    a = torch.randint(-span, span + 1, (*shape, 8), generator=gen)
    y2 = a[..., :1] + 2 * a
    y2[..., 0] = a[..., 0]
    y2[..., 7] = a[..., 0] + 4 * a[..., 7] - 2 * a[..., 1:7].sum(-1)
    return y2


def lattice_weight(torch, gen, N, D, spans, scale=0.25):
    """Weights that are E8 points times an exact scale: block spans cycle through ``spans``."""
    span = torch.tensor(spans)[torch.arange(N * D // 8) % len(spans)].view(N, D // 8)
    y2 = torch.stack([e8_y2(torch, gen, (), int(s)) for s in span.view(-1)]).view(N, D // 8, 8)
    return (y2.double() * (scale / 2)).view(N, D), torch.full((N,), scale, dtype=torch.float16), y2


# ---------------------------------------------------------------------------------------------- block codec
@pytest.mark.parametrize("k", range(1, 9))
def test_block_codec_matches_oracle_and_round_trips(mc, block, torch, k):
    gen = torch.Generator().manual_seed(1000 + k)
    labels = torch.arange(1 << 4 * k) if k <= 4 else torch.randint(0, 1 << 4 * k, (4096,), generator=gen)
    S, B = block.mcw1_synth(labels, k)
    assert torch.equal(block.mcw1_residual(S, B), block.mcw1_residual_ref(S, B))
    n = mc.mcw1_decode_labels(labels, k)
    assert torch.equal(n, mc.mcw1_decode_labels(labels, k, normative=True))
    for L, row in zip(labels.tolist(), n.tolist()):
        S1, B1 = ref_synth(L, k)
        assert ref_residual(S1, B1) == ref_residual_ref(S1, B1) == lean_select(S1, B1), (k, L)
        assert ref_decode(L, k) == row, (k, L)
        assert ref_encode(row, k) == (L, [0] * 8, True), (k, L)
    L2, c2 = mc.mcw1_encode_y2(n, k)
    assert torch.equal(L2, labels) and not c2.any()
    carry = e8_y2(torch, gen, (len(labels),), 8)
    L3, c3 = mc.mcw1_encode_y2(mc.mcw1_add_carry(n, carry, k), k)
    assert torch.equal(L3, labels) and torch.equal(c3, carry)
    # T_k E8 holds 2**(m+1) e_i, so |z_i| <= 2**m; with |2C| <= 128 every |n| <= 2080 at k = 8, below 8191.
    assert int(n.abs().max()) <= 2 << (k >> 1)


def test_roots_match_block_header_and_invert(mc, torch):
    roots = mc.MCW1_ROOTS2.tolist()
    assert roots == [ref_root(code) for code in range(240)]
    assert len({tuple(r) for r in roots}) == 240
    assert all(sum(v * v for v in r) == 8 and sum(r) % 4 == 0 for r in roots)
    assert mc._root_codes(mc.MCW1_ROOTS2.long()).tolist() == list(range(240))


def test_a4_round_to_nearest_even_on_ties(mc, torch):
    scale = torch.arange(0x3C00, 0x3D00, dtype=torch.int16).view(torch.float16).float()
    n = torch.arange(-8191, 8192, dtype=torch.float32)
    w = scale[:, None] * n[None, :] * 0.5
    u = w.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    tie = (u & 0xFFFF) == 0x8000
    assert bool((tie & ((u >> 16) & 1).bool()).any()) and bool((tie & ~((u >> 16) & 1).bool()).any())
    want = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF) >> 16
    assert torch.equal(w.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF, want)
    # End to end: 257 and 259 are bf16 ties; RNE gives 256 and 260.
    weight = torch.zeros(3, 8, dtype=torch.float64)
    weight[:, :2] = torch.tensor([[257.0], [259.0], [-257.0]])
    unit = mc.encode_mcw1(weight, k=8, scales=torch.ones(3, dtype=torch.float16))
    assert mc.decode_mcw1(unit)[:, :2].float().tolist() == [[256.0, 256.0], [260.0, 260.0], [-256.0, -256.0]]


# ---------------------------------------------------------------------------------------------- encode and decode
@pytest.mark.parametrize("D", [8, 320, 2560, 5120])
def test_lattice_weights_decode_exactly_with_every_carry_class(mc, torch, D):
    gen = torch.Generator().manual_seed(D)
    N = max(4, 2048 // D)
    weight, scales, y2 = lattice_weight(torch, gen, N, D, [0, 1, 1, 3, 12])
    weight[0] = 0  # a row of empty tiles
    y2[0] = 0
    unit = mc.encode_mcw1(weight, k=2, scales=scales)
    c2 = mc.mcw1_encode_y2(y2, 2)[1]
    norm = c2.square().sum(-1)
    assert bool((norm == 8).any()) and bool((norm > 8).any()) and bool((norm == 0).any())
    want = (scales.float()[:, None, None] * y2.float() * 0.5).to(torch.bfloat16).view(N, D)
    out = mc.decode_mcw1(unit)
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))
    assert [bits(torch, row) for row in out] == [ref_row(unit, r) for r in range(N)]
    assert wire.parse_mcw1(unit).header.carry_payload_bytes > 0


@pytest.mark.parametrize("kind,D,bands", [
    (1, 2560, dict(k=7)), (0, 2560, dict(k=4)), (1, 5120, dict(split_row=2, k_hot=3, k_cold=6)),
    (0, 320, dict(split_row=1, k_hot=8, k_cold=1)), (1, 8, dict(k=5))])
def test_gaussian_round_trip_matches_oracle(mc, torch, kind, D, bands):
    gen = torch.Generator().manual_seed(7 * D + kind)
    weight = torch.randn(5, D, generator=gen) * torch.exp(0.5 * torch.randn(5, D, generator=gen))
    unit = mc.encode_mcw1(weight, kind=kind, alpha=0.4, **bands)
    h = wire.parse_mcw1(unit).header
    assert (h.kind, h.split_row) == (kind, bands.get("split_row", 0))
    out = mc.decode_mcw1(unit)
    assert [bits(torch, row) for row in out] == [ref_row(unit, r) for r in range(5)]
    picked = mc.decode_mcw1_rows(unit, [4, 0, 4, 2])
    assert torch.equal(picked.view(torch.int16), out[[4, 0, 4, 2]].view(torch.int16))
    if kind == 0:
        assert h.hdr_nbytes == h.blob_nbytes == 0
    else:  # the nearest E8 point of w / scale is within the covering radius 1 of E8
        w = weight.double().view(5, -1, 8)
        scale = mc.mcw1_to_tensors(unit).scales.double()
        assert bool(((w - out.double().view(5, -1, 8)).norm(dim=-1) <= scale[:, None] + w.norm(dim=-1) / 128).all())


def test_kind0_clip_has_no_carry_and_keeps_points_inside(mc, torch):
    gen = torch.Generator().manual_seed(5)
    weight, scales, y2 = lattice_weight(torch, gen, 3, 2048, [0, 1, 6])
    unit = mc.encode_mcw1(weight, k=3, kind=0, scales=scales)
    inside = ~mc.mcw1_encode_y2(y2, 3)[1].any(-1)
    out = mc.decode_mcw1(unit).double().view(3, -1, 8)
    assert bool(inside.any()) and bool((~inside).any())
    assert torch.equal(out[inside], weight.view(3, -1, 8)[inside])
    back = mc.mcw1_encode_y2((2 * out / 0.25).round().long(), 3)[1]
    assert not back.any()


@pytest.mark.parametrize("k", range(1, 9))
def test_a7_kind0_blocks_on_and_past_the_boundary_get_a_zero_carry(mc, torch, k):
    """Points inside, on (``T C / 2``) and past (``T C``, ``T C + z``) the Voronoi boundary of ``T_k E8``."""
    gen = torch.Generator().manual_seed(70 + k)
    inside = [[0] * 8] + e8_y2(torch, gen, (5,), 1).tolist()
    codes = [0, 37, 111, 112, 200, 239]
    translate = [ref_add_carry([0] * 8, ref_root(code), k) for code in codes]
    halves = [[v // 2 for v in y] for y in translate]
    in_2e8 = [all(v % 2 == 0 for v in y) and len({v & 1 for v in h}) == 1 and sum(h) % 4 == 0
              for h, y in zip(halves, translate)]
    assert all(in_2e8) == (k > 1)  # T_k C / 2 is an E8 point once T_k holds a factor 2
    halves = [h if ok else y for h, y, ok in zip(halves, translate, in_2e8)]
    shifted = [ref_add_carry(z, ref_root(code), k) for z, code in zip(inside[:4], codes)]
    y2 = torch.tensor(inside + halves + shifted[:4])  # 16 blocks: two rows of D = 64
    carried = [any(ref_encode(y, k)[1]) for y in y2.tolist()]
    assert any(carried) and not all(carried)
    unit = mc.encode_mcw1((y2.double() * 0.125).view(2, 64), k=k, kind=0, scales=torch.full((2,), 0.25,
                                                                                        dtype=torch.float16))
    out = mc.decode_mcw1(unit)
    assert [bits(torch, row) for row in out] == [ref_row(unit, r) for r in range(2)]
    got = (out.double().view(16, 8) * 8).round().long().tolist()
    assert all(ref_encode(y, k)[1:] == ([0] * 8, True) for y in got)  # section 4 split: no carry
    assert [g for g, c in zip(got, carried) if not c] == [y for y, c in zip(y2.tolist(), carried) if not c]
    assert all(g != y for g, y, c in zip(got, y2.tolist(), carried) if c)


def test_a7_writer_refuses_bytes_that_decode_elsewhere(mc, torch, monkeypatch):
    gen = torch.Generator().manual_seed(77)
    weight, scales, _ = lattice_weight(torch, gen, 2, 2560, [1, 1, 3, 12])
    assert mc.encode_mcw1(weight, k=2, scales=scales)  # the positive control
    pack, segments = mc._pack_labels, mc._carry_segments

    def flipped(L, k, stride):
        out = pack(L, k, stride).clone()
        out[0, 0] ^= 1
        return out

    def recoded(c2, D):
        """Replace the first root code of row 0, tile 0 (after 8 mask words) by the next root: the segment
        stays well formed, so only the A7 decode comparison can see the change."""
        blob, words = segments(c2, D)
        m = sum(bin(v).count("1") for v in blob[:32].tolist())
        at = 32 + next(i for i, code in enumerate(blob[32:32 + m].tolist()) if code < 240)
        blob = blob.clone()
        blob[at] = (int(blob[at]) + 1) % 240
        return blob, words

    for name, fault in (("_pack_labels", flipped), ("_carry_segments", recoded)):
        with monkeypatch.context() as patch:
            patch.setattr(mc, name, fault)
            with pytest.raises(GrammarError, match="reference decode of the written bytes differs"):
                mc.encode_mcw1(weight, k=2, scales=scales)


def test_a7_kind0_refuses_a_carry_the_clip_leaves(mc, torch, monkeypatch):
    gen = torch.Generator().manual_seed(78)
    weight, scales, _ = lattice_weight(torch, gen, 2, 2048, [0, 1, 6])
    assert mc.encode_mcw1(weight, k=3, kind=0, scales=scales)  # the positive control
    monkeypatch.setattr(mc, "_clip", lambda x, k: (2 * mc._nearest_e8(x)).to(torch.int64))
    with pytest.raises(GrammarError, match="kind 0 has a block with a nonzero carry"):
        mc.encode_mcw1(weight, k=3, kind=0, scales=scales)


def test_a4_zero_coordinates_decode_to_positive_zero(mc, torch):
    weight = torch.zeros(3, 16, dtype=torch.float64)
    weight[1] = torch.tensor([-0.01, -0.2, 0.0, 3.0, -2.0, -0.1, 0.05, -0.04] * 2)
    weight[2, :8] = -1e-3
    weight[2, 8] = 4.0
    unit = mc.encode_mcw1(weight, k=4, alpha=0.5)
    t = mc.mcw1_to_tensors(unit)
    assert t.scales.view(torch.int16)[0].item() == 0 and not t.labels[:t.header.row_stride_hot].any()
    b = mc.decode_mcw1(unit).view(torch.int16).to(torch.int64) & 0xFFFF
    assert b[0].tolist() == [0] * 16 and not bool((b == 0x8000).any())
    assert bool(((b == 0) & (weight < 0)).any())
    for bad in (-1.0, -0.0, float("nan"), float("inf")):
        with pytest.raises(GrammarError, match="clear sign bit"):
            mc.encode_mcw1(weight, k=4, scales=torch.tensor([0.0, 1.0, bad], dtype=torch.float16))


@pytest.mark.parametrize("bits16", [0x8000, 0xBC00, 0x7C00, 0x7E00, 0xFC00])
def test_a4_parser_refuses_signed_and_nonfinite_scales(bits16):
    with pytest.raises(SchemaError, match="WIRE.md A4"):
        small_unit(scales=struct.pack("<3H", 0x3800, bits16, 0x4000))


def test_target_bpw_fits_the_exact_budget(mc, torch):
    gen = torch.Generator().manual_seed(4)
    weight = torch.randn(24, 2048, generator=gen) * torch.exp(0.5 * torch.randn(24, 2048, generator=gen))
    unit = mc.encode_mcw1(weight, k=7, target_bpw=4.0)
    h = wire.parse_mcw1(unit).header
    assert len(unit) == h.total_bytes <= 24 * 2048 * 4 // 8
    assert len(unit) == wire.mcw1_artifact_bytes(24, 2048, 1, k=7, carry_payload_bytes=h.carry_payload_bytes)
    assert h.carry_payload_bytes > 0
    assert [bits(torch, row) for row in mc.decode_mcw1(unit)[:2]] == [ref_row(unit, r) for r in range(2)]
    with pytest.raises(GrammarError, match="gives 18432 bytes; a unit of this shape needs at least 22784"):
        mc.encode_mcw1(weight, k=7, target_bpw=3.0)  # the labels alone are 3.5 bpw
    with pytest.raises(GrammarError, match="needs kind 1"):
        mc.encode_mcw1(weight, k=7, kind=0, target_bpw=4.0)


# ---------------------------------------------------------------------------------------------- slicing
def test_slices_decode_like_the_full_unit_and_price_their_tensors(mc, torch):
    gen = torch.Generator().manual_seed(9)
    weight, scales, _ = lattice_weight(torch, gen, 7, 2560, [0, 1, 3, 9])
    unit = mc.encode_mcw1(weight, split_row=3, k_hot=5, k_cold=2, scales=scales)
    planes = wire.parse_mcw1(unit)
    full = mc.decode_mcw1(unit).view(torch.int16)
    assert wire.slice_mcw1_rows(planes, 0, 7) == unit
    cases = {(0, 2): (5, 0), (0, 3): (5, 0), (3, 7): (2, 0), (4, 6): (2, 0), (1, 6): (0, 2), (2, 4): (0, 1)}
    for (a, b), (k, split) in cases.items():
        part = wire.slice_mcw1_rows(planes, a, b)
        h = wire.parse_mcw1(part).header
        assert (h.N, h.k, h.split_row) == (b - a, k, split)
        assert h.cold_label_offset == split * h.row_stride_hot
        assert torch.equal(mc.decode_mcw1(part).view(torch.int16), full[a:b])
        t = mc.mcw1_to_tensors(part)
        held = sum(x.numel() * x.element_size() for x in (t.scales, t.labels, t.hdr, t.blob))
        assert wire.mcw1_slice_resident_bytes(unit, a, b) == wire.mcw1_slice_resident_bytes(planes, a, b) == held
    assert wire.mcw1_slice_resident_bytes(unit, 4, 4) == 0
    flat = mc.encode_mcw1(weight, k=3, kind=0, scales=scales)
    assert torch.equal(mc.decode_mcw1(wire.slice_mcw1_rows(flat, 2, 5)).view(torch.int16),
                       mc.decode_mcw1(flat).view(torch.int16)[2:5])
    t = mc.mcw1_to_tensors(wire.slice_mcw1_rows(flat, 2, 5))
    assert wire.mcw1_slice_resident_bytes(flat, 2, 5) == 2 * 3 + t.labels.numel() and t.hdr is None


def test_gather_takes_the_wire_rules_and_the_block_codec(mc, torch):
    """``mcw1_gather`` keeps no copy of a byte formula, a constant, the root table or the codec."""
    from tessera import mcw1_gather as g

    assert g.mcw1_root_table() is mc.MCW1_ROOTS2
    assert (g.MCW1_GUARD_BYTES, g.MCW1_TILE_BLOCKS, g.MCW1_K_MIN, g.MCW1_K_MAX) == (
        wire.MCW1_GUARD_BYTES, wire.MCW1_TILE_BLOCKS, wire.MCW1_K_MIN, wire.MCW1_K_MAX)
    for cols in (8, 2048, 2056, 5120):
        assert g.mcw1_ntiles(cols) == wire.mcw1_ntile(cols)
        assert [g.mcw1_row_stride(cols, k) for k in range(1, 9)] == [wire.mcw1_row_stride(cols, k) for k in range(1, 9)]
    labels = torch.arange(1 << 12)
    for normative in (False, True):
        assert torch.equal(g.mcw1_decode_labels_cpu(labels, 3, normative=normative),
                           mc.mcw1_decode_labels(labels, 3, normative=normative))


def test_tensors_feed_the_merged_gather_bit_exactly(mc, torch):
    """``mcw1_to_tensors`` planes go unchanged into ``mcw1_gather`` (CPU route) and ``validate_mcw1_planes``."""
    from tessera import mcw1_gather as g

    gen = torch.Generator().manual_seed(31)
    weight = torch.randn(6, 5120, generator=gen) * torch.exp(0.5 * torch.randn(6, 5120, generator=gen))
    weight[3] = 0  # an all-zero row: scale +0.0 (A4)
    two = mc.encode_mcw1(weight, split_row=2, k_hot=3, k_cold=6, alpha=0.4)
    lattice, scales, _ = lattice_weight(torch, gen, 4, 2560, [0, 1, 3, 12])  # roots and escapes
    lattice[1], scales[1] = 0, 0
    units = [mc.encode_mcw1(weight, k=7, alpha=0.4), mc.encode_mcw1(weight, k=4, kind=0, alpha=0.4), two,
             mc.encode_mcw1(weight, split_row=4, k_hot=8, k_cold=1, kind=0, alpha=0.4),
             wire.slice_mcw1_rows(two, 1, 5), mc.encode_mcw1(lattice, k=2, scales=scales)]
    assert [mc.mcw1_to_tensors(u).scales.view(torch.int16)[r].item() for u, r in zip(units, (3, 3, 3, 3, 2, 1))] \
        == [0] * 6
    for unit in units:
        t = mc.mcw1_to_tensors(unit)
        h = t.header
        bands = dict(split_row=h.split_row, k_cold=h.k_cold, cold_label_offset=h.cold_label_offset) \
            if h.is_two_band else {}
        args = dict(cols=h.D, k=h.k_hot, kind=h.kind, hdr=t.hdr, blob=t.blob, **bands)
        g.validate_mcw1_planes(t.scales, t.labels, **args)
        ids = torch.tensor([h.N - 1, 0, h.N - 1, h.N // 2], dtype=torch.int32)
        out = g.mcw1_gather(ids, t.scales, t.labels, **args)
        assert torch.equal(out.view(torch.int16), mc.decode_mcw1_rows(t, ids).view(torch.int16))


# ---------------------------------------------------------------------------------------------- wire (stdlib only)
def small_unit(**change):
    """N = 3, D = 320 (40 blocks, a partial mask word), k = 3, kind 1. Row 0 carries blocks 0, 5, 39:
    a root, an escape and a root. Rows 1 and 2 carry nothing."""
    fields = dict(N=3, D=320, kind=1, k=3, scales=struct.pack("<3e", 0.5, 1.0, 2.0),
                  labels_payload=bytes(range(180)), tile_headers=struct.pack("<4I", 0, 5, 5, 5),
                  carry_payload=struct.pack("<II", 1 | 1 << 5, 1 << 7) + bytes([7, 255, 200])
                  + struct.pack("8b", 4, 4, 0, 0, 0, 0, 0, 0) + b"\0")
    return wire.pack_mcw1(**{**fields, **change})


def patched(data, offset, raw):
    out = bytearray(data)
    out[offset:offset + len(raw)] = raw
    return bytes(out)


def test_header_bytes_sit_at_the_locked_offsets():
    data = wire.pack_mcw1(N=4, D=2048, kind=1, split_row=1, k_hot=7, k_cold=4, scales=bytes(8),
                          labels_payload=bytes(896 + 3 * 512), tile_headers=bytes(20))
    h = wire.parse_mcw1_header(data)
    assert data[:4] == b"MCW1" and struct.unpack_from("<HHI", data, 4) == (1, 4, wire.MCW1_FLAG_TWO_BAND)
    assert struct.unpack_from("<IIBBBBII", data, 12) == (4, 2048, 0, 1, 0, 0, 1, 896)
    assert struct.unpack_from("<IBBHQ", data, 32) == (1, 7, 4, 0, 896)
    assert struct.unpack_from("<9Q", data, 48) == (256, 8, 512, 896 + 1536 + 16, 512 + 2560, 20, 3072 + 256, 16,
                                                   3072 + 256 + 256)
    assert struct.unpack_from("<I", data, 120) == (512,) and not any(data[124:256])
    assert len(data) == h.total_bytes and (h.labels_payload_bytes, h.carry_payload_bytes) == (2432, 0)


@pytest.mark.parametrize("N,D,k,segments,total", [
    (248320, 2048, 7, 30117576, 254103040),  # Qwen4 embed_tokens, 4 bpw (Flux f8bXioDaPzP)
    (248320, 2048, 5, 30136464, 190552064),  # 3 bpw
    (129280, 5120, 7, 39362996, 330760960)])  # DSv4.1 embed, three tiles
def test_artifact_bytes_match_the_council_receipts(N, D, k, segments, total):
    assert wire.mcw1_artifact_bytes(N, D, 1, k=k, carry_payload_bytes=segments) == total
    S, ntile = 4 * -(-D * k // 64), -(-D // 2048)
    assert wire.mcw1_resident_bytes(N, D, 1, k=k, carry_payload_bytes=segments) == (
        2 * N + N * S + 16 + 4 * (N * ntile + 1) + segments + 16)
    assert wire.mcw1_resident_bytes(0, D, 1, k=k) == wire.mcw1_resident_bytes(0, D, 0, k=k) == 0


def test_word_offsets_reach_sixteen_gib():
    nine = 4 * 0x90000000
    assert wire.mcw1_artifact_bytes(1, 2048, 1, k=8, carry_payload_bytes=nine) == (
        256 + 256 + wire.mcw1_align256(1024 + 16) + 256 + wire.mcw1_align256(nine + 16))
    assert wire.mcw1_resident_bytes(1, 2048, 1, k=8, carry_payload_bytes=4 * 0xFFFFFFFF) == (
        2 + 1040 + 8 + 4 * 0xFFFFFFFF + 16)
    for bad in (4 * 0xFFFFFFFF + 4, 6, -4):
        with pytest.raises(SchemaError, match="carry_payload_bytes"):
            wire.mcw1_artifact_bytes(1, 2048, 1, k=8, carry_payload_bytes=bad)


def test_word_offsets_survive_int32_tensors(mc, torch):
    words = torch.tensor([0, 0x7FFFFFFF, 0x90000000, 0xFFFFFFFF])
    raw = struct.pack("<4I", *words.tolist())
    held = torch.frombuffer(bytearray(raw), dtype=torch.int32)
    assert torch.equal(mc._u32(words), held)
    assert ((held.long() & 0xFFFFFFFF) << 2).tolist() == [0, 4 * 0x7FFFFFFF, 9 << 30, 4 * 0xFFFFFFFF]


def test_small_unit_round_trips_and_slices():
    data = small_unit()
    p = wire.parse_mcw1(data)
    assert (p.header.N, p.header.ntile, p.header.carry_payload_bytes) == (3, 1, 20)
    assert wire.slice_mcw1_rows(data, 0, 3) == data
    tail = wire.slice_mcw1_rows(p, 1, 3)
    assert wire.parse_mcw1(tail).header.kind == 1 and struct.unpack_from("<3I", tail, wire.parse_mcw1_header(
        tail).hdr_offset) == (0, 0, 0)
    assert wire.mcw1_slice_resident_bytes(data, 1, 3) == 4 + 120 + 16 + 12 + 16
    assert wire.mcw1_slice_resident_bytes(data, 0, 1) == 2 + 60 + 16 + 8 + 20 + 16
    assert wire.mcw1_slice_resident_bytes(data, 2, 2) == 0
    for a, b in ((2, 2), (2, 1), (0, 4), (-1, 1)):
        with pytest.raises(SchemaError, match="row range"):
            wire.slice_mcw1_rows(data, a, b)


def _blob(data):
    return wire.parse_mcw1_header(data).blob_offset


def _labels(data):
    h = wire.parse_mcw1_header(data)
    return h.labels_offset + h.labels_payload_bytes


def _hdr(data):
    return wire.parse_mcw1_header(data).hdr_offset


NEGATIVE = {
    "had": (22, b"\1", "had is 1"),
    "k0": (20, b"\0", "k is 0"),
    "k9": (20, b"\x09", "k is 9"),
    "kind2": (21, b"\2", "kind is 2"),
    "offset_u64": (8, struct.pack("<I", wire.MCW1_FLAG_OFFSET_U64), "OFFSET_U64"),
    "flag_bit0": (8, struct.pack("<I", 1), "unknown bits"),
    "flag_bit9": (8, struct.pack("<I", 1 << 9), "unknown bits"),
    "two_band_without_split": (8, struct.pack("<I", wire.MCW1_FLAG_TWO_BAND), "split_row 0"),
    "split_without_flag": (32, struct.pack("<I", 1), "split_row"),
    "reserved_u8": (23, b"\1", "reserved"),
    "reserved_band": (38, b"\1", "reserved"),
    "reserved_tail": (255, b"\1", "reserved"),
    "version": (6, b"\3", "version"),
    "magic": (0, b"MCW2", "magic"),
    "d_not_multiple_of_8": (16, struct.pack("<I", 324), "D is 324"),
    "ntile": (24, struct.pack("<I", 2), "ntile"),
    "stride": (28, struct.pack("<I", 64), "row_stride_hot"),
    "total": (112, struct.pack("<Q", 4096), "total_bytes"),
    "padding": (256 + 6, b"\1", "padding"),
    "labels_guard": (_labels, b"\1", "labels guard"),
    "blob_guard": (lambda d: _blob(d) + 20, b"\1", "carry_blob guard"),
    "code_240": (lambda d: _blob(d) + 8, b"\xf0", "240..254"),
    "code_254": (lambda d: _blob(d) + 10, b"\xfe", "240..254"),
    "mask_pad_bit": (lambda d: _blob(d) + 5, b"\1", "above block 39"),
    "empty_mask": (_blob, bytes(8), "no carry"),
    "escape_mixed_parity": (lambda d: _blob(d) + 11, struct.pack("8b", 1, 0, 0, 0, 0, 0, 0, 1), "escape 0"),
    "escape_zero": (lambda d: _blob(d) + 11, bytes(8), "escape 0"),
    "escape_root": (lambda d: _blob(d) + 11, struct.pack("8b", 2, 2, 0, 0, 0, 0, 0, 0), "escape 0"),
    "escape_odd_sum": (lambda d: _blob(d) + 11, struct.pack("8b", 2, 2, 2, 0, 0, 0, 0, 0), "escape 0"),
    "segment_pad": (lambda d: _blob(d) + 19, b"\1", "zero-padded"),
    "headers_decrease": (lambda d: _hdr(d) + 8, struct.pack("<I", 0), "must not decrease"),
    "headers_start": (_hdr, struct.pack("<I", 1), "tile headers run"),
    "headers_end": (lambda d: _hdr(d) + 12, struct.pack("<I", 4), "tile headers run"),
}


@pytest.mark.parametrize("name", sorted(NEGATIVE))
def test_parser_refuses_each_malformed_field(name):
    data = small_unit()
    wire.parse_mcw1(data)  # the positive control
    offset, raw, message = NEGATIVE[name]
    with pytest.raises(SchemaError, match=message):
        wire.parse_mcw1(patched(data, offset(data) if callable(offset) else offset, raw))


def test_parser_refuses_wrong_lengths_and_writer_refuses_bad_fields():
    data = small_unit()
    for wrong in (data[:-1], data + b"\0", data[:200]):
        with pytest.raises(SchemaError):
            wire.parse_mcw1(wrong)
    two = wire.pack_mcw1(N=3, D=320, kind=0, split_row=1, k_hot=3, k_cold=2, scales=bytes(6),
                         labels_payload=bytes(60 + 2 * 40))
    with pytest.raises(SchemaError, match="cold_label_offset"):
        wire.parse_mcw1(patched(two, 40, struct.pack("<Q", 0)))
    with pytest.raises(SchemaError, match="k is 3 in a 2-band unit"):
        wire.parse_mcw1(patched(two, 20, b"\3"))
    for bad, message in ((dict(k=0), "k is 0"), (dict(k=9), "k is 9"), (dict(kind=2), "kind is 2"),
                         (dict(D=324), "D is 324"), (dict(N=0), "N is 0"),
                         (dict(k=None, split_row=1, k_hot=3, k_cold=3), "two rates"),
                         (dict(k=None, split_row=3, k_hot=3, k_cold=2), "0 < split_row < N"),
                         (dict(k=3, k_hot=4), "k_hot is 4"), (dict(scales=bytes(4)), "scales has 4 bytes"),
                         (dict(carry_payload=bytes(19)), "multiple of 4"),
                         (dict(kind=0), "kind 0 has no carry blob")):
        with pytest.raises(SchemaError, match=message):
            small_unit(**bad)


def test_zero_scale_rows_hold_no_label_and_no_carry():
    """A +0.0 scale times a negative ``n`` is -0.0, so a +0.0 row must decode to n = 0 (WIRE.md A4)."""
    zero = struct.pack("<e", 0.0)
    wire.pack_mcw1(N=1, D=8, kind=0, k=4, scales=zero, labels_payload=bytes(4))  # the positive control
    with pytest.raises(SchemaError, match="row 0 has scale \\+0.0 and a nonzero label"):
        wire.pack_mcw1(N=1, D=8, kind=0, k=4, scales=zero, labels_payload=b"\4\0\0\0")  # n[7] = -2
    ok = wire.pack_mcw1(N=1, D=8, kind=0, k=4, scales=struct.pack("<e", 1.0), labels_payload=b"\4\0\0\0")
    with pytest.raises(SchemaError, match="row 0 has scale \\+0.0 and a nonzero label"):
        wire.parse_mcw1(patched(ok, wire.parse_mcw1_header(ok).scales_offset, zero))
    # 2-band, D = 320: row 0 is hot (60 bytes), rows 1 and 2 are cold (40 bytes each); row 2 has scale +0.0.
    scales = struct.pack("<3e", 1.0, 1.0, 0.0)
    two = dict(N=3, D=320, kind=0, split_row=1, k_hot=3, k_cold=2, scales=scales)
    wire.pack_mcw1(**two, labels_payload=bytes(99) + b"\1" + bytes(40))  # the last byte of row 1
    with pytest.raises(SchemaError, match="row 2 has scale \\+0.0 and a nonzero label"):
        wire.pack_mcw1(**two, labels_payload=bytes(100) + b"\1" + bytes(39))  # the first byte of row 2
    # kind 1: row 0 has zero labels but a carry segment.
    rows = bytes(60) + bytes(range(120))
    with pytest.raises(SchemaError, match="row 0 has scale \\+0.0 and a carry"):
        small_unit(scales=struct.pack("<3e", 0.0, 1.0, 2.0), labels_payload=rows)
    carried = small_unit(labels_payload=rows)
    with pytest.raises(SchemaError, match="row 0 has scale \\+0.0 and a carry"):
        wire.parse_mcw1(patched(carried, wire.parse_mcw1_header(carried).scales_offset, zero))


def test_tensors_and_decoder_refuse_codes_240_to_254(mc, torch):
    data = patched(small_unit(), _blob(small_unit()) + 8, b"\xf0")
    with pytest.raises(SchemaError, match="240..254"):
        mc.mcw1_to_tensors(data)
    with pytest.raises(SchemaError, match="240..254"):
        mc.decode_mcw1(mc.mcw1_to_tensors(data, validate_carries=False))


def test_decoder_refuses_tensors_that_break_the_wire(mc, torch):
    from dataclasses import replace

    t = mc.mcw1_to_tensors(small_unit())
    mc.decode_mcw1(t)  # the positive control
    for scale, message in ((0.0, "scale \\+0.0 and a nonzero point"), (-1.0, "sign bit")):
        scales = t.scales.clone()
        scales[0] = scale
        with pytest.raises(SchemaError, match=message):
            mc.decode_mcw1(replace(t, scales=scales))
    with pytest.raises(SchemaError, match="past the carry blob"):
        mc.decode_mcw1(replace(t, blob=t.blob[:12].clone()))
    hdr = t.hdr.clone()
    hdr[1:] = 6  # a 24-byte segment for 20 bytes of mask, codes and escape
    with pytest.raises(SchemaError, match="needs 20"):
        mc.decode_mcw1(replace(t, hdr=hdr))


def test_wire_module_imports_neither_torch_nor_numpy():
    code = ("import sys, tessera.mcw1_wire\n"
            "loaded = sorted({'torch', 'numpy'} & set(sys.modules))\n"
            "print(loaded)\n"
            "sys.exit(1 if loaded else 0)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------------------------- encoder refusals
def test_encoder_refuses_out_of_range_points_and_bad_inputs(mc, torch):
    ones = torch.ones(1, dtype=torch.float16)
    big = torch.zeros(1, 8, dtype=torch.float64)
    big[0, :2] = 5000.0
    with pytest.raises(GrammarError, match="exceeds 8191"):
        mc.encode_mcw1(big, k=4, scales=ones)
    wide = torch.zeros(1, 8, dtype=torch.float64)
    wide[0, :2] = 70.0  # k = 1: C = (70, 0, ...), so 2C = 140
    with pytest.raises(GrammarError, match=r"outside \[-128, 127\]"):
        mc.encode_mcw1(wide, k=1, scales=ones)
    assert mc.encode_mcw1(wide * 60 / 70, k=1, scales=ones)  # 2C = 120 is a legal escape
    w = torch.randn(2, 16)
    for kwargs, error, message in (
            (dict(k=0, alpha=1.0), SchemaError, "k is 0"), (dict(k=9, alpha=1.0), SchemaError, "k is 9"),
            (dict(k=4, kind=2, alpha=1.0), SchemaError, "kind is 2"),
            (dict(split_row=1, k_hot=4, k_cold=4, alpha=1.0), SchemaError, "two rates"),
            (dict(k=4, split_row=1, k_hot=4, k_cold=5, alpha=1.0), SchemaError, "k is 4 in a 2-band unit"),
            (dict(k=4), GrammarError, "exactly one"), (dict(k=4, alpha=1.0, scales=ones), GrammarError, "exactly one"),
            (dict(k=4, alpha=0.0), GrammarError, "alpha"), (dict(k=4, scales=ones), GrammarError, "shape"),
            (dict(k=4, scales=torch.zeros(2, dtype=torch.float16)), GrammarError, "only for an all-zero row")):
        with pytest.raises(error, match=message):
            mc.encode_mcw1(w, **kwargs)
    for weight, message in ((torch.randn(2, 12), "D is 12"), (torch.randn(16), "2-D"),
                            (torch.full((2, 8), float("nan")), "NaN"), (torch.ones(2, 8, dtype=torch.int32), "2-D")):
        with pytest.raises((GrammarError, SchemaError), match=message):
            mc.encode_mcw1(weight, k=4, alpha=1.0)
    with pytest.raises(GrammarError, match="row id"):
        mc.decode_mcw1_rows(small_unit(), [3])
