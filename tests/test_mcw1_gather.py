"""Tests for MCW1 v1.4 register-only E8-ModCarry gather kernels (CUDA, HIP, CPU)."""
from __future__ import annotations

import math
import pytest
import torch

import tessera.mcw1_gather as mg


def _cuda_supported_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required for GPU MCW1 gather tests")
    ok, reason = mg.mcw1_gather_supported(torch.device("cuda:0"))
    if not ok:
        pytest.skip(f"MCW1 GPU kernel unsupported on this device: {reason}")
    return torch.device("cuda:0")


def _scalar_wire_decode_block(label: int, k: int) -> list[int]:
    """Independent scalar implementation of WIRE.md §4 (normative two-candidate form)."""
    m = k >> 1
    mask = (1 << m) - 1
    u = [(label >> (m * i)) & mask for i in range(8)]
    if k & 1:
        h = label >> (8 * m)
        u[0] += (h & 1) << m
        u[1] += ((h >> 1) & 1) << m
        u[3] += ((h >> 2) & 1) << m
        u[6] += ((h >> 3) & 1) << m
    R = [0] * 8
    R[0] = u[0]
    for i in range(1, 7):
        R[i] = u[0] + 2 * u[i]
    R[7] = u[0] - 2 * sum(u[1:7]) + 4 * u[7]
    if not (k & 1):
        S = R
        B = m + 1
    else:
        S = [0] * 8
        for j in range(0, 8, 2):
            S[j] = R[j] + R[j + 1]
            S[j + 1] = R[j] - R[j + 1]
        B = m + 2
    half = 1 << (B - 1)
    full = 1 << B
    cands = []
    dists = []
    for c in (0, 1):
        f = [(s >> B) if c else ((s + half) >> B) for s in S]
        e = [S[i] - (f[i] << B) - (half if c else 0) for i in range(8)]
        if sum(f) & 1:
            j = max(range(8), key=lambda idx: abs(e[idx]))
            e[j] += -full if e[j] >= 0 else full
        cands.append(e)
        dists.append(sum(v * v for v in e))
    use1 = dists[1] < dists[0] or (dists[1] == dists[0] and cands[1][0] > cands[0][0])
    n_prime = cands[1] if use1 else cands[0]
    if not (k & 1):
        return n_prime
    n = [0] * 8
    for j in range(0, 8, 2):
        n[j] = (n_prime[j] + n_prime[j + 1]) >> 1
        n[j + 1] = (n_prime[j] - n_prime[j + 1]) >> 1
    return n


def _scalar_add_carry(n: list[int], c2: list[int], k: int) -> list[int]:
    s = 1 << (k >> 1)
    out = list(n)
    if not (k & 1):
        for i in range(8):
            out[i] += c2[i] * s
    else:
        for j in range(0, 8, 2):
            out[j] += (c2[j] + c2[j + 1]) * s
            out[j + 1] += (c2[j] - c2[j + 1]) * s
    return out


def _pack_row_labels(block_labels: list[int], cols: int, k: int) -> bytes:
    stride = mg.mcw1_row_stride(cols, k)
    buf = bytearray(stride)
    bits = 4 * k
    for blk, lab in enumerate(block_labels):
        bit = blk * bits
        for b in range(bits):
            if (lab >> b) & 1:
                pos = bit + b
                buf[pos >> 3] |= 1 << (pos & 7)
    return bytes(buf)


def _pack_tile_carry(nbt: int, carries: dict[int, tuple[int, list[int] | None]]) -> bytes:
    if not carries:
        return b""
    words = (nbt + 31) // 32
    mask = [0] * words
    codes = bytearray()
    escapes = bytearray()
    for b in sorted(carries):
        mask[b >> 5] |= 1 << (b & 31)
        code, esc = carries[b]
        codes.append(code)
        if code == 255:
            assert esc is not None and len(esc) == 8
            for v in esc:
                escapes.append(v & 0xFF)
    seg = bytearray()
    for w in mask:
        seg.extend(w.to_bytes(4, "little"))
    seg.extend(codes)
    seg.extend(escapes)
    while len(seg) % 4:
        seg.append(0)
    return bytes(seg)


def _build_fixture(
    rows: int,
    cols: int,
    k_hot: int,
    *,
    kind: int = 1,
    split_row: int = 0,
    k_cold: int | None = None,
    pad_cold_256: bool = False,
    seed: int = 3172,
    force_all_roots: bool = False,
):
    """Build deterministic MCW1 v1.4 planes + exact scalar-decoded BF16 reference [rows, cols]."""
    gen = torch.Generator().manual_seed(seed)
    k_cold_eff = k_hot if (split_row == 0 or k_cold is None) else k_cold
    nb = cols // 8
    ntile = mg.mcw1_ntiles(cols)
    roots = mg.mcw1_root_table().tolist()

    # Finite FP16 scales with a clear sign bit (WIRE.md A4): +0.0, the smallest normal and a subnormal
    raw_scales = (torch.randn(rows, generator=gen) * 0.05).abs().to(torch.float16)
    if rows >= 4:
        raw_scales[1] = 0.0
        raw_scales[2] = 2.0 ** -14
        raw_scales[3] = 2.0 ** -18  # subnormal fp16

    stride_hot = mg.mcw1_row_stride(cols, k_hot)
    stride_cold = mg.mcw1_row_stride(cols, k_cold_eff)
    hot_buf = bytearray()
    cold_buf = bytearray()
    hdr_words = [0] * (rows * ntile + 1)
    blob_buf = bytearray()
    ref_bf16 = torch.empty((rows, cols), dtype=torch.bfloat16)

    root_cursor = 0
    for r in range(rows):
        is_hot = split_row > 0 and r < split_row
        rk = k_hot if is_hot else k_cold_eff
        lmask = (1 << (4 * rk)) - 1
        labs = [int(torch.randint(0, 1 << 30, (1,), generator=gen).item()) |
                (int(torch.randint(0, 1 << 20, (1,), generator=gen).item()) << 30)
                for _ in range(nb)]
        labs = [x & lmask for x in labs]
        if r == 0 and nb >= 2:
            labs[0] = 0
            labs[1] = lmask
        zero_row = not raw_scales[r]  # a +0.0 row has label 0 and no carry (WIRE.md A4)
        if zero_row:
            labs = [0] * nb
        packed_row = _pack_row_labels(labs, cols, rk)
        if is_hot:
            hot_buf.extend(packed_row)
        else:
            cold_buf.extend(packed_row)

        scale_f32 = float(raw_scales[r].to(torch.float32).item())
        row_vals = []
        for t in range(ntile):
            hdr_words[r * ntile + t] = len(blob_buf) >> 2
            nbt = min(mg.MCW1_TILE_BLOCKS, nb - t * mg.MCW1_TILE_BLOCKS)
            carries: dict[int, tuple[int, list[int] | None]] = {}
            if kind == 1:
                # Leave some tiles carry-free to test zero-carry fast path
                empty_tile = zero_row or ((not force_all_roots) and ((r + t) % 4 == 3))
                if not empty_tile:
                    for b in range(nbt):
                        if force_all_roots and root_cursor < 240:
                            carries[b] = (root_cursor, None)
                            root_cursor += 1
                        else:
                            h = int(torch.randint(0, 100, (1,), generator=gen).item())
                            if h < 34:
                                if h < 4:
                                    # Escape 2C for an E8 point C that is neither zero nor a root (WIRE.md A1)
                                    ev = [2 * int(torch.randint(-6, 7, (1,), generator=gen).item()) for _ in range(8)]
                                    ev[7] -= 2 * (sum(ev) % 4 != 0)  # the coordinates of C sum to an even number
                                    if sum(v * v for v in ev) <= 8:  # 2C is zero or a root
                                        ev = [4, 0, 0, 0, 0, 0, 0, 0]
                                    if (r + b) % 5 == 0:
                                        # Extreme int8 escape boundary (|n| <= 2080 << 8191 for k <= 8)
                                        ev = [-128, 126, -126, 124, -100, 100, -4, 8]
                                    carries[b] = (255, ev)
                                else:
                                    carries[b] = (int(torch.randint(0, 240, (1,), generator=gen).item()), None)
                seg = _pack_tile_carry(nbt, carries)
                assert len(seg) % 4 == 0
                blob_buf.extend(seg)
            for b in range(nbt):
                blk = t * mg.MCW1_TILE_BLOCKS + b
                n = _scalar_wire_decode_block(labs[blk], rk)
                if b in carries:
                    code, esc = carries[b]
                    c2 = roots[code] if code < 240 else esc
                    assert c2 is not None
                    n = _scalar_add_carry(n, c2, rk)
                for v in n:
                    f = torch.tensor((scale_f32 * float(v)) * 0.5, dtype=torch.float32)
                    row_vals.append(f.to(torch.bfloat16))
        ref_bf16[r] = torch.stack(row_vals)
    hdr_words[rows * ntile] = len(blob_buf) >> 2

    if split_row > 0:
        if pad_cold_256:
            cold_offset = ((len(hot_buf) + 255) // 256) * 256
            labels_bytes = bytes(hot_buf) + bytes(cold_offset - len(hot_buf)) + bytes(cold_buf) + bytes(mg.MCW1_GUARD_BYTES)
        else:
            cold_offset = len(hot_buf)
            labels_bytes = bytes(hot_buf) + bytes(cold_buf) + bytes(mg.MCW1_GUARD_BYTES)
    else:
        cold_offset = None
        labels_bytes = bytes(cold_buf) + bytes(mg.MCW1_GUARD_BYTES)

    labels = torch.frombuffer(bytearray(labels_bytes), dtype=torch.uint8)
    if kind == 1:
        hdr = torch.tensor(hdr_words, dtype=torch.int64).to(torch.int32)
        blob = torch.frombuffer(bytearray(blob_buf) + bytearray(mg.MCW1_GUARD_BYTES), dtype=torch.uint8)
    else:
        hdr = None
        blob = None

    return {
        "scales": raw_scales,
        "labels": labels,
        "hdr": hdr,
        "blob": blob,
        "cols": cols,
        "k": k_hot,
        "k_cold": k_cold if split_row > 0 else None,
        "split_row": split_row,
        "cold_label_offset": cold_offset,
        "kind": kind,
        "ref_bf16": ref_bf16,
        "stride_hot": stride_hot,
        "stride_cold": stride_cold,
    }


def test_mcw1_geometry_and_platform_contract():
    # WIRE.md amendment A6: row stride is 4 * ceil(D * k / 64)
    assert mg.mcw1_row_stride(2048, 7) == 896
    assert mg.mcw1_row_stride(2048, 5) == 640
    assert mg.mcw1_row_stride(2048, 8) == 1024
    assert mg.mcw1_row_stride(128, 5) == 40
    assert mg.mcw1_row_stride(128, 7) == 56
    assert mg.mcw1_row_stride(8, 1) == 4
    assert mg.mcw1_row_stride(2056, 8) == 4 * math.ceil(2056 * 8 / 64)
    assert mg.MCW1_K_MIN == 1 and mg.MCW1_K_MAX == 8
    assert mg.mcw1_ntiles(8) == 1
    assert mg.mcw1_ntiles(2048) == 1
    assert mg.mcw1_ntiles(2056) == 2
    assert mg.mcw1_ntiles(4096) == 2

    for bad_cols in (0, -8, 4, 12):
        with pytest.raises(mg.GrammarError):
            mg.mcw1_row_stride(bad_cols, 7)
    for bad_k in (0, -1, 9, 12, 16, True):
        with pytest.raises(mg.GrammarError):
            mg.mcw1_row_stride(2048, bad_k)
        with pytest.raises(mg.GrammarError):
            mg.mcw1_decode_labels_cpu(torch.tensor([0], dtype=torch.int64), bad_k)

    for ok_tok in ("sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "sm_121", "gfx1151", "gfx1201"):
        ok, reason = mg.mcw1_platform_supported(ok_tok)
        assert ok and reason is None, (ok_tok, reason)
        flags = mg.mcw1_build_flags(ok_tok)
        if ok_tok.startswith("sm_"):
            assert "--fmad=false" in flags
        else:
            assert "-ffp-contract=off" in flags and "-fno-fast-math" in flags

    for bad_tok in ("sm_75", "sm_70", "gfx1100", "gfx942", "M5"):
        ok, reason = mg.mcw1_platform_supported(bad_tok)
        assert not ok and reason is not None

    assert mg.mcw1_gather_supported(torch.device("cpu")) == (True, None)
    assert mg.mcw1_gather_decoder_name(torch.device("cpu")) == "mcw1_cpu"


def test_mcw1_normative_vs_kernel_exhaustive_k1_to_k4_and_sampled_k5_to_k8():
    for k in (1, 2, 3, 4):
        labels = torch.arange(1 << (4 * k), dtype=torch.int64)
        n_kern = mg.mcw1_decode_labels_cpu(labels, k, normative=False)
        n_norm = mg.mcw1_decode_labels_cpu(labels, k, normative=True)
        assert torch.equal(n_kern, n_norm), f"k={k}: kernel vs normative mismatch"
        # E8 doubled coordinates: all entries share parity and sum % 4 == 0
        par = n_kern & 1
        assert torch.equal(par, par[:, :1].expand_as(par)), f"k={k}: non-E8 parity"
        assert bool(((n_kern.sum(dim=1) & 3) == 0).all()), f"k={k}: sum % 4 != 0"
        if k <= 2:
            for idx in range(len(labels)):
                assert n_kern[idx].tolist() == _scalar_wire_decode_block(idx, k)

    gen = torch.Generator().manual_seed(317201)
    for k in range(5, 9):
        lmask = (1 << (4 * k)) - 1
        hi = torch.randint(0, 1 << 16, (2048,), generator=gen, dtype=torch.int64)
        lo = torch.randint(0, 1 << 16, (2048,), generator=gen, dtype=torch.int64)
        samples = ((hi << 16) | lo) & lmask
        edges = torch.tensor([0, 1, lmask, lmask ^ 1, 1 << (4 * k - 1)], dtype=torch.int64)
        labels = torch.cat([edges, samples])
        n_kern = mg.mcw1_decode_labels_cpu(labels, k, normative=False)
        n_norm = mg.mcw1_decode_labels_cpu(labels, k, normative=True)
        assert torch.equal(n_kern, n_norm), f"k={k}: sampled kernel vs normative mismatch"
        for idx in range(len(edges)):
            assert n_kern[idx].tolist() == _scalar_wire_decode_block(int(edges[idx].item()), k)


def test_mcw1_root_table_matches_e8_specification():
    roots = mg.mcw1_root_table()
    assert roots.shape == (240, 8) and roots.dtype == torch.int32
    assert len({tuple(row) for row in roots.tolist()}) == 240
    assert bool(((roots.to(torch.int64) ** 2).sum(dim=1) == 8).all())
    # First 112: type-1 (±2, ±2, 0^6) in lexicographic (i, j) order
    idx = 0
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                want = [0] * 8
                want[i] = -2 if (s & 1) else 2
                want[j] = -2 if (s & 2) else 2
                assert roots[idx].tolist() == want
                idx += 1
    # Next 128: type-2 (±1)^8 with even number of -1 entries
    for s in range(128):
        row = [-1 if ((s >> t) & 1) else 1 for t in range(7)]
        row.append(-1 if (bin(s).count("1") & 1) else 1)
        assert roots[112 + s].tolist() == row


@pytest.mark.parametrize("k", list(range(1, 9)))
def test_mcw1_gather_cpu_all_k_kind0_and_kind1(k):
    for kind in (0, 1):
        cols = 64 if k not in (7, 8) else 128
        fx = _build_fixture(rows=6, cols=cols, k_hot=k, kind=kind, seed=31720 + k * 10 + kind)
        mg.validate_mcw1_planes(
            fx["scales"], fx["labels"], cols=cols, k=k, kind=kind, hdr=fx["hdr"], blob=fx["blob"],
        )
        ids = torch.tensor([5, 0, 3, 2, 1, 4, 0], dtype=torch.int64)
        got = mg.mcw1_gather(ids, fx["scales"], fx["labels"], cols=cols, k=k, kind=kind,
                             hdr=fx["hdr"], blob=fx["blob"])
        want = fx["ref_bf16"][ids]
        assert got.dtype == torch.bfloat16 and got.shape == (len(ids), cols)
        assert torch.equal(got.view(torch.uint16), want.view(torch.uint16)), f"k={k} kind={kind} bit mismatch"


def test_mcw1_gather_cpu_all_240_roots_escapes_and_multitile_tail():
    # D=2056 -> ntile=2 (tile 0 = 256 blocks, tile 1 = 1 block), covers all 240 roots + escapes
    fx = _build_fixture(rows=5, cols=2056, k_hot=7, kind=1, seed=317299, force_all_roots=True)
    mg.validate_mcw1_planes(
        fx["scales"], fx["labels"], cols=2056, k=7, kind=1, hdr=fx["hdr"], blob=fx["blob"],
    )
    ids = torch.tensor([[0, 1, 2], [4, 3, 0]], dtype=torch.int32)
    got = mg.mcw1_gather(ids, fx["scales"], fx["labels"], cols=2056, k=7, kind=1,
                         hdr=fx["hdr"], blob=fx["blob"])
    want = fx["ref_bf16"][ids.long()]
    assert got.shape == (2, 3, 2056)
    assert torch.equal(got.view(torch.uint16), want.view(torch.uint16))


@pytest.mark.parametrize("pad_cold_256", [False, True])
def test_mcw1_gather_cpu_two_band_mixed_k_and_o1_vocab_parallel_slice(pad_cold_256):
    # Exercises k_hot=8 (full 32-bit uint32 label) + k_cold=5 in one table
    fx = _build_fixture(
        rows=12, cols=256, k_hot=8, k_cold=5, split_row=5, kind=1,
        pad_cold_256=pad_cold_256, seed=317255 + int(pad_cold_256),
    )
    mg.validate_mcw1_planes(
        fx["scales"], fx["labels"], cols=256, k=8, kind=1, hdr=fx["hdr"], blob=fx["blob"],
        split_row=5, k_cold=5, cold_label_offset=fx["cold_label_offset"],
    )
    ids = torch.tensor([0, 4, 5, 11, 2, 7, 5, 0], dtype=torch.int64)
    got = mg.mcw1_gather(
        ids, fx["scales"], fx["labels"], cols=256, k=8, kind=1,
        hdr=fx["hdr"], blob=fx["blob"], split_row=5, k_cold=5,
        cold_label_offset=fx["cold_label_offset"],
    )
    assert torch.equal(got.view(torch.uint16), fx["ref_bf16"][ids].view(torch.uint16))

    # O(1) vocab-parallel row slicing across 3 TP ranks (rank 1 straddles split_row=5!)
    if not pad_cold_256:
        ntile = mg.mcw1_ntiles(256)
        s_hot, s_cold = fx["stride_hot"], fx["stride_cold"]
        hdr_u64 = fx["hdr"].to(torch.int64) & 0xFFFFFFFF
        for start, stop in ((0, 4), (4, 8), (8, 12)):
            n_loc = stop - start
            sc_loc = fx["scales"][start:stop].contiguous()
            base_word = int(hdr_u64[start * ntile].item())
            end_word = int(hdr_u64[stop * ntile].item())
            hdr_loc = (hdr_u64[start * ntile : stop * ntile + 1] - base_word).to(torch.int32).contiguous()
            blob_loc = torch.cat([
                fx["blob"][base_word << 2 : end_word << 2],
                torch.zeros(mg.MCW1_GUARD_BYTES, dtype=torch.uint8),
            ]).contiguous()
            if stop <= 5:
                lab_start, lab_end = start * s_hot, stop * s_hot
                sp_loc, kh_loc, kc_loc = 0, 8, None
            elif start >= 5:
                lab_start = 5 * s_hot + (start - 5) * s_cold
                lab_end = 5 * s_hot + (stop - 5) * s_cold
                sp_loc, kh_loc, kc_loc = 0, 5, None
            else:
                lab_start = start * s_hot
                lab_end = 5 * s_hot + (stop - 5) * s_cold
                sp_loc, kh_loc, kc_loc = 5 - start, 8, 5
            lab_loc = torch.cat([
                fx["labels"][lab_start:lab_end],
                torch.zeros(mg.MCW1_GUARD_BYTES, dtype=torch.uint8),
            ]).contiguous()
            loc_ids = torch.arange(n_loc, dtype=torch.int32)
            got_loc = mg.mcw1_gather(
                loc_ids, sc_loc, lab_loc, cols=256, k=kh_loc, kind=1,
                hdr=hdr_loc, blob=blob_loc, split_row=sp_loc, k_cold=kc_loc,
            )
            want_loc = fx["ref_bf16"][start:stop]
            assert torch.equal(got_loc.view(torch.uint16), want_loc.view(torch.uint16))
            # Continuous endpoint behavior: split_row=0 with explicit k=8, k_cold=5 decodes all cold rows;
            # split_row=n_loc with explicit k=8, k_cold=5 decodes all hot rows.
            if start >= 5:
                got_ep = mg.mcw1_gather(
                    loc_ids, sc_loc, lab_loc, cols=256, k=8, kind=1,
                    hdr=hdr_loc, blob=blob_loc, split_row=0, k_cold=5,
                )
                assert torch.equal(got_ep.view(torch.uint16), want_loc.view(torch.uint16))
            elif stop <= 5:
                got_ep = mg.mcw1_gather(
                    loc_ids, sc_loc, lab_loc, cols=256, k=8, kind=1,
                    hdr=hdr_loc, blob=blob_loc, split_row=n_loc, k_cold=5,
                )
                assert torch.equal(got_ep.view(torch.uint16), want_loc.view(torch.uint16))


def test_mcw1_gather_cpu_word_offsets_uint32_oob_empty_and_out_buffer():
    fx = _build_fixture(rows=4, cols=64, k_hot=7, kind=1, seed=317277)
    # Accept both torch.int32 and torch.uint32 for hdr
    hdr_u32 = fx["hdr"].view(torch.uint32)
    ids = torch.tensor([-1, 0, 4, 2, 99], dtype=torch.int64)
    out = torch.full((5, 64), 7.0, dtype=torch.bfloat16)
    got = mg.mcw1_gather(ids, fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                         hdr=hdr_u32, blob=fx["blob"], out=out)
    assert got is out
    assert torch.equal(got[0].view(torch.uint16), torch.zeros(64, dtype=torch.uint16))
    assert torch.equal(got[2].view(torch.uint16), torch.zeros(64, dtype=torch.uint16))
    assert torch.equal(got[4].view(torch.uint16), torch.zeros(64, dtype=torch.uint16))
    assert torch.equal(got[1].view(torch.uint16), fx["ref_bf16"][0].view(torch.uint16))
    assert torch.equal(got[3].view(torch.uint16), fx["ref_bf16"][2].view(torch.uint16))

    # Empty batch
    empty = mg.mcw1_gather(torch.empty((2, 0), dtype=torch.int32), fx["scales"], fx["labels"],
                           cols=64, k=7, kind=1, hdr=fx["hdr"], blob=fx["blob"])
    assert empty.shape == (2, 0, 64) and empty.dtype == torch.bfloat16

    # Direct custom-op call matches wrapper bitwise
    op_out = torch.ops.tessera.mcw1_gather(
        torch.tensor([3, 1], dtype=torch.int64), fx["scales"], fx["labels"],
        fx["hdr"], fx["blob"], 64, 7, 7, 0, 0, 1,
    )
    assert torch.equal(op_out.view(torch.uint16), fx["ref_bf16"][[3, 1]].view(torch.uint16))

    # Unsigned u32 word-offset arithmetic above 2 GiB (bit 31 set in int32 -> 8 GiB byte offset)
    hi_word = torch.tensor([0x8000_0001], dtype=torch.int64).to(torch.int32)
    byte_off = mg._word_offsets_to_bytes_u64(hi_word)
    assert int(byte_off[0].item()) == (0x8000_0001 << 2) == 8_589_934_596


def test_mcw1_validate_planes_and_fail_closed_refusals(monkeypatch):
    fx = _build_fixture(rows=4, cols=64, k_hot=7, kind=1, seed=317288)
    # Non-finite scale refused
    bad_scales = fx["scales"].clone()
    bad_scales[1] = float("nan")
    with pytest.raises(mg.GrammarError, match="finite"):
        mg.validate_mcw1_planes(bad_scales, fx["labels"], cols=64, k=7, kind=1,
                                hdr=fx["hdr"], blob=fx["blob"])

    # Non-zero hdr[0] refused
    bad_hdr = fx["hdr"].clone()
    bad_hdr[0] = 1
    with pytest.raises(mg.GrammarError, match="hdr\\[0\\]"):
        mg.validate_mcw1_planes(fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                                hdr=bad_hdr, blob=fx["blob"])

    # Non-monotonic hdr refused
    bad_hdr2 = fx["hdr"].clone()
    bad_hdr2[-1] = 0
    if int(bad_hdr2[-2].item()) > 0:
        with pytest.raises(mg.GrammarError, match="must not decrease"):
            mg.validate_mcw1_planes(fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                                    hdr=bad_hdr2, blob=fx["blob"])

    # Illegal carry code 240..254 refused
    bad_blob = fx["blob"].clone()
    seg0_start = int(fx["hdr"][0].item()) << 2
    seg0_end = int(fx["hdr"][1].item()) << 2
    if seg0_end > seg0_start:
        bad_blob[seg0_start + 4] = 242  # 64 cols -> 8 blocks -> 1 mask word (4 bytes) -> first code byte
        with pytest.raises(mg.GrammarError, match="240..254"):
            mg.validate_mcw1_planes(fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                                    hdr=fx["hdr"], blob=bad_blob)

    # Missing guard bytes on labels refused
    with pytest.raises(mg.GrammarError, match="labels"):
        mg.mcw1_gather(torch.tensor([0]), fx["scales"], fx["labels"][:-1], cols=64, k=7, kind=1,
                       hdr=fx["hdr"], blob=fx["blob"])

    # Wrong out dtype refused
    with pytest.raises(mg.GrammarError, match="bfloat16"):
        mg.mcw1_gather(torch.tensor([0]), fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                       hdr=fx["hdr"], blob=fx["blob"], out=torch.empty((1, 64), dtype=torch.float16))

    # Misaligned cold_label_offset refused
    with pytest.raises(mg.GrammarError, match="multiple of 4"):
        mg.mcw1_gather(torch.tensor([0]), fx["scales"], fx["labels"], cols=64, k=7, kind=1,
                       hdr=fx["hdr"], blob=fx["blob"], split_row=2, k_cold=5, cold_label_offset=3)

    # k > 8 refused fail-closed per WIRE.md v1.4 (MCW1_K_MAX = 8)
    with pytest.raises(mg.GrammarError, match="\\[1, 8\\]"):
        mg.mcw1_gather(torch.tensor([0]), fx["scales"], fx["labels"], cols=64, k=9, kind=1,
                       hdr=fx["hdr"], blob=fx["blob"])

    # kind=0 accepts empty 0-element hdr/blob without error
    fx0 = _build_fixture(rows=4, cols=64, k_hot=6, kind=0, seed=317289)
    got0 = mg.mcw1_gather(
        torch.tensor([0, 3]), fx0["scales"], fx0["labels"], cols=64, k=6, kind=0,
        hdr=torch.empty(0, dtype=torch.int32), blob=torch.empty(0, dtype=torch.uint8),
    )
    assert torch.equal(got0.view(torch.uint16), fx0["ref_bf16"][[0, 3]].view(torch.uint16))

    # TESSERA_LOAD_BUILT refuses JIT build fail-closed
    from tessera.serving import ext
    monkeypatch.setenv(ext.LOAD_BUILT_ENV, "/nonexistent/retained")
    with pytest.raises(RuntimeError):
        mg.mcw1_gather_extension(torch.device("cpu"))


def _one_row(scale: float, *, label: int = 0, escape=None):
    """One row, D = 64, k = 7, kind 1: FP16 ``scale``, label byte 0 ``label`` and, with ``escape``, one escape
    carry on block 0."""
    labels = torch.zeros(mg.mcw1_row_stride(64, 7) + mg.MCW1_GUARD_BYTES, dtype=torch.uint8)
    labels[0] = label
    seg = _pack_tile_carry(8, {} if escape is None else {0: (255, list(escape))})
    return dict(scales=torch.tensor([scale], dtype=torch.float16), labels=labels, cols=64, k=7, kind=1,
                hdr=torch.tensor([0, len(seg) // 4], dtype=torch.int32),
                blob=torch.frombuffer(bytearray(seg) + bytearray(mg.MCW1_GUARD_BYTES), dtype=torch.uint8))


@pytest.mark.parametrize("scale", [0.0, 1.0, 2.0 ** -14, 2.0 ** -18, 65504.0])
def test_mcw1_validate_planes_accepts_finite_scales_with_a_clear_sign_bit(scale):
    mg.validate_mcw1_planes(**_one_row(scale))


@pytest.mark.parametrize("scale", [-0.0, -1.0, -(2.0 ** -18), float("nan"), float("inf"), float("-inf")])
def test_mcw1_validate_planes_refuses_signed_and_nonfinite_scales(scale):
    # WIRE.md A4: a zero coordinate decodes to +0.0, so the scale sign bit is clear (-0.0 is bits 0x8000)
    mg.validate_mcw1_planes(**_one_row(1.0))  # the positive control
    with pytest.raises(mg.GrammarError, match="clear sign bit"):
        mg.validate_mcw1_planes(**_one_row(scale))


def test_mcw1_validate_planes_refuses_a_zero_scale_row_with_a_label_or_a_carry():
    # +0.0 times a negative n is -0.0, so a +0.0 row holds label 0 and no carry (WIRE.md A4)
    mg.validate_mcw1_planes(**_one_row(0.0))  # the positive control
    for unit in (_one_row(0.0, label=1), _one_row(0.0, escape=(4, 0, 0, 0, 0, 0, 0, 0))):
        with pytest.raises(mg.GrammarError, match="row 0 has scale \\+0.0"):
            mg.validate_mcw1_planes(**unit)
    # 2-band with a padded cold band: the zero-scale check reads exactly the cold row's own label bytes
    fx = _build_fixture(rows=12, cols=256, k_hot=8, k_cold=5, split_row=5, kind=0, pad_cold_256=True, seed=317256)
    args = dict(cols=256, k=8, kind=0, split_row=5, k_cold=5, cold_label_offset=fx["cold_label_offset"])
    scales, labels = fx["scales"].clone(), fx["labels"].clone()
    start, stride = fx["cold_label_offset"] + 2 * fx["stride_cold"], fx["stride_cold"]
    scales[7] = 0.0
    labels[start:start + stride] = 0
    mg.validate_mcw1_planes(scales, labels, **args)
    labels[start + stride - 1] = 1  # the last label byte of row 7
    with pytest.raises(mg.GrammarError, match="row 7 has scale \\+0.0"):
        mg.validate_mcw1_planes(scales, labels, **args)


@pytest.mark.parametrize("escape", [(4, 0, 0, 0, 0, 0, 0, 0), (-128, 126, -126, 124, -100, 100, -4, 8),
                                    (3, 1, 1, 1, 1, 1, 1, -1)])
def test_mcw1_validate_planes_accepts_canonical_escapes(escape):
    mg.validate_mcw1_planes(**_one_row(1.0, escape=escape))


@pytest.mark.parametrize("escape", [(0,) * 8, (2, 2, 0, 0, 0, 0, 0, 0), (1,) * 8, (1, 2, 0, 0, 0, 0, 0, 0),
                                    (2, 0, 0, 0, 0, 0, 0, 0), (-1, 1, 1, 1, 1, 1, 1, 1)])
def test_mcw1_validate_planes_refuses_non_canonical_escapes(escape):
    # Zero, a type-1 root, a type-2 root, mixed parity, and an even and an odd sum that 4 does not divide
    mg.validate_mcw1_planes(**_one_row(1.0, escape=(4, 0, 0, 0, 0, 0, 0, 0)))  # the positive control
    with pytest.raises(mg.GrammarError, match="2C for an E8 point"):
        mg.validate_mcw1_planes(**_one_row(1.0, escape=escape))


def test_mcw1_r1_safety_validation_overlap_neg_and_out_op():
    # P0 #1: validate_mcw1_planes must validate carry segments by default (no opt-in flag needed)
    fx_wide = _build_fixture(rows=1, cols=2048, k_hot=7, kind=1, seed=317291)
    trunc_hdr = torch.tensor([0, 1], dtype=torch.int32)
    trunc_blob = torch.zeros(20, dtype=torch.uint8)
    with pytest.raises(mg.GrammarError, match="carry mask is short"):
        mg.validate_mcw1_planes(
            fx_wide["scales"], fx_wide["labels"], cols=2048, k=7, kind=1,
            hdr=trunc_hdr, blob=trunc_blob,
        )
    # Illegal carry code 242 refused by default without extra flags
    fx = _build_fixture(rows=4, cols=64, k_hot=7, kind=1, seed=317292)
    seg0_start = int(fx["hdr"][0].item()) << 2
    seg0_end = int(fx["hdr"][1].item()) << 2
    assert seg0_end > seg0_start
    bad_blob = fx["blob"].clone()
    bad_blob[seg0_start + 4] = 242
    with pytest.raises(mg.GrammarError, match="240..254"):
        mg.validate_mcw1_planes(
            fx["scales"], fx["labels"], cols=64, k=7, kind=1,
            hdr=fx["hdr"], blob=bad_blob,
        )
    # CPU gather also refuses truncated carry blob instead of silently misreading
    with pytest.raises(mg.GrammarError, match="carry"):
        mg.mcw1_gather(
            torch.tensor([0], dtype=torch.int64), fx_wide["scales"], fx_wide["labels"],
            cols=2048, k=7, kind=1, hdr=trunc_hdr, blob=trunc_blob,
        )

    # P0 #2: out overlapping live input storage refused (e.g. BF16 view into labels)
    ids1 = torch.tensor([0], dtype=torch.int64)
    alias_out = fx["labels"][: 64 * 2].view(torch.bfloat16).view(1, 64)
    with pytest.raises(mg.GrammarError, match="overlap"):
        mg.mcw1_gather(
            ids1, fx["scales"], fx["labels"], cols=64, k=7, kind=1,
            hdr=fx["hdr"], blob=fx["blob"], out=alias_out,
        )
    # Lazy-negated views (torch._neg_view sets is_neg() without copying) on scales, hdr, and out refused
    neg_scales = torch._neg_view(fx["scales"])
    neg_hdr = torch._neg_view(fx["hdr"])
    neg_out = torch._neg_view(torch.empty((1, 64), dtype=torch.bfloat16))
    assert neg_scales.is_neg() and neg_hdr.is_neg() and neg_out.is_neg()
    with pytest.raises(mg.GrammarError, match="negative"):
        mg.mcw1_gather(
            ids1, neg_scales, fx["labels"], cols=64, k=7, kind=1,
            hdr=fx["hdr"], blob=fx["blob"],
        )
    with pytest.raises(mg.GrammarError, match="negative"):
        mg.mcw1_gather(
            ids1, fx["scales"], fx["labels"], cols=64, k=7, kind=1,
            hdr=neg_hdr, blob=fx["blob"],
        )
    with pytest.raises(mg.GrammarError, match="negative"):
        mg.mcw1_gather(
            ids1, fx["scales"], fx["labels"], cols=64, k=7, kind=1,
            hdr=fx["hdr"], blob=fx["blob"], out=neg_out,
        )

    # P1 #5: registered mutating custom op tessera::mcw1_gather_out + FakeTensorMode + full shape
    out_buf = torch.empty((2, 64), dtype=torch.bfloat16)
    torch.ops.tessera.mcw1_gather_out(
        torch.tensor([3, 1], dtype=torch.int64), fx["scales"], fx["labels"],
        fx["hdr"], fx["blob"], 64, 7, 7, 0, 0, 1, out_buf,
    )
    assert torch.equal(out_buf.view(torch.uint16), fx["ref_bf16"][[3, 1]].view(torch.uint16))

    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        f_ids = torch.empty((2, 3), dtype=torch.int64)
        f_sc = torch.empty((4,), dtype=torch.float16)
        f_lab = torch.empty((256,), dtype=torch.uint8)
        f_hdr = torch.empty((5,), dtype=torch.int32)
        f_blob = torch.empty((32,), dtype=torch.uint8)
        f_y = torch.ops.tessera.mcw1_gather(f_ids, f_sc, f_lab, f_hdr, f_blob, 64, 7, 7, 0, 0, 1)
        assert f_y.shape == (2, 3, 64) and f_y.dtype == torch.bfloat16
        f_out = torch.empty((2, 3, 64), dtype=torch.bfloat16)
        res = torch.ops.tessera.mcw1_gather_out(f_ids, f_sc, f_lab, f_hdr, f_blob, 64, 7, 7, 0, 0, 1, f_out)
        assert res is None

    # P2 exact worst-case bound: k=8, label=0x80000000, escape=(-128, 0^7) -> n[0] == -2080
    from tessera.mcw1_block import mcw1_add_carry

    n_k8 = mg.mcw1_decode_labels_cpu(torch.tensor([0x8000_0000], dtype=torch.int64), 8, normative=False)
    c2_ext = torch.tensor([[-128, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    n_tot = mcw1_add_carry(n_k8, c2_ext, 8)
    assert int(n_tot[0, 0].item()) == -2080


def test_mcw1_import_under_meta_device_keeps_root_table_on_cpu():
    """Fresh import inside ``torch.device('meta')`` leaves ``MCW1_ROOTS2`` on CPU for subsequent gathers."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    gather_path = Path(mg.__file__).resolve()
    src_dir = str(gather_path.parents[1])
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "import torch\n"
        "with torch.device('meta'):\n"
        "    import tessera.mcw1_gather as mg\n"
        "    import tessera.mcw1_block as mb\n"
        "assert Path(mg.__file__).resolve() == Path(sys.argv[1]), mg.__file__\n"
        "scales = torch.tensor([1.0], dtype=torch.float16)\n"
        "labels = torch.zeros(mg.mcw1_row_stride(8, 2) + mg.MCW1_GUARD_BYTES, dtype=torch.uint8)\n"
        "hdr = torch.tensor([0, 2], dtype=torch.int32)\n"
        "blob = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0] + [0] * mg.MCW1_GUARD_BYTES, dtype=torch.uint8)\n"
        "got = mg.mcw1_gather(\n"
        "    torch.tensor([0], dtype=torch.int64), scales, labels, cols=8, k=2, kind=1, hdr=hdr, blob=blob,\n"
        ")\n"
        "want = torch.tensor([[2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)\n"
        "assert torch.equal(got.view(torch.uint16), want.view(torch.uint16)), got\n"
        "assert mg.mcw1_root_table() is mb.MCW1_ROOTS2\n"
        "assert mb.MCW1_ROOTS2.device == torch.device('cpu'), mb.MCW1_ROOTS2.device\n"
    )
    py_path = os.pathsep.join([src_dir, *(p for p in sys.path if p)])
    env = {**os.environ, "PYTHONPATH": py_path, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(gather_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_mcw1_gpu_r1_native_safety_guards():
    dev = _cuda_supported_or_skip()
    ext = mg.mcw1_gather_extension(dev)
    fx = _build_fixture(rows=4, cols=64, k_hot=7, kind=1, seed=417291)
    scales_d = fx["scales"].to(dev)
    labels_d = fx["labels"].to(dev)
    hdr_d = fx["hdr"].to(dev)
    blob_d = fx["blob"].to(dev)
    ids_d = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    out_d = torch.empty((2, 64), dtype=torch.bfloat16, device=dev)

    # P0 #2: native rejects overlapping out and lazy-negated scales/hdr/out/labels
    alias_d = labels_d[: 64 * 2].view(torch.bfloat16).view(1, 64)
    with pytest.raises(RuntimeError, match="overlap"):
        ext.gather_bf16(ids_d[:1], scales_d, labels_d, hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, alias_d)
    neg_scales_d = torch._neg_view(scales_d)
    neg_hdr_d = torch._neg_view(hdr_d)
    neg_out_d = torch._neg_view(out_d)
    neg_labs_d = torch._neg_view(torch.tensor([1, 2], dtype=torch.int64, device=dev))
    assert neg_scales_d.is_neg() and neg_hdr_d.is_neg() and neg_out_d.is_neg() and neg_labs_d.is_neg()
    with pytest.raises(RuntimeError, match="neg"):
        ext.gather_bf16(ids_d, neg_scales_d, labels_d, hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, out_d)
    with pytest.raises(RuntimeError, match="neg"):
        ext.gather_bf16(ids_d, scales_d, labels_d, neg_hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, out_d)
    with pytest.raises(RuntimeError, match="neg"):
        ext.gather_bf16(ids_d, scales_d, labels_d, hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, neg_out_d)
    with pytest.raises(RuntimeError, match="neg"):
        ext.decode_labels_i32(neg_labs_d, 7, False)

    # P0 #3: native rejects signed int64 overflow on cold_label_offset = INT64_MAX - 3
    with pytest.raises(RuntimeError, match="overflow"):
        ext.gather_bf16(
            ids_d[:1], scales_d[:1], labels_d, hdr_d[:2], blob_d,
            1, 64, 7, 7, 0, (1 << 63) - 4, 1, out_d[:1],
        )

    # P1 #5: native enforces full out shape (*ids.shape, cols), not just matching numel
    ids_2d = torch.tensor([[0, 1, 2], [3, 0, 1]], dtype=torch.int64, device=dev)
    flat_out = torch.empty((6, 64), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="shape|rank"):
        ext.gather_bf16(ids_2d, scales_d, labels_d, hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, flat_out)
    empty_ids = torch.empty((2, 0), dtype=torch.int64, device=dev)
    wrong_empty_out = torch.empty((0, 2, 64), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="shape"):
        ext.gather_bf16(empty_ids, scales_d, labels_d, hdr_d, blob_d, 4, 64, 7, 7, 0, 0, 1, wrong_empty_out)

    # P0 #1: device-side carry bounds prevent OOB reads on truncated blob & skip illegal codes 240..254
    fx_w = _build_fixture(rows=1, cols=2048, k_hot=7, kind=0, seed=417292)
    out_w = torch.empty((1, 2048), dtype=torch.bfloat16, device=dev)
    trunc_hdr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    trunc_blob = torch.zeros(20, dtype=torch.uint8, device=dev)
    ext.gather_bf16(
        torch.tensor([0], dtype=torch.int64, device=dev),
        fx_w["scales"].to(dev), fx_w["labels"].to(dev),
        trunc_hdr, trunc_blob, 1, 2048, 7, 7, 0, 0, 1, out_w,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_w.cpu().view(torch.uint16), fx_w["ref_bf16"].view(torch.uint16))

    # Illegal code 242 does NOT enter escape path (leaves block un-carried without OOB read)
    seg_242 = bytearray(8)
    seg_242[0] = 1      # bit 0 set
    seg_242[4] = 242    # illegal carry code in 240..254
    blob_242 = torch.frombuffer(seg_242 + bytearray(mg.MCW1_GUARD_BYTES), dtype=torch.uint8).to(dev)
    hdr_242 = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    fx_s = _build_fixture(rows=1, cols=64, k_hot=7, kind=0, seed=417293)
    out_242 = torch.empty((1, 64), dtype=torch.bfloat16, device=dev)
    ext.gather_bf16(
        torch.tensor([0], dtype=torch.int64, device=dev),
        fx_s["scales"].to(dev), fx_s["labels"].to(dev),
        hdr_242, blob_242, 1, 64, 7, 7, 0, 0, 1, out_242,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_242.cpu().view(torch.uint16), fx_s["ref_bf16"].view(torch.uint16))

    # Registered mutating op tessera::mcw1_gather_out executes on GPU cleanly
    out_mut = torch.empty((2, 64), dtype=torch.bfloat16, device=dev)
    torch.ops.tessera.mcw1_gather_out(
        ids_d, scales_d, labels_d, hdr_d, blob_d, 64, 7, 7, 0, 0, 1, out_mut,
    )
    assert torch.equal(out_mut.cpu().view(torch.uint16), fx["ref_bf16"][[0, 2]].view(torch.uint16))


def test_mcw1_gpu_exhaustive_k1_to_k5_and_roots():
    dev = _cuda_supported_or_skip()
    ext = mg.mcw1_gather_extension(dev)
    assert ext.K_MIN == 1 and ext.K_MAX == 8
    with pytest.raises(RuntimeError):
        ext.decode_labels_i32(torch.tensor([0], dtype=torch.int64, device=dev), 9, False)
    assert ext.root_table_i32().cpu().equal(mg.mcw1_root_table())
    for k in (1, 2, 3, 4, 5):
        labels = torch.arange(1 << (4 * k), dtype=torch.int64, device=dev)
        n_kern = ext.decode_labels_i32(labels, k, False)
        n_norm = ext.decode_labels_i32(labels, k, True)
        assert torch.equal(n_kern, n_norm), f"GPU k={k}: kernel vs normative mismatch"
        if k <= 4:
            cpu_n = mg.mcw1_decode_labels_cpu(labels.cpu(), k, normative=False)
            assert torch.equal(n_kern.cpu(), cpu_n), f"GPU vs CPU k={k} mismatch"

    gen = torch.Generator().manual_seed(317209)
    for k in range(6, 9):
        lmask = (1 << (4 * k)) - 1
        hi = torch.randint(0, 1 << 16, (4096,), generator=gen, dtype=torch.int64)
        lo = torch.randint(0, 1 << 16, (4096,), generator=gen, dtype=torch.int64)
        edges = torch.tensor([0, 1, lmask, lmask ^ 1, 1 << (4 * k - 1)], dtype=torch.int64)
        labels_cpu = torch.cat([edges, ((hi << 16) | lo) & lmask])
        labels_gpu = labels_cpu.to(dev)
        n_kern = ext.decode_labels_i32(labels_gpu, k, False)
        n_norm = ext.decode_labels_i32(labels_gpu, k, True)
        assert torch.equal(n_kern, n_norm), f"GPU k={k}: kernel vs normative mismatch"
        assert torch.equal(n_kern.cpu(), mg.mcw1_decode_labels_cpu(labels_cpu, k, normative=False))


def test_mcw1_gpu_gather_matches_cpu_all_k_and_two_band():
    dev = _cuda_supported_or_skip()
    for k in range(1, 9):
        for kind in (0, 1):
            cols = 128 if k % 3 == 0 else 64
            fx = _build_fixture(rows=6, cols=cols, k_hot=k, kind=kind, seed=41720 + k * 10 + kind)
            ids_cpu = torch.tensor([5, 0, -1, 3, 6, 2, 1, 4], dtype=torch.int64)
            got_cpu = mg.mcw1_gather(ids_cpu, fx["scales"], fx["labels"], cols=cols, k=k, kind=kind,
                                     hdr=fx["hdr"], blob=fx["blob"])
            got_gpu = mg.mcw1_gather(
                ids_cpu.to(dev), fx["scales"].to(dev), fx["labels"].to(dev),
                cols=cols, k=k, kind=kind,
                hdr=None if fx["hdr"] is None else fx["hdr"].to(dev),
                blob=None if fx["blob"] is None else fx["blob"].to(dev),
            )
            assert torch.equal(got_gpu.cpu().view(torch.uint16), got_cpu.view(torch.uint16)), (
                f"GPU vs CPU mismatch at k={k} kind={kind}"
            )

    # Multi-tile D=2056 with all 240 roots + escapes + int32 2D ids
    fx_mt = _build_fixture(rows=5, cols=2056, k_hot=7, kind=1, seed=417299, force_all_roots=True)
    ids_2d = torch.tensor([[0, 1, 2], [4, 3, 0]], dtype=torch.int32)
    got_mt = mg.mcw1_gather(
        ids_2d.to(dev), fx_mt["scales"].to(dev), fx_mt["labels"].to(dev),
        cols=2056, k=7, kind=1, hdr=fx_mt["hdr"].to(dev), blob=fx_mt["blob"].to(dev),
    )
    assert torch.equal(got_mt.cpu().view(torch.uint16), fx_mt["ref_bf16"][ids_2d.long()].view(torch.uint16))

    # 2-band mixed-k (k_hot=8, k_cold=5) contiguous & padded + preallocated out + empty batch
    for pad in (False, True):
        fx2 = _build_fixture(rows=10, cols=256, k_hot=8, k_cold=5, split_row=4, kind=1,
                             pad_cold_256=pad, seed=417255 + int(pad))
        ids = torch.tensor([0, 3, 4, 9, 2, 7, -1, 10], dtype=torch.int32)
        want_cpu = mg.mcw1_gather(
            ids, fx2["scales"], fx2["labels"], cols=256, k=8, kind=1,
            hdr=fx2["hdr"], blob=fx2["blob"], split_row=4, k_cold=5,
            cold_label_offset=fx2["cold_label_offset"],
        )
        out_gpu = torch.empty((len(ids), 256), dtype=torch.bfloat16, device=dev)
        got_gpu = mg.mcw1_gather(
            ids.to(dev), fx2["scales"].to(dev), fx2["labels"].to(dev),
            cols=256, k=8, kind=1, hdr=fx2["hdr"].to(dev), blob=fx2["blob"].to(dev),
            split_row=4, k_cold=5, cold_label_offset=fx2["cold_label_offset"], out=out_gpu,
        )
        assert got_gpu is out_gpu
        assert torch.equal(got_gpu.cpu().view(torch.uint16), want_cpu.view(torch.uint16))

    empty_gpu = mg.mcw1_gather(
        torch.empty(0, dtype=torch.int64, device=dev),
        fx_mt["scales"].to(dev), fx_mt["labels"].to(dev),
        cols=2056, k=7, kind=1, hdr=fx_mt["hdr"].to(dev), blob=fx_mt["blob"].to(dev),
    )
    assert empty_gpu.shape == (0, 2056) and empty_gpu.dtype == torch.bfloat16


def test_mcw1_gpu_graph_capture_and_replay():
    dev = _cuda_supported_or_skip()
    for kind, split_row, k_cold in ((0, 0, None), (1, 0, None), (1, 4, 5)):
        fx = _build_fixture(rows=8, cols=2048, k_hot=7, k_cold=k_cold, split_row=split_row,
                            kind=kind, seed=51720 + kind * 10 + split_row)
        scales_d = fx["scales"].to(dev)
        labels_d = fx["labels"].to(dev)
        hdr_d = None if fx["hdr"] is None else fx["hdr"].to(dev)
        blob_d = None if fx["blob"] is None else fx["blob"].to(dev)

        ids_a = torch.tensor([0, 3, 4, 7, 1, 6], dtype=torch.int64, device=dev)
        ids_b = torch.tensor([7, 5, 2, 0, 4, 3], dtype=torch.int64, device=dev)
        ids_buf = ids_a.clone()

        def call():
            return mg.mcw1_gather(
                ids_buf, scales_d, labels_d, cols=2048, k=7, kind=kind,
                hdr=hdr_d, blob=blob_d, split_row=split_row, k_cold=k_cold,
                cold_label_offset=fx["cold_label_offset"],
            )

        # Warmup outside capture
        _ = call()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = call()

        for target_ids in (ids_a, ids_b):
            ids_buf.copy_(target_ids)
            g.replay()
            torch.cuda.synchronize()
            eager = mg.mcw1_gather(
                target_ids, scales_d, labels_d, cols=2048, k=7, kind=kind,
                hdr=hdr_d, blob=blob_d, split_row=split_row, k_cold=k_cold,
                cold_label_offset=fx["cold_label_offset"],
            )
            assert torch.equal(y_graph.view(torch.uint16), eager.view(torch.uint16))
            assert torch.equal(y_graph.cpu().view(torch.uint16),
                               fx["ref_bf16"][target_ids.cpu()].view(torch.uint16))
