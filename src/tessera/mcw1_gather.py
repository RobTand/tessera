"""MCW1 v1.4 register-only E8-ModCarry row gather (CUDA sm_80+, ROCm HIP gfx1151/gfx1201, CPU).

Implements WIRE.md §3–§4 (normative integer-only decode, zero LUT, zero shared memory/LDS,
zero register spills, ``1 <= k <= 8`` so every block label fits in ``uint32_t`` and
``|n| <= 2080 << 8191`` is guaranteed exact in FP32) plus v1.3/v1.4 upgrades:

* ``u32`` 4-byte word offsets in tile headers (``byte_off = uint64(hdr[idx]) << 2``), lifting
  carry-blob capacity to 16 GiB at 0 B cost.
* Optional 2-band mixed-``k`` layout (``split_row``, ``k_hot``, ``k_cold``,
  ``cold_label_offset``) inside a single contiguous ``labels`` plane for ``O(1)``
  vocabulary-parallel row slicing.
"""
from __future__ import annotations

from functools import cache
from hashlib import sha256
from pathlib import Path
import re
import struct

import torch

from .errors import GrammarError
from .load_built import load_built
from .serving.backend import (
    PLATFORM_TOKEN_ENV,
    PlatformMismatchError,
    backend as detect_backend,
    device_probes,
    ensure_toolchain_on_path,
    offload_flags,
    pin_build_arch,
    probed_platform_token,
    retained_flags_match,
)
from .serving.ext import (
    csrc_dir,
    guarded_build_name,
    jit_build_directory,
    refuse_build,
)

__all__ = [
    "MCW1_CUDA_MIN_SM",
    "MCW1_GATHER_MODULE_PREFIX",
    "MCW1_GATHER_SOURCE",
    "MCW1_GUARD_BYTES",
    "MCW1_K_MAX",
    "MCW1_K_MIN",
    "MCW1_SUPPORTED_ROCM_ARCHS",
    "MCW1_TILE_BLOCKS",
    "GrammarError",
    "mcw1_build_flags",
    "mcw1_decode_labels_cpu",
    "mcw1_gather",
    "mcw1_gather_cpu",
    "mcw1_gather_decoder_name",
    "mcw1_gather_extension",
    "mcw1_gather_supported",
    "mcw1_ntiles",
    "mcw1_platform_supported",
    "mcw1_root_table",
    "mcw1_row_stride",
    "validate_mcw1_planes",
]

MCW1_TILE_BLOCKS = 256
MCW1_GUARD_BYTES = 16
MCW1_K_MIN = 1
MCW1_K_MAX = 8
MCW1_CUDA_MIN_SM = 80
MCW1_SUPPORTED_ROCM_ARCHS = frozenset({"gfx1151", "gfx1201"})

MCW1_GATHER_MODULE_PREFIX = "tessera_mcw1_gather_"
MCW1_GATHER_SOURCE = "csrc/mcw1_gather.cu"
_MCW1_SOURCES = ("mcw1_gather.cu", "mcw1_block.cuh")
_MCW1_SOURCES_HIP = ("mcw1_gather.cu", "mcw1_block.cuh", "rdna_wmma.cuh")
_ILLEGAL_CARRY_CODES = frozenset(range(240, 255))
_SM_TOKEN_RE = re.compile(r"^sm_([0-9]+)$")


def _require_int(value, name: str) -> int:
    if type(value) is not int:
        raise GrammarError(f"mcw1: {name} must be an int, got {value!r}")
    return value


def _require_cols(cols: int) -> int:
    cols = _require_int(cols, "cols")
    if cols <= 0 or (cols % 8) != 0:
        raise GrammarError(f"mcw1: cols must be a positive multiple of 8, got {cols}")
    return cols


def _require_k(k: int, name: str = "k") -> int:
    k = _require_int(k, name)
    if k < MCW1_K_MIN or k > MCW1_K_MAX:
        raise GrammarError(f"mcw1: {name} must be in [{MCW1_K_MIN}, {MCW1_K_MAX}], got {k}")
    return k


def mcw1_row_stride(cols: int, k: int) -> int:
    """Row label stride in bytes (WIRE.md amendment A6: 4 * ceil(D * k / 64))."""
    cols = _require_cols(cols)
    k = _require_k(k)
    return 4 * ((cols * k + 63) // 64)


def mcw1_ntiles(cols: int) -> int:
    """Carry tiles per row (256 E8 blocks = 2048 weights per tile)."""
    cols = _require_cols(cols)
    nb = cols // 8
    return (nb + MCW1_TILE_BLOCKS - 1) // MCW1_TILE_BLOCKS


def mcw1_platform_supported(token: str) -> tuple[bool, str | None]:
    """Whether GPU platform token ``token`` is supported by the MCW1 GPU gather kernel."""
    if not isinstance(token, str) or not token:
        return False, f"invalid platform token {token!r}"
    m = _SM_TOKEN_RE.match(token)
    if m is not None:
        sm = int(m.group(1))
        if sm >= MCW1_CUDA_MIN_SM:
            return True, None
        return False, f"MCW1 CUDA gather requires sm_{MCW1_CUDA_MIN_SM}+, got {token}"
    if token in MCW1_SUPPORTED_ROCM_ARCHS:
        return True, None
    return False, f"MCW1 GPU gather does not support platform {token!r}"


def mcw1_build_flags(token: str) -> tuple[str, ...]:
    """Compiler flags for ``mcw1_gather.cu`` on ``token`` (FMA contraction disabled per A4)."""
    ok, reason = mcw1_platform_supported(token)
    if not ok:
        raise ValueError(reason)
    if token.startswith("sm_"):
        return ("-O3", "--fmad=false", *offload_flags(token))
    return (*offload_flags(token), "-O3", "-fno-fast-math", "-ffp-contract=off")


def mcw1_gather_supported(device) -> tuple[bool, str | None]:
    """Whether ``device`` can execute :func:`mcw1_gather` (CPU, supported CUDA, or supported HIP)."""
    dev = torch.device(device)
    if dev.type == "cpu":
        return True, None
    if dev.type != "cuda":
        return False, f"MCW1 gather does not support device type {dev.type!r}"
    if not torch.cuda.is_available():
        return False, "CUDA/ROCm runtime is unavailable"
    try:
        token = probed_platform_token(dev, torch)
    except Exception as exc:  # noqa: BLE001
        return False, f"could not probe GPU platform on {dev}: {exc}"
    return mcw1_platform_supported(token)


def mcw1_gather_decoder_name(device) -> str:
    """Telemetry decoder identifier for ``device``."""
    dev = torch.device(device)
    if dev.type == "cpu":
        return "mcw1_cpu"
    if dev.type == "cuda":
        return "mcw1_hip" if detect_backend(torch) == "hip" else "mcw1_cuda"
    raise ValueError(f"unsupported MCW1 gather device {dev!r}")


def _word_offsets_to_bytes_u64(hdr: torch.Tensor) -> torch.Tensor:
    """Interpret int32/uint32 tile header entries as unsigned u32 4-byte word offsets -> int64 bytes."""
    return (hdr.to(torch.int64) & 0xFFFFFFFF) << 2


def _normalize_band_params(
    rows: int,
    cols: int,
    k: int,
    split_row: int,
    k_cold: int | None,
    cold_label_offset: int | None,
) -> tuple[int, int, int, int, int, int]:
    """Return canonical ``(k_hot, k_cold_eff, split_eff, cold_offset, stride_hot, stride_cold)``."""
    cols = _require_cols(cols)
    k_hot = _require_k(k, "k")
    split_row = _require_int(split_row, "split_row")
    if split_row < 0 or split_row > rows:
        raise GrammarError(f"mcw1: split_row must be in [0, {rows}], got {split_row}")
    stride_hot = mcw1_row_stride(cols, k_hot)
    if split_row == 0:
        k_cold_eff = k_hot if k_cold is None else _require_k(k_cold, "k_cold")
        stride_cold = mcw1_row_stride(cols, k_cold_eff)
        if cold_label_offset is None:
            cold_off = 0
        else:
            cold_off = _require_int(cold_label_offset, "cold_label_offset")
            if cold_off < 0 or (cold_off % 4) != 0:
                raise GrammarError(f"mcw1: cold_label_offset must be a non-negative multiple of 4, got {cold_off}")
            if k_cold is None and cold_off != 0:
                raise GrammarError("mcw1: uniform single-band expects cold_label_offset 0 or None")
        return k_hot, k_cold_eff, 0, cold_off, stride_hot, stride_cold
    if split_row == rows:
        if k_cold is not None:
            _require_k(k_cold, "k_cold")
        if cold_label_offset is not None:
            cold_off = _require_int(cold_label_offset, "cold_label_offset")
            if (cold_off % 4) != 0 or cold_off < rows * stride_hot:
                raise GrammarError(
                    f"mcw1: cold_label_offset must be a multiple of 4 >= {rows * stride_hot}, got {cold_off}"
                )
        return k_hot, k_hot, 0, 0, stride_hot, stride_hot
    if k_cold is None:
        raise GrammarError("mcw1: 2-band split_row requires explicit k_cold")
    k_cold_eff = _require_k(k_cold, "k_cold")
    stride_cold = mcw1_row_stride(cols, k_cold_eff)
    min_cold_off = split_row * stride_hot
    if cold_label_offset is None:
        cold_off = min_cold_off
    else:
        cold_off = _require_int(cold_label_offset, "cold_label_offset")
        if cold_off < min_cold_off or (cold_off % 4) != 0:
            raise GrammarError(
                f"mcw1: cold_label_offset must be a multiple of 4 >= {min_cold_off}, got {cold_off}"
            )
    return k_hot, k_cold_eff, split_row, cold_off, stride_hot, stride_cold


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return 0, 0
    base = int(t.data_ptr())
    es = int(t.element_size())
    if t.is_contiguous():
        return base, base + int(t.numel()) * es
    max_off = sum((int(s) - 1) * int(st) for s, st in zip(t.shape, t.stride()) if s > 0 and st > 0)
    return base, base + (max_off + 1) * es


def _check_out_disjoint(out: torch.Tensor, live_inputs: tuple[torch.Tensor, ...]) -> None:
    if out.numel() == 0:
        return
    o0, o1 = _tensor_byte_span(out)
    for inp in live_inputs:
        if inp.numel() == 0 or inp.device != out.device:
            continue
        i0, i1 = _tensor_byte_span(inp)
        if o0 < i1 and i0 < o1:
            raise GrammarError("mcw1_gather: out storage must not overlap live input tensors")


def _check_plane_metadata(
    scales: torch.Tensor,
    labels: torch.Tensor,
    *,
    cols: int,
    k: int,
    kind: int,
    hdr: torch.Tensor | None,
    blob: torch.Tensor | None,
    split_row: int,
    k_cold: int | None,
    cold_label_offset: int | None,
) -> tuple[int, int, int, int, int, int, int, int]:
    """O(1) host-only metadata check (zero GPU sync; safe on CUDA/HIP-Graph capture path)."""
    cols = _require_cols(cols)
    kind = _require_int(kind, "kind")
    if kind not in (0, 1):
        raise GrammarError(f"mcw1: kind must be 0 or 1, got {kind}")
    if scales.is_neg():
        raise GrammarError("mcw1: scales must not be a lazy-negative view")
    if scales.ndim != 1 or scales.dtype != torch.float16 or not scales.is_contiguous():
        raise GrammarError("mcw1: scales must be contiguous 1-D float16 [rows]")
    rows = int(scales.shape[0])
    k_hot, k_cold_eff, split_eff, cold_off, stride_hot, stride_cold = _normalize_band_params(
        rows, cols, k, split_row, k_cold, cold_label_offset
    )
    ntile = mcw1_ntiles(cols)
    cold_rows = rows - split_eff
    min_labels = (cold_off + cold_rows * stride_cold if cold_rows > 0 else split_eff * stride_hot) + MCW1_GUARD_BYTES
    if labels.is_neg():
        raise GrammarError("mcw1: labels must not be a lazy-negative view")
    if labels.ndim != 1 or labels.dtype != torch.uint8 or not labels.is_contiguous():
        raise GrammarError("mcw1: labels must be contiguous 1-D uint8")
    if labels.device != scales.device:
        raise GrammarError("mcw1: labels and scales must share one device")
    if int(labels.numel()) < min_labels:
        raise GrammarError(
            f"mcw1: labels needs at least {min_labels} bytes (including {MCW1_GUARD_BYTES}-byte guard), "
            f"got {int(labels.numel())}"
        )
    if kind == 1:
        if hdr is None or blob is None:
            raise GrammarError("mcw1: kind=1 requires hdr and blob tensors")
        if hdr.is_neg():
            raise GrammarError("mcw1: hdr must not be a lazy-negative view")
        if (hdr.ndim != 1 or hdr.dtype not in (torch.int32, torch.uint32) or not hdr.is_contiguous()
                or hdr.device != scales.device):
            raise GrammarError("mcw1: hdr must be contiguous 1-D int32/uint32 on scales.device")
        expected_hdr = rows * ntile + 1
        if int(hdr.numel()) != expected_hdr:
            raise GrammarError(f"mcw1: hdr needs {expected_hdr} entries, got {int(hdr.numel())}")
        if blob.is_neg():
            raise GrammarError("mcw1: blob must not be a lazy-negative view")
        if (blob.ndim != 1 or blob.dtype != torch.uint8 or not blob.is_contiguous()
                or blob.device != scales.device or int(blob.numel()) < MCW1_GUARD_BYTES):
            raise GrammarError(
                f"mcw1: blob must be contiguous 1-D uint8 (>= {MCW1_GUARD_BYTES} guard bytes) on scales.device"
            )
    else:
        if hdr is not None and int(hdr.numel()) != 0:
            raise GrammarError("mcw1: kind=0 expects hdr to be None or empty")
        if blob is not None and int(blob.numel()) != 0:
            raise GrammarError("mcw1: kind=0 expects blob to be None or empty")
    return rows, ntile, k_hot, k_cold_eff, split_eff, cold_off, stride_hot, stride_cold


def validate_mcw1_planes(
    scales: torch.Tensor,
    labels: torch.Tensor,
    *,
    cols: int,
    k: int,
    kind: int = 1,
    hdr: torch.Tensor | None = None,
    blob: torch.Tensor | None = None,
    split_row: int = 0,
    k_cold: int | None = None,
    cold_label_offset: int | None = None,
) -> None:
    """Complete load-time validator for MCW1 v1.4 planes (scales, headers, and every carry segment)."""
    rows, ntile, _, _, _, _, _, _ = _check_plane_metadata(
        scales, labels, cols=cols, k=k, kind=kind, hdr=hdr, blob=blob,
        split_row=split_row, k_cold=k_cold, cold_label_offset=cold_label_offset,
    )
    scales_cpu = scales.detach().cpu()
    if not bool(torch.isfinite(scales_cpu).all()):
        raise GrammarError("mcw1: scales must be finite FP16 values")
    if kind == 0:
        return
    assert hdr is not None and blob is not None
    hdr_bytes = _word_offsets_to_bytes_u64(hdr.detach().cpu())
    if int(hdr_bytes[0].item()) != 0:
        raise GrammarError(f"mcw1: hdr[0] must be 0 on a rank-local unit, got {int(hdr_bytes[0].item()) >> 2}")
    if hdr_bytes.numel() > 1 and bool((hdr_bytes[1:] < hdr_bytes[:-1]).any()):
        raise GrammarError("mcw1: hdr word offsets must be non-decreasing")
    total_blob = int(hdr_bytes[-1].item())
    if total_blob + MCW1_GUARD_BYTES > int(blob.numel()):
        raise GrammarError(
            f"mcw1: blob has {int(blob.numel())} bytes, need at least {total_blob + MCW1_GUARD_BYTES}"
        )
    blob_bytes = blob.detach().cpu().numpy().tobytes()
    nb = cols // 8
    offsets = hdr_bytes.tolist()
    tile_specs = []
    for t in range(ntile):
        nbt = min(MCW1_TILE_BLOCKS, nb - t * MCW1_TILE_BLOCKS)
        words = (nbt + 31) // 32
        pad_mask = ~((1 << (nbt & 31)) - 1) & 0xFFFFFFFF if (nbt & 31) else 0
        tile_specs.append((words, 4 * words, struct.Struct(f"<{words}I").unpack_from, pad_mask))
    illegal = _ILLEGAL_CARRY_CODES
    for r in range(rows):
        base_idx = r * ntile
        for t, (words, mask_bytes, unpack_mask, pad_mask) in enumerate(tile_specs):
            idx = base_idx + t
            a, e = offsets[idx], offsets[idx + 1]
            if e == a:
                continue
            if e - a < mask_bytes:
                raise GrammarError(f"mcw1: truncated carry mask at row={r} tile={t}")
            mask_words = unpack_mask(blob_bytes, a)
            if pad_mask and (mask_words[-1] & pad_mask):
                raise GrammarError(f"mcw1: mask padding bits non-zero at row={r} tile={t}")
            m = sum(w.bit_count() for w in mask_words)
            if m == 0:
                raise GrammarError(f"mcw1: non-empty carry segment with 0 mask bits at row={r} tile={t}")
            codes_off = a + mask_bytes
            if codes_off + m > e:
                raise GrammarError(f"mcw1: truncated carry codes at row={r} tile={t}")
            codes = blob_bytes[codes_off : codes_off + m]
            if not illegal.isdisjoint(codes):
                for j, code in enumerate(codes):
                    if 240 <= code <= 254:
                        raise GrammarError(f"mcw1: illegal carry code {code} at row={r} tile={t} rank={j}")
            esc = codes.count(255)
            need = 4 * ((mask_bytes + m + 8 * esc + 3) // 4)
            if e - a != need:
                raise GrammarError(
                    f"mcw1: carry segment length {e - a} != expected {need} at row={r} tile={t}"
                )


# ---------------------------------------------------------------------------
# Pure-PyTorch integer CPU reference (WIRE.md §4, bit-exact with mcw1_block.cuh)
# ---------------------------------------------------------------------------


@cache
def mcw1_root_table() -> torch.Tensor:
    """All 240 E8 roots in doubled coordinates ``2C`` (``[240, 8]`` int32, ``e8wire._roots`` order)."""
    rows: list[list[int]] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for s in range(4):
                v = [0] * 8
                v[i] = -2 if (s & 1) else 2
                v[j] = -2 if (s & 2) else 2
                rows.append(v)
    for s in range(128):
        v = [-1 if ((s >> t) & 1) else 1 for t in range(7)]
        v.append(-1 if (s.bit_count() & 1) else 1)
        rows.append(v)
    return torch.tensor(rows, dtype=torch.int32)


def mcw1_decode_labels_cpu(labels: torch.Tensor, k: int, *, normative: bool = False) -> torch.Tensor:
    """Decode 1-D ``int64`` labels ``[M]`` -> doubled E8 coordinates ``n = 2z`` (``[M, 8]`` int32)."""
    k = _require_k(k)
    if labels.device.type != "cpu" or labels.dtype != torch.int64 or labels.ndim != 1:
        raise GrammarError("mcw1_decode_labels_cpu: labels must be 1-D CPU int64")
    if labels.numel() == 0:
        return torch.empty((0, 8), dtype=torch.int32)

    m = k >> 1
    mask = (1 << m) - 1
    shifts = torch.arange(8, dtype=torch.int64) * m
    u = (labels[:, None] >> shifts[None, :]) & mask
    if k & 1:
        h = labels >> (8 * m)
        u = u.clone()
        u[:, 0] += (h & 1) << m
        u[:, 1] += ((h >> 1) & 1) << m
        u[:, 3] += ((h >> 2) & 1) << m
        u[:, 6] += ((h >> 3) & 1) << m

    R = torch.empty_like(u)
    u0 = u[:, 0]
    R[:, 0] = u0
    R[:, 1:7] = u0[:, None] + 2 * u[:, 1:7]
    R[:, 7] = u0 - 2 * u[:, 1:7].sum(dim=1) + 4 * u[:, 7]

    if not (k & 1):
        S = R
        B = m + 1
    else:
        S = torch.empty_like(R)
        even = R[:, 0::2]
        odd = R[:, 1::2]
        S[:, 0::2] = even + odd
        S[:, 1::2] = even - odd
        B = m + 2

    half = 1 << (B - 1)
    full = 1 << B
    if normative:
        # Two-candidate normative form (WIRE.md §4 step 4)
        f0 = (S + half) >> B
        e0 = S - (f0 << B)
        par0 = (f0.sum(dim=1) & 1) != 0
        j0 = torch.argmax(e0.abs(), dim=1)
        idx = torch.arange(labels.shape[0], dtype=torch.int64)
        e0_j = e0[idx, j0]
        e0[idx, j0] = torch.where(par0, e0_j + torch.where(e0_j >= 0, -full, full), e0_j)
        d0 = (e0 * e0).sum(dim=1)

        f1 = S >> B
        e1 = S - (f1 << B) - half
        par1 = (f1.sum(dim=1) & 1) != 0
        j1 = torch.argmax(e1.abs(), dim=1)
        e1_j = e1[idx, j1]
        e1[idx, j1] = torch.where(par1, e1_j + torch.where(e1_j >= 0, -full, full), e1_j)
        d1 = (e1 * e1).sum(dim=1)

        use1 = (d1 < d0) | ((d1 == d0) & (e1[:, 0] > e0[:, 0]))
        r = torch.where(use1[:, None], e1, e0)
    else:
        # Zero-multiply kernel form (mcw1_block.cuh::mcw1_residual)
        e = ((S + half) & (full - 1)) - half
        a = e.abs()
        asum = a.sum(dim=1)
        jmax = torch.argmax(a, dim=1)
        jmin = torch.argmin(a, dim=1)
        idx = torch.arange(labels.shape[0], dtype=torch.int64)
        amax = a[idx, jmax]
        amin = a[idx, jmin]
        par1 = (S >> B).sum(dim=1) & 1
        neg = (e < 0).to(torch.int64).sum(dim=1) & 1
        par0 = par1 ^ neg
        delta = 2 * full - asum + par1 * (2 * amin) - par0 * (2 * (half - amax))
        sgn = torch.where(e >= 0, 1, -1)
        cols_idx = torch.arange(8, dtype=torch.int64)[None, :]
        v0 = torch.where((par0[:, None] != 0) & (cols_idx == jmax[:, None]), e - full * sgn, e)
        v1 = torch.where((par1[:, None] != 0) & (cols_idx == jmin[:, None]), e + half * sgn, e - half * sgn)
        sel = (delta < 0) | ((delta == 0) & (v1[:, 0] > v0[:, 0]))
        r = torch.where(sel[:, None], v1, v0)

    if not (k & 1):
        return r.to(torch.int32)
    n = torch.empty_like(r)
    re_ = r[:, 0::2]
    ro_ = r[:, 1::2]
    n[:, 0::2] = (re_ + ro_) >> 1
    n[:, 1::2] = (re_ - ro_) >> 1
    return n.to(torch.int32)


def _extract_row_labels_cpu(labels_bytes: bytes, row_off: int, nb: int, k: int) -> torch.Tensor:
    """Extract ``nb`` little-endian ``4k``-bit labels for one row from ``labels_bytes``."""
    bits = 4 * k
    lmask = (1 << bits) - 1
    out = [0] * nb
    for blk in range(nb):
        bit = blk * bits
        byte_pos = row_off + (bit >> 3)
        sh = bit & 7
        # 8 bytes cover 64 bits; max sh + bits = 7 + 32 = 39 <= 64.
        val = int.from_bytes(labels_bytes[byte_pos : byte_pos + 8], "little")
        out[blk] = (val >> sh) & lmask
    return torch.tensor(out, dtype=torch.int64)


def _add_carry_cpu(n: torch.Tensor, c2: torch.Tensor, k: int) -> torch.Tensor:
    s = 1 << (k >> 1)
    if not (k & 1):
        return n + c2 * s
    out = n.clone()
    c_even = c2[:, 0::2]
    c_odd = c2[:, 1::2]
    out[:, 0::2] += (c_even + c_odd) * s
    out[:, 1::2] += (c_even - c_odd) * s
    return out


def mcw1_gather_cpu(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    *,
    cols: int,
    k: int,
    kind: int = 1,
    hdr: torch.Tensor | None = None,
    blob: torch.Tensor | None = None,
    split_row: int = 0,
    k_cold: int | None = None,
    cold_label_offset: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU integer reference for :func:`mcw1_gather` (WIRE.md §4)."""
    if ids.device.type != "cpu" or scales.device.type != "cpu":
        raise GrammarError("mcw1_gather_cpu: tensors must be on CPU")
    if ids.dtype not in (torch.int32, torch.int64):
        raise GrammarError(f"mcw1_gather: ids must be int32 or int64, got {ids.dtype}")
    rows, ntile, k_hot, k_cold_eff, split_eff, cold_off, stride_hot, stride_cold = _check_plane_metadata(
        scales, labels, cols=cols, k=k, kind=kind, hdr=hdr, blob=blob,
        split_row=split_row, k_cold=k_cold, cold_label_offset=cold_label_offset,
    )
    out_shape = (*ids.shape, cols)
    if out is None:
        result = torch.empty(out_shape, dtype=torch.bfloat16, device="cpu")
    else:
        if out.is_neg():
            raise GrammarError("mcw1_gather: out must not be a lazy-negative view")
        if out.device.type != "cpu" or out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != out_shape:
            raise GrammarError(f"mcw1_gather: out must be contiguous CPU bfloat16 {out_shape}")
        live = (ids, scales, labels, hdr, blob) if (kind == 1 and hdr is not None and blob is not None) else (ids, scales, labels)
        _check_out_disjoint(out, live)
        result = out
    flat_ids = ids.resolve_neg().reshape(-1).to(torch.int64).tolist()
    if not flat_ids:
        return result

    flat_out = result.view(len(flat_ids), cols)
    labels_bytes = labels.numpy().tobytes()
    scales_f32 = scales.to(torch.float32)
    hdr_bytes = _word_offsets_to_bytes_u64(hdr).tolist() if (kind == 1 and hdr is not None) else None
    blob_bytes = blob.numpy().tobytes() if (kind == 1 and blob is not None) else None
    roots = mcw1_root_table()
    nb = cols // 8

    for tok, row in enumerate(flat_ids):
        if row < 0 or row >= rows:
            flat_out[tok].zero_()
            continue
        is_hot = split_eff > 0 and row < split_eff
        rk = k_hot if is_hot else k_cold_eff
        row_off = row * stride_hot if is_hot else cold_off + (row - split_eff) * stride_cold
        row_labs = _extract_row_labels_cpu(labels_bytes, row_off, nb, rk)
        n = mcw1_decode_labels_cpu(row_labs, rk, normative=False)  # [nb, 8] int32

        if kind == 1 and hdr_bytes is not None and blob_bytes is not None:
            carry_blks: list[int] = []
            carry_c2: list[torch.Tensor] = []
            for t in range(ntile):
                idx = row * ntile + t
                a, e = hdr_bytes[idx], hdr_bytes[idx + 1]
                if e <= a:
                    continue
                nbt = min(MCW1_TILE_BLOCKS, nb - t * MCW1_TILE_BLOCKS)
                words = (nbt + 31) // 32
                if e > len(blob_bytes) or e - a < 4 * words:
                    raise GrammarError(f"mcw1: truncated carry segment at row={row} tile={t}")
                masks = [int.from_bytes(blob_bytes[a + 4 * w : a + 4 * w + 4], "little") for w in range(words)]
                m = sum(w.bit_count() for w in masks)
                codes_off = a + 4 * words
                if codes_off + m > e:
                    raise GrammarError(f"mcw1: truncated carry codes at row={row} tile={t}")
                rank = 0
                esc = 0
                for b in range(nbt):
                    if (masks[b >> 5] >> (b & 31)) & 1:
                        code = blob_bytes[codes_off + rank]
                        rank += 1
                        if code < 240:
                            c2 = roots[code]
                        elif code == 255:
                            rec_off = codes_off + m + 8 * esc
                            esc += 1
                            if rec_off + 8 > e:
                                raise GrammarError(f"mcw1: truncated carry escape at row={row} tile={t}")
                            rec = blob_bytes[rec_off : rec_off + 8]
                            c2 = torch.tensor(
                                [v - 256 if v >= 128 else v for v in rec], dtype=torch.int32
                            )
                        else:
                            raise GrammarError(f"mcw1: illegal carry code {code} at row={row} tile={t}")
                        carry_blks.append(t * MCW1_TILE_BLOCKS + b)
                        carry_c2.append(c2)
            if carry_blks:
                blk_idx = torch.tensor(carry_blks, dtype=torch.int64)
                c2_stack = torch.stack(carry_c2, dim=0)
                n[blk_idx] = _add_carry_cpu(n[blk_idx], c2_stack, rk)

        scale_val = scales_f32[row]
        flat_out[tok] = ((scale_val * n.reshape(cols).to(torch.float32)) * 0.5).to(torch.bfloat16)
    return result


# ---------------------------------------------------------------------------
# CUDA / ROCm HIP extension build & load
# ---------------------------------------------------------------------------


@cache
def _load_gpu_extension(token: str, probed: str):
    from torch.utils.cpp_extension import _get_build_directory, load

    ok, reason = mcw1_platform_supported(token)
    if not ok:
        raise ValueError(reason)
    src_root = Path(csrc_dir())
    src_names = _MCW1_SOURCES if token.startswith("sm_") else _MCW1_SOURCES_HIP
    files = [src_root / name for name in src_names]
    contents = [path.read_bytes() for path in files]
    flags = mcw1_build_flags(token)
    digest = sha256(
        b"".join(sha256(data).digest() for data in contents) + "\0".join(flags).encode()
    ).hexdigest()[:16]
    module_name = f"{MCW1_GATHER_MODULE_PREFIX}{token}_{digest}"

    retained = load_built(
        module_name,
        torch=torch,
        platform_token=lambda torch=torch: token,
        probed_platform_token=lambda torch=torch: probed,
        retained_flags_match=retained_flags_match,
    )
    if retained is not None:
        return retained
    refuse_build(module_name)

    build = _get_build_directory(guarded_build_name(module_name), verbose=False)
    with jit_build_directory(build) as build:
        # Copy sources into private build dir so ROCm hipify never writes into read-only installs.
        for path, data in zip(files, contents):
            local = Path(build) / path.name
            if not local.exists() or local.read_bytes() != data:
                local.write_bytes(data)
        ensure_toolchain_on_path(torch)
        pin_build_arch(token, torch)
        lib = load(
            name=f"{MCW1_GATHER_MODULE_PREFIX}{token}_{digest}",
            sources=[str(Path(build) / _MCW1_SOURCES[0])],
            build_directory=build,
            extra_include_paths=[str(build)],
            extra_cuda_cflags=list(flags),
        )
    if token != probed:
        raise PlatformMismatchError(
            f"MCW1 gather extension compiled for {token} ({PLATFORM_TOKEN_ENV}) while device probes {probed}; "
            "refusing to serve a cross-compiled build"
        )
    return lib


def mcw1_gather_extension(device=None):
    """Build or load the native CUDA/HIP MCW1 gather extension for ``device`` (fail-closed)."""
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        refuse_build(MCW1_GATHER_MODULE_PREFIX)
        raise ValueError(f"mcw1_gather_extension requires a CUDA/ROCm device, got {dev}")
    if not torch.cuda.is_available():
        refuse_build(MCW1_GATHER_MODULE_PREFIX)
        raise RuntimeError("mcw1_gather_extension: CUDA/ROCm runtime is unavailable")
    plat_fn, probe_fn = device_probes(dev)
    token = plat_fn(torch=torch)
    probed = probe_fn(torch=torch)
    return _load_gpu_extension(token, probed)


# ---------------------------------------------------------------------------
# Registered custom op (CUDA/HIP-Graph & torch.compile safe) + public wrapper
# ---------------------------------------------------------------------------


def _run_gather_into(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    hdr: torch.Tensor,
    blob: torch.Tensor,
    cols: int,
    k_hot: int,
    k_cold: int,
    split_row: int,
    cold_label_offset: int,
    kind: int,
    out: torch.Tensor,
) -> None:
    if ids.device.type == "cpu":
        mcw1_gather_cpu(
            ids, scales, labels, cols=cols, k=k_hot, kind=kind,
            hdr=hdr if kind == 1 else None, blob=blob if kind == 1 else None,
            split_row=split_row, k_cold=k_cold,
            cold_label_offset=cold_label_offset,
            out=out,
        )
        return
    if ids.device.type != "cuda":
        raise ValueError(f"mcw1_gather does not support device {ids.device!r}")
    if out.is_neg():
        raise GrammarError("mcw1_gather: out must not be a lazy-negative view")
    live = (ids, scales, labels, hdr, blob) if kind == 1 else (ids, scales, labels)
    _check_out_disjoint(out, live)
    # Fail closed on GPU: NEVER silently fall back to CPU!
    ext = mcw1_gather_extension(ids.device)
    ids_c = ids.resolve_neg().contiguous()
    ext.gather_bf16(
        ids_c, scales, labels, hdr, blob,
        int(scales.shape[0]), cols, k_hot, k_cold, split_row, cold_label_offset, kind, out,
    )


@torch.library.custom_op("tessera::mcw1_gather", mutates_args=())
def _mcw1_gather_op(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    hdr: torch.Tensor,
    blob: torch.Tensor,
    cols: int,
    k_hot: int,
    k_cold: int,
    split_row: int,
    cold_label_offset: int,
    kind: int,
) -> torch.Tensor:
    out = torch.empty((*ids.shape, cols), dtype=torch.bfloat16, device=ids.device)
    _run_gather_into(
        ids, scales, labels, hdr, blob,
        cols, k_hot, k_cold, split_row, cold_label_offset, kind, out,
    )
    return out


@_mcw1_gather_op.register_fake
def _mcw1_gather_fake(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    hdr: torch.Tensor,
    blob: torch.Tensor,
    cols: int,
    k_hot: int,
    k_cold: int,
    split_row: int,
    cold_label_offset: int,
    kind: int,
) -> torch.Tensor:
    return torch.empty((*ids.shape, cols), dtype=torch.bfloat16, device=ids.device)


@torch.library.custom_op("tessera::mcw1_gather_out", mutates_args=("out",))
def _mcw1_gather_out_op(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    hdr: torch.Tensor,
    blob: torch.Tensor,
    cols: int,
    k_hot: int,
    k_cold: int,
    split_row: int,
    cold_label_offset: int,
    kind: int,
    out: torch.Tensor,
) -> None:
    _run_gather_into(
        ids, scales, labels, hdr, blob,
        cols, k_hot, k_cold, split_row, cold_label_offset, kind, out,
    )


@_mcw1_gather_out_op.register_fake
def _mcw1_gather_out_fake(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    hdr: torch.Tensor,
    blob: torch.Tensor,
    cols: int,
    k_hot: int,
    k_cold: int,
    split_row: int,
    cold_label_offset: int,
    kind: int,
    out: torch.Tensor,
) -> None:
    return None


def mcw1_gather(
    ids: torch.Tensor,
    scales: torch.Tensor,
    labels: torch.Tensor,
    *,
    cols: int,
    k: int,
    kind: int = 1,
    hdr: torch.Tensor | None = None,
    blob: torch.Tensor | None = None,
    split_row: int = 0,
    k_cold: int | None = None,
    cold_label_offset: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather rows ``ids`` from an MCW1 v1.4 unit -> ``bfloat16 [*ids.shape, cols]``.

    Dispatches to the compiled CUDA/HIP kernel on GPU (failing closed on unsupported GPUs
    without falling back to CPU) and to the exact integer reference on CPU.
    """
    if ids.dtype not in (torch.int32, torch.int64):
        raise GrammarError(f"mcw1_gather: ids must be int32 or int64, got {ids.dtype}")
    if ids.device != scales.device:
        raise GrammarError("mcw1_gather: ids and scales must share one device")
    _, _, k_hot, k_cold_eff, split_eff, cold_off, _, _ = _check_plane_metadata(
        scales, labels, cols=cols, k=k, kind=kind, hdr=hdr, blob=blob,
        split_row=split_row, k_cold=k_cold, cold_label_offset=cold_label_offset,
    )
    hdr_t = hdr if hdr is not None else torch.empty(0, dtype=torch.int32, device=ids.device)
    blob_t = blob if blob is not None else torch.empty(0, dtype=torch.uint8, device=ids.device)
    if out is not None:
        want_shape = (*ids.shape, cols)
        if out.is_neg():
            raise GrammarError("mcw1_gather: out must not be a lazy-negative view")
        if (out.device != ids.device or out.dtype != torch.bfloat16
                or not out.is_contiguous() or tuple(out.shape) != want_shape):
            raise GrammarError(f"mcw1_gather: out must be contiguous bfloat16 {want_shape} on {ids.device}")
        live = (ids, scales, labels, hdr_t, blob_t) if kind == 1 else (ids, scales, labels)
        _check_out_disjoint(out, live)
        torch.ops.tessera.mcw1_gather_out(
            ids, scales, labels, hdr_t, blob_t,
            cols, k_hot, k_cold_eff, split_eff, cold_off, kind, out,
        )
        return out
    return torch.ops.tessera.mcw1_gather(
        ids, scales, labels, hdr_t, blob_t,
        cols, k_hot, k_cold_eff, split_eff, cold_off, kind,
    )
