"""Shared metadata validation and row gather for RDNA register-direct vocabularies."""
import weakref

import torch

_INT32_MAX = (1 << 31) - 1


def _check_ids_and_geometry(ids, rows, window_bits, *, even_rows=False):
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64):
        got = getattr(ids, "dtype", type(ids).__name__)
        raise ValueError(f"embedding token IDs require int32 or int64, got {got}")
    if isinstance(rows, bool) or not isinstance(rows, int) or not 0 < rows <= _INT32_MAX:
        raise ValueError(f"RDNA gather rows must be a positive int32, got {rows!r}")
    if even_rows and rows % 2:
        raise ValueError(f"RDNA W4A4 gather requires even rows, got {rows}")
    if isinstance(window_bits, bool) or not isinstance(window_bits, int) or window_bits not in range(10, 15):
        raise ValueError(f"RDNA gather window_bits must be in 10..14, got {window_bits!r}")
    return (rows + 63) // 64, 1 << window_bits


def _check_plane(tensor, shape, dtype, device, name, *, allow_neg=False):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()
            or (not allow_neg and tensor.is_neg())):
        raise ValueError(f"RDNA gather {name} requires contiguous {dtype} {tuple(shape)} on {device}")


def validate_window_gather_metadata(
    ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits, *, table_dtype,
):
    """Validate BF16 or E4M3 gather metadata identically across eager, empty, and FakeTensor paths."""
    tiles, table_size = _check_ids_and_geometry(ids, rows, window_bits)
    if not isinstance(seeds, torch.Tensor) or seeds.ndim != 6:
        raise ValueError("RDNA gather seeds must be a 6-D [1, tiles, 1, groups, 4, 16] tensor")
    groups = seeds.shape[3]
    if not 0 < groups <= _INT32_MAX // 16:
        raise ValueError(f"RDNA gather groups must lie in 1..{_INT32_MAX // 16}, got {groups}")
    device = ids.device
    for name, tensor, shape, dtype, allow_neg in (
        ("words", words, (words.numel(),) if isinstance(words, torch.Tensor) else (), torch.int32, False),
        ("seeds", seeds, (1, tiles, 1, groups, 4, 16), torch.int16, False),
        ("kperm", kperm, (1, groups), torch.int32, False),
        ("rate_offsets", rate_offsets, (1, groups + 1), torch.int32, False),
        ("expert_offsets", expert_offsets, (2,), torch.int64, False),
        ("tables", tables, (1, 1, table_size), table_dtype, table_dtype == torch.bfloat16),
        ("scales", scales, (1, 1, rows), torch.float32, True),
    ):
        _check_plane(tensor, shape, dtype, device, name, allow_neg=allow_neg)
    return tiles, groups


def validate_a4_gather_metadata(
    ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scale_plane, scale_lut, weight_global,
    rows, window_bits,
):
    """Validate W4A4 gather metadata identically across eager, empty, and FakeTensor paths."""
    tiles, table_size = _check_ids_and_geometry(ids, rows, window_bits, even_rows=True)
    if not isinstance(seeds, torch.Tensor) or seeds.ndim != 5:
        raise ValueError("RDNA W4A4 gather seeds must be a 5-D [1, tiles, 1, groups, 16] tensor")
    groups = seeds.shape[3]
    if not 0 < groups <= _INT32_MAX // 16:
        raise ValueError(f"RDNA gather groups must lie in 1..{_INT32_MAX // 16}, got {groups}")
    device = ids.device
    for name, tensor, shape, dtype, allow_neg in (
        ("words", words, (words.numel(),) if isinstance(words, torch.Tensor) else (), torch.int32, False),
        ("seeds", seeds, (1, tiles, 1, groups, 16), torch.int16, False),
        ("kperm", kperm, (1, groups), torch.int32, False),
        ("rate_offsets", rate_offsets, (1, groups + 1), torch.int32, False),
        ("expert_offsets", expert_offsets, (2,), torch.int64, False),
        ("tables", tables, (1, 1, table_size), torch.uint8, False),
        ("scale_plane", scale_plane, (1, tiles, 1, groups, 32), torch.uint8, False),
        ("scale_lut", scale_lut, (1, 1, 16), torch.uint8, False),
        ("weight_global", weight_global, (1, 1), torch.float32, True),
    ):
        _check_plane(tensor, shape, dtype, device, name, allow_neg=allow_neg)
    return tiles, groups


def validate_gather_indices(words, kperm, rate_offsets, expert_offsets, tiles, groups, *, words_per_slot_rate):
    """Validate expert_offsets, rate_offsets, and kperm contents once per tensor version."""
    key = (
        tiles, groups, words_per_slot_rate, words.numel(), words.data_ptr(),
        kperm._version, rate_offsets._version, expert_offsets._version,
    )
    cached = getattr(expert_offsets, "_tessera_gather_checked", None)
    if (cached is not None and cached[0]() is words and cached[1]() is kperm
            and cached[2]() is rate_offsets and cached[3] == key):
        return
    eo = expert_offsets.tolist()
    if len(eo) != 2 or eo[0] < 0 or eo[0] > eo[1] or eo[1] > words.numel():
        raise ValueError("RDNA gather expert_offsets must define a valid interval inside words")
    ro = rate_offsets[0].tolist()
    if ro[0] != 0:
        raise ValueError("RDNA gather rate_offsets must start at zero")
    rates = [hi - lo for lo, hi in zip(ro, ro[1:])]
    if not rates or rates != sorted(rates) or not 1 <= rates[0] <= rates[-1] <= 8:
        raise ValueError("RDNA gather rate_offsets must contain sorted rates in 1..8")
    if eo[1] - eo[0] != tiles * ro[-1] * words_per_slot_rate:
        raise ValueError("RDNA gather expert_offsets and rate_offsets disagree on word span")
    kp = kperm[0].tolist()
    if sorted(kp) != list(range(groups)):
        raise ValueError("RDNA gather kperm must be a permutation of 0..groups-1")
    try:
        expert_offsets._tessera_gather_checked = (
            weakref.ref(words), weakref.ref(kperm), weakref.ref(rate_offsets), key,
        )
    except (AttributeError, TypeError):
        pass


def gather_rows(ids, rows, cols, native, reference):
    """Return BF16 rows ``ids`` of a resident [rows, cols] vocabulary as [*ids.shape, cols].

    Out-of-range IDs (outside ``[0, rows)``) produce zero BF16 rows and read no weight planes on
    both CPU and GPU, with one native Wave32 launch and zero device assertion kernels on GPU.
    """
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64):
        got = getattr(ids, "dtype", type(ids).__name__)
        raise ValueError(f"embedding token IDs require int32 or int64, got {got}")
    flat = ids.resolve_neg().contiguous().view(-1)
    out = torch.empty((flat.numel(), cols), device=flat.device, dtype=torch.bfloat16)
    if flat.device.type != "cpu":
        # Invoke the native binding even for empty batches so plane/alignment checks always run.
        native(flat, out)
    elif flat.numel():
        valid = (flat >= 0) & (flat < rows)
        if valid.any():
            good = flat[valid].long()
            tiles, local = torch.unique(good >> 6, return_inverse=True)
            index = (tiles[:, None] * 64 + torch.arange(64)).reshape(-1).clamp(max=rows - 1)
            values = reference(tiles.tolist(), index)[local * 64 + (good & 63)]
            picked = out.new_empty(values.shape)
            picked.copy_(values)
            picked.view(torch.int16)[values.isnan()] = 0x7fff
            out[valid] = picked
        if not valid.all():
            out[~valid] = 0
    return out.reshape(*ids.shape, cols)
