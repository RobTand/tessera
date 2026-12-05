"""Shared metadata validation and row gather for RDNA register-direct and CUDA fused-window vocabularies."""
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


def _check_plane(tensor, shape, dtype, device, name, *, allow_neg=False, platform="RDNA"):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()
            or (not allow_neg and tensor.is_neg())):
        raise ValueError(f"{platform} gather {name} requires contiguous {dtype} {tuple(shape)} on {device}")


def validate_window_gather_metadata(
    ids, words, seeds, kperm, rate_offsets, expert_offsets, tables, scales, rows, window_bits, *, table_dtype,
    rate_max=8,
):
    """Validate BF16 or E4M3 gather metadata identically across eager, empty, and FakeTensor paths.

    ``rate_max`` is the stack's highest slot rate: 8, or up to 14 for BF16.
    """
    tiles, table_size = _check_ids_and_geometry(ids, rows, window_bits)
    if not isinstance(seeds, torch.Tensor) or seeds.ndim != 6:
        raise ValueError("RDNA gather seeds must be a 6-D [1, tiles, 1, groups, 4, 16] tensor")
    groups = seeds.shape[3]
    if not 0 < groups <= _INT32_MAX // 16:
        raise ValueError(f"RDNA gather groups must lie in 1..{_INT32_MAX // 16}, got {groups}")
    if isinstance(kperm, torch.Tensor) and tuple(kperm.shape) == (1, 16 * groups):
        raise ValueError("RDNA gather writes whole original K=16 groups; a stack that permutes single "
                         "columns (a fractional rung) has no gather")
    if isinstance(rate_max, bool) or rate_max not in range(1, (14 if table_dtype == torch.bfloat16 else 8) + 1):
        raise ValueError(f"RDNA gather rate_max {rate_max!r} is outside this table's launch rates")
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
    min_words = 32 * tiles * groups
    if words.numel() < min_words:
        raise ValueError(f"RDNA gather words requires at least {min_words} int32 entries, got {words.numel()}")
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
    min_words = 16 * tiles * groups
    if words.numel() < min_words:
        raise ValueError(f"RDNA W4A4 gather words requires at least {min_words} int32 entries, got {words.numel()}")
    return tiles, groups


def validate_gather_indices(words, kperm, rate_offsets, expert_offsets, tiles, groups, *, words_per_slot_rate,
                            rate_max=8):
    """Validate CPU expert_offsets, rate_offsets, and kperm directly (inference_mode & pickle safe)."""
    eo = expert_offsets.tolist()
    if len(eo) != 2 or eo[0] < 0 or eo[0] > eo[1] or eo[1] > words.numel():
        raise ValueError("RDNA gather expert_offsets must define a valid interval inside words")
    ro = rate_offsets[0].tolist()
    if ro[0] != 0:
        raise ValueError("RDNA gather rate_offsets must start at zero")
    rates = [hi - lo for lo, hi in zip(ro, ro[1:])]
    if not rates or rates != sorted(rates) or not 1 <= rates[0] <= rates[-1] <= rate_max:
        raise ValueError(f"RDNA gather rate_offsets must contain sorted rates in 1..{rate_max}")
    if eo[1] - eo[0] != tiles * ro[-1] * words_per_slot_rate:
        raise ValueError("RDNA gather expert_offsets and rate_offsets disagree on word span")
    kp = kperm[0].tolist()
    if sorted(kp) != list(range(groups)):
        raise ValueError("RDNA gather kperm must be a permutation of 0..groups-1")


def validate_fused_gather_metadata(ids, rows, tile_words, words, init, has_init, runs, desc, planes, *, e2m1=False):
    """Validate CUDA fused-window gather metadata identically across eager, empty, and FakeTensor paths.

    ``planes(cols)`` lists the family's ``(name, tensor, shape, dtype)`` beside the shared window
    planes.  Return the role's columns.
    """
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64):
        got = getattr(ids, "dtype", type(ids).__name__)
        raise ValueError(f"embedding token IDs require int32 or int64, got {got}")
    chunk, desc_ints = (64, 4) if e2m1 else (32, 12)
    cols = init.shape[-1] if isinstance(init, torch.Tensor) and init.ndim == 2 else 0
    if (isinstance(rows, bool) or not isinstance(rows, int) or not 0 < rows <= _INT32_MAX or (e2m1 and rows % 2)
            or not 0 < cols <= _INT32_MAX or cols % chunk):
        raise ValueError(f"CUDA gather needs positive int32 rows{' in E2M1 tuples' if e2m1 else ''} "
                         f"and columns in whole {chunk}-column chunks, got {rows!r} x {cols}")
    steps = rows // 2 if e2m1 else rows
    if isinstance(tile_words, bool) or not isinstance(tile_words, int) or not 0 < tile_words <= _INT32_MAX:
        raise ValueError(f"CUDA gather tile_words must be a positive int32, got {tile_words!r}")
    width = words.shape[-1] if isinstance(words, torch.Tensor) and words.ndim == 2 else 0
    if width < -(-steps // 512) * tile_words:
        raise ValueError(f"CUDA gather words must hold every 512-step tile of {steps} steps")
    for name, tensor, shape, dtype in (
        ("words", words, (1, width), torch.int32),
        ("init", init, (1, cols), torch.int32),
        ("has_init", has_init, (1,), torch.int32),
        ("runs", runs, (1, 8), torch.int32),
        ("desc", desc, (1, cols // chunk, desc_ints), torch.int32),
        *planes(cols),
    ):
        _check_plane(tensor, shape, dtype, ids.device, name, platform="CUDA")
    return cols


def fused_window_states(words, init, has_init, runs, desc, tile_words, steps):
    """The 14-bit window state of each step (row; E2M1: tuple) in ``steps`` at every original column.

    The dense launch's column map (``col_map`` over 32-column blocks, ``col_map4`` over E2M1 64-column
    chunks) and stream history (the previous tile's last word, the cut's start state, or zero).
    """
    cols = init.shape[-1]
    r_lo, _, n_lo, _, r_hi, _, n_hi, w_hi = (int(v) for v in runs.reshape(8).tolist())
    rate, perm, cw0 = torch.full((cols,), r_lo), torch.arange(cols), torch.arange(cols) * 16 * r_lo
    if n_hi:
        d = desc.reshape(-1, desc.shape[-1]).long()
        chunk = cols // d.shape[0]
        kc = torch.arange(d.shape[0])[:, None]
        if chunk == 64:
            bits = (((d[:, :2] & 0xFFFFFFFF)[:, :, None] >> torch.arange(32)) & 1).reshape(-1, 64)
            hi, col = bits.bool(), kc * 64 + torch.arange(64)
            before = bits.cumsum(1) - bits
            rank = torch.where(hi, kc * 64 - d[:, 2:3] + before, d[:, 2:3] + torch.arange(64) - before)
        else:
            m = torch.arange(32)
            col = kc * 32 + desc.reshape(-1, 12)[:, :8].contiguous().view(torch.uint8).long()
            hi = m >= d[:, 9:10]
            rank = torch.where(hi, kc * 32 - d[:, 8:9] + m - d[:, 9:10], d[:, 8:9] + m)
        rate[col] = torch.where(hi, r_hi, r_lo)
        perm[col] = torch.where(hi, n_lo + rank, rank)
        cw0[col] = torch.where(hi, w_hi + rank * 16 * r_hi, rank * 16 * r_lo)
    w = words.reshape(-1).long() & 0xFFFFFFFF
    tile, t = steps[:, None] // 512, steps[:, None] % 512
    base = tile * tile_words + cw0
    e = (t + 1) * rate
    wb = (e - 1) >> 5
    start = init.reshape(-1)[perm].long() & 0xFFFFFFFF if int(has_init.reshape(())) else torch.zeros_like(perm)
    prior = torch.where(tile > 0, w[(base - tile_words + 16 * rate - 1).clamp(min=0)], start)
    before = torch.where(wb > 0, w[(base + wb - 1).clamp(min=0)], prior)
    return (((before << 32) | w[base + wb]) >> (32 * (wb + 1) - e)) & 0x3FFF


def gather_rows(ids, rows, cols, native, reference):
    """Return BF16 rows ``ids`` of a resident [rows, cols] vocabulary as [*ids.shape, cols].

    Out-of-range IDs (outside ``[0, rows)``) produce zero BF16 rows and read no weight planes on
    both CPU and GPU, with one native launch (RDNA Wave32 or CUDA fused window) and zero device
    assertion kernels on GPU.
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
