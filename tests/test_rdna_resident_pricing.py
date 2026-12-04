"""Per-platform RDNA resident pricing proofs (priced(platform) == served(platform)).

Covers:
1. Leaf constant parity between pure-stdlib ``resident_pricing`` and
   ``rdna_regdirect_launch`` / ``metadata``.
2. Exact byte agreement between ``resident_pricing.rdna_regdirect_stack_bytes``
   and the three standalone kernel ``resident_bytes()`` formulas across uniform
   and mixed-rate schedules, shared table axes, and window widths 10..14.
3. Exact CPU and live ``gfx1151``/``gfx1201`` parity against real repacked
   ``PreparedRdnaWindowDenseModule``, ``PreparedRdnaA4DenseModule``,
   ``ResidentRdnaWindowMoE``, and ``ResidentRdnaA4MoE`` owners across all
   eight RDNA serving paths (BF16, FP8 T1/T2, NVFP4 T1 x dense & routed).
"""
from __future__ import annotations

import pytest
import torch

from tessera import kernel_window_gemv as kg
from tessera import rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
from tessera.compact_prep import WindowLutUnit
from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_T2, NVFP4_T2
from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS
from tessera.resident_pricing import (
    NATIVE_WINDOW_BITS,
    RDNA_PRICING_PLATFORMS,
    RDNA_TILE_ROWS,
    _NVFP4_T2,
    rdna_dense_resident_bytes,
    rdna_regdirect_stack_bytes,
    rdna_routed_stack_resident_bytes,
)
from tessera.serving import rdna_a4_dispatch as rd_a4
from tessera.serving import rdna_target as rd_target
from tessera.serving import rdna_window_dispatch as rd_win
from tessera.serving.backend import probed_platform_token
from window_pack_reference import pack_bitstream


def _channel_unit(rows: int, cols: int, *, family: str, rates, window_bits: int = NATIVE_WINDOW_BITS,
                  seed: int = 0, device: torch.device = torch.device("cpu")) -> kg.WindowGemvUnit:
    gen = torch.Generator().manual_seed(seed)
    codes = torch.zeros((rows, cols), dtype=torch.int64)
    for col, rate in enumerate(rates):
        codes[:, col] = torch.randint(0, 1 << int(rate), (rows,), generator=gen, dtype=torch.int64)
    rep = pack_bitstream(codes, list(rates))
    size = 1 << window_bits
    scale = (0.1 + 0.05 * torch.rand(rows, generator=gen, dtype=torch.float32)).contiguous()
    init = torch.randint(0, size, (cols,), generator=gen, dtype=torch.int32)
    if device.type != "cpu":
        rep = rep.to(device)
        scale = scale.to(device)
        init = init.to(device)
    if family == "value":
        table = (torch.randn(size, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        if device.type != "cpu":
            table = table.to(device)
        return kg.WindowGemvUnit(
            rep=rep, table=table, scale=scale, window_bits=window_bits, plan=kg.Plan(),
            family="value", initial_state=init, row_offset=0,
        )
    codes_of_state = torch.randint(0, 256, (size,), generator=gen, dtype=torch.uint8)
    native = torch.arange(256, dtype=torch.uint8)
    table = torch.zeros(size, dtype=torch.bfloat16)
    if device.type != "cpu":
        codes_of_state = codes_of_state.to(device)
        native = native.to(device)
        table = table.to(device)
    return kg.WindowGemvUnit(
        rep=rep, table=table, scale=scale,
        window_bits=window_bits, plan=kg.Plan(),
        codes_of_state=codes_of_state, native=native,
        family="e4m3", initial_state=init, row_offset=0,
    )


def _lut_unit(rows: int, cols: int, *, rates, window_bits: int = NATIVE_WINDOW_BITS,
              global_scale: float = 0.5, seed: int = 0,
              device: torch.device = torch.device("cpu")) -> WindowLutUnit:
    gen = torch.Generator().manual_seed(seed)
    pair_rows = rows // 2
    codes = torch.zeros((pair_rows, cols), dtype=torch.int64)
    for col, rate in enumerate(rates):
        codes[:, col] = torch.randint(0, 1 << int(rate), (pair_rows,), generator=gen, dtype=torch.int64)
    rep = pack_bitstream(codes, list(rates))
    size = 1 << window_bits
    table = torch.randint(0, 256, (size,), generator=gen, dtype=torch.uint8)
    scale_plane = torch.randint(0, 256, ((cols // 16) * pair_rows,), generator=gen, dtype=torch.uint8)
    scale_lut = torch.randint(16, 80, (16,), generator=gen, dtype=torch.uint8)
    init = torch.randint(0, size, (cols,), generator=gen, dtype=torch.int32)
    unit = WindowLutUnit(
        rep=rep, codes=table, scale_plane=scale_plane, scale_lut=scale_lut,
        global_scale=float(global_scale), window_bits=window_bits,
        rows=rows, cols=cols, arity=2, half=16, initial_state=init, row_offset=0,
    )
    if device.type == "cpu":
        return unit
    return WindowLutUnit(
        rep=rep.to(device), codes=table.to(device), scale_plane=scale_plane.to(device),
        scale_lut=scale_lut.to(device), global_scale=float(global_scale), window_bits=window_bits,
        rows=rows, cols=cols, arity=2, half=16, initial_state=init.to(device), row_offset=0,
    )


def _live_rdna() -> str:
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
        pytest.skip("requires live ROCm gfx1151 or gfx1201")
    token = probed_platform_token(torch.device("cuda:0"), torch)
    if token not in RDNA_REGDIRECT_PLATFORMS:
        pytest.skip(f"requires live ROCm gfx1151 or gfx1201, got {token}")
    return token


def test_rdna_pricing_leaf_constants_match_owners():
    assert RDNA_PRICING_PLATFORMS == RDNA_REGDIRECT_PLATFORMS
    assert _NVFP4_T2 == NVFP4_T2


def test_rdna_stack_pricing_matches_all_three_kernel_formulas():
    schedules = [
        (3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16,
        (4,) * 16 + (2,) * 16 + (6,) * 16 + (3,) * 16,
        (2,) * 16 + (7,) * 16 + (1,) * 16 + (8,) * 16,
    ]
    for platform in sorted(RDNA_REGDIRECT_PLATFORMS):
        for rows in (32, 64, 96, 130):
            for proj in ("down", "gate_up"):
                for wb in (10, 12, 14):
                    for te, pt in ((None, None), (1, 1), (0, 1)):
                        for family, ref_fn in (
                            ("TESSERA_BF16", rdna_regdirect_bf16.resident_bytes),
                            ("TESSERA_FP8", rdna_regdirect.resident_bytes),
                            ("TESSERA_NVFP4", rdna_regdirect_a4.resident_bytes),
                        ):
                            got = rdna_regdirect_stack_bytes(
                                family, rows, schedules, projection_group=proj, window_bits=wb,
                                experts=len(schedules), table_experts=te, tables_per_expert=pt,
                                backend=platform,
                            )
                            want = ref_fn(
                                rows, schedules, projection_group=proj, window_bits=wb,
                                experts=len(schedules), table_experts=te, tables_per_expert=pt,
                            )
                            assert got == want, (platform, family, rows, proj, wb, te, pt)


def _assert_served_equals_priced(device: torch.device, platform: str, *, warm=None):
    rates_a = (3,) * 16 + (5,) * 16 + (4,) * 16 + (2,) * 16
    rates_b = (4,) * 16 + (2,) * 16 + (6,) * 16 + (3,) * 16

    # Dense BF16 / FP8 T1 / FP8 T2 (multi-role, heterogeneous rows & rates)
    for family, pub_family, two_term, contract in (
        ("value", "TESSERA_BF16", False, BF16_ACTIVATION_CONTRACT),
        ("e4m3", "TESSERA_FP8", False, "fp8_per_token_dynamic"),
        ("e4m3", "TESSERA_FP8", True, FP8_T2),
    ):
        u0 = _channel_unit(64, 64, family=family, rates=rates_a, seed=11, device=device)
        u1 = _channel_unit(96, 64, family=family, rates=rates_b, seed=12, device=device)
        mod = rd_win.prepare_rdna_window_dense(
            [("q", u0), ("k", u1)], family=family, device=device, two_term=two_term, warm=warm,
        )
        roles = [
            {"rows": 64, "cols": 64, "rates": rates_a, "window_bits": 14, "tile_rows": RDNA_TILE_ROWS},
            {"rows": 96, "cols": 64, "rates": rates_b, "window_bits": 14, "tile_rows": RDNA_TILE_ROWS},
        ]
        # bf16_route / fp8_route also register a rows*4 FP32 row_scale/scale_b buffer.
        actual = mod.packed_bytes() + mod.row_scale().nbytes
        assert rdna_dense_resident_bytes(
            pub_family, 160, 64, roles, backend=platform, activation_contract=contract,
        ) == actual

    # Dense NVFP4 T1 (nvfp4_route deletes trellis_input_global_scale; no 4-byte scale tensor retained)
    a0 = _lut_unit(64, 64, rates=rates_a, global_scale=0.5, seed=21, device=device)
    a1 = _lut_unit(96, 64, rates=rates_b, global_scale=0.75, seed=22, device=device)
    mod_a4 = rd_a4.prepare_rdna_a4_dense(
        [("q", a0), ("k", a1)], device=device, input_global=1.25, warm=warm,
    )
    a4_roles = [
        {"rows": 64, "cols": 64, "rates": rates_a, "arity": 2, "half": 16,
         "window_bits": 14, "tile_rows": RDNA_TILE_ROWS},
        {"rows": 96, "cols": 64, "rates": rates_b, "arity": 2, "half": 16,
         "window_bits": 14, "tile_rows": RDNA_TILE_ROWS},
    ]
    assert rdna_dense_resident_bytes("TESSERA_NVFP4", 160, 64, a4_roles, backend=platform) == mod_a4.packed_bytes()

    # Routed MoE across BF16, FP8 T1, FP8 T2, NVFP4 T1 with per-expert mixed rates
    experts = 3
    rates_gu = [rates_a, rates_b, rates_a]
    rates_dn = [rates_b, rates_a, rates_b]
    for family, pub_family, two_term, contract in (
        ("value", "TESSERA_BF16", False, BF16_ACTIVATION_CONTRACT),
        ("e4m3", "TESSERA_FP8", False, "fp8_per_token_dynamic"),
        ("e4m3", "TESSERA_FP8", True, FP8_T2),
        ("e2m1", "TESSERA_NVFP4", False, "e2m1_group16_ue4m3_static"),
    ):
        if family == "e2m1":
            g = [_lut_unit(64, 64, rates=rates_gu[e], seed=30 + e, device=device) for e in range(experts)]
            u = [_lut_unit(64, 64, rates=rates_gu[e], seed=40 + e, device=device) for e in range(experts)]
            d = [_lut_unit(64, 64, rates=rates_dn[e], seed=50 + e, device=device) for e in range(experts)]
            owner = rd_a4.prepare_rdna_a4_moe_from_units(
                g, u, d, device=device, gs13=1.25, gs2=0.75, warm=warm,
            )
            expected_stack = 0
        else:
            g = [_channel_unit(64, 64, family=family, rates=rates_gu[e], seed=30 + e, device=device) for e in range(experts)]
            u = [_channel_unit(64, 64, family=family, rates=rates_gu[e], seed=40 + e, device=device) for e in range(experts)]
            d = [_channel_unit(64, 64, family=family, rates=rates_dn[e], seed=50 + e, device=device) for e in range(experts)]
            owner = rd_win.prepare_rdna_window_moe_from_units(
                g, u, d, family=family, device=device, two_term=two_term, warm=warm,
            )
            expected_stack = 4 * experts
        layouts = [
            {"expert": e, "group": "w13", "projection": role, "rows": 64, "cols": 64,
             "rates": rates_gu[e], "window_bits": 14}
            for e in range(experts) for role in ("gate_proj", "up_proj")
        ] + [
            {"expert": e, "group": "w2", "projection": "down_proj", "rows": 64, "cols": 64,
             "rates": rates_dn[e], "window_bits": 14}
            for e in range(experts)
        ]
        priced_units, priced_stack = rdna_routed_stack_resident_bytes(
            pub_family, experts, layouts, backend=platform, activation_contract=contract,
        )
        assert priced_units == owner.resident_bytes()
        assert priced_stack == expected_stack


def test_rdna_cpu_repacked_owners_match_resident_pricing(monkeypatch):
    monkeypatch.setattr(rd_target, "require_rdna_device", lambda dev, ctx="": "gfx1201")
    for platform in sorted(RDNA_REGDIRECT_PLATFORMS):
        _assert_served_equals_priced(torch.device("cpu"), platform, warm=lambda *_a: None)


def test_live_rdna_served_owners_match_resident_pricing():
    token = _live_rdna()
    _assert_served_equals_priced(torch.device("cuda:0"), token, warm=None)


def test_rdna_hip_sources_avoid_templated_const_data_ptr():
    """PyTorch 2.11 ROCm headers declare ``TensorBase::const_data_ptr<T>`` with an
    ``enable_if_t`` default template parameter that Clang ``hipcc`` mangles
    differently from GCC-built ``libtorch_cpu.so``, causing undefined-symbol
    failures at ``.so`` load. Keep RDNA HIP sources and headers on
    ``mutable_data_ptr<T>`` or untyped ``const_data_ptr()``.
    """
    import ast
    import inspect
    from pathlib import Path
    import re
    from tessera import rdna_quant

    csrc = Path(__file__).resolve().parents[1] / "src" / "tessera" / "serving" / "csrc"
    # Derive the complete RDNA .cu/.cuh set from the modules that load them (Rule 3).
    names: set[str] = set(rdna_quant._RDNA_PREFIX_BY_ENTRY) | set(rdna_quant._QUANT_SOURCES) | {"rdna_wmma.cuh"}
    for mod in (rdna_regdirect, rdna_regdirect_bf16, rdna_regdirect_a4):
        tree = ast.parse(inspect.getsource(mod._extension))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith((".cu", ".cuh")):
                names.add(node.value)
    assert len(names) >= 9, f"expected all RDNA .cu/.cuh sources, got {sorted(names)}"

    pattern = re.compile(r"\bconst_data_ptr\s*<")
    hits = []
    for name in sorted(names):
        text = (csrc / name).read_text()
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{name}:{lineno}: {line.strip()}")
    assert not hits, (
        "templated const_data_ptr<T> breaks Clang-vs-GCC PyTorch 2.11 ROCm linking:\n"
        + "\n".join(hits)
    )
