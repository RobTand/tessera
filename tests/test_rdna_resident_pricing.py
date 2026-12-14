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

from _rdna_units import channel_unit as _channel_unit, live_rdna as _live_rdna, lut_unit as _lut_unit, table_sha256
from tessera import manifest, rdna_regdirect, rdna_regdirect_a4, rdna_regdirect_bf16
from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_T2, NVFP4_T2
from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS
from tessera.resident_pricing import (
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


def test_rdna_pricing_leaf_constants_match_owners():
    from tessera import resident_pricing
    assert resident_pricing.SCALE_GROUP_KS == manifest.SCALE_GROUP_KS
    assert RDNA_PRICING_PLATFORMS == RDNA_REGDIRECT_PLATFORMS
    assert _NVFP4_T2 == NVFP4_T2


@pytest.mark.parametrize("family,unit,rd,repack", [
    ("TESSERA_FP8", "e4m3", rdna_regdirect, rdna_regdirect.repack_e4m3_stack),
    ("TESSERA_BF16", "value", rdna_regdirect_bf16, rdna_regdirect_bf16.repack_bf16_stack),
])
def test_window_stack_charges_one_seed_per_column(family, unit, rd, repack):
    rates = (4,) * 16 + (2,) * 16
    rows, e, p, g = 130, 2, 2, 2
    pair = [_channel_unit(rows, len(rates), family=unit, rates=rates, seed=i) for i in range(p)]
    stack = repack([pair] * e)
    args = dict(projection_group="gate_up", experts=e, window_bits=14)
    priced = rdna_regdirect_stack_bytes(family, rows, rates, **args)
    assert priced == rd.resident_bytes(rows, rates, **args) == rd.prepared_bytes(stack)
    old = sum(t.nbytes for name, t in stack.named_tensors() if name != "seeds") + 128 * 3 * p * e * g
    assert old - priced == (128 * 3 - 32) * p * e * g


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


def test_a4_saves_all_seeds_after_tile_zero():
    rates = (1,) * 16 + (8,) * 16
    unit = _lut_unit(192, 32, rates=rates, window_bits=10)
    wire = rdna_regdirect_a4.repack_a4_stack([(unit, unit)] * 3)
    opts = dict(projection_group="gate_up", experts=3, window_bits=10)
    actual = rdna_regdirect_a4.prepared_bytes(wire)
    assert actual == rdna_regdirect_a4.resident_bytes(192, rates, **opts)
    assert actual == rdna_regdirect_stack_bytes("TESSERA_NVFP4", 192, rates, **opts)
    old = 64 * 3 * 2 * 3 * (9 + 2) + 4 * 3 * 5 + 8 * 4 + 3 * 2 * (1024 + 20)
    assert old - actual == 32 * (3 - 1) * 2 * 3 * 2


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
             "rates": rates_gu[e], "window_bits": 14, "table_sha256": table_sha256(unit)}
            for e in range(experts) for role, unit in (("gate_proj", g[e]), ("up_proj", u[e]))
        ] + [
            {"expert": e, "group": "w2", "projection": "down_proj", "rows": 64, "cols": 64,
             "rates": rates_dn[e], "window_bits": 14, "table_sha256": table_sha256(d[e])}
            for e in range(experts)
        ]
        from tessera.table_plan import rdna_routed_table_plan, rdna_table_bank_plan

        priced_units, priced_stack = rdna_routed_stack_resident_bytes(
            pub_family, experts, layouts, backend=platform, activation_contract=contract,
            table_plan=rdna_table_bank_plan if family == "e2m1" else rdna_routed_table_plan,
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
    from tessera import rdna_quant, rdna_window

    csrc = Path(__file__).resolve().parents[1] / "src" / "tessera" / "serving" / "csrc"
    # Derive the complete RDNA .cu/.cuh set from all five loader modules (Rule 3).
    names: set[str] = set(rdna_quant._RDNA_PREFIX_BY_ENTRY) | set(rdna_quant._QUANT_SOURCES)
    for fn in (rdna_window._load, rdna_regdirect._extension, rdna_regdirect_bf16._extension, rdna_regdirect_a4._extension):
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith((".cu", ".cuh")):
                names.add(node.value)
    assert len(names) >= 12, f"expected all RDNA .cu/.cuh sources, got {sorted(names)}"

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


def test_a4_indexed_bank_and_scale_padding():
    rates = (4,) * 64
    a, b = (_lut_unit(66, 64, rates=rates, window_bits=10, seed=i) for i in range(2))
    for half in (16, 32, 64):
        from dataclasses import replace
        stack = [(replace(u, half=half, scale_plane=u.scale_plane[:33 * (64 // half)]),) for u in (a, b, a)]
        wire = rdna_regdirect_a4.repack_a4_stack(stack, table_index=(0, 1, 0), table_experts=2)
        opts = dict(projection_group="down", experts=3, window_bits=10, half=half, table_experts=2, table_index=True)
        actual = rdna_regdirect_a4.prepared_bytes(wire)
        assert wire.scale_plane.nbytes == 3 * 2 * 32 * (64 // half)
        assert wire.table_index.nbytes == 12
        assert actual == rdna_regdirect_a4.resident_bytes(66, rates, **opts)
        assert actual == rdna_regdirect_stack_bytes("TESSERA_NVFP4", 66, rates, **opts)
