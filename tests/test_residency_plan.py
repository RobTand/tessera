"""Hand-computed load peaks and named offline refusals."""
from __future__ import annotations

import copy
import importlib
import json
import os
import subprocess
import sys
from collections import UserString

import pytest


@pytest.fixture
def planner():
    try:
        return importlib.import_module("tessera.residency_plan")
    except ModuleNotFoundError as exc:
        if exc.name != "tessera.residency_plan":
            raise
        pytest.fail("tessera.residency_plan is not published")


def spec(**tensors):
    return {"tensors": {name: {"shape": shape, "dtype": dtype}
                        for name, (shape, dtype) in tensors.items()}}


def allocation(name, tensor=None, *, ranks=(0,), start=0, stop=None, **extra):
    return {"id": name, "tensor": tensor or name, "ranks": list(ranks),
            "start": start, "stop": stop, **extra}


def plan(*allocations, capacities=(1000,), reserves=None):
    reserves = reserves or (0,) * len(capacities)
    return {"ranks": [{"capacity_bytes": c, "reserve_bytes": r}
                      for c, r in zip(capacities, reserves)],
            "allocations": list(allocations)}


def test_peak_includes_source_output_and_workspace(planner):
    structure = spec(weight=([4, 8], "bfloat16"), output=([4, 8], "uint8"),
                     scratch=([8], "float32"))
    placement = plan(allocation("source", "weight", stop=2),
                     allocation("output", start=1), allocation("scratch", start=1, stop=2),
                     capacities=(144,), reserves=(16,))
    original = copy.deepcopy((structure, placement))
    result = planner.plan_residency(structure, placement)
    rank = result["ranks"][0]
    assert rank["peak_bytes"] == 16 + 64 + 32 + 32 == 144
    assert rank["peak_step"] == 1
    assert rank["peak_allocations"] == {"source": 64, "output": 32, "scratch": 32}
    assert rank["final_bytes"] == 16 + 32 == 48
    assert rank["headroom_bytes"] == 0
    assert result["fits"] is True
    assert (structure, placement) == original


def test_rank_placement_and_row_column_shards(planner):
    structure = spec(rows=([6, 8], "float16"), cols=([4, 10], "float32"),
                     norm=([4], "float32"), draft=([5, 8], "bfloat16"))
    placement = plan(allocation("rows", ranks=(0, 1), shard_axis=0),
                     allocation("cols", ranks=(0, 1), shard_axis=1),
                     allocation("norm", ranks=(0, 1)), allocation("draft", ranks=(1,)),
                     capacities=(144, 224))
    ranks = planner.plan_residency(structure, placement)["ranks"]
    assert [r["peak_bytes"] for r in ranks] == [48 + 80 + 16, 48 + 80 + 16 + 80]


def test_lifetimes_are_half_open(planner):
    structure = spec(a=([10], "int64"), b=([10], "int64"))
    result = planner.plan_residency(structure, plan(allocation("a", stop=1),
                                                  allocation("b", start=1), capacities=(80,)))
    assert result["ranks"][0]["peak_bytes"] == 80
    assert result["ranks"][0]["peak_step"] == 0
    assert result["ranks"][0]["final_bytes"] == 80


def test_vocab_padding_counts_each_rank(planner):
    result = planner.plan_residency(spec(head=([65, 4], "bfloat16")),
                                    plan(allocation("head", ranks=(0, 1), shard_axis=0,
                                                    padding_multiple=64), capacities=(512, 512)))
    assert [r["peak_bytes"] for r in result["ranks"]] == [64 * 4 * 2] * 2


def test_capacity_refusal_names_every_rank_and_peak(planner):
    placement = plan(allocation("weight", ranks=(0, 1)), capacities=(63, 50), reserves=(1, 2))
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(weight=([4, 8], "bfloat16")), placement)
    report = caught.value.report
    assert report["fits"] is False
    assert [(r["rank"], r["code"], r["excess_bytes"]) for r in report["reasons"]] == [
        (0, "capacity_exceeded", 2), (1, "capacity_exceeded", 16)]
    assert report["ranks"][0]["peak_allocations"] == {"weight": 64}
    assert "rank 0" in str(caught.value) and "rank 1" in str(caught.value)


@pytest.mark.parametrize("dtype,width", [("bool", 1), ("uint8", 1), ("int8", 1),
    ("float8_e4m3fn", 1), ("float8_e5m2", 1), ("uint16", 2), ("int16", 2),
    ("float16", 2), ("bfloat16", 2), ("uint32", 4), ("int32", 4), ("float32", 4),
    ("uint64", 8), ("int64", 8), ("float64", 8)])
def test_dtype_bytes_and_scalar_shape(planner, dtype, width):
    report = planner.plan_residency(spec(value=([], dtype)), plan(allocation("value")))
    assert report["ranks"][0]["peak_bytes"] == width


def test_native_dense_uses_rank_local_padding_and_tables(planner):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS}
    expected = TILE_ROWS * 32 * 4 // 8 + (1 << NATIVE_WINDOW_BITS) + 256 + 32 * 4 + 16 + 32 * 8 + 32 * 4
    placement = plan(allocation("dense", ranks=(0, 1), shard_axis=0, storage=storage),
                     capacities=(expected, expected))
    report = planner.plan_residency(spec(dense=([64, 32], "bfloat16")), placement)
    # Each rank has 32 rows. The compact loader pads these rows to its row tile.
    assert [r["peak_bytes"] for r in report["ranks"]] == [expected] * 2
    assert expected == 25360


class _StrSub(str):
    pass


@pytest.mark.parametrize("backend", [
    "rocm", None, True, False, "", " cuda ", "CUDA",
    pytest.param(UserString("cuda"), id="user-string"),
    pytest.param(_StrSub("cuda"), id="str-subclass"),
])
def test_native_storage_prices_only_the_declared_supported_backend(planner, backend):
    storage = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": 14, "tile_rows": 512}
    inventory = spec(weight=([64, 32], "bfloat16"))
    placement = plan(allocation("weight", storage=storage), capacities=(25616,))
    expected = planner.plan_residency(inventory, placement)
    storage["backend"] = backend
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(inventory, placement)
    reason, = caught.value.report["reasons"]
    assert reason["code"] == "invalid_storage"
    assert reason["field"] == "plan.allocations[0].storage.backend"
    assert f"backend {backend!r}" in reason["message"]
    storage["backend"] = "cuda"
    assert planner.plan_residency(inventory, placement) == expected


@pytest.mark.parametrize("table_dtype,element_bytes", [("uint8", 1), ("float16", 2)])
def test_native_routed_slices_rates_in_placement_order(planner, table_dtype, element_bytes):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "routed_window", "family": "TESSERA_FP8", "rates": [3] * 32 + [5] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS, "table_dtype": table_dtype}

    def expected(rate):
        unit = TILE_ROWS * 32 * rate // 8 + 64 * 4 + 32 * 4 + 4
        tables = (1 << NATIVE_WINDOW_BITS) * element_bytes + 4 * 8 + 4 * 12
        return 2 * (unit + tables) + 2 * 4 + 2 * 4

    placement = plan(allocation("experts", ranks=(1, 0), shard_axis=2, storage=storage),
                     allocation("inverse", ranks=(0, 1)), allocation("counters", ranks=(0, 1)),
                     capacities=(expected(5), expected(3)))
    inventory = spec(experts=([2, 64, 64], "bfloat16"), inverse=([2], "int32"), counters=([1, 2], "int32"))
    report = planner.plan_residency(inventory, placement)
    assert [row["peak_bytes"] for row in report["ranks"]] == [expected(5), expected(3)]


def test_native_a4_uses_shared_accountant(planner):
    from tessera.resident_pricing import E2M1_TAIL_TUPLES
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "dense_a4", "rates": [2] * 256, "arity": 2, "half": 16,
               "window_bits": 14, "tile_rows": TILE_ROWS}
    # 16 tuples are held in one item of the cut last tile (tessera#2696).
    expected = 4 + E2M1_TAIL_TUPLES * 256 * 2 // 8 + 16384 + 256 + 16 + 1024 + 64 + 4 + 4 + 32
    report = planner.plan_residency(spec(weight=([32, 256], "bfloat16")),
        plan(allocation("weight", storage=storage), capacities=(expected,)))
    assert report["ranks"][0]["peak_bytes"] == expected


@pytest.mark.parametrize("retired", ["memory", "lut_entries"])
def test_native_a4_refuses_the_retired_tcq_fields(planner, retired):
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "dense_a4", "rates": [2] * 256, "arity": 2, "half": 16,
               "window_bits": 14, "tile_rows": TILE_ROWS, retired: 1}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(weight=([32, 256], "bfloat16")),
                               plan(allocation("weight", storage=storage)))
    reason = caught.value.report["reasons"][0]
    assert reason["code"] == "unknown_field"
    assert reason["field"].endswith("." + retired)


def test_empty_inventory_has_only_reserve(planner):
    report = planner.plan_residency(spec(), plan(capacities=(30,), reserves=(30,)))
    assert report["ranks"][0]["peak_bytes"] == report["ranks"][0]["final_bytes"] == 30


@pytest.mark.parametrize("change,code", [
    (lambda s,p: s["tensors"]["x"].update(dtype="mystery"), "unknown_dtype"),
    (lambda s,p: s["tensors"]["x"].update(shape=[0, 8]), "invalid_shape"),
    (lambda s,p: s["tensors"]["x"].update(shape=[True, 8]), "invalid_shape"),
    (lambda s,p: p["allocations"][0].update(tensor="missing"), "unknown_tensor"),
    (lambda s,p: p["allocations"][0].update(ranks=[0, 0]), "invalid_placement"),
    (lambda s,p: p["allocations"][0].update(ranks=[1]), "invalid_placement"),
    (lambda s,p: p["allocations"][0].update(ranks=[]), "invalid_placement"),
    (lambda s,p: p["allocations"][0].update(shard_axis=2), "invalid_placement"),
    (lambda s,p: p["allocations"][0].update(padding_multiple=64), "invalid_placement"),
    (lambda s,p: p["allocations"][0].update(start=-1), "invalid_lifetime"),
    (lambda s,p: p["allocations"][0].update(stop=0), "invalid_lifetime"),
    (lambda s,p: p["allocations"].append(copy.deepcopy(p["allocations"][0])), "duplicate_allocation"),
    (lambda s,p: p["allocations"].clear(), "unplaced_tensor"),
    (lambda s,p: p["ranks"][0].update(capacity_bytes=1.5), "invalid_budget"),
    (lambda s,p: p["ranks"][0].update(reserve_bytes=-1), "invalid_budget"),
    (lambda s,p: p["allocations"][0].update(storag={}), "unknown_field"),
    (lambda s,p: p["allocations"][0].update(storage={"kind":"mystery"}), "unknown_storage"),
])
def test_input_refusals_name_the_field(planner, change, code):
    structure, placement = spec(x=([4, 8], "float16")), plan(allocation("x"))
    change(structure, placement)
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(structure, placement)
    reason = caught.value.report["reasons"][0]
    assert reason["code"] == code
    assert reason["field"]


def test_nondivisible_shard_refuses_before_price(planner):
    with pytest.raises(planner.ResidencyRefusal, match="shard_axis"):
        planner.plan_residency(spec(x=([3, 8], "float16")),
                              plan(allocation("x", ranks=(0, 1), shard_axis=0), capacities=(99, 99)))


def test_missing_native_layout_refuses(planner):
    with pytest.raises(planner.ResidencyRefusal, match="rates"):
        planner.plan_residency(spec(x=([32, 32], "float16")),
                              plan(allocation("x", storage={"kind": "dense_window"})))


def test_cli_fit_and_capacity_refusal(planner, tmp_path):
    structure_path, plan_path = tmp_path / "structure.json", tmp_path / "plan.json"
    structure_path.write_text(json.dumps(spec(x=([4, 8], "bfloat16"))))
    command = [sys.executable, "-m", "tessera.residency_plan", "--structure-spec", str(structure_path),
               "--plan", str(plan_path)]
    environment = {**os.environ, "PYTHONPATH": "src"}
    for capacity, exit_code in [(64, 0), (63, 2)]:
        plan_path.write_text(json.dumps(plan(allocation("x"), capacities=(capacity,))))
        result = subprocess.run(command, env=environment, text=True, capture_output=True)
        assert result.returncode == exit_code, result.stderr
        report = json.loads(result.stdout)
        assert report["ranks"][0]["peak_bytes"] == 64
        assert report["fits"] is (exit_code == 0)


@pytest.mark.parametrize("kind", ["dense_window", "dense_a4"])
def test_oversized_native_table_refuses_by_name(planner, kind):
    from tessera.manifest import WINDOW_BITS_MAX
    from tessera.window_geometry import TILE_ROWS
    columns = 32 if kind == "dense_window" else 256
    storage = {"kind": kind, "rates": [2] * columns,
               "window_bits": WINDOW_BITS_MAX + 1, "tile_rows": TILE_ROWS}
    if kind == "dense_window":
        storage["family"] = "TESSERA_FP8"
    else:
        storage.update(arity=2, half=16)
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(x=([32, columns], "bfloat16")),
                              plan(allocation("x", storage=storage)))
    assert caught.value.report["reasons"][0]["code"] == "invalid_storage"
    assert caught.value.report["reasons"][0]["field"].endswith(".window_bits")


def test_import_needs_no_tensor_runtime(planner):
    code = "import sys; import tessera.residency_plan; assert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": "src"},
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr



@pytest.mark.parametrize("kind", ["dense_window", "routed_window"])
@pytest.mark.parametrize("tile_rows", [64, 1024])
def test_native_tile_geometry_refuses_before_pricing(planner, kind, tile_rows):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    shape = [64, 32] if kind == "dense_window" else [2, 64, 32]
    storage = {"kind": kind, "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": tile_rows}
    if kind == "routed_window":
        storage["table_dtype"] = "uint8"
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(x=(shape, "bfloat16")),
                              plan(allocation("x", storage=storage), capacities=(100000,)))
    reason = caught.value.report["reasons"][0]
    assert reason["code"] == "invalid_storage"
    assert reason["field"].endswith(".tile_rows")


def test_routed_rate_wider_than_window_refuses(planner):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "routed_window", "family": "TESSERA_FP8",
               "rates": [NATIVE_WINDOW_BITS + 1] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS, "table_dtype": "uint8"}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(x=([2, 64, 32], "bfloat16")),
                              plan(allocation("x", storage=storage), capacities=(100000,)))
    reason = caught.value.report["reasons"][0]
    assert reason["code"] == "invalid_storage"
    assert reason["field"].endswith(".rates")
    assert f"{NATIVE_WINDOW_BITS + 1}" in reason["message"]
    assert f"{NATIVE_WINDOW_BITS}-bit window" in reason["message"]



@pytest.mark.parametrize("rows,expected", [(31, 25352), (512, 29200), (513, 37400)])
def test_dense_row_padding_matches_loader_tiles(planner, rows, expected):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS}
    report = planner.plan_residency(spec(x=([rows, 32], "bfloat16")),
                                    plan(allocation("x", storage=storage), capacities=(expected,)))
    assert report["ranks"][0]["peak_bytes"] == expected


def test_dense_loader_padding_refuses_the_old_small_capacity(planner):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    storage = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(x=([64, 32], "bfloat16")),
                              plan(allocation("x", ranks=(0, 1), shard_axis=0, storage=storage),
                                   capacities=(18192, 18192)))
    assert [rank["peak_bytes"] for rank in caught.value.report["ranks"]] == [25360, 25360]
    assert [reason["excess_bytes"] for reason in caught.value.report["reasons"]] == [7168, 7168]



@pytest.mark.parametrize("kind,invalid,expected", [
    ("dense_window", None, 25360), ("routed_window", None, 50088),
    ("dense_window", "tile_rows", None), ("routed_window", "rates", None),
    ("dense_window", "window_bits", None), ("routed_window", "window_bits", None),
])
def test_native_plan_and_refusal_use_only_stdlib(planner, kind, invalid, expected):
    from pathlib import Path
    storage = {"kind": kind, "family": "TESSERA_FP8", "rates": [4] * 32,
               "window_bits": 14, "tile_rows": 512}
    shape = [32, 32] if kind == "dense_window" else [2, 64, 32]
    if kind == "routed_window":
        storage["table_dtype"] = "uint8"
    if invalid == "tile_rows":
        storage["tile_rows"] = 64
    elif invalid == "rates":
        storage.update(rates=[15] * 32)
    elif invalid == "window_bits":
        storage["window_bits"] = 12
    payload = json.dumps([spec(x=(shape, "bfloat16")),
                          plan(allocation("x", storage=storage), capacities=(100000,))])
    source = str(Path(__file__).resolve().parents[1] / "src")
    code = f"""
import json
import sys
sys.path.insert(0, {source!r})
from tessera.residency_plan import ResidencyRefusal, plan_residency
structure, placement = json.loads({payload!r})
try:
    report = plan_residency(structure, placement)
except ResidencyRefusal as exc:
    report = exc.report
assert 'torch' not in sys.modules
print(json.dumps(report))
"""
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    if invalid is None:
        assert report["fits"] is True
        assert report["ranks"][0]["peak_bytes"] == expected
    else:
        assert report["fits"] is False
        assert report["reasons"][0]["code"] == "invalid_storage"
        assert report["reasons"][0]["field"].endswith("." + invalid)


@pytest.mark.parametrize("kind,family", [
    ("dense_window", "TESSERA_BF16"),
    ("dense_window", "TESSERA_FP8"),
    ("routed_window", "TESSERA_BF16"),
    ("routed_window", "TESSERA_FP8"),
    ("dense_a4", None),
])
@pytest.mark.parametrize("window_bits", [12, 14, 15])
def test_native_window_storage_requires_native_window_bits(planner, kind, family, window_bits):
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS
    if kind == "dense_a4":
        shape = [32, 256]
        storage = {"kind": "dense_a4", "rates": [2] * 256, "arity": 2, "half": 16,
                   "window_bits": window_bits, "tile_rows": TILE_ROWS}
    elif kind == "dense_window":
        shape = [64, 32]
        storage = {"kind": "dense_window", "family": family, "rates": [4] * 32,
                   "window_bits": window_bits, "tile_rows": TILE_ROWS}
    else:
        shape = [2, 64, 32]
        storage = {"kind": "routed_window", "family": family, "rates": [4] * 32,
                   "window_bits": window_bits, "tile_rows": TILE_ROWS,
                   "table_dtype": "bfloat16" if family == "TESSERA_BF16" else "uint8"}
    if window_bits == NATIVE_WINDOW_BITS:
        report = planner.plan_residency(spec(x=(shape, "bfloat16")),
                                        plan(allocation("x", storage=storage), capacities=(1_000_000,)))
        assert report["fits"] is True
        assert report["ranks"][0]["peak_bytes"] > 0
    else:
        with pytest.raises(planner.ResidencyRefusal) as caught:
            planner.plan_residency(spec(x=(shape, "bfloat16")),
                                   plan(allocation("x", storage=storage), capacities=(1_000_000,)))
        reason = caught.value.report["reasons"][0]
        assert reason["code"] == "invalid_storage"
        assert reason["field"].endswith(".window_bits")
        assert str(NATIVE_WINDOW_BITS) in reason["message"]


def test_rdna_native_storage_pricing_and_refusals(planner):
    from pathlib import Path
    from tessera.resident_pricing import RDNA_PRICING_PLATFORMS, RDNA_TILE_ROWS, rdna_regdirect_stack_bytes

    rates = [3] * 16 + [5] * 16
    for platform in sorted(RDNA_PRICING_PLATFORMS):
        # Dense BF16 / FP8 (includes rows * 4 route scale buffer)
        for family in ("TESSERA_BF16", "TESSERA_FP8"):
            storage = {"kind": "dense_window", "family": family, "rates": rates,
                       "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": platform}
            expected = 64 * 4 + rdna_regdirect_stack_bytes(
                family, 64, rates, projection_group="down", window_bits=14, experts=1, backend=platform)
            report = planner.plan_residency(spec(w=([64, 32], "bfloat16")),
                                            plan(allocation("w", storage=storage), capacities=(expected,)))
            assert report["fits"] is True
            assert report["ranks"][0]["peak_bytes"] == expected

        # Dense A4 (no static scale tensor retained on RDNA)
        a4_storage = {"kind": "dense_a4", "rates": rates, "arity": 2, "half": 16,
                      "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": platform}
        expected_a4 = rdna_regdirect_stack_bytes(
            "TESSERA_NVFP4", 64, rates, projection_group="down", window_bits=14, experts=1, backend=platform)
        report = planner.plan_residency(spec(w=([64, 32], "bfloat16")),
                                        plan(allocation("w", storage=a4_storage), capacities=(expected_a4,)))
        assert report["ranks"][0]["peak_bytes"] == expected_a4

        # Routed stacks across all 3 families (down and gate_up)
        for family, table_dtype, group in (
            ("TESSERA_BF16", "bfloat16", "gate_up"),
            ("TESSERA_FP8", "uint8", "down"),
            ("TESSERA_NVFP4", "uint8", "gate_up"),
        ):
            r_storage = {"kind": "routed_window", "family": family, "rates": rates,
                         "window_bits": 14, "tile_rows": RDNA_TILE_ROWS,
                         "table_dtype": table_dtype, "projection_group": group, "backend": platform}
            expected_r = rdna_regdirect_stack_bytes(
                family, 64, rates, projection_group=group, window_bits=14, experts=2, backend=platform)
            report = planner.plan_residency(spec(e=([2, 64, 32], "bfloat16")),
                                            plan(allocation("e", storage=r_storage), capacities=(expected_r,)))
            assert report["ranks"][0]["peak_bytes"] == expected_r

    # CUDA tile_rows (512) is refused on RDNA; non-16-group rates are refused on RDNA; gfx1100 refused.
    bad_tile = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": rates,
                "window_bits": 14, "tile_rows": 512, "backend": "gfx1201"}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(w=([64, 32], "bfloat16")), plan(allocation("w", storage=bad_tile)))
    assert caught.value.report["reasons"][0]["field"].endswith(".tile_rows")

    bad_rates = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": [3, 4] * 16,
                 "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": "gfx1201"}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(w=([64, 32], "bfloat16")), plan(allocation("w", storage=bad_rates)))
    assert caught.value.report["reasons"][0]["field"].endswith(".rates")

    # Column-sharding a 48-col RDNA dense_window across 2 ranks yields 24-col shards
    # (not divisible by 16); the planner must fail closed rather than silently pricing
    # tile_rows=64 on the CUDA/Triton fallback formula.
    sharded_rdna = {"kind": "dense_window", "family": "TESSERA_BF16", "rates": [4] * 48,
                    "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": "gfx1201"}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(
            spec(w=([64, 48], "bfloat16")),
            plan(allocation("w", shard_axis=1, ranks=(0, 1), storage=sharded_rdna),
                 capacities=(100000, 100000)),
        )
    assert caught.value.report["reasons"][0]["code"] == "invalid_storage"
    assert "tile_rows=512" in caught.value.report["reasons"][0]["message"]

    for bad_backend in ("gfx1100", "GFX1201", UserString("gfx1201"), _StrSub("gfx1201")):
        bad_b = {"kind": "dense_window", "family": "TESSERA_FP8", "rates": rates,
                 "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": bad_backend}
        with pytest.raises(planner.ResidencyRefusal) as caught:
            planner.plan_residency(spec(w=([64, 32], "bfloat16")), plan(allocation("w", storage=bad_b)))
        assert caught.value.report["reasons"][0]["field"].endswith(".backend")

    # Stdlib-only execution under -I -S (no torch import).
    payload = json.dumps([
        spec(w=([64, 32], "bfloat16")),
        plan(allocation("w", storage={"kind": "dense_window", "family": "TESSERA_FP8", "rates": rates,
                                      "window_bits": 14, "tile_rows": RDNA_TILE_ROWS, "backend": "gfx1201"}),
             capacities=(100000,)),
    ])
    source = str(Path(__file__).resolve().parents[1] / "src")
    code = f"""
import json, sys
sys.path.insert(0, {source!r})
from tessera.residency_plan import plan_residency
structure, placement = json.loads({payload!r})
report = plan_residency(structure, placement)
assert 'torch' not in sys.modules
print(json.dumps(report))
"""
    res = subprocess.run([sys.executable, "-I", "-S", "-c", code], text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["fits"] is True


@pytest.mark.parametrize("cols,field", [(128, "native_library"), (64, "lane")])
def test_dense_refusal_field_survives_message_change(planner, monkeypatch, cols, field):
    price = planner.dense_resident_bytes_resident_mode

    def reworded(*args, **kwargs):
        try:
            return price(*args, **kwargs)
        except ValueError as exc:
            exc.args = ("cannot price this role",)
            raise

    monkeypatch.setattr(planner, "dense_resident_bytes_resident_mode", reworded)
    storage = dict(kind="dense_window", family="TESSERA_FP8", lane="fused", rates=[4] * cols,
                   window_bits=14, tile_rows=512)
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(dense=([128, cols], "bfloat16")), plan(allocation("dense", storage=storage)))
    assert caught.value.report["reasons"][0]["field"].endswith("." + field)


@pytest.mark.parametrize("family,native_library,elem_bytes", [
    ("TESSERA_FP8", "e4m3mma", 1),
    ("TESSERA_FP8", "e4m3", 2),
    ("TESSERA_BF16", "value", 2),
])
def test_native_dense_fused_prices_library_table_width_and_refuses_omission(
        planner, family, native_library, elem_bytes):
    from pathlib import Path
    from tessera.serving_parts import NATIVE_WINDOW_BITS
    from tessera.window_geometry import TILE_ROWS

    cols = 256
    storage = {"kind": "dense_window", "family": family, "rates": [4] * cols,
               "window_bits": NATIVE_WINDOW_BITS, "tile_rows": TILE_ROWS,
               "native_library": native_library}
    # Sharded on axis 0 across 2 ranks: 64 rows x 256 cols per rank -> LANE_FUSED.
    per_rank = (
        64 * 4                              # route row_scale / scale_b
        + TILE_ROWS * cols * 4 // 8         # words
        + 64 * 4 + cols * 4 + 4             # wscale, init, fused_has_init
        + 32 + (cols // 32) * 12 * 4        # fused_runs, fused_bdesc
        + (1 << NATIVE_WINDOW_BITS) * elem_bytes
    )
    placement = plan(allocation("dense", ranks=(0, 1), shard_axis=0, storage=storage),
                     capacities=(per_rank, per_rank))
    report = planner.plan_residency(spec(dense=([128, cols], "bfloat16")), placement)
    assert [r["peak_bytes"] for r in report["ranks"]] == [per_rank] * 2

    # Omitting native_library on a fused-eligible CUDA dense_window fails closed.
    missing = {k: v for k, v in storage.items() if k != "native_library"}
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(spec(dense=([128, cols], "bfloat16")),
                               plan(allocation("dense", storage=missing), capacities=(per_rank * 2,)))
    reason = caught.value.report["reasons"][0]
    assert reason["code"] == "invalid_storage"
    assert reason["field"].endswith(".native_library")

    # Explicit lane="triton" models TESSERA_DENSE_FUSED=0 without requiring native_library.
    triton_storage = {**missing, "lane": "triton"}
    triton_table = (1 << NATIVE_WINDOW_BITS) * (2 if family == "TESSERA_BF16" else 1) + (
        256 if family == "TESSERA_FP8" else 0)
    expected_triton = 64 * 4 + TILE_ROWS * cols * 4 // 8 + triton_table + 64 * 4 + 16 + cols * 8
    triton_report = planner.plan_residency(
        spec(dense=([128, cols], "bfloat16")),
        plan(allocation("dense", ranks=(0, 1), shard_axis=0, storage=triton_storage),
             capacities=(expected_triton, expected_triton)),
    )
    assert [r["peak_bytes"] for r in triton_report["ranks"]] == [expected_triton] * 2

    # Column-sharding 256 -> 64 cols per rank drops below 128 cols: auto falls back to LANE_TRITON,
    # whereas forced lane="fused" refuses by name on .lane.
    col_triton = 128 * 4 + TILE_ROWS * 64 * 4 // 8 + triton_table + 128 * 4 + 16 + 64 * 8
    col_report = planner.plan_residency(
        spec(dense=([128, cols], "bfloat16")),
        plan(allocation("dense", ranks=(0, 1, 2, 3), shard_axis=1, storage=storage),
             capacities=(col_triton,) * 4),
    )
    assert [r["peak_bytes"] for r in col_report["ranks"]] == [col_triton] * 4
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(
            spec(dense=([128, cols], "bfloat16")),
            plan(allocation("dense", ranks=(0, 1, 2, 3), shard_axis=1,
                            storage={**storage, "lane": "fused"}),
                 capacities=(col_triton * 2,) * 4),
        )
    assert caught.value.report["reasons"][0]["field"].endswith(".lane")

    # Wrong-family native_library and bad lane refuse by field name.
    bad_lib = "value" if family == "TESSERA_FP8" else "e4m3mma"
    with pytest.raises(planner.ResidencyRefusal) as caught:
        planner.plan_residency(
            spec(dense=([128, cols], "bfloat16")),
            plan(allocation("dense", storage={**storage, "native_library": bad_lib}),
                 capacities=(per_rank * 2,)),
        )
    assert caught.value.report["reasons"][0]["field"].endswith(".native_library")

    # Stdlib-only execution under -I -S (no torch import).
    payload = json.dumps([
        spec(dense=([128, cols], "bfloat16")),
        plan(allocation("dense", ranks=(0, 1), shard_axis=0, storage=storage),
             capacities=(per_rank, per_rank)),
    ])
    source = str(Path(__file__).resolve().parents[1] / "src")
    code = f"""
import json, sys
sys.path.insert(0, {source!r})
from tessera.residency_plan import plan_residency
structure, placement = json.loads({payload!r})
report = plan_residency(structure, placement)
assert 'torch' not in sys.modules
print(json.dumps(report))
"""
    proc = subprocess.run([sys.executable, "-I", "-S", "-c", code], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert [r["peak_bytes"] for r in json.loads(proc.stdout)["ranks"]] == [per_rank] * 2


@pytest.mark.parametrize("family,dtype", [("TESSERA_BF16", "uint8"), ("TESSERA_FP8", "bfloat16")])
def test_cuda_routed_table_must_match_family(planner, family, dtype):
    storage = dict(kind="routed_window", family=family, rates=[4] * 512,
                   window_bits=14, tile_rows=512, table_dtype=dtype)
    with pytest.raises(planner.ResidencyRefusal, match="table_dtype"):
        planner.plan_residency(spec(w=([1, 512, 512], "bfloat16")),
                               plan(allocation("w", storage=storage), capacities=(200000,)))
