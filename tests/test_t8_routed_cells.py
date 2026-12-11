"""Admit R768 only on the base routed E4M3 cells.

The base-image TP2 receipt proves the current class decoder at R768.
The runtime twins retain their master scope.
The D41 slice remains kernel evidence, not a receipt allowance.
R640 and R1280-R2048 remain refused on the base cells; the export gate refuses
rungs above the attested routed E4M3 cells (R1300, R1536, R2048; v83 attested
R1280 on the sm_121 E4M3 T2 runtime cells).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tessera.serving.contract import (
    cell_covers_rung,
    format_entry,
    load_serving_contract,
)

E4M3 = "TESSERA_E4M3_K1"
BASE_IDS = (
    "tessera_e4m3_k1_routed_moe_sm121_decode_resident",
    "tessera_e4m3_k1_routed_moe_sm121_batch_resident",
)
TWIN_IDS = (
    "tessera_e4m3_k1_routed_moe_sm121_decode_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
    "tessera_e4m3_k1_routed_moe_sm121_batch_resident_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e",
)
CENSUS_RUNGS = [768, 832, 864, 896, 928, 944, 960, 1024, 1088]
REFUSED = (256, 640, 1280, 1300, 1536, 1792, 2048)
CENSUS = Path(__file__).resolve().parents[1] / "experiments" / "results" / "t8_d41_r768_census.json"


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def _cell(contract, cell_id):
    return next(c for c in contract["lane_eligibility"]["cells"] if c["id"] == cell_id)


def _row(contract):
    return next(e for e in contract["formats"] if e["family"] == E4M3)


def test_base_routed_cells_admit_table_3_from_their_served_image(contract):
    for cell_id in BASE_IDS:
        cell = _cell(contract, cell_id)
        assert cell["rungs_q256"] == CENSUS_RUNGS, cell_id
        assert cell["run_tables"] == [[3], [3, 4], [4], [4, 5]], cell_id


def test_covered_rungs_stop_below_768_and_above_1279(contract):
    row = _row(contract)
    for cell_id in BASE_IDS:
        cell = _cell(contract, cell_id)
        covered = [q for q in range(256, 2049) if cell_covers_rung(cell, q, row)]
        assert covered == list(range(768, 1280)), cell_id


def test_unmeasured_and_unserved_rungs_are_refused(contract):
    row = _row(contract)
    for cell_id in BASE_IDS:
        cell = _cell(contract, cell_id)
        for q in REFUSED:
            assert not cell_covers_rung(cell, q, row), (cell_id, q)


def test_the_export_gate_admits_r768_with_a_qualified_base_operation(contract):
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, refuse_unserveable_wire

    assert refuse_unserveable_wire(
        "E4M3", 768, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
        target="stack.probe", structure=STRUCTURE_ROUTED_MOE, contract=contract) == "TESSERA_FP8"


@pytest.mark.parametrize("q", [1300, 1536, 2048])
def test_the_export_gate_refuses_a_routed_stack_above_the_sweep(contract, q):
    import copy
    from tessera.serving.scheme import STRUCTURE_ROUTED_MOE, refuse_unserveable_wire

    # Contract v88 attests full-band T1 routed E4M3 across 256..2048.
    assert refuse_unserveable_wire(
        "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
        target="stack.probe", structure=STRUCTURE_ROUTED_MOE, contract=contract) == "TESSERA_FP8"

    # With only the base sweep cells present, rungs above the base sweep are refused.
    narrow = copy.deepcopy(contract)
    narrow["lane_eligibility"]["cells"] = [
        c for c in narrow["lane_eligibility"]["cells"]
        if not (c.get("family") == E4M3 and c.get("structure") == STRUCTURE_ROUTED_MOE
                and 2048 in c.get("rungs_q256", ()))
    ]
    with pytest.raises(ValueError) as caught:
        refuse_unserveable_wire(
            "E4M3", q, "WINDOW", "CHANNEL", family="TESSERA_FP8", span=1,
            target="stack.probe", structure=STRUCTURE_ROUTED_MOE, contract=narrow)
    assert BASE_IDS[0] in str(caught.value)


def test_runtime_twins_preserve_their_served_scope(contract):
    row = _row(contract)
    for cell_id in TWIN_IDS:
        cell = _cell(contract, cell_id)
        assert cell["rungs_q256"] == [896, 928, 1024, 1088], cell_id
        assert cell["run_tables"] == [[3, 4], [4], [4, 5]], cell_id
        assert not cell_covers_rung(cell, 768, row), cell_id


def test_the_staged_r768_census_measures_but_admits_nothing():
    """The staged D41 slice is evidence, not admission: rung 768, measured
    and supported with no anomaly flags, 20 of 20 cells, on the kernel
    build the table names. It names no run table and no cell."""
    from tessera.serving.contract import rung_rates

    doc = json.loads(CENSUS.read_text(encoding="utf-8"))
    assert doc["table_version"] == 9
    assert doc["kernel_build"]["id"] == "e4m3mma-sm_121-d12fba61b3467f3e"
    assert "admits" not in doc
    rung = doc["rung"]
    assert rung["rung"] == 768
    assert rung["measurement_status"] == "measured" and rung["supported"] is True
    assert rung["anomaly_flags"] == []
    evidence = rung["measurements"]
    assert len(evidence) == 20
    assert {e["measurement_status"] for e in evidence} == {"measured"}
    gate_up_m1 = next(e for e in evidence if e["cell_id"] == "routed:gate_up:M1")
    assert gate_up_m1["kernel_time_us"] == pytest.approx(241.96, abs=1.0)
    row = {"grid": "E4M3", "native_terminal_q256": 2048}
    assert rung_rates(row, 768) == (3,)
