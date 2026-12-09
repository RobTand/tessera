"""What the pair reader must not let past it.

``experiments/pair_report.py`` is the thing the #18 receipt is read off, so
the properties worth pinning are the ones that decide whether a table can be
believed: every ratio is rebuilt from the raw arms and only against a
reference at the *same bytes*, and a file that lost cells or lost a control
is reported as such rather than summarised.

The grid invariant underneath it (#93, #96) is pinned here too: at every rung
the count of ``R{q}_vs_shipped`` entries is ``|{L in pair_bits : L * 256 >=
q256}| x |pair_ratios|``, the denominator comes from the run's own recorded
``args`` and never from the rows that survived, an absent cell is named, and a
control that never ran is not a control that passed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# ``pair_report`` imports ``pair_grid_audit`` as a sibling, so the directory
# has to be importable -- but the module itself is loaded by path and NOT with
# ``importorskip``. An ``importorskip`` here turns a broken reader into a
# skipped module: a green suite over code nobody ran, which is the failure
# mode #97 is about. If it cannot import, that is the finding.
sys.path.insert(0, str(ROOT / "experiments"))
_spec = importlib.util.spec_from_file_location(
    "pair_report", ROOT / "experiments" / "pair_report.py")
pair_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pair_report)
_grid_spec = importlib.util.spec_from_file_location(
    "pair_grid_audit", ROOT / "experiments" / "pair_grid_audit.py")
PGA = importlib.util.module_from_spec(_grid_spec)
_grid_spec.loader.exec_module(PGA)


TABLE_BPP = {12: 0.02, 14: 0.08, 16: 0.32}


def _arm(q256, L, ratio, *, rung, err, bpp):
    return {"bpp": bpp, "q256": q256, "rung": rung, "L": L, "ratio": ratio,
            "wt": err, "h": err, "out": err, "over": 0.1, "reach_rms": 4.0,
            "sha": f"{q256}-{L}-{ratio}", "tsha": f"t{q256}-{L}-{ratio}",
            "secs": 1.0}


def _doc(*, drop_cell=None, break_control=False, unmatched_bytes=False,
         shipped_L=14, requested=None, cross_group=False):
    """A two-unit, one-rung pair document with a known answer.

    Every candidate is built so that the shipped-pair arm at its own bytes
    exists, and ``L=16`` is made 10% better than the reference it is matched
    against -- so a reader that rebuilt ratios correctly must report 2/2 wins
    at 0.9x, and one that matched the wrong reference cannot.
    """
    bits, ratios, q = [12, 14, 16], [1.0, 1.25], 1024
    units = {}
    for u, base in (("u1", 0.10), ("u2", 0.20)):
        res = {"rows": 8, "cols": 8, "numel": 64, "gate": "h",
               "default_L": shipped_L}
        for L in bits:
            bpp = 4.0 + TABLE_BPP[L]
            # the byte-matched shipped-pair reference at this width's bytes
            ref_q = q + int(round((TABLE_BPP[L] - TABLE_BPP[shipped_L]) * 256))
            key = (f"R{ref_q} L={shipped_L} r=1"
                   + ("" if L == shipped_L else f" [bytematch L={L}]"))
            # ``cross_group`` moves the L=16 reference two rungs away while
            # keeping its bytes: an exact bpp match that is not the same
            # comparison, which is the collision ``same_rung_group`` exists
            # to refuse.
            ref_rung = q + 512 if (cross_group and L == 16) else q
            res[key] = _arm(ref_q, shipped_L, 1.0, rung=ref_rung, err=base,
                            bpp=bpp)
            for r in ratios:
                if L == shipped_L and r == 1.0:
                    continue
                factor = 0.9 if L == 16 else 1.1
                arm_bpp = bpp + (0.5 if unmatched_bytes and L == 12 else 0.0)
                res[f"R{q} L={L} r={r:g}"] = _arm(
                    q, L, r, rung=q, err=base * factor, bpp=arm_bpp)
        if drop_cell:
            res.pop(drop_cell, None)
        res[f"R{q} L={shipped_L} r=1 [repeat]"] = _arm(
            q, shipped_L, 1.0, rung=q, err=base,
            bpp=4.0 + TABLE_BPP[shipped_L])
        res[f"R{q}_control"] = {
            "arm": "R1024 shipped pair", "ran": not break_control,
            "bytes_identical": True, "tensor_identical": True,
            "secs_first": 10.0, "secs_repeat": 10.0}
        if break_control:
            res[f"R{q}_control"] = {"arm": "x", "ran": False, "reason": "gone"}
        # A stored comparison that is present, complete and WRONG: every
        # ratio 1.0.  The reader must ignore it and rebuild from the arms --
        # that is the property under test, and a file whose stored block was
        # merely absent would not distinguish "rebuilt" from "read".
        res[f"R{q}_vs_shipped"] = {
            k: {"ref": "whatever", "bpp_gap": 0.0, "bytes_matched": True,
                "wt_ratio": 1.0, "h_ratio": 1.0, "out_ratio": 1.0}
            for k in list(res) if k.startswith(f"R{q} L=") and "[" not in k}
        if drop_cell:
            res[f"R{q}_vs_shipped"].pop(drop_cell, None)
        units[u] = res
    args = {"pair_bits": bits, "pair_ratios": ratios, "rungs": [q],
            "eval_rows": 8}
    if requested is not None:
        args["stage"], args["units"] = "pair-dense", list(requested)
    return {"args": args, "grid": "bf16", "population": "test", "gate": "h",
            "units": units}


def _run(tmp_path, doc, name="pair.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return pair_report.report(str(p))


def test_ratios_come_from_the_raw_arms_at_matched_bytes(tmp_path, capsys):
    """The reader must not read the stored comparison, which here is wrong.

    The fixture's ``R{q}_vs_shipped`` is complete and says every arm is level
    with the shipped pair. The arms say ``L=16`` is 10% better than the
    reference at its own bytes, on both units, and that is what a reader that
    rebuilds must print.
    """
    assert _run(tmp_path, _doc()) is True
    out = capsys.readouterr().out
    assert "L=16 r=1" in out
    line = [l for l in out.splitlines() if l.startswith("L=16 r=1 ")][0]
    assert line.split()[2:4] == ["2", "2"], line          # wins, wins@1%
    assert "0.9000" in line, line
    assert "every candidate found an exact-bpp reference" in out


def test_a_candidate_with_no_reference_at_its_bytes_is_refused(tmp_path, capsys):
    """A ratio is only a ratio if the two arms provably weigh the same."""
    assert _run(tmp_path, _doc(unmatched_bytes=True)) is False
    assert "UNMATCHED" in capsys.readouterr().out


def test_a_missing_cell_is_named_not_silently_dropped(tmp_path, capsys):
    """#93: an absent cell must not read like a cell that was measured."""
    assert _run(tmp_path, _doc(drop_cell="R1024 L=16 r=1.25")) is False
    out = capsys.readouterr().out
    assert "GRID INCOMPLETE" in out and "L=16 r=1.25" in out


def test_a_control_that_did_not_run_is_not_a_control_that_passed(tmp_path,
                                                                 capsys):
    """#96: three outcomes, and only one of them is 'checked and clean'."""
    assert _run(tmp_path, _doc(break_control=True)) is False
    assert "CONTROL MISSING" in capsys.readouterr().out


def test_a_partial_unit_set_is_named_not_summarised(tmp_path, capsys):
    """A sweep in flight looks exactly like a finished one.

    The units are written as they complete, into one fixed path, so a re-run
    of a sweep truncates the artifact it is reproducing -- which happened to
    ``pair_dense.json`` while the #18 receipt was being merged, and a reader
    that took its denominator from the units present would have reported the
    partial file as a whole population.
    """
    doc = _doc(requested=["u1", "u2", "u3"])
    assert _run(tmp_path, doc) is False
    out = capsys.readouterr().out
    assert "UNIT SET INCOMPLETE: 2 of 3" in out
    assert "missing: u3" in out


def test_a_complete_unit_set_says_so(tmp_path, capsys):
    """Reporting completeness only by silence cannot be told from not checking."""
    assert _run(tmp_path, _doc(requested=["u1", "u2"])) is True
    assert "unit set: 2 of 2 requested units present" in capsys.readouterr().out


def test_an_undeclared_unit_set_is_reported_as_unchecked(tmp_path, capsys):
    assert _run(tmp_path, _doc()) is True
    assert "args declares no unit set -- NOT checked" in capsys.readouterr().out


def test_the_shipped_width_comes_from_the_file_not_the_constant(tmp_path,
                                                                capsys):
    """The reference width is the run's ``default_L``, whatever the recipe is.

    A reader holding ``L=14`` after the recipe moved to 12 would find no
    reference for the shipped arm and drop it, and would score every other arm
    against a width this run never ran.
    """
    assert _run(tmp_path, _doc(shipped_L=12)) is True
    out = capsys.readouterr().out
    assert "shipped L=12" in out
    assert "vs byte-matched shipped pair L=12 r=1" in out
    assert "L=14 r=1 " in out                     # now a candidate, not the ref


def test_a_reference_at_the_wrong_rung_group_is_refused(tmp_path, capsys):
    """Equal bytes are necessary and not sufficient.

    Byte matching deliberately shifts the reference's rung, so the rungs must
    not be required to agree -- but a match more than a table's bytes away is
    two arms that weigh the same and are not the same comparison.
    """
    assert _run(tmp_path, _doc(cross_group=True)) is False
    out = capsys.readouterr().out
    assert "matched across rung groups" in out


# ======================================================= the grid audit

BITS = [12, 14, 16]
RATIOS = [1.0, 1.25, 1.4142135623730951, 1.75]


def _cmp(q256, bits=BITS, ratios=RATIOS, *, drop=()):
    """A comparison block over the grid, minus the cells in ``drop``."""
    return {PGA.pair_arm_key(q256, L, r): {"bytes_matched": True}
            for L in bits for r in ratios
            if PGA.cell_label(L, r) not in drop and L * 256 >= q256}


def _control(passed=True):
    return {"arm": "shipped pair", "ran": True, "bytes_identical": passed,
            "tensor_identical": passed}


def _grid_doc(units, *, rungs=(1024,), bits=BITS, ratios=RATIOS):
    return {"args": {"pair_bits": list(bits), "pair_ratios": list(ratios),
                     "rungs": list(rungs)},
            "gate": "h", "units": units}


# ------------------------------------------------------------ the invariant

@pytest.mark.parametrize("q256,expect", [
    (1024, 12),      # every width is legal at R=4
    (2048, 12),      # ... and at R=8: 12 * 256 = 3072 >= 2048
    (3300, 8),       # L=12 costs a table wider than the rung's budget
    (3800, 4),       # only L=16 survives
])
def test_the_grid_is_the_widths_the_rung_can_carry(q256, expect):
    cells = PGA.requested_cells(q256, BITS, RATIOS)
    assert len(cells) == expect
    assert len(cells) == len(PGA.legal_widths(q256, BITS)) * len(RATIOS)
    assert all(L * 256 >= q256 for L, _ in cells)


def test_a_full_grid_is_complete():
    audit = PGA.audit_rung(1024, BITS, RATIOS, _cmp(1024))
    assert (audit["expected"], audit["present"]) == (12, 12)
    assert audit["complete"] and not audit["missing"]


def test_the_denominator_survives_a_drop():
    """The whole of #93 in one assertion: 12 does not become 8."""
    drop = {PGA.cell_label(12, r) for r in RATIOS}
    audit = PGA.audit_rung(1024, BITS, RATIOS, _cmp(1024, drop=drop))
    assert audit["expected"] == 12 and audit["present"] == 8
    assert not audit["complete"]
    assert set(audit["missing"]) == drop


def test_a_missing_cell_carries_a_reason():
    audit = PGA.audit_rung(
        1024, BITS, RATIOS, _cmp(1024, drop={"L=16 r=1.75"}),
        reasons={"L=16 r=1.75": PGA.NO_BYTE_MATCH})
    assert audit["missing"] == {"L=16 r=1.75": PGA.NO_BYTE_MATCH}
    # A caller that knows nothing still gets an honest answer, not a guess.
    blind = PGA.audit_rung(1024, BITS, RATIOS, _cmp(1024, drop={"L=16 r=1.75"}))
    assert blind["missing"] == {"L=16 r=1.75": PGA.CANDIDATE_MISSING}


def test_an_unmatched_arm_is_present_but_flagged():
    """Encoded at the wrong bpp is a different fault from never encoded."""
    cmp_ = _cmp(1024)
    cmp_[PGA.pair_arm_key(1024, 12, 1.25)]["bytes_matched"] = False
    audit = PGA.audit_rung(1024, BITS, RATIOS, cmp_)
    assert audit["complete"] and audit["present"] == 12
    assert audit["unmatched"] == ["L=12 r=1.25"]


def test_a_key_outside_the_grid_is_reported():
    """Writer/reader label drift looks exactly like this, and must not be quiet."""
    cmp_ = _cmp(1024)
    cmp_["R1024 L=13 r=1"] = {"bytes_matched": True}
    assert PGA.audit_rung(1024, BITS, RATIOS, cmp_)["unexpected"] == \
        ["R1024 L=13 r=1"]


def test_the_log_names_every_absent_cell():
    drop = {PGA.cell_label(12, r) for r in RATIOS}
    lines = "\n".join(PGA.audit_lines(
        PGA.audit_rung(1024, BITS, RATIOS, _cmp(1024, drop=drop))))
    assert "8 of 12 arms" in lines and "GRID INCOMPLETE at R1024" in lines
    assert all(label in lines for label in drop)


# ----------------------------------------------------------- the reader side

def test_reader_passes_a_complete_file(capsys):
    doc = _grid_doc({"unit": {"R1024_vs_shipped": _cmp(1024),
                         "R1024_control": _control()}})
    result = PGA.audit_doc(doc)
    assert result["complete"] and result["controls_ok"]


def test_reader_fails_the_shape_of_the_broken_artifact(tmp_path, capsys):
    """The exact reading #93 describes: four cells where twelve were asked for."""
    keep = {PGA.cell_label(14, r) for r in RATIOS}
    drop = {PGA.cell_label(L, r) for L in (12, 16) for r in RATIOS}
    doc = _grid_doc({"unit": {"R1024_vs_shipped": _cmp(1024, drop=drop)}})
    assert len(doc["units"]["unit"]["R1024_vs_shipped"]) == len(keep) == 4

    result = PGA.audit_doc(doc)
    assert not result["complete"]
    audit = result["units"]["unit"]["R1024"]
    assert (audit["expected"], audit["present"]) == (12, 4)

    path = tmp_path / "pair.json"
    path.write_text(json.dumps(doc))
    assert PGA.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "GRID INCOMPLETE" in out and "VERDICT" in out
    assert all(label in out for label in drop)
    # A complete file exits 0, so the CLI is usable as a gate in a chain.
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_grid_doc({"unit": {
        "R1024_vs_shipped": _cmp(1024), "R1024_control": _control()}})))
    assert PGA.main([str(good)]) == 0


def test_reader_treats_a_missing_rung_block_as_a_whole_absent_rung():
    doc = _grid_doc({"unit": {"R1024_vs_shipped": _cmp(1024)}}, rungs=(1024, 2048))
    audit = PGA.audit_doc(doc)["units"]["unit"]["R2048"]
    assert audit["present"] == 0 and audit["expected"] == 12


def test_reader_refuses_a_file_that_does_not_record_its_grid():
    """A file that never says what it asked for cannot be cleared, only refused."""
    doc = _grid_doc({"unit": {"R1024_vs_shipped": _cmp(1024)}})
    del doc["args"]["pair_ratios"]
    with pytest.raises(SystemExit, match="pair_ratios"):
        PGA.audit_doc(doc)


# ------------------------------------------------------- the repeat control
#
# #96, the same silence one key over: the stage's contamination check was
# recorded only when its repeat arm survived, so a rung with no check read
# exactly like a rung whose check passed.

def test_a_control_that_never_ran_is_not_a_control_that_passed():
    """Three outcomes, not two: ran-and-agreed, ran-and-disagreed, absent."""
    passed = PGA.control_status(_control())
    failed = PGA.control_status(_control(passed=False))
    absent = PGA.control_status(None)
    unrun = PGA.control_status({"ran": False,
                                "reason": PGA.CONTROL_REPEAT_MISSING})
    assert (passed["ran"], passed["passed"]) == (True, True)
    assert (failed["ran"], failed["passed"]) == (True, False)
    assert (absent["ran"], absent["passed"]) == (False, None)
    assert unrun["reason"] == PGA.CONTROL_REPEAT_MISSING
    # A gap in the evidence and evidence of a bug read differently.
    assert "CONTROL MISSING" in PGA.control_line(1024, absent)
    assert "CONTROL FAILED" in PGA.control_line(1024, failed)
    assert PGA.control_line(1024, passed) is None


def test_reader_refuses_a_file_whose_rung_has_no_control(tmp_path, capsys):
    doc = _grid_doc({"unit": {"R1024_vs_shipped": _cmp(1024)}})   # no control key
    result = PGA.audit_doc(doc)
    assert result["complete"] and not result["controls_ok"]
    path = tmp_path / "nocontrol.json"
    path.write_text(json.dumps(doc))
    assert PGA.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "CONTROL MISSING at R1024" in out and "(#96)" in out
