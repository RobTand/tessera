"""Gate C CPU controls use the served encoder and the real reference reader."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def pilot():
    from tools import gate_c_pilot
    return gate_c_pilot


def write(path, value):
    path.write_text(json.dumps(value))
    return str(path)


@pytest.fixture
def inputs(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from hessian_reference_support import build_reference, CANONICAL_CAPTURE
    from tessera.export import build_hout_diags_index

    rng = torch.Generator().manual_seed(3119)
    experts, weights, hessians, hout = [], {}, {}, {}
    for i in range(2):
        projections = {}
        for p in ("w1", "w3", "w2"):
            name = f"layer.experts.{i}.{p}"
            projections[p] = name + ".weight"
            rows, cols = (4, 32) if p == "w2" else (2, 64)
            weights[projections[p]] = torch.randn(rows, cols, generator=rng)
            hessians[name] = torch.diag(torch.arange(1., cols + 1) + i)
            hout[name] = torch.arange(1., rows + 1)
        experts.append(dict(expert=f"E{i}", projections=projections))
    model = tmp_path / "model.safetensors"
    save_file(weights, model)
    capture = build_reference(tmp_path, H=hessians)[0]
    path = tmp_path / "hout.safetensors"
    save_file(hout, path)
    index = build_hout_diags_index(path)
    return dict(checkpoint=str(tmp_path), hessian=str(capture), canonical_capture=CANONICAL_CAPTURE,
                hout_diags=str(path), hout_diags_index=write(tmp_path / "index.json", index),
                hout_diags_sha256=index["file_sha256"], experts=experts, rates=[384, 448, 512],
                device="cpu", batch_size=2, ldlq_block=32)


def run(pilot, tmp_path, cfg, command="refit-screen", *flags, status=0):
    out, md = tmp_path / "out.json", tmp_path / "out.md"
    assert pilot.main([command, "--config", write(tmp_path / "config-pilot.json", cfg),
                       "--out-json", str(out), "--out-md", str(md), *flags]) == status
    receipt = json.loads(out.read_text())
    assert out.read_text() == json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    assert "q256" in md.read_text() and receipt["summary"]["decision"] in md.read_text()
    return receipt


def test_refit_screen(pilot, inputs, tmp_path):
    result = run(pilot, tmp_path, inputs, "refit-screen", "--require-exact")
    assert result["order"] == {"E0": [4, 3, 2], "E1": [4, 2, 3]}
    assert result["summary"]["decision"] == "keep_4_no_acceptance_limit"
    assert result["exactness_passed"] is True and result["complete"]
    assert result["producer"]["backend"] == "cpu"
    assert {"hostname", "device_name", "torch_version", "cuda_version", "hip_version", "math_mode",
            "encoder_fixture_id", "encoder_source_sha256", "warmup_separated"} <= result["producer"].keys()
    rows = result["rows"]
    assert len(rows) == 54
    assert [r["scale_refit"] for r in rows[::9]] == [4, 3, 2, 4, 2, 3]
    assert {r["profile"]["active_batch_size"] for r in rows} == {1, 2}
    controls = {(r["unit"], r["q256"]): r for r in rows if r["scale_refit"] == 4}
    assert len(controls) == 18
    for r in rows:
        p = r["profile"]
        assert {"wall_ms", "peak_alloc_bytes", "peak_reserved_bytes", "h_verify_ms", "factor_build_ms",
                "initial_lut_ms", "feedback_ms", "viterbi_ms", "swap_ms", "encode_ms", "framing_ms",
                "decode_verify_ms", "hash_ms", "write_ms"} <= p.keys()
        assert p["wall_ms"] >= p["encode_ms"] >= 0
        assert r["verified"] and r["exact_bytes"] > r["stripped_bytes"] > 0
        assert r["bpp"] == 8 * r["exact_bytes"] / 128
        assert r["identity"]["recipe"].get("scale_refit", 4) == r["scale_refit"]
        for key in ("mse", "relative_frobenius", "h_error", "output_loss"):
            base = controls[r["unit"], r["q256"]][key]
            assert base > 0
            assert r["paired"][key] == {"delta": r[key] - base, "ratio": r[key] / base}
    for r in controls.values():
        proof = r["exactness"]
        assert proof["passed"] and proof["max_abs_diff"] == 0 and not proof["mismatches"]
        for field in ("h_sha256", "factor_sha256", "codes_sha256", "body_sha256", "framed_sha256",
                      "stripped_sha256", "decoded_sha256", "scales", "verified"):
            assert proof["oracle"][field] == r[field]
        assert set(r["scales"]) == {"scale_lut", "scale_refine", "scale_base", "scale_global"}
    opt, fresh = result["counters"]["refit-4"], result["counters"]["uncached"]
    assert opt["physical_h_reads"] == opt["factor_builds"] == 4
    assert opt["initial_lut_fits"] == opt["importance_score_builds"] == 6
    assert opt["wire_parses"] == opt["wire_hashes"] == 18
    assert fresh["physical_h_reads"] == fresh["factor_builds"] == fresh["initial_lut_fits"] == 18
    assert fresh["wire_parses"] == 4 * 18 and fresh["wire_hashes"] == 3 * 18
    assert pilot.compare(result, result)["summary"]["silent_reassignment_allowed"]


def test_quality_and_limit(pilot):
    torch = pytest.importorskip("torch")
    w, decoded = torch.eye(2), torch.tensor([[0., 1.], [0., 1.]])
    h = torch.tensor([[2., 1.], [1., 4.]])
    q = pilot.scorer(w, h, torch.tensor([3., 1.]))(decoded)
    assert q == dict(h_error=4/6, output_loss=12/10, mse=0.5, relative_frobenius=1.)
    zero = pilot.scorer(w, h * 0, None)(decoded)
    assert zero["h_error"] is zero["output_loss"] is None
    pairs = [pilot.paired(dict(q, output_loss=1.5), q)]
    assert pilot.loss_verdict(pairs, 0.25)["accepted"]
    verdict = pilot.loss_verdict(pairs, 0.24)
    assert not verdict["accepted"] and verdict["worst_regression"] == 0.25


def test_grid_screen(pilot, inputs, tmp_path, monkeypatch):
    from tessera.cached_unit import parse_accepted_unit

    spans = []
    original = pilot.decode_wire

    def inspect(accepted, device):
        unit = parse_accepted_unit(accepted).unit
        exponents = unit.scale_lut[unit.scale_refine.long()] >> 3
        spans.append(int(exponents.max() - exponents.min()))
        return original(accepted, device)

    monkeypatch.setattr(pilot, "decode_wire", inspect)
    cfg = dict(inputs, units=["layer.experts.0.w1"], rates=[384])
    del cfg["experts"]
    result = run(pilot, tmp_path, cfg, "scale-grid-screen")
    rows = result["rows"]
    assert len(rows) == 6
    assert [r["max_span"] for r in rows] == spans
    for grid in ("po2", "ue4m3"):
        cells = {r["half_weights"]: r for r in rows if r["scale_grid"] == grid}
        assert cells.keys() == {16, 32, 64}
        assert cells[16]["exact_bytes"] > cells[32]["exact_bytes"] > cells[64]["exact_bytes"]
        assert cells[16]["stripped_bytes"] > cells[32]["stripped_bytes"] > cells[64]["stripped_bytes"]
        for r in cells.values():
            assert r["schema_minor"] == 10 and r["max_span"] >= 0
            assert r["scale_refit"] == 4 and r["output_loss"] is not None
            assert r["paired"]["h_error"]["delta"] == r["h_error"] - rows[0]["h_error"]
    assert (rows[0]["half_weights"], rows[0]["scale_grid"]) == (16, "ue4m3")


@pytest.mark.parametrize("stock", ["mxfp4", "block_fp8", "bf16", "fp16"])
def test_checkpoint(pilot, stock, tmp_path):
    torch = pytest.importorskip("torch")
    from hessian_reference_support import PROVENANCE
    from safetensors.torch import save_file
    from tessera.tensor_digest import tensor_identity

    w = torch.ones(2, 32)
    if stock == "mxfp4":
        data = {"p.weight": torch.full((2, 16), 0x22, dtype=torch.int8),
                "p.scale": torch.full((2, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)}
    elif stock == "block_fp8":
        data = {"p.weight": w.to(torch.float8_e4m3fn), "p.weight_scale_inv": torch.ones(1, 1)}
    else:
        w = w.to(torch.bfloat16 if stock == "bf16" else torch.float16)
        data = {"p.weight": w}
    write(tmp_path / "config.json", {"quantization_config": {"weight_block_size": [32, 32]}})
    model = tmp_path / "weights.safetensors"
    save_file(data, model)
    write(tmp_path / "model.safetensors.index.json", {"weight_map": dict.fromkeys(data, model.name)})
    torch.save(dict(H={"p": torch.eye(32)}, provenance=PROVENANCE), tmp_path / "h.pt")
    cfg = dict(checkpoint=str(tmp_path if len(data) > 1 else model), hessian=str(tmp_path / "h.pt"),
               units=["p.weight"], refits=[4], rates=[512])
    result = run(pilot, tmp_path, cfg)
    row, = result["rows"]
    assert result["exactness_passed"] and row["identity"]["source"] == tensor_identity(w)
    assert bool(row["source_planes_sha256"]) == (len(data) > 1)
    assert row["output_loss"] is None


def test_require_exact_signed_zero(pilot, inputs, tmp_path, monkeypatch):
    original = pilot.decode_wire
    calls = iter([0., -0.])

    def perturb(*args):
        decoded = original(*args).clone()
        decoded[0, 0] = next(calls)
        return decoded

    monkeypatch.setattr(pilot, "decode_wire", perturb)
    cfg = dict(inputs, rates=[384], refits=[4], units=["layer.experts.0.w1"])
    del cfg["experts"]
    result = run(pilot, tmp_path, cfg, "refit-screen", "--require-exact", status=1)
    proof = result["rows"][0]["exactness"]
    assert not result["exactness_passed"] and proof["max_abs_diff"] == 0
    assert "decoded_sha256" in proof["mismatches"]
    assert proof["oracle"]["decoded_sha256"] != result["rows"][0]["decoded_sha256"]


def test_loss_limit_cli(pilot, inputs, tmp_path, monkeypatch):
    original = pilot.decode_wire
    expert = [{"expert": "E", "projections": {"p": "layer.experts.0.w1.weight"}}]
    out = tmp_path / "screen.json"
    args = ["refit-screen", "--checkpoint", inputs["checkpoint"], "--hessian", inputs["hessian"],
            "--canonical-capture", ",".join(inputs["canonical_capture"]), "--rates", "384",
            "--refits", "4", "3", "--experts-json", json.dumps(expert), "--out-json", str(out)]
    assert pilot.main([*args, "--max-loss-regression", "1"]) == 0
    assert json.loads(out.read_text())["summary"]["accepted"] == ["refit-3"]
    offsets = iter([0, 0, 10])
    monkeypatch.setattr(pilot, "decode_wire", lambda *a: original(*a) + next(offsets))
    assert pilot.main([*args, "--max-loss-regression", "0"]) == 0
    summary = json.loads(out.read_text())["summary"]
    assert not summary["accepted"] and summary["decision"] == "keep_4"


def test_stop_after_over_budget_batch(pilot, inputs, tmp_path, monkeypatch):
    clock = [0]
    original = pilot.decode_wire

    def expire(*args):
        clock[0] = 301 * 10**9
        return original(*args)

    monkeypatch.setattr(pilot, "perf_counter_ns", lambda: clock[0])
    monkeypatch.setattr(pilot, "decode_wire", expire)
    result = run(pilot, tmp_path, inputs, "refit-screen", "--no-check-exactness", status=1)
    assert not result["complete"] and result["summary"]["decision"] == "keep_4_incomplete"
    assert [r["q256"] for r in result["rows"]] == [384, 384]
    with pytest.raises(ValueError):
        pilot.compare(result, result)


def test_compare(pilot, tmp_path):
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    identity = dict(unit="p", source={"sha256": "a"*64}, calibration=dict(hessian={"sha256": "b"*64},
                    hout_diag={"sha256": "c"*64}), recipe=dict(grid="E2M1x2", q256=384))
    row = dict(unit="p", expert="E", projection="p", q256=384, arm="refit-4", identity=identity,
               source_planes_sha256=None, h_sha256="b"*64, framed_sha256="d"*64, stripped_sha256="e"*64,
               decoded_sha256=digest(bytes(4)), h_error=0.5, output_loss=0.25, exact_bytes=100,
               stripped_bytes=50, profile={"wall_ms": 2.}, verified=True)
    a = dict(schema=pilot.SCHEMA, command="refit-screen", complete=True, rows=[row], settings={"seed": 0})
    out, md = tmp_path / "comparison.json", tmp_path / "comparison.md"
    args = ["compare", write(tmp_path / "a.json", a), str(tmp_path / "b.json"),
            "--out-json", str(out), "--out-md", str(md), "--require-bit-exact"]
    for field in (None, "framed_sha256", "stripped_sha256", "decoded_sha256"):
        b = deepcopy(a)
        other = b["rows"][0]
        other.update(h_error=0.25, exact_bytes=101, profile={"wall_ms": 3.})
        if field:
            other[field] = digest(bytes.fromhex("00000080"))
        write(tmp_path / "b.json", b)
        assert pilot.main(args) == int(bool(field))
        result = json.loads(out.read_text())
        summary = result["summary"]
        assert summary["silent_reassignment_allowed"] == (field is None)
        assert summary["all_decoded_bits_identical"] == (field != "decoded_sha256")
        assert summary["all_blobs_bit_identical"] == (field in (None, "decoded_sha256"))
        assert summary["mismatch_count"] == len(summary["mismatches"]) == int(bool(field))
        change, = result["rows"]
        assert (change["wall_ratio"], change["h_error_delta"], change["byte_delta"]) == (1.5, -0.25, 1)
        assert "q256" in md.read_text()
    for key in ("source", "hessian", "hout_diag", "source_planes_sha256", "q256", "arm", "schema"):
        b = deepcopy(a)
        r = b["rows"][0]
        if key in ("source", "hessian", "hout_diag"):
            ident = r["identity"]
            (ident if key == "source" else ident["calibration"])[key]["sha256"] = "f"*64
        else:
            (b if key == "schema" else r)[key] = "changed"
        with pytest.raises(ValueError):
            pilot.compare(a, b)
    with pytest.raises(ValueError):
        pilot.compare(a, dict(a, rows=[row, row]))


@pytest.mark.parametrize("bad", [dict(refits=[3, 4]), dict(rates=[]), dict(rates=[384, 384]),
                                 dict(batch_size=0), dict(max_loss_regression=float("nan")),
                                 dict(check_exactness=False, require_exact=True), dict(verify="no")])
def test_invalid_config(pilot, inputs, bad, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        pilot.main(["refit-screen", "--config", write(tmp_path / "bad.json", inputs | bad),
                    "--out-json", str(tmp_path / "out.json")])
