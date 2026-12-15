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
def inputs(tmp_path, request):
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
            rows, cols = (4, 32) if p == "w2" else (2, getattr(request, "param", 64))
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
    assert fresh["wire_parses"] == 4 * 18 and fresh["wire_hashes"] == 2 * 18  # tessera#3160: lazy ObservedWire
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


@pytest.mark.parametrize("inputs", [256], indirect=True)
def test_grid_screen(pilot, inputs, tmp_path, monkeypatch):
    from tessera.unit_codec import parse_unit_artifact

    spans = []
    original = pilot.decode_wire

    def inspect(accepted, device):
        unit = parse_unit_artifact(accepted.blob).unit
        exponents = unit.scale_lut[unit.scale_refine.long()] >> 3
        spans.append(int(exponents.max() - exponents.min()))
        return original(accepted, device)

    monkeypatch.setattr(pilot, "decode_wire", inspect)
    cfg = dict(inputs, units=["layer.experts.0.w1"], rates=[384])
    del cfg["experts"]
    result = run(pilot, tmp_path, cfg, "scale-grid-screen")
    rows = result["rows"]
    assert len(rows) == 10
    assert [r["max_span"] for r in rows] == spans
    for grid in ("po2", "ue4m3"):
        cells = {r["half_weights"]: r for r in rows if r["scale_grid"] == grid}
        assert cells.keys() == {16, 32, 64, 128, 256}
        assert cells[16]["exact_bytes"] > cells[32]["exact_bytes"] > cells[64]["exact_bytes"]
        assert cells[16]["stripped_bytes"] > cells[32]["stripped_bytes"] > cells[64]["stripped_bytes"]
        for r in cells.values():
            assert r["schema_minor"] == 10 and r["max_span"] >= 0
            assert r["scale_refit"] == 4 and r["output_loss"] is not None
            assert r["paired"]["h_error"]["delta"] == r["h_error"] - rows[0]["h_error"]
    assert (rows[0]["half_weights"], rows[0]["scale_grid"]) == (16, "ue4m3")


@pytest.mark.parametrize("inputs", [256], indirect=True)
def test_target_bpps(pilot, inputs, tmp_path):
    inputs.pop("rates")
    inputs.pop("experts")
    inputs.update(units=["layer.experts.0.w1"], scale_refit=0)
    spec = dict(routed_layers=2, experts_per_layer=3, table_classes=2, fixed_resident_bytes=32,
                budget_gib=1, projections=dict.fromkeys(("gate_proj", "up_proj", "down_proj"), [256, 256]))
    targets = {256: [192, 224, 240, 248, 252], 320: [256, 288, 304, 312, 316],
               352: [288, 320, 336, 344, 348], 384: [320, 352, 368, 376, 380],
               576: [512, 544, 560, 568, 572]}
    result = run(pilot, tmp_path, inputs, pilot.GRID, "--target-bpps", "1", "1.25", "1.375", "1.5", "2.25",
                 "--resident-projection", write(tmp_path / "projection.json", spec))
    rows = result["rows"]
    assert len(rows) == 50
    controls = {r["target_q256"]: r for r in rows if r["arm"] == "k16-ue4m3"}
    assert controls.keys() == targets.keys()
    assert controls[256]["resident_bytes"] == 8276
    for row in rows:
        target = row["target_q256"]
        k = row["half_weights"]
        assert row["q256"] == targets[target][[16, 32, 64, 128, 256].index(k)]
        assert row["target_bpp"] == target / 256 == row["body_bpp"] + row["scale_bpp"]
        assert row["body_bpp"] == row["q256"] / 256
        for metric in ("h_error", "output_loss"):
            base = controls[target][metric]
            assert row["paired"][metric] == dict(delta=row[metric] - base, ratio=row[metric] / base)
    points = result["summary"]["arms"]["k256-po2"]["points"]
    assert [p["target_q256"] for p in points] == list(targets)
    first = points[0]
    assert first["routed_resident_bytes"] == 389664
    assert first["total_resident_bytes"] == 389696
    assert first["scale_bytes_saved_vs_k16"] == 34560
    assert first["headroom_gib"] == 1 - 389696 / 2**30 and first["fits_budget"]
    md = (tmp_path / "out.md").read_text()
    assert all(key in md for key in ("total_resident_gib", "scale_gib_saved_vs_k16", "fits_budget", "h_error_ratio"))
    assert pilot.compare(result, dict(result, rows=rows[::-1]))["summary"]["silent_reassignment_allowed"]
    for key in ("target_bpps", "resident_projection", "scale_group_ks"):
        b = deepcopy(result)
        del b["settings"][key]
        with pytest.raises(ValueError):
            pilot.compare(result, b)
    b = deepcopy(result)
    b["rows"][0]["target_q256"] += 1
    with pytest.raises(ValueError):
        pilot.compare(result, b)


def test_resident_projection(pilot, inputs, tmp_path):
    spec = dict(routed_layers=1, experts_per_layer=2, backend="gfx1201")
    inputs.update(rates=[384], scale_group_ks=[16, 32], scale_grids=["ue4m3"], scale_refit=0,
                  resident_projection=spec)
    result = run(pilot, tmp_path, inputs, pilot.GRID)
    arms = result["summary"]["arms"]
    assert arms["k16-ue4m3"]["points"][0]["routed_resident_bytes"] == 54552
    point, = arms["k32-ue4m3"]["points"]
    assert point["scale_bytes_saved_vs_k16"] == 320
    assert point["total_resident_gib"] == 54232 / 2**30 and "fits_budget" not in point
    for bad in (dict(table_classes=3), dict(routed_layers=True), dict(experts_per_layer=0),
                dict(fixed_resident_bytes=-1), dict(budget_gib=0), dict(backend="cpu"), dict(projections={})):
        with pytest.raises(ValueError):
            pilot._config(pilot.GRID, dict(inputs, out_json="x", resident_projection=spec | bad))
    projections = inputs["experts"][1]["projections"]
    projections["w1"], projections["w2"] = projections["w2"], projections["w1"]
    with pytest.raises(ValueError, match="projection"):
        pilot.screen(pilot._config(pilot.GRID, dict(inputs, out_json="x")))
    del projections["w2"]
    with pytest.raises(ValueError, match="projection"):
        pilot.screen(pilot._config(pilot.GRID, dict(inputs, out_json="x")))


def test_grid_rates(pilot, inputs):
    inputs.pop("rates")
    inputs.update(out_json="x")
    assert pilot._config(pilot.GRID, dict(inputs, target_bpps=[1.25])).target_bpps == [1.25]
    for options in ({}, dict(rates=[384], target_bpps=[1]), dict(target_bpps=[1.1]), dict(target_bpps=[True]),
                    dict(target_bpps=[0.5]), dict(target_bpps=[4.25]), dict(target_bpps=[1, 1.0]),
                    dict(target_bpps=[float("inf")]), dict(rates=[384], scale_group_ks=[16, 512])):
        with pytest.raises(ValueError):
            pilot._config(pilot.GRID, inputs | options)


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


def siblings(cfg):
    cfg.pop("experts")
    return dict(cfg, units=["layer.experts.0.w1", "layer.experts.0.w3"], rates=[384, 448], refits=[4])


def test_oracle_diagonal_scope(pilot, inputs, tmp_path, monkeypatch):
    from tessera.export import ActivationSource

    cfg = siblings(inputs)
    _, full = pilot._diagonals(cfg, cfg["units"], True)
    assert set(full) == set(cfg["units"])
    seen = []
    init = ActivationSource.__post_init__

    def observe(source):
        if isinstance(source.hessians, dict):
            seen.append(tuple(source.hout_diags))
        init(source)

    monkeypatch.setattr(ActivationSource, "__post_init__", observe)
    assert run(pilot, tmp_path, cfg)["exactness_passed"]
    assert seen == [(name,) for name in cfg["units"] for _ in cfg["rates"]]


def test_diagonal_trust(pilot, inputs, tmp_path, capsys):
    cfg = siblings(inputs)
    path, index, pin = (cfg.pop(k) for k in ("hout_diags", "hout_diags_index", "hout_diags_sha256"))
    args = ["refit-screen", "--config", write(tmp_path / "pilot.json", cfg), "--hout-diags", path,
            "--out-json", str(tmp_path / "receipt.json"), "--require-exact"]
    assert pilot.main([*args, "--hout-diags-sha256", pin]) == 0
    tampered = json.loads(Path(index).read_text())
    tampered["units"][cfg["units"][0]]["sha256"] = "0"*64
    bad = write(tmp_path / "tampered.json", tampered)
    for flags in (["--hout-diags-sha256", "0"*64], ["--hout-diags-index", bad], []):
        with pytest.raises(SystemExit, match="2"):
            pilot.main(args + flags)
    assert "hout_diags requires a trusted index or expected_file_sha256" in capsys.readouterr().err


def test_diagonal_path_replaced_after_subset(pilot, inputs, monkeypatch):
    from tessera import export
    from tessera.errors import GrammarError

    cfg = siblings(inputs)
    path = Path(cfg["hout_diags"])
    load = export.load_hout_diags_subset

    def swap(*args, **kwargs):
        subset = load(*args, **kwargs)
        path.symlink_to(path.rename(path.with_suffix(".original")))
        return subset

    monkeypatch.setattr(export, "load_hout_diags_subset", swap)
    with pytest.raises((GrammarError, ValueError, OSError), match="symlink|changed|replaced|symbolic"):
        pilot._diagonals(cfg, cfg["units"], True)


def test_encode_peaks_precede_shared_quality(pilot, inputs, tmp_path, monkeypatch):
    import weakref
    import torch
    from safetensors.torch import load_file
    from tessera import export

    cfg = dict(siblings(inputs), check_exactness=False, refits=[4, 3])
    weights = load_file(tmp_path / "model.safetensors")
    encode, finish, score, decode = export.encode_linears_planes, pilot.Profile.finish, pilot.scorer, pilot.decode_wire
    events, live, hessians, decoded = [], [], [], []

    def encoding(*args, **kwargs):
        events.append("encode")
        assert all(obj() is None for obj in live)
        return encode(*args, **kwargs)

    def snapshot(profile):
        events.append("peak")
        return finish(profile)

    def scoring(w, h, hout):
        if len(hessians) % 2 == 0:
            assert events[-4:] == ["encode", "peak", "encode", "peak"]
        events.append("score")
        assert h.dtype == torch.float64
        if len(hessians) % 2:
            assert hessians[-1]() is h
        hessians.append(weakref.ref(h))
        fn = score(w, h, hout)
        live.extend((weakref.ref(fn), weakref.ref(h)))
        return fn

    def observe(*args):
        result = decode(*args)
        decoded.append(result)
        return result

    monkeypatch.setattr(export, "encode_linears_planes", encoding)
    monkeypatch.setattr(pilot.Profile, "finish", snapshot)
    monkeypatch.setattr(pilot, "scorer", scoring)
    monkeypatch.setattr(pilot, "decode_wire", observe)
    rows = run(pilot, tmp_path, cfg)["rows"]
    assert events == ["encode", "peak", "encode", "peak", "score", "score"] * 2
    assert all(obj() is None for obj in live)
    diag, hout = torch.arange(1., 65, dtype=torch.float64), torch.tensor([1., 2.], dtype=torch.float64)
    controls = {}
    for row, actual in zip(rows, decoded, strict=True):
        assert row["profile"]["quality_ms"] is not None
        w = weights[row["unit"] + ".weight"].double()
        error = actual.double() - w
        num, den = ((x * diag * x).sum(1) for x in (error, w))
        for k, expected in (("h_error", float(num.sum() / den.sum())),
                            ("output_loss", float((num @ hout) / (den @ hout)))):
            base = controls.setdefault((row["unit"], row["q256"], k), expected)
            assert row[k] == expected
            assert row["paired"][k] == dict(delta=expected - base, ratio=expected / base)


def test_profile_device_and_exception(pilot, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    device, calls = torch.device("cuda:1"), []

    def metric(name):
        def read(target=None):
            calls.append((name, target))
            return 0
        return read

    event = SimpleNamespace(record=lambda: calls.append("record"), elapsed_time=lambda other: 0.)
    monkeypatch.setattr(torch, "cuda", SimpleNamespace(
        Event=lambda **kwargs: event, reset_peak_memory_stats=metric("reset"), synchronize=metric("sync"),
        max_memory_allocated=metric("allocated"), max_memory_reserved=metric("reserved")))
    profile = pilot.Profile(device, 1)
    with pytest.raises(ValueError, match="interrupted"):
        with profile.phase("encode"):
            raise ValueError("interrupted")
    profile.finish()
    assert calls == [("reset", device), "record", "record", ("sync", device),
                     ("allocated", device), ("reserved", device)]


def test_collection_authority_and_unindexed_shards(pilot, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from hessian_reference_support import build_reference, PROVENANCE
    from reuse_authority_fixture import PATH
    from tessera.export import ActivationSource
    from tessera.hessian_capture import COLLECTION_SCHEMA, ReferenceHessianCollection

    h = {"a": torch.eye(32), "b": 2 * torch.eye(32)}
    refs = []
    for name, matrix in h.items():
        save_file({name + ".weight": torch.ones(2, 32)}, tmp_path / f"{name}.safetensors")
        child = build_reference(tmp_path / name, H={name: matrix})[0]
        refs.append(dict(path=str(child), sha256=hashlib.sha256(child.read_bytes()).hexdigest()))
    path = write(tmp_path / "both.collection.references.json", dict(schema=COLLECTION_SCHEMA,
                 references=refs, units=list(h), capture_sha256=ActivationSource(h, PROVENANCE).capture_sha256()))
    cfg = dict(checkpoint=str(tmp_path), hessian=path, units=list(h), rates=[384], refits=[4])
    receipts = []
    close = ReferenceHessianCollection.close

    def record(owner):
        close(owner)
        receipts.append(owner.receipt())

    monkeypatch.setattr(ReferenceHessianCollection, "close", record)
    result = run(pilot, tmp_path, cfg, "refit-screen", "--producer-authority", str(PATH))
    assert result["exactness_passed"] and receipts[0]["closed"]
    children = receipts[0]["references"]
    assert [c["loaded_entries"] for c in children if c["closed"]] == [2, 2]
    for counts in result["counters"].values():
        assert counts["physical_h_reads"] == 2
        assert counts["source_read_bytes"] == sum((tmp_path / n / "capture" / "inputs" / f"{n}.pt").stat().st_size
                                                  for n in h)


def test_invalid_json_types(pilot, tmp_path):
    path = write(tmp_path / "bad.json", [])
    with pytest.raises(SystemExit, match="2"):
        pilot.main(["compare", path, path])
    for data in (dict(units=[1]), dict(experts=[None]), dict(experts=[dict(expert="x", projections={"a": 1})])):
        with pytest.raises((ValueError, TypeError)):
            pilot._experts(data)


@pytest.mark.parametrize("inputs", [256], indirect=True)
@pytest.mark.parametrize("target", [False, True])
def test_e4m3_mx_screen(pilot, inputs, tmp_path, target):
    inputs.pop("experts")
    inputs.pop("rates")
    inputs.update(units=["layer.experts.0.w1"], scale_refit=1)
    spec = dict(routed_layers=2, experts_per_layer=3,
                projections=dict.fromkeys(("gate_proj", "up_proj", "down_proj"), [256, 256]))
    result = run(pilot, tmp_path, inputs, pilot.GRID, "--grid", "E4M3",
                 *(["--target-bpps", "5"] if target else ["--rates", "1280"]),
                 "--resident-projection", json.dumps(spec))
    control, *mx = result["rows"]
    assert control["arm"] == control["identity"]["recipe"]["plane"] == "channel"
    assert [r["scale_group_k"] for r in mx] == [32, 64, 128, 256]
    for r in result["rows"]:
        k = r["scale_group_k"]
        scale = 2048 // k if k else 32
        assert r["scale_bpp"] == scale / 256
        assert r["q256"] == (1280 - scale if target else 1280)
        assert r["target_q256"] == r["q256"] + scale
        assert r["resident_bytes"] == 64 * r["q256"] + 1028 + (512 // k if k else 8)
        assert r["paired"]["h_error"]["delta"] == r["h_error"] - control["h_error"]
        point, = result["summary"]["arms"][r["arm"]]["points"]
        assert point["scale_bytes_saved_vs_channel"] == (18 * 256 * (4 - 256 // k) if k else 0)
    assert pilot.compare(result, dict(result, rows=mx + [control]))["summary"]["silent_reassignment_allowed"]
    for row in (control, mx[0]):
        for cols in (0, -256, 256.0, True):
            bad = deepcopy(row)
            bad["identity"]["source"]["shape"][1] = cols
            with pytest.raises(ValueError, match="columns"):
                pilot.compare(result, dict(result, rows=[bad]))
    mx[0]["scale_group_k"] = 16
    with pytest.raises(ValueError):
        pilot.compare(result, result)
