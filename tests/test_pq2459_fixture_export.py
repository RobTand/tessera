"""Cached-routed exports must build the supplement plan before either CLI path.

These probes cover plan construction, sealed-source preflight, and backend
command dispatch, not wire construction or GPU qualification.
"""
from __future__ import annotations

import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from child_env import child_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import pq2459_fixture_export as exporter
from tools import pq2459_source

PACKET = ROOT / "docs/measurements/pq2459-fixture-inputs.json"
SUFFIX = "_runtime_1bd4e9052e00b217fe52b40a9b9a9e2445b6cdd504bef051d8410d3fbc72a96e"

EXPECTED = {
    ("TESSERA_BF16_K1", "dense", "batch", (832, 880, 960, 1024, 1088)),
    ("TESSERA_BF16_K1", "dense", "decode", (832, 880, 960, 1024, 1088)),
    ("TESSERA_BF16_K1", "routed_moe", "batch", (1024,)),
    ("TESSERA_BF16_K1", "routed_moe", "decode", (1024,)),
    ("TESSERA_E4M3_K1", "dense", "batch", (832, 960, 1024, 1088)),
    ("TESSERA_E4M3_K1", "dense", "decode", (832, 960, 1024, 1088)),
    ("TESSERA_E4M3_K1", "routed_moe", "batch", (896, 928, 1024, 1088)),
    ("TESSERA_E4M3_K1", "routed_moe", "decode", (896, 928, 1024, 1088)),
}

PREFIX = "model.language_model.layers."
# This eleven-unit roster is the additive fixture decision, not a format menu.
DENSE_RECIPES = {
    PREFIX + suffix + ".weight": {"grid": grid, "q256": q256}
    for suffix, grid, q256 in (
        ("0.mlp.gate_proj", "BF16", 880),
        ("0.mlp.up_proj", "BF16", 880),
        ("0.mlp.down_proj", "BF16", 880),
        ("1.mlp.gate_proj", "BF16", 1088),
        ("1.mlp.up_proj", "BF16", 1088),
        ("1.mlp.down_proj", "BF16", 1024),
        ("2.mlp.gate_proj", "E4M3", 1024),
        ("2.mlp.up_proj", "E4M3", 1024),
        ("2.mlp.down_proj", "E4M3", 1088),
        ("3.mlp.shared_experts.gate_proj", "BF16", 880),
        ("3.mlp.shared_experts.up_proj", "BF16", 880),
    )
}
ROUTED = PREFIX + "4.mlp.experts"
UNSELECTED = PREFIX + "3.self_attn.q_proj.weight"


@pytest.fixture
def invocation(tmp_path):
    original = {name: {"grid": "E4M3", "q256": 960} for name in DENSE_RECIPES}
    original.update({ROUTED: {"grid": "BF16", "q256": 1024},
                     PREFIX + "5.mlp.experts": "PASSTHROUGH",
                     UNSELECTED: {"grid": "E4M3", "q256": 960}})
    original_path = tmp_path / "original.json"
    original_path.write_text(json.dumps(original))
    source = tmp_path / "source"
    source.mkdir()
    output, plan = tmp_path / "export", tmp_path / "plan.json"
    archive = ROOT / "experiments/pq2459/source-9eef9fea6.tar"
    cache = tmp_path / "cached-routed.json"
    # Backend cache intake is outside these preflight/dispatch probes.
    args = ["--source", str(source), "--original-plan", str(original_path),
            "--cached-routed", str(cache), "--producer-package", str(tmp_path / "producer"),
            "--producer-source-sha256", "dispatch-producer-digest",
            "--producer-authority", str(ROOT / "experiments/pq2459/producer_authority.py"),
            "--hessian", str(tmp_path / "hessian"),
            "--source-digest-cache", str(tmp_path / "digests"),
            "--output", str(output), "--plan-output", str(plan), "--intake-threads", "1",
            "--source-archive", str(archive),
            "--source-archive-sha256", hashlib.sha256(archive.read_bytes()).hexdigest()]
    return SimpleNamespace(args=args, original=original, original_path=original_path,
                           source=source, output=output, plan=plan, cache=cache)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cached_routed_preflight_uses_sealed_parsers(invocation, tmp_path, device):
    # Keep the dispatch probes runnable in the dependency-free hosted pure job.
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.torch").save_file

    names = [*DENSE_RECIPES, UNSELECTED,
             *(ROUTED + ".0." + role + ".weight"
               for role in ("gate_proj", "up_proj", "down_proj"))]
    save_file({name: torch.zeros((2, 2)) for name in names},
              str(invocation.source / "model.safetensors"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/pq2459_fixture_export.py"),
         *invocation.args, "--device", device, "--preflight"],
        env=child_env(TMPDIR=str(tmp_path)), capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The producer-authority loader logs its path before the JSON receipt.
    receipt = json.loads(result.stdout.splitlines()[-1])
    assert receipt["dense_units"] == 11
    assert receipt["source_shards"] == 1
    assert receipt["routed_source_units"] == 3
    assert receipt["qualified_cells"] == 0
    assert Path(receipt["source"]["archive"]) == Path(
        invocation.args[invocation.args.index("--source-archive") + 1])
    assert not invocation.plan.exists()
    assert not invocation.output.exists()


@pytest.mark.parametrize("device,backend_status", [("cpu", 0), ("cuda", 7)])
def test_cached_routed_export_writes_supplement_and_dispatches(
        invocation, monkeypatch, device, backend_status):
    monkeypatch.setattr(pq2459_source, "activate_source", lambda *_args: {})
    commands = []

    def run(command, *, check):
        assert check is False
        commands.append(command)
        return SimpleNamespace(returncode=backend_status)

    monkeypatch.setattr(exporter.subprocess, "run", run)
    original_bytes = invocation.original_path.read_bytes()
    assert exporter.main([*invocation.args, "--device", device]) == backend_status
    plan = json.loads(invocation.plan.read_text())
    assert plan == {**DENSE_RECIPES, ROUTED: invocation.original[ROUTED],
                    PREFIX + "5.mlp.experts": "PASSTHROUGH", UNSELECTED: "PASSTHROUGH"}
    assert invocation.original_path.read_bytes() == original_bytes
    assert len(commands) == 1
    command = commands[0]
    prefix = ([sys.executable, "-m", "tessera.export_serving"] if device == "cpu" else
              [sys.executable, str(ROOT / "tools/pq2459_export_progress.py")])
    assert command == [
        *prefix, str(invocation.source), str(invocation.output), "--device", device,
        "--plan-json", str(invocation.plan), "--cached-expert-units", str(invocation.cache),
        "--cached-producer-package", invocation.args[invocation.args.index("--producer-package") + 1],
        "--cached-producer-source-sha256", "dispatch-producer-digest",
        "--producer-authority", str(ROOT / "experiments/pq2459/producer_authority.py"),
        "--hessian", invocation.args[invocation.args.index("--hessian") + 1],
        "--cached-hessian-identity", "committed", "--cached-intake-threads", "1",
        "--source-digest-cache", invocation.args[invocation.args.index("--source-digest-cache") + 1],
        "--fit-tp-size", "2",
    ]
    assert not invocation.output.exists()


def test_authorized_cells_have_actual_wire_geometry():
    packet = json.loads(PACKET.read_text())
    assert {(cell["family"], cell["structure"], cell["regime"], tuple(cell["q256"]))
            for cell in packet["cells"]} == EXPECTED
    for cell in packet["cells"]:
        name = cell["family"].lower()
        assert cell["id"] == f"{name}_{cell['structure']}_sm121_{cell['regime']}_resident" + SUFFIX
        assert cell["runtime"]["tessera_commit"] == packet["serving"]["commit"]
        assert cell["runtime"]["serving_source_sha256"] == packet["serving"]["source_sha256"]
        shapes = packet["profiles"][cell["profiles"][0]][cell["structure"] + "_nk"]
        required = set(product(cell["q256"], map(tuple, shapes)))
        observed = {(wire["q256"], tuple(wire["rank_local_nk"]))
                    for wire in cell["wires"]}
        assert required <= observed, (cell["id"], required - observed)
        for wire in cell["wires"]:
            assert wire["bytes"] > 0
            assert len(bytes.fromhex(wire["sha256"])) == 32
            assert wire["artifact"] in packet["artifacts"]
            assert ".45." not in wire["target"]
    assert set(packet["entrypoints"]) == {"tr3_batch", "speed_batch", "speed_decode"}
    assert len(packet["token_inputs"]["receipt"]["arrays"]) == 25
    assert packet["qualification"]["qualified_cells"] == 0
    assert packet["authorization"]["decision"] == "dec-1009-160015-14aa"
