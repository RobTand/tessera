"""An explicit plan entry is an obligation the direct export implements or refuses (#211).

The direct (non-partitioned) serving export used to demote an explicit
quantized target to BF16 passthrough in silence -- on a shape the grid cannot
cut, on the ``--layers`` smoke bound, on fused-group disagreement, and under
``--passthrough-unrouted`` -- and then published ``config.json`` without ever
checking the emitted roles against the plan.  The whole-layer merge path
already refuses through ``serving_parts.validate_explicit_plan``; these tests
hold the direct publication seam to the same rule.

ONE SNAPSHOT, FOUR USES (#301).  The gate above was static: it reread the
mutable ``--plan-json`` path at each of the four moments that consume it, so a
planner that regenerated or atomically replaced its output while a long export
ran made the encoded artifact and the published plan describe different
allocations -- and the gate accepted that, because an entry that had become
``"PASSTHROUGH"`` carried no obligation to check.  The tests below replace the
file mid-export and hold the publication to the plan that drove the encode,
and hold the shared gate to explicit NEGATIVE obligations.

Deliberate behaviour that must NOT change: an *implicitly* planned tensor (the
``--grid``/``--q256`` default) still passes through on a shape failure, and an
explicit ``"PASSTHROUGH"``/``"BF16"`` entry is still a passthrough.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from cpu_trellis_memo import _cpu_trellis_memo  # noqa: E402
from tessera import export_serving, serving_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
exporter = importlib.import_module("tessera.export_serving")


@pytest.fixture(scope="module", autouse=True)
def _memoized_cpu_trellis():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(*_cpu_trellis_memo())
        yield


BODY = "model.language_model.layers."


# #721: Glm5Next serves q/k/v as separate Linears (#706), so no qkv_proj fused
# group forms there.  The fused-group refusal tests name a fused-qkv architecture.
FUSED_QKV_ARCHITECTURE = "LlamaForCausalLM"


def _write(tmp_path: Path, tensors, architecture="Glm5NextForConditionalGeneration") -> Path:
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in tensors.items()},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps({
        "architectures": [architecture],
        "text_config": {"hidden_size": 32, "moe_intermediate_size": 32},
    }))
    return src


_FIXTURE_OUTPUT_SIZES = {
    "language_model.model.layers.*.mlp.down_proj": [32],
}


def _declare_fixture_geometry(monkeypatch):
    """Use the fixture's own partition list, and nothing else."""
    import copy
    from tessera.serving.contract import construction_entry as live_entry
    real = live_entry

    def _entry(architectures, contract=None):
        entry = real(architectures) if contract is None else real(architectures, contract)
        if entry is None or entry.get("architecture") != "Glm5NextForConditionalGeneration":
            return entry
        entry = copy.deepcopy(entry)
        entry.setdefault("output_sizes", {}).update(_FIXTURE_OUTPUT_SIZES)
        return entry

    monkeypatch.setattr(exporter, "construction_entry", _entry)


def _run(tmp_path, monkeypatch, tensors, plan, *extra,
         architecture="Glm5NextForConditionalGeneration"):
    _write(tmp_path, tensors, architecture)
    out = tmp_path / "out"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(
        "sys.argv",
        ["export_tessera_serving.py", str(tmp_path / "src"), str(out),
         "--grid", "E4M3", "--q256", "1024", "--device", "cpu", "--no-verify",
         "--plan-json", str(plan_path), *extra])
    _declare_fixture_geometry(monkeypatch)
    exporter.main()
    return out


def _tensor(rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=g).bfloat16()


def test_stock_twin_writes_glm_dense_mlp_checkpoint_path(tmp_path, monkeypatch):
    twin = tmp_path / "twin"
    _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, {NAME: QUANTIZED},
         "--stock-twin", str(twin))
    config = json.loads((twin / "config.json").read_text())["quantization_config"]
    assert config["config_groups"]["group_0"]["targets"] == [MODULE]
    from safetensors import safe_open
    with safe_open(twin / "model.safetensors", framework="pt") as shard:
        assert set(shard.keys()) == {NAME, NAME + "_scale"}


def test_stock_twin_refuses_glm_attention_without_a_stock_constructor(tmp_path, monkeypatch):
    module = BODY + "0.self_attn.o_proj"
    name = module + ".weight"
    monkeypatch.setitem(_FIXTURE_OUTPUT_SIZES, "language_model.model.layers.*.self_attn.o_proj", [32])
    twin = tmp_path / "twin"
    with pytest.raises(SystemExit, match="stock consumer has no quantized constructor") as caught:
        _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)}, {name: QUANTIZED},
             "--stock-twin", str(twin), "--allow-unrouted")
    assert module in str(caught.value)
    assert not twin.exists()


@pytest.mark.parametrize("module", ["lm_head", "Linear", "", ".proj", "model.", "model..proj", "re:model.proj"])
def test_stock_targets_refuse_nonpaths(module):
    with pytest.raises(ValueError, match="dotted checkpoint path") as caught:
        exporter.stock_targets([module])
    assert repr(module) in str(caught.value)


def test_stock_targets_refuse_a_group_vllm_would_skip_as_attention():
    path = "model.layers.0.LinearAttention"
    with pytest.raises(ValueError, match="Attention") as caught:
        exporter.require_stock_linears(["Qwen3ForCausalLM"], [path, path])
    assert path in str(caught.value)
    exporter.require_stock_linears(["Qwen3ForCausalLM"], [path, MODULE])


def test_stock_targets_include_only_complete_fusions():
    base = BODY + "0.mlp.shared_experts."
    gate, up, fused = (base + leaf for leaf in ("gate_proj", "up_proj", "gate_up_proj"))
    assert exporter.stock_targets([up, gate, up]) == sorted([gate, up, fused])
    from tessera.errors import GrammarError
    with pytest.raises(GrammarError, match="up_proj"):
        exporter.stock_targets([gate])


def test_stock_targets_follow_the_architecture_qkv_owner():
    module = BODY + "0.self_attn.q_proj"
    assert exporter.stock_targets([module], architecture="Glm5NextForConditionalGeneration") == [module]


def test_allow_unrouted_cannot_write_an_uncensused_stock_twin(tmp_path, monkeypatch):
    name = BODY + "0.mlp.down_proj.weight"
    twin = tmp_path / "twin"
    with pytest.raises(ValueError, match="UnknownMappedModel"):
        _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)}, {name: {"grid": "E4M3", "q256": 1024}},
             "--stock-twin", str(twin), "--allow-unrouted", architecture="UnknownMappedModel")
    assert not twin.exists() and not (tmp_path / "out").exists()


def _rewrite_plan_at_first_encode(monkeypatch, plan_path: Path, replacement):
    """Model an independent planner replacing its output mid-export.

    The hook fires inside the numerical encode -- after planning, the
    construction gate and (in a partitioned run) the sealed export identity,
    and before the plan gate and the manifest.  ``replacement is None`` deletes
    the file instead, which is what proves the exporter never reads it twice.
    """
    real = exporter.encode_linear_planes
    fired: list[int] = []

    def encode(*args, **kwargs):
        if not fired:
            fired.append(1)
            if replacement is None:
                plan_path.unlink()
            else:
                plan_path.write_text(json.dumps(replacement))
        return real(*args, **kwargs)

    monkeypatch.setattr(exporter, "encode_linear_planes", encode)
    return fired


def test_an_explicit_target_whose_shape_fails_is_refused_not_demoted(tmp_path, monkeypatch):
    """The #211 direct-writer repro: two down_proj at 31x32 and 32x32, both
    explicitly E4M3 q1024.  The 31-row tensor cannot be cut (rows % 32), and
    the export used to pass it through as BF16, name it in ignore, and publish
    a config.json that does not implement its plan."""
    bad = BODY + "0.mlp.down_proj.weight"
    good = BODY + "1.mlp.down_proj.weight"
    plan = {bad: {"grid": "E4M3", "q256": 1024}, good: {"grid": "E4M3", "q256": 1024}}
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch, {bad: _tensor(31, 32, 0), good: _tensor(32, 32, 1)}, plan)
    message = str(caught.value)
    assert bad in message and "rows" in message
    assert not (tmp_path / "out" / "config.json").exists()


def test_an_implicit_default_tensor_whose_shape_fails_still_passes_through(tmp_path, monkeypatch):
    """The deliberate default is untouched: no plan entry, no obligation."""
    bad = BODY + "0.mlp.down_proj.weight"
    good = BODY + "1.mlp.down_proj.weight"
    out = _run(tmp_path, monkeypatch,
               {bad: _tensor(31, 32, 0), good: _tensor(32, 32, 1)},
               {good: {"grid": "E4M3", "q256": 1024}})
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    assert BODY + "0.mlp.down_proj" in config["ignore"]
    targets = sorted(t for g in config["config_groups"].values() for t in g["targets"])
    assert targets == [BODY + "1.mlp.down_proj"]


def test_an_explicit_target_beyond_the_smoke_bound_is_refused(tmp_path, monkeypatch):
    """--layers N excluding a tensor the plan gives a rung is a contradiction,
    exactly as it already is for an expert stack; one of the two is wrong."""
    first = BODY + "0.mlp.down_proj.weight"
    second = BODY + "1.mlp.down_proj.weight"
    plan = {first: "PASSTHROUGH", second: {"grid": "E4M3", "q256": 1024}}
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch,
             {first: _tensor(32, 32, 0), second: _tensor(32, 32, 1)},
             plan, "--layers", "1")
    message = str(caught.value)
    assert second in message and "--layers 1" in message
    assert not (tmp_path / "out" / "config.json").exists()


def test_a_fused_group_with_an_explicit_member_and_passthrough_siblings_is_refused(tmp_path, monkeypatch):
    """q explicitly quantized, k/v explicitly PASSTHROUGH: one vLLM method per
    fused module, so the exporter cannot implement q's rung.  It used to drop
    q from the plan with a print."""
    q = BODY + "0.self_attn.q_proj.weight"
    k = BODY + "0.self_attn.k_proj.weight"
    v = BODY + "0.self_attn.v_proj.weight"
    plan = {q: {"grid": "E4M3", "q256": 1024}, k: "PASSTHROUGH", v: "PASSTHROUGH"}
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch,
             {name: _tensor(64, 32, i) for i, name in enumerate((q, k, v))}, plan,
             architecture=FUSED_QKV_ARCHITECTURE)
    message = str(caught.value)
    assert BODY + "0.self_attn.qkv_proj" in message and q in message
    assert not (tmp_path / "out" / "config.json").exists()


def test_a_fused_group_whose_explicit_members_disagree_on_scheme_is_refused(tmp_path, monkeypatch):
    q = BODY + "0.self_attn.q_proj.weight"
    k = BODY + "0.self_attn.k_proj.weight"
    v = BODY + "0.self_attn.v_proj.weight"
    plan = {q: {"grid": "E4M3", "q256": 1024},
            k: {"grid": "E2M1x2", "q256": 896},
            v: {"grid": "E4M3", "q256": 1024}}
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch,
             {name: _tensor(64, 256, i) for i, name in enumerate((q, k, v))}, plan,
             architecture=FUSED_QKV_ARCHITECTURE)
    message = str(caught.value)
    assert BODY + "0.self_attn.qkv_proj" in message
    assert not (tmp_path / "out" / "config.json").exists()


def test_passthrough_unrouted_refuses_to_drop_an_explicit_target(tmp_path, monkeypatch):
    """The flag resolves *implicitly* planned unrouted modules; an explicit rung
    on a module the runtime will not route is a contradiction to surface, not
    a target to silently shed.  (The whole-layer merge already refuses this
    artifact through validate_explicit_plan.)"""
    o = BODY + "0.self_attn.o_proj.weight"
    plan = {o: {"grid": "E4M3", "q256": 1024}}
    with pytest.raises(SystemExit) as caught:
        _run(tmp_path, monkeypatch, {o: _tensor(32, 32, 0)}, plan,
             "--passthrough-unrouted")
    message = str(caught.value)
    assert BODY + "0.self_attn.o_proj" in message and "plan" in message
    assert not (tmp_path / "out" / "config.json").exists()


def test_the_emitted_roles_are_validated_against_the_plan_before_publication(tmp_path, monkeypatch):
    """The direct export runs serving_parts.validate_explicit_plan -- the same
    gate the whole-layer merge runs -- before config.json exists.  Proved by
    injection: a validator that refuses must stop publication."""
    name = BODY + "0.mlp.down_proj.weight"

    def refuse(plan, modules, config_groups, *, source_tensors=None):
        raise ValueError("plan-verification-marker")

    monkeypatch.setattr(exporter, "validate_explicit_plan", refuse)
    with pytest.raises(SystemExit, match="plan-verification-marker"):
        _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)},
             {name: "PASSTHROUGH"}, "--layers", "0")
    assert not (tmp_path / "out" / "config.json").exists()


def test_a_compliant_passthrough_export_still_publishes(tmp_path, monkeypatch):
    """The gate accepts the artifact that implements its plan."""
    name = BODY + "0.mlp.down_proj.weight"
    out = _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)},
               {name: "PASSTHROUGH"}, "--layers", "0")
    assert (out / "config.json").exists()


def test_the_manifest_records_the_plan_content_not_only_its_path(tmp_path, monkeypatch):
    """The merged path seals options.plan into export_identity; the direct
    manifest stored only a pathname, so a later sidecar check without
    --plan-json could not recover the obligation (#211).  The content rides
    in the manifest beside the path."""
    name = BODY + "0.mlp.down_proj.weight"
    plan = {name: "PASSTHROUGH"}
    out = _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)}, plan,
               "--layers", "0")
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["plan"] == plan
    assert manifest["plan_json"] is not None


# --- one snapshot from planning to publication (#301) -----------------------

NAME = BODY + "0.mlp.down_proj.weight"
MODULE = BODY + "0.mlp.down_proj"
QUANTIZED = {"grid": "E4M3", "q256": 1024}


def _emitted_role(out: Path) -> dict:
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    roles = [r for m in manifest["modules"].values() for r in m["roles"]]
    assert len(roles) == 1, roles
    return roles[0]


def test_a_plan_replaced_during_encode_does_not_change_the_published_plan(tmp_path, monkeypatch):
    """The #301 repro.  An E4M3 q1024 plan drives the encode; the file is
    replaced with ``PASSTHROUGH`` while the unit is being encoded.  The export
    used to publish a manifest recording PASSTHROUGH for a tensor it had just
    written as an E4M3 q1024 wire -- and the pre-publication gate accepted it,
    because it reread the same replaced file and a PASSTHROUGH entry carried
    no obligation."""
    plan = {NAME: dict(QUANTIZED)}
    fired = _rewrite_plan_at_first_encode(monkeypatch, tmp_path / "plan.json",
                                          {NAME: "PASSTHROUGH"})
    out = _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, plan)
    assert fired, "the encode hook never ran; the repro proves nothing"
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["plan"] == plan
    role = _emitted_role(out)
    assert (role["grid"], role["q256"]) == ("E4M3", 1024)
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    targets = sorted(t for g in config["config_groups"].values() for t in g["targets"])
    assert targets == [MODULE] and MODULE not in config["ignore"]


def test_a_plan_replaced_after_validation_does_not_change_the_published_plan(tmp_path, monkeypatch):
    """The second acceptance case: the replacement lands between the
    pre-publication gate and the manifest write, which used to be two separate
    reads of the same mutable path."""
    plan = {NAME: dict(QUANTIZED)}
    plan_path = tmp_path / "plan.json"
    real = exporter.validate_explicit_plan
    fired: list[int] = []

    def validate_then_replace(*args, **kwargs):
        real(*args, **kwargs)
        fired.append(1)
        plan_path.write_text(json.dumps({NAME: "PASSTHROUGH"}))

    monkeypatch.setattr(exporter, "validate_explicit_plan", validate_then_replace)
    out = _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, plan)
    assert fired, "the gate never ran; the repro proves nothing"
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["plan"] == plan
    assert (_emitted_role(out)["grid"], _emitted_role(out)["q256"]) == ("E4M3", 1024)


def test_the_plan_file_is_read_once_and_never_reread(tmp_path, monkeypatch):
    """Deleting the file after planning is the strongest statement of the same
    rule: an export that still needs it has more than one snapshot."""
    plan = {NAME: dict(QUANTIZED)}
    fired = _rewrite_plan_at_first_encode(monkeypatch, tmp_path / "plan.json", None)
    out = _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, plan)
    assert fired and not (tmp_path / "plan.json").exists()
    assert json.loads((out / "tessera_serving_manifest.json").read_text())["plan"] == plan


def test_a_partitioned_export_seals_the_snapshot_it_planned(tmp_path, monkeypatch):
    """The partition path seals ``options.plan`` into ``export_identity``, which
    every sibling part is compared against at merge.  It is the third read of
    the same path and must be the same snapshot."""
    plan = {NAME: dict(QUANTIZED)}
    fired = _rewrite_plan_at_first_encode(monkeypatch, tmp_path / "plan.json", None)
    out = _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, plan,
               "--partition", "0/1", "--partition-runtime-image",
               "example/runtime@sha256:" + "0" * 64)
    assert fired
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["export_partition"]["identity"]["options"]["plan"] == plan
    assert manifest["plan"] == plan


def test_partition_rejects_replaced_source(tmp_path, monkeypatch):
    claim = exporter.claim_export_outputs

    def replace_after_hash(*args, **kwargs):
        claim(*args, **kwargs)
        replacement = tmp_path / "new"
        save_file({NAME: _tensor(32, 32, 1)}, replacement)
        replacement.replace(tmp_path / "src" / "model.safetensors")

    monkeypatch.setattr(exporter, "claim_export_outputs", replace_after_hash)
    with pytest.raises(ValueError, match="model.safetensors"):
        _run(tmp_path, monkeypatch, {NAME: _tensor(32, 32, 0)}, {NAME: dict(QUANTIZED)},
             "--partition", "0/1", "--partition-runtime-image", "example/runtime@sha256:" + "0" * 64)
    assert not (tmp_path / "out" / "tessera_serving_manifest.json").exists()


def test_a_passthrough_plan_entry_refuses_a_quantized_emitted_role():
    """The complete-plan gate skipped ``PASSTHROUGH``/``BF16`` entries, so an
    explicit negative obligation was the one plan statement nothing checked.
    It is the same shared gate the whole-layer merge runs."""
    from tessera.serving_parts import validate_explicit_plan

    modules = {MODULE: {"family": "TESSERA_FP8", "structure": "dense", "roles": [
        {"tensor": NAME, "role": "down_proj", "rows": 32, "cols": 32,
         "grid": "E4M3", "q256": 1024}]}}
    groups = {"dense": {"targets": [MODULE], "scheme": {"family": "TESSERA_FP8"}}}
    validate_explicit_plan({NAME: dict(QUANTIZED)}, modules, groups)   # the control
    for spelling in ("PASSTHROUGH", "BF16"):
        with pytest.raises(ValueError) as caught:
            validate_explicit_plan({NAME: spelling}, modules, {})
        assert NAME in str(caught.value) and spelling in str(caught.value)


def test_a_passthrough_stack_entry_refuses_an_emitted_routed_moe_module():
    from tessera.serving_parts import validate_explicit_plan

    stack = BODY + "0.mlp.experts"
    modules = {stack: {"family": "TESSERA_FP8", "structure": "routed_moe", "roles": []}}
    with pytest.raises(ValueError) as caught:
        validate_explicit_plan({stack: "PASSTHROUGH"}, modules, {})
    assert stack in str(caught.value) and "PASSTHROUGH" in str(caught.value)


def test_main_and_twin_shards_are_readable_by_an_unprivileged_consumer(tmp_path, monkeypatch):
    """A root container's 0600 safetensors result must cross the host handoff.

    The same test runs as an ordinary user in CPU CI; the root-writer arm
    drops the reader to nobody and therefore exercises the other-read bit.
    """
    import hashlib
    import os
    import stat
    import subprocess
    import sys
    import tempfile

    real_save = exporter.save_file
    written = []
    sources = []

    def private_save(tensors, filename, **kwargs):
        real_save(tensors, filename, **kwargs)
        path = Path(filename)
        path.chmod(0o600)  # reproduce the measured writer result on every library version
        written.append(hashlib.sha256(path.read_bytes()).hexdigest())
        source = root / "src" / "model.safetensors"
        sources.append((stat.S_IMODE(source.stat().st_mode), hashlib.sha256(source.read_bytes()).hexdigest()))

    monkeypatch.setattr(exporter, "save_file", private_save)
    with tempfile.TemporaryDirectory(prefix="tessera-shard-handoff-", dir="/tmp") as directory:
        root = Path(directory)
        root.chmod(0o755)
        name = "model.layers.0.mlp.down_proj.weight"
        out = _run(root, monkeypatch, {name: _tensor(32, 32, 0)},
                   {name: "BF16"}, "--layers", "0", "--stock-twin", str(root / "twin"),
                   architecture="Qwen3ForCausalLM")
        for destination, digest in zip((out, root / "twin"), written, strict=True):
            path = destination / "model.safetensors"
            assert stat.S_IMODE(path.stat().st_mode) == 0o644
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            # The directory is a traversable artifact destination; this test
            # targets the newly written shard, not umask policy for ancestors.
            destination.chmod(0o755)
            consumer = 65534 if os.geteuid() == 0 else os.geteuid()
            kwargs = {"user": consumer, "group": 65534, "extra_groups": []} if os.geteuid() == 0 else {}
            read = subprocess.run([sys.executable, "-c",
                "import hashlib,os,pathlib,sys; assert os.geteuid()!=0; "
                "print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())",
                str(path)], capture_output=True, text=True, **kwargs)
            assert read.returncode == 0, read.stderr
            assert read.stdout.strip() == digest
        assert len(written) == 2
        source = root / "src" / "model.safetensors"
        assert all(value == (stat.S_IMODE(source.stat().st_mode),
                             hashlib.sha256(source.read_bytes()).hexdigest()) for value in sources)


def test_a_failed_shard_write_keeps_the_previous_published_bytes(tmp_path, monkeypatch):
    name = BODY + "0.mlp.down_proj.weight"
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "model.safetensors"
    previous.write_bytes(b"previous published shard")

    def failed_save(_tensors, filename, **_kwargs):
        Path(filename).write_bytes(b"incomplete replacement")
        raise OSError("writer failed before publication")

    monkeypatch.setattr(exporter, "save_file", failed_save)
    with pytest.raises(OSError, match="before publication"):
        _run(tmp_path, monkeypatch, {name: _tensor(32, 32, 0)},
             {name: "BF16"}, "--layers", "0")
    assert previous.read_bytes() == b"previous published shard"
    assert sorted(p.name for p in out.iterdir()) == ["model.safetensors"]


def test_plan_snapshot_hashes_the_exact_crlf_bytes(tmp_path):
    import hashlib
    entries = {NAME: "PASSTHROUGH"}
    raw = json.dumps(entries, indent=2).replace("\n", "\r\n").encode("utf-8")
    plan = tmp_path / "crlf-plan.json"
    plan.write_bytes(raw)
    snapshot = exporter.PlanSnapshot.read(plan)
    assert snapshot.sha256 == hashlib.sha256(raw).hexdigest()
    assert snapshot.published() == entries
    plan.write_bytes(b"{}")
    assert snapshot.sha256 == hashlib.sha256(raw).hexdigest()
    assert snapshot.published() == entries


@pytest.mark.parametrize("leaves,owner", [
    (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "self_attn.qkv_proj"),
    (("mlp.gate_proj", "mlp.up_proj"), "mlp.gate_up_proj"),
])
def test_fused_activation_disagreement_precedes_encoding(tmp_path, monkeypatch, leaves, owner):
    from tessera.metadata import FP8_T2

    names = [BODY + "0." + leaf + ".weight" for leaf in leaves]
    plan = {name: {"grid": "E4M3", "q256": 1024} for name in names}
    plan[names[-1]]["activation_contract"] = FP8_T2
    with pytest.raises(SystemExit, match=rf"fused module .*{owner}.*{FP8_T2}"):
        _run(tmp_path, monkeypatch, {name: _tensor(64, 256, i) for i, name in enumerate(names)},
             plan, architecture=FUSED_QKV_ARCHITECTURE)
    assert not (tmp_path / "out").exists()


# --- the export refuses an unstampable commit before writing any byte (#714) ---
# R3 attempt 3 streamed 120 shards and only then refused: the refusal is
# correct, its timing is the defect. These tests drive ``main()`` on a tiny CPU
# fixture with every commit source blinded (no git, no TESSERA_GIT, no install
# commit -- the linked-worktree case), counting shard writes through a fake
# writer. The driver is mutated (argv, env, monkeypatched writer); the fixture
# is an ordinary tiny checkpoint.

FAKE_COMMIT = "failfast-fake-commit"


def _tiny_source(path):
    path.mkdir()
    (path / "config.json").write_text("{}")
    save_file({"model.layers.0.mlp.down_proj.weight": torch.zeros(64, 64)},
              str(path / "model.safetensors"))


def _blind_commit(monkeypatch):
    monkeypatch.delenv("TESSERA_GIT", raising=False)
    monkeypatch.setattr(subprocess, "check_output", _no_git)
    # ``git_hash`` moved to the identity owner (tessera.serving_parts) and
    # resolves its install fallback there; the blind stays on that owner.
    monkeypatch.setattr(serving_parts, "_installed_commit_id", lambda: None)


def _no_git(*args, **kwargs):
    raise FileNotFoundError("no git here")


def _counting_writer(monkeypatch):
    writes = []
    real = export_serving.save_serving_shard

    def _count(payload, destination):
        writes.append(destination.name)
        return real(payload, destination)

    monkeypatch.setattr(export_serving, "save_serving_shard", _count)
    return writes


def _run_main(monkeypatch, src, out):
    # --allow-unrouted: the synthetic module is uncensused, so the pinned
    # runtime routes nothing through the plugin; the research escape encodes
    # it as dead wire (stamping the refusal into serving_gate) instead of
    # refusing or passing everything through. That keeps the driver on the
    # normal encode path to the manifest stamp. Driver mutation, not fixture.
    # --grid BF16: the default NVFP4 route needs static input scales; BF16
    # needs none, and the encode of one tiny weight on CPU is seconds.
    monkeypatch.setattr("sys.argv",
                        ["export_serving", str(src), str(out), "--device", "cpu",
                         "--allow-unrouted", "--grid", "BF16"])
    return export_serving.main()


def test_unstampable_commit_refuses_before_any_write(tmp_path, monkeypatch):
    src = tmp_path / "src"
    _tiny_source(src)
    out = tmp_path / "out"
    _blind_commit(monkeypatch)
    writes = _counting_writer(monkeypatch)
    with pytest.raises(SystemExit, match="cannot stamp the Tessera commit"):
        _run_main(monkeypatch, src, out)
    assert writes == [], f"the write phase ran before the refusal: {writes}"


def test_tessera_git_export_stamps_the_same_value(tmp_path, monkeypatch):
    """Value continuity: a TESSERA_GIT export stamps the env value, before
    and after the hoist."""
    src = tmp_path / "src"
    _tiny_source(src)
    out = tmp_path / "out"
    # Blind git as well: where git resolves, the git path shadows the env
    # path by design, so the env path is only deterministic with git blind.
    _blind_commit(monkeypatch)
    monkeypatch.setenv("TESSERA_GIT", FAKE_COMMIT)
    _run_main(monkeypatch, src, out)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["git"] == FAKE_COMMIT
