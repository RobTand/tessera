"""The exporter's producer selection, its receipt, and the joined encode.

Two contracts live here, both sealed into the artifacts the exporter writes.

**Producer selection** (``TESSERA_PRODUCER_PYTHON``): a partition producer
that claims a genuine lineage must run under the interpreter it named, from
that interpreter's *installed* distribution -- not a sys.path or PYTHONPATH
shadow, however equal the bytes -- against a clean checkout of a commit that
descends from the genuine ancestor, projected to the files a wheel actually
ships (``tessera._dev`` is repository tooling and no wheel carries it).  The
receipt binds every one of those facts, and the partition stamp seals it, so
two parts of one checkpoint cannot join unless one producer wrote both.

**Joined fresh encodes** (``--encode-batch``): N same-shape units of one
stack ride one ``encode_linears_planes`` call.  Every blob is byte-identical
to the one-unit encode, so this is a machine schedule -- and the value is
sealed into the part identity anyway (a conservative exact comparison: parts
batched differently refuse to merge), because a knob whose only defence is a
byte-equality test stays a knob only while someone runs the test.

The auth success path runs the real exporter in a subprocess under a fixture
install (a synthetic site-packages, the ``test_serving_plan_schema``
precedent): this process imports tessera from the checkout, which is exactly
the shadow the contract refuses.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import types
from functools import partial
from pathlib import Path

import pytest

from _serving_wire import inline_unit

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from tessera import export_serving as export
from tessera import serving_parts as parts
from tessera import source_profiles

from export_serving_support import (
    EXPERTS, HIDDEN, PART_ARGV, ROOT, STACK,
    _checkpoint, _config, _declare_fixture_geometry, _fixture_install,
    _fixture_output_sizes, _git, _selected_export_argv, _selected_export_env, _write,
)


# --------------------------------------------------------------------------
# Fixtures: the miniature checkpoint and the in-process exporter run
# --------------------------------------------------------------------------


def _export(tmp_path, monkeypatch, tensors, plan, *extra, config=None):
    _declare_fixture_geometry(monkeypatch)
    src = _write(tmp_path, tensors, config)
    out = tmp_path / "out"
    argv = ["export", str(src), str(out), "--grid", "E4M3", "--q256", "1024",
            "--passthrough-unrouted", *extra]
    if plan is not None:
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(plan))
        argv += ["--plan-json", str(plan_path)]
    monkeypatch.setattr("sys.argv", argv)
    export.main()
    return out


def _part_manifest(out: Path) -> dict:
    return json.loads((out / "tessera_serving_manifest.json").read_text())


# --------------------------------------------------------------------------
# Producer selection: the refusals, in process
# --------------------------------------------------------------------------

def test_no_selection_authenticates_nothing(monkeypatch):
    monkeypatch.delenv("TESSERA_PRODUCER_PYTHON", raising=False)
    monkeypatch.delenv("TESSERA_PRODUCER_SOURCE", raising=False)
    assert export.authenticate_producer_python() is None


def test_a_relative_selection_refuses_by_variable_name(monkeypatch):
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", "python3")
    with pytest.raises(SystemExit, match="TESSERA_PRODUCER_PYTHON"):
        export.authenticate_producer_python()


def test_a_selection_this_process_is_not_refuses_by_variable_name(monkeypatch):
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", "/usr/bin/definitely-not-python3")
    with pytest.raises(SystemExit) as caught:
        export.authenticate_producer_python()
    message = str(caught.value)
    assert "TESSERA_PRODUCER_PYTHON" in message
    assert sys.executable in message, "the refusal names the interpreter that is running"


def test_a_selection_without_a_source_reference_refuses(monkeypatch):
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", sys.executable)
    monkeypatch.delenv("TESSERA_PRODUCER_SOURCE", raising=False)
    with pytest.raises(SystemExit, match="TESSERA_PRODUCER_SOURCE"):
        export.authenticate_producer_python()


def _source_reference(tmp_path, *, dirty=False, ancestor=True) -> tuple[Path, str]:
    """A fixture checkout; returns (root, the fixture's ancestry reference).

    With ``ancestor`` the package commit is a real DESCENDANT of the
    reference commit; without it the package is the root commit itself, so
    nothing descends from the reference a caller names.  The package bytes
    are this tree's own and the pyproject is this tree's own, so the
    packaging projection is the real one.
    """
    root = tmp_path / "checkout"
    root.mkdir()
    _git("init", "-q", "-b", "main", cwd=root)
    _git("config", "user.email", "fixture@tessera", cwd=root)
    _git("config", "user.name", "fixture", cwd=root)
    shutil.copy2(ROOT / "pyproject.toml", root / "pyproject.toml")
    if ancestor:
        (root / "README").write_text("the reference commit carries no package\n")
        _git("add", "-A", cwd=root)
        _git("commit", "-q", "-m", "reference", cwd=root)
    shutil.copytree(ROOT / "src" / "tessera", root / "src" / "tessera",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "README").write_text("the package commit\n" if ancestor else "the only commit\n")
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "package" if ancestor else "package as root", cwd=root)
    base = _fixture_ancestor(root)
    if dirty:
        tracked = root / "src" / "tessera" / "exact.py"
        tracked.write_text(tracked.read_text() + "\n# dirty\n")
    return root, base


def test_a_dirty_source_reference_refuses_by_variable_name(monkeypatch, tmp_path):
    root, _base = _source_reference(tmp_path, dirty=True)
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", sys.executable)
    monkeypatch.setenv("TESSERA_PRODUCER_SOURCE", str(root / "src" / "tessera"))
    with pytest.raises(SystemExit) as caught:
        export.authenticate_producer_python()
    assert "TESSERA_PRODUCER_SOURCE" in str(caught.value)
    assert "dirty" in str(caught.value)


def test_a_source_reference_outside_the_lineage_refuses(monkeypatch, tmp_path):
    root, _base = _source_reference(tmp_path, ancestor=False)
    unrelated = _git("commit-tree", "HEAD^{tree}", "-m", "unrelated root", cwd=root).stdout.strip()
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", sys.executable)
    monkeypatch.setenv("TESSERA_PRODUCER_SOURCE", str(root / "src" / "tessera"))
    with pytest.raises(SystemExit) as caught:
        export.authenticate_producer_python(expected_package=root / "src" / "tessera",
                                            descends_from=unrelated)
    assert "TESSERA_PRODUCER_SOURCE" in str(caught.value)
    assert f"does not descend from {unrelated}" in str(caught.value)


def test_the_genuine_ancestor_reference_is_a_full_commit_name():
    assert export.GENUINE_PRODUCER_ANCESTOR == \
        "b770727c50eef822132518bdc4fd6efe84359c9e"


def test_this_process_imports_a_shadow_and_refuses_by_variable_name(monkeypatch, tmp_path):
    """The session imports tessera from the checkout, which is no install.

    That is precisely the legacy experiments shim: ``checkout/src`` on the
    path, bytes equal to anything you like, and no distribution behind it.
    Selection must refuse it by name whatever the bytes say.
    """
    root, _base = _source_reference(tmp_path)
    monkeypatch.setenv("TESSERA_PRODUCER_PYTHON", sys.executable)
    monkeypatch.setenv("TESSERA_PRODUCER_SOURCE", str(root / "src" / "tessera"))
    with pytest.raises(SystemExit) as caught:
        export.authenticate_producer_python(expected_package=root / "src" / "tessera",
                                            descends_from=_fixture_ancestor(root))
    message = str(caught.value)
    assert "TESSERA_PRODUCER_PYTHON" in message
    assert "installed" in message


def test_a_foreign_loaded_submodule_refuses_with_installed_init(tmp_path, monkeypatch):
    """THE MIXED ORIGIN: an installed ``__init__`` beside a submodule imported
    from elsewhere.  The fake init entry stands in for the install; the real
    ``tessera.export_serving`` of this process stays imported from the
    checkout -- exactly the shape that must refuse, naming the exporter
    module, before anything else in the authentication can pass."""
    site = _fixture_install(tmp_path / "site")
    installed_pkg = site / "tessera"
    payload = {name: (installed_pkg / name).read_bytes() for name in ("__init__.py", "export_serving.py")}
    fake = types.ModuleType("tessera")
    fake.__file__ = str(installed_pkg / "__init__.py")
    fake.__path__ = [str(installed_pkg)]
    monkeypatch.setitem(sys.modules, "tessera", fake)
    with pytest.raises(SystemExit) as caught:
        export._require_loaded_origins(installed_pkg, payload)
    message = str(caught.value)
    assert "TESSERA_PRODUCER_PYTHON" in message
    assert "loaded module" in message and "mixed origin" in message.lower()


def _fixture_ancestor(root):
    """The fixture's chosen ancestry reference: its base commit."""
    return _git("rev-list", "--max-parents=0", "HEAD", cwd=root).stdout.strip()


# --------------------------------------------------------------------------
# Producer selection: the receipt, in a real subprocess under a fixture install
# --------------------------------------------------------------------------


def _run_selected_exporter(tmp_path, site, repo):
    """Run the real exporter under the fixture install.

    The driver declares the fixture ancestry and miniature output partitions.
    All identity checks, origin checks and receipt sealing use production code.
    """
    src = _write(tmp_path, {
        n: (w[:32, :32] if ".mlp." in n and not n.startswith(STACK) and not n.endswith(".gate.weight")
            else w[:HIDDEN, :HIDDEN])
        for n, w in _checkpoint(1).items()
    }, _config(1, inter=HIDDEN))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({STACK: {"grid": "E4M3", "q256": 768}}))
    out = tmp_path / "out"
    base = _fixture_ancestor(repo)
    driver = tmp_path / "driver.py"
    sizes = _fixture_output_sizes(hidden=32, mlp_inter=32, shared_inter=32)
    driver.write_text(
        "from functools import partial\n"
        "from tessera import export_serving as export\n"
        "real = export.authenticate_producer_python\n"
        "export.authenticate_producer_python = "
        f"lambda *a, **k: real(*a, descends_from={base!r}, **k)\n"
        # The fixture is a miniature; state its own partition lists here,
        # inside the subprocess, beside the ancestry binding above.
        "import copy\n"
        "from tessera.serving.contract import construction_entry as live_entry\n"
        "small = copy.deepcopy(live_entry(['Glm5NextForConditionalGeneration']))\n"
        f"small['output_sizes'].update({sizes!r})\n"
        "export.construction_entry = lambda architectures, contract=None: small\n"
        "export.encode_linear_planes = partial(export.encode_linear_planes, scale_refit=0)\n"
        "export.main()\n")
    done = subprocess.run(
        [sys.executable, str(driver), *_selected_export_argv(src, out, plan_path, q256=256)],
        cwd=str(tmp_path), env=_selected_export_env(site, repo),
        capture_output=True, text=True, timeout=900)
    return done, out


def test_a_selected_producer_seals_its_receipt_and_commit(tmp_path):
    """The one full-authentication path in this suite, end to end.

    The subprocess runs under the fixture install (its tessera is an
    installed distribution, not a path entry), against the fixture checkout
    (clean, a real descendant of the fixture's chosen reference).  The part
    identity carries the receipt; the manifest's commit stamp is the
    receipt's verified head -- a wheel install has no git and no direct_url
    commit, so without the receipt the exporter could not stamp at all.
    """
    repo, _base = _source_reference(tmp_path)
    site = _fixture_install(tmp_path / "site")
    done, out = _run_selected_exporter(tmp_path, site, repo)
    assert done.returncode == 0, done.stderr[-4000:]
    manifest = _part_manifest(out)
    identity = manifest["export_partition"]["identity"]
    receipt = identity["producer"]
    head = _git("rev-parse", "HEAD", cwd=repo).stdout.strip()
    assert receipt["schema"] == "tessera.producer_python.v1"
    assert receipt["requested_interpreter"] == receipt["interpreter"] == sys.executable
    assert receipt["executable_sha256"] == \
        hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    assert receipt["sys_prefix"] == sys.prefix
    # The producer's observed execution environment, as observed -- never a
    # claim about the reader/runtime image the parts are destined for.
    assert receipt["python_version"] == platform.python_version()
    assert receipt["torch_version"] == torch.__version__
    assert receipt["git_head"] == head
    assert receipt["descends_from"] == _fixture_ancestor(repo)
    assert receipt["expected_package_sha256"] == receipt["package_sha256"]
    assert receipt["runtime_contract_sha256"] == hashlib.sha256(
        (site / "tessera" / "serving" / "runtime_contract.json").read_bytes()).hexdigest()
    # The projection is the wheel's roster: _dev is repository tooling and
    # ships in neither the expectation nor the install.
    assert "producer" in manifest
    assert manifest["git"] == head, "the selected producer stamps its verified head"
    assert manifest["encode_batch"] == 1
    assert identity["options"]["encode_batch"] == 1
    # No variable claim stands in for the verification: TESSERA_GIT was not
    # in the environment, and the stamp names the fixture's own HEAD.


def test_an_installed_payload_that_drifts_from_the_source_refuses(tmp_path):
    """Installed-vs-source equality is checked on the bytes: a transient
    mismatch (an install one edit behind its checkout) refuses by name."""
    repo, _base = _source_reference(tmp_path)
    site = _fixture_install(tmp_path / "site")
    drifted = site / "tessera" / "exact.py"
    drifted.write_text(drifted.read_text() + "\n# one edit behind\n")
    done, out = _run_selected_exporter(tmp_path, site, repo)
    assert done.returncode != 0
    assert "TESSERA_PRODUCER_SOURCE" in done.stderr
    assert not out.exists() or not (out / "tessera_serving_manifest.json").exists()


def test_an_installed_payload_with_an_extra_file_refuses_by_roster(tmp_path):
    """The roster is compared before any byte: a file the source never shipped
    refuses by name, with the file in the message."""
    repo, _base = _source_reference(tmp_path)
    site = _fixture_install(tmp_path / "site")
    (site / "tessera" / "unshipped_module.py").write_text("# not in the source\n")
    done, out = _run_selected_exporter(tmp_path, site, repo)
    assert done.returncode != 0
    assert "TESSERA_PRODUCER_PYTHON" in done.stderr
    assert "projected wheel roster" in done.stderr and "unshipped_module.py" in done.stderr
    assert not out.exists() or not (out / "tessera_serving_manifest.json").exists()


# --------------------------------------------------------------------------
# Merge: one producer per checkpoint, one scale file, one batch schedule
# --------------------------------------------------------------------------

def _merge(tmp_path, edit=None):
    """Two parts per the ``test_serving_parts`` fixture, both sealed by ONE
    receipt; ``edit`` then mutates part 1's identity.  The edits are what a
    real second part could differ by -- a different producer, a missing
    receipt, another batch schedule, another scale file."""
    from serving_parts_support import _fixture

    source, paths = _fixture(tmp_path)
    for path in paths:
        manifest_path = path / "tessera_serving_manifest.json"
        value = json.loads(manifest_path.read_text())
        value["export_partition"]["identity"]["producer"] = dict(_RECEIPT)
        manifest_path.write_text(json.dumps(value))
    if edit is not None:
        manifest_path = paths[1] / "tessera_serving_manifest.json"
        value = json.loads(manifest_path.read_text())
        edit(value["export_partition"]["identity"])
        manifest_path.write_text(json.dumps(value))
    return parts.merge_serving_parts(paths, tmp_path / "merged", source)


_RECEIPT = {"schema": "tessera.producer_python.v1", "git_head": "c" * 64}


def test_parts_from_different_producers_refuse_to_merge(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        _merge(tmp_path, lambda identity: identity.update(
            {"producer": {**_RECEIPT, "git_head": "d" * 64}}))


def test_a_part_without_a_producer_receipt_refuses_to_join_one_with(tmp_path):
    def _remove(identity):
        del identity["producer"]

    with pytest.raises(ValueError, match="identity"):
        _merge(tmp_path, _remove)


def test_parts_at_different_encode_batches_refuse_to_merge(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        _merge(tmp_path, lambda identity: identity["options"].update({"encode_batch": 4}))


def test_parts_with_different_scale_bindings_refuse_to_merge(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        _merge(tmp_path, lambda identity: identity["options"].update(
            {"input_scales_sha256": "e" * 64}))


# --------------------------------------------------------------------------
# The input-scale binding seals the bytes the roles consumed
# --------------------------------------------------------------------------

NVFP4_HIDDEN = NVFP4_INTER = 256


def _nvfp4_scales(experts=1):
    return {f"{STACK}.{e}.{projection}.input_global_scale": float(3 + 2 * i + 7 * e)
            for e in range(experts)
            for i, projection in enumerate(("gate_proj", "up_proj", "down_proj"))}


def test_the_scale_binding_seals_the_bytes_the_roles_consumed(tmp_path, monkeypatch):
    """The identity's ``input_scales_sha256`` and every written scale come
    from ONE read.  The regression rewrites the file after the identity
    seals it but before the old code re-opened it: the roles had to carry
    the sealed scalars, or the export had to refuse -- never both."""
    from tessera import encoder_identity

    scales = _nvfp4_scales(1)
    donor = tmp_path / "input_scales.safetensors"

    def _write_donor(offset=0.0):
        scale_tensors = {key: torch.tensor([value + offset], dtype=torch.float32) for key, value in scales.items()}
        safetensors_torch.save_file(scale_tensors, str(donor), metadata={"format": "pt"})

    _write_donor()
    original = donor.read_bytes()

    real_fixture_id = encoder_identity.encoder_fixture_id

    def _rewrite_donor_after_seal():
        try:
            return real_fixture_id()
        finally:
            _write_donor(100.0)

    monkeypatch.setattr(encoder_identity, "encoder_fixture_id",
                        _rewrite_donor_after_seal)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    generator = torch.Generator().manual_seed(492)
    tensors = {f"{STACK}.0.{projection}.weight":
               torch.randn(NVFP4_INTER, NVFP4_HIDDEN, generator=generator) * 0.02
               for projection in ("gate_proj", "up_proj", "down_proj")}
    tensors["model.language_model.layers.0.norm.weight"] = torch.randn(
        NVFP4_HIDDEN, generator=generator).bfloat16()
    config = _config(1)
    config["text_config"].update(hidden_size=NVFP4_HIDDEN, moe_intermediate_size=NVFP4_INTER)
    out = _export(tmp_path, monkeypatch, tensors, {STACK: {"grid": "E2M1x2", "q256": 896}},
                  "--device", "cpu", "--input-scales", str(donor), *PART_ARGV, config=config)
    options = _part_manifest(out)["export_partition"]["identity"]["options"]
    assert options["input_scales_sha256"] == hashlib.sha256(original).hexdigest()
    with safetensors_torch.safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        for key, value in scales.items():
            assert handle.get_tensor(key).tolist() == [value], \
                f"{key} carries scalars the sealed identity does not describe"


# --------------------------------------------------------------------------
# Joined fresh encodes: planning, staging, and the CLI
# --------------------------------------------------------------------------

def test_joined_encodes_take_each_key_in_loop_order():
    keys = ["a", "b", "a", "a", "b", "a", "c"]
    assert export.plan_joined_encodes(keys, 2) == [[0, 2], [1, 4], [3, 5], [6]]
    assert export.plan_joined_encodes(keys, 1) == [[i] for i in range(len(keys))]
    assert export.plan_joined_encodes(keys, 9) == [[0, 2, 3, 5], [1, 4], [6]]
    with pytest.raises(ValueError, match="at least one unit"):
        export.plan_joined_encodes(keys, 0)


def test_a_differing_per_unit_block_schedule_splits_and_keeps_order():
    """``--ldlq-block-budget`` derives each unit's LDLQ block from its own
    Hessian, so one join key can hold differing shared schedules: the
    exporter splits where they differ -- the batched entry's grammar owns
    what must be shared and refuses a mixed mapping by key -- and commits
    every unit in its own order."""
    prepared = [({"tensor": f"u{i}"}, None, mapping)
                for i, mapping in enumerate([
                    {"ldl": "H0", "ldl_block": 32}, {"ldl_block": 64},
                    {"ldl_block": 32}, {"refit_reach_floor": True}])]
    assert export.split_by_shared_schedule(prepared) == [[0, 2], [1], [3]]


def test_a_joined_batch_reads_each_tensor_once_and_hands_it_back_to_the_loop():
    reads = []

    class Handle:
        def get_tensor(self, name):
            reads.append(name)
            return f"T:{name}"

    units = [(f"n{i}", {"tensor": f"u{i}", "stack": "s", "rows": 4, "cols": 8})
             for i in range(5)]
    # u2 is another shape: it rides alone and the a-key batches skip over it.
    units[2][1]["rows"] = 8
    calls = []

    def encode(members):
        calls.append([unit["tensor"] for unit, _source in members])
        return [(unit["tensor"], source) for unit, source in members]

    joined = export.JoinedExpertEncode(Handle(), units, 2, encode)
    got = []
    for name, unit in units:
        got.append(joined.take(name, unit, joined.source(name)))
    assert calls == [["u0", "u1"], ["u2"], ["u3", "u4"]]
    assert got == [(f"u{i}", f"T:n{i}") for i in range(5)]
    assert reads == [f"n{i}" for i in range(5)], "each source tensor is read exactly once"
    assert not joined.staged and not joined.done


@pytest.fixture
def joined_reference(tmp_path_factory, monkeypatch):
    hidden, inter, q256 = 32, 64, 896
    config = _config()
    config["text_config"].update(hidden_size=hidden, moe_intermediate_size=inter)
    generator = torch.Generator().manual_seed(11)
    tensors = {f"{STACK}.{expert}.{projection}.weight": torch.randn(
        (hidden, inter) if projection == "down_proj" else (inter, hidden), generator=generator)
        for expert in range(EXPERTS) for projection in ("gate_proj", "up_proj", "down_proj")}
    # The native lane refuses a stack below 128 columns, so both exports carry the stamped override.
    inputs = (tensors, {STACK: {"grid": "E4M3", "q256": q256}}, "--device", "cpu", "--allow-unserveable", *PART_ARGV)
    monkeypatch.setattr("tessera.window_cost.WINDOW_CHUNK_BYTES", 1 << 20)
    with monkeypatch.context() as patch:
        out = _export(tmp_path_factory.mktemp("one"), patch, *inputs, config=config)
    assert json.loads((out.parent / "src/config.json").read_text()) == config
    assert json.loads((out.parent / "plan.json").read_text()) == inputs[1]
    options = _part_manifest(out)["export_partition"]["identity"]["options"]
    assert options["encode_batch"] == 1
    return inputs, config, (out / "model.safetensors").read_bytes(), options


@pytest.mark.parametrize("batch", ["5"])
def test_joined_expert_encodes_group_across_names_and_write_the_one_unit_bytes(
        tmp_path, monkeypatch, batch, joined_reference):
    """Join nine real expert projections across names and compare their bytes."""
    inputs, config, one_bytes, one_options = joined_reference
    observed, real = [], export.encode_linears_planes

    def spy(weights, **kwargs):
        observed.append((len(weights), tuple(kwargs.get("names") or ())))
        return real(weights, **kwargs)

    monkeypatch.setattr(export, "encode_linears_planes", spy)
    joined = _export(tmp_path, monkeypatch, *inputs, "--encode-batch", batch, config=config)
    assert (joined / "model.safetensors").read_bytes() == one_bytes
    joined_sizes = [size for size, _names in observed if size > 1]
    assert joined_sizes, "the joined entry never saw a batch"
    assert any(size == int(batch) for size in joined_sizes)
    for size, names in observed:
        assert len(names) == size
        if size > 1:
            assert len({name.split(".experts.")[0] for name in names}) == 1
            assert len(set(names)) == size
    joined_manifest = _part_manifest(joined)
    assert joined_manifest["export_partition"]["identity"]["options"] == {**one_options, "encode_batch": int(batch)}
    assert joined_manifest["encode_batch"] == int(batch)
    observed = joined_manifest["encode_batch_observed"]
    assert observed[str(int(batch))] >= 1
    assert max(map(int, observed)) == int(batch)
    assert sum(observed.values()) == (-(-6 // int(batch)) + -(-3 // int(batch)))


@pytest.mark.parametrize("extra", [["--encode-batch", "0"],
                                   ["--encode-batch", "2", "--cached-units", "x.json"]])
def test_an_encode_batch_the_exporter_cannot_honour_is_refused(tmp_path, monkeypatch, extra):
    with pytest.raises(SystemExit):
        _export(tmp_path, monkeypatch, _checkpoint(experts=1), None, "--device", "cpu",
                *extra, config=_config(1))


@pytest.mark.parametrize("options,reason", [
    (["--cached-units", "cache", "--cached-units-sha256", digest], "64 lowercase hexadecimal")
    for digest in ("a" * 63, "A" * 64, "g" * 64, "a" * 64 + "\n")
] + [
    (["--cached-units-sha256", "0" * 64], "requires --cached-units or --cached-expert-units"),
    (["--allow-manifest-producers"], "requires --cached-units or --cached-expert-units"),
    (["--cached-expert-units", "cache", "--cached-units-sha256", "0" * 64,
      "--allow-manifest-producers"], "not allowed with argument --cached-units-sha256"),
])
def test_cached_manifest_options_refuse_before_export(monkeypatch, capsys, options, reason):
    monkeypatch.setattr(sys, "argv", ["export", "src", "out", *options])
    with pytest.raises(SystemExit) as error:
        export.main()
    assert error.value.code == 2
    assert reason in capsys.readouterr().err.split("error: ")[-1]


# --------------------------------------------------------------------------
# The packaging projection: what a wheel ships of a tracked tree
# --------------------------------------------------------------------------

def test_the_projection_omits_exactly_what_the_wheel_omits():
    config = source_profiles.packaged_projection_config(
        (ROOT / "pyproject.toml").read_bytes())
    tracked = ["src/tessera/__init__.py", "src/tessera/exact.py",
               "src/tessera/_dev/suite_source.py", "src/tessera/_dev/native_identity.py",
               "src/tessera/serving/contract.py", "src/tessera/serving/runtime_contract.json",
               "src/tessera/serving/csrc/window_gemv.cu",
               "src/tessera/serving/csrc/undeclared.c",
               "src/tessera/py.typed", "src/tessera/README.md"]
    shipped = source_profiles.shipped_payload_paths(config, tracked)
    assert "tessera/__init__.py" in shipped and "tessera/exact.py" in shipped
    assert "tessera/serving/contract.py" in shipped
    assert "tessera/serving/runtime_contract.json" in shipped
    assert "tessera/serving/csrc/window_gemv.cu" in shipped
    assert not any(name.startswith("tessera/_dev") for name in shipped)
    assert "tessera/serving/csrc/undeclared.c" not in shipped
    assert "tessera/py.typed" not in shipped and "tessera/README.md" not in shipped
    assert shipped == sorted(shipped)


@pytest.fixture(scope="module")
def dense_slice_baseline(tmp_path_factory):
    from tessera import cached_unit
    from tessera.fused import parse_fused
    import reuse_authority_fixture as authority

    tmp_path = tmp_path_factory.mktemp("slice-baseline")
    src = tmp_path / "source"
    src.mkdir()
    module = "model.layers.0.feed_forward.w2"
    tensor = module + ".weight"
    weight = torch.randn(128, 256, generator=torch.Generator().manual_seed(2405)).bfloat16()
    safetensors_torch.save_file({tensor: weight}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps({"architectures": ["Lfm2MoeForCausalLM"],
                                                  "hidden_size": 256, "num_experts": 1}))
    grid, rung = export.grid_for("E2M1x2"), 896
    scale_path = tmp_path / "scales.safetensors"
    safetensors_torch.save_file({module + ".input_global_scale": torch.tensor([2.])}, scale_path)
    capture = tmp_path / "fit.pt"
    torch.save({"H": {module: torch.eye(256)}, "provenance": {
        "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}}, capture)
    activation = export.ActivationSource.from_capture(capture, ldlq_sigma=-1)

    def run(out, *options):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(export, "output_partitions", lambda census, name: [32, 32, 64])
            patch.setattr(sys, "argv", ["export", str(src), str(out), "--grid", grid.name,
                          "--q256", str(rung), "--device", "cpu", "--allow-unrouted",
                          "--hessian", str(capture), "--ldlq-sigma", "-1", *map(str, options)])
            export.main()
        return safetensors_torch.load_file(out / "model.safetensors")[module + ".wire_bytes"].numpy().tobytes()

    fresh = run(tmp_path / "fresh", "--input-scales", scale_path)
    members = parse_fused(fresh)
    assert [m.rows for m in members] == [32, 32, 64]
    records = {}
    for start, member in zip((0, 32, 64), members, strict=True):
        stop = start + member.rows
        key = f"{tensor}[{start}:{stop}]"
        filename = f"unit-{start}.wire"
        blob = inline_unit(tmp_path / "fresh", member)
        (tmp_path / filename).write_bytes(blob)
        inputs = cached_unit.encoding_input_identity(weight[start:stop], tensor, grid, rung, activation=activation)
        role = dict(tensor=tensor, row_offset=start, source_rows=member.rows, rows=member.rows,
                    padding_rows=0)
        identity = dict(inputs, unit=key, dense_slice=role, input_global_scale=2.)
        records[key] = cached_unit.make_unit_record(blob, identity, filename=filename)
    source = parts.source_identity(src)
    manifest = dict(schema=cached_unit.CACHE_SCHEMA, source=source, units=records)

    def bound(name, doc):
        target = tmp_path / name
        target.write_text(json.dumps(doc))
        return {"path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

    flat = manifest.copy()
    seal = cached_unit.encoder_source_sha256()
    package = {"path": str(Path(cached_unit.__file__).resolve().parent), "sha256": seal}
    original = "a" * 64
    fixture_id = inputs["encoder_fixture_id"]
    proof = bound("proof", dict(schema=authority.PROOF_SCHEMA, ok=True, encoder_fixture_id_equal=True,
                  pins={"old": {"encoder_source_sha256": original}, "new": {"encoder_source_sha256": seal}},
                  fixture_id={"ids": {"old": fixture_id, "new": fixture_id}}))
    adoptions = {key: dict(schema=authority.ADOPTION_SCHEMA, reference_pair=[key, "old"],
                           candidate_encoding_identity=r["identity"], encoder_source_proof=proof,
                           reference_encoding_identity=dict(r["identity"], encoder_source_sha256=original))
                 for key, r in records.items()}
    policy = bound("policy", dict(schema=authority.SERVED_POLICY_SCHEMA, rates=[rung], executed_grouping={
        "groups": {module: {"members": list(records), "input_global_scale": 2.}}}))
    manifest.update(schema=cached_unit.ROOTED_CACHE_SCHEMA, wire_roots={"added": str(tmp_path)},
                    unit_roots=dict.fromkeys(records, "added"), producer_packages={seal: package},
                    reuse_authority={"checkpoint_encoder_source_sha256": original, "encoder_source_proofs": [proof],
                                     **{k: bound(k, {"schema": v}) for k, v in (
                                         ("catalog_extension", authority.CATALOG_EXTENSION_SCHEMA),
                                         ("candidate_overlay", authority.CANDIDATE_OVERLAY_SCHEMA))}},
                    encoder_adoptions=adoptions, served_activation_policy=policy,
                    served_activations=dict.fromkeys(records, {"group": module, "input_global_scale": 2.}))
    parent = dict(schema=cached_unit.COMPOSED_CACHE_SCHEMA, source=source,
                  children=[dict(manifest=bound("child", manifest), producer_package=None)])
    # The producer's files where they lie, named from a manifest in another directory.
    direct = dict(flat, units={key: dict(r, file=str(tmp_path / r["file"])) for key, r in records.items()})
    (tmp_path / "elsewhere").mkdir()
    for name, document in (("flat", flat), ("rooted", manifest), ("composed", parent),
                           ("elsewhere/direct", direct)):
        (tmp_path / name).write_text(json.dumps(document))
    return tmp_path, run, fresh


@pytest.fixture
def cached_slice(dense_slice_baseline, tmp_path, monkeypatch):
    import reuse_authority_fixture as authority

    root, run, fresh = dense_slice_baseline
    monkeypatch.setattr(export, "encode_dense_role", lambda *a, **kw: pytest.fail("cache encoded a role"))

    def adopt(bundle, *options, pin=True):
        if pin:
            options += ("--cached-units-sha256", hashlib.sha256((root / bundle).read_bytes()).hexdigest())
        return run(tmp_path / "cached", "--cached-units", root / bundle,
                   "--producer-authority", authority.PATH, *options)

    return root, adopt, fresh


@pytest.mark.parametrize("schema", ["flat", "rooted", "composed", "elsewhere/direct"])
def test_cached_dense_slice_export(cached_slice, schema):
    root, adopt, fresh = cached_slice
    assert adopt(schema, "--input-scales", root / "scales.safetensors") == fresh


@pytest.mark.parametrize("schema", ["rooted", "composed"])
def test_unpinned_manifest_cannot_load_producers(cached_slice, monkeypatch, schema):
    root, adopt, _ = cached_slice
    monkeypatch.setattr("tessera.historical_producer.load_historical_producer",
                        lambda *a, **kw: pytest.fail("loaded an untrusted manifest producer"))
    with pytest.raises(SystemExit, match="--cached-units-sha256.*--allow-manifest-producers"):
        adopt(schema, "--input-scales", root / "scales.safetensors", pin=False)


@pytest.mark.parametrize("schema", ["flat", "composed"])
def test_manifest_digest_mismatch_precedes_bundle(cached_slice, monkeypatch, schema):
    root, adopt, _ = cached_slice
    path = root / schema
    raw = path.read_bytes()
    expected, actual = (hashlib.sha256(data).hexdigest() for data in (raw + b"\n", raw))
    monkeypatch.setattr("tessera.cached_unit.CachedUnitBundle",
                        lambda *a, **kw: pytest.fail("constructed a bundle before authentication"))
    monkeypatch.setattr("tessera.historical_producer.load_historical_producer",
                        lambda *a, **kw: pytest.fail("loaded a producer before authentication"))
    with pytest.raises(ValueError, match="--cached-units-sha256") as error:
        adopt(schema, "--input-scales", root / "scales.safetensors", "--cached-units-sha256", expected, pin=False)
    assert all(field in str(error.value) for field in (str(path), expected, actual))


def test_a_routed_ldlq_sigma_keeps_producer_dense_slices_on_the_dense_sigma(cached_slice, tmp_path):
    """tessera#3184: producer identities of dense slices keep --ldlq-sigma; routed units get their own."""
    root, adopt, fresh = cached_slice
    assert adopt("rooted", "--input-scales", root / "scales.safetensors", "--routed-ldlq-sigma", "1.0") == fresh
    manifest = _part_manifest(tmp_path / "cached")
    receipt = manifest["cached_units"]
    assert receipt["hessian_identity"]["schema"] == receipt["routed_hessian_identity"]["schema"] == \
        "tessera.cached_unit_hessian_identity.by_producer.v1"
    assert (manifest["activation_aware"]["ldlq_sigma"], manifest["activation_aware"]["routed_ldlq_sigma"]) == (None, 1.0)


def test_explicit_manifest_producer_opt_in(cached_slice, tmp_path):
    root, adopt, fresh = cached_slice
    assert adopt("composed", "--input-scales", root / "scales.safetensors",
                 "--allow-manifest-producers", pin=False) == fresh
    receipt = _part_manifest(tmp_path / "cached")["cached_units"]
    assert receipt["manifest_trust"] == "allow_manifest_producers"
    assert receipt["manifest_raw_sha256"] == hashlib.sha256((root / "composed").read_bytes()).hexdigest()


def _produce_dense_slice(root, window):
    from tessera import cached_unit

    weights = safetensors_torch.load_file(root / "source" / "model.safetensors")
    tensor, weight = next(iter(weights.items()))
    activation = export.ActivationSource.from_capture(root / "fit.pt", ldlq_sigma=-1)
    grid, rung = export.grid_for("E2M1x2"), 896
    unit = tensor
    if window is not None:
        start, stop = window
        unit = f"{tensor}[{start}:{stop}]"
        weight = weight[start:stop]
    wire = export.encode_dense_role(weight, tensor, unit, grid, rung, activation=activation,
                                    device="cpu", verify=False)[0].blob
    identity = cached_unit.encoding_input_identity(weight, tensor, grid, rung, activation=activation)
    return wire, identity


@pytest.mark.parametrize("window", [(0, 32), (32, 64), (64, 128)])
def test_fresh_dense_slice_matches_independent_encode(dense_slice_baseline, window):
    root, _, _ = dense_slice_baseline
    wire, _ = _produce_dense_slice(root, window)
    assert wire == (root / f"unit-{window[0]}.wire").read_bytes()


def test_cached_dense_slice_requires_slice_coverage(dense_slice_baseline, tmp_path, monkeypatch):
    from tessera import cached_unit

    root, run, _ = dense_slice_baseline
    real = export.encode_linear_planes
    monkeypatch.setattr(export, "encode_linear_planes",
                        lambda *a, **kw: real(*a, **{**kw, "scale_refit": 0, "refit_metric": None}))
    wire, identity = _produce_dense_slice(root, None)
    filename = "whole.wire"
    (tmp_path / filename).write_bytes(wire)
    units = {identity["unit"]: cached_unit.make_unit_record(wire, identity, filename=filename)}
    bundle = tmp_path / "whole.json"
    bundle.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, units=units,
                                      source=parts.source_identity(root / "source"))))
    with pytest.raises(ValueError, match=r"coverage.*w2\.weight\[0:32\]"):
        run(tmp_path / "cached", "--cached-units", bundle, "--input-scales", root / "scales.safetensors")


@pytest.mark.parametrize(("schema", "refusal"), [("flat", "input_global_scale"), ("composed", "bound served policy")])
def test_cached_dense_slice_refuses_wrong_scale(cached_slice, tmp_path, schema, refusal):
    _, adopt, _ = cached_slice
    scale_path = tmp_path / "wrong.safetensors"
    safetensors_torch.save_file({"model.layers.0.feed_forward.w2.input_global_scale": torch.tensor([3.])}, scale_path)
    with pytest.raises(ValueError, match=refusal):
        adopt(schema, "--input-scales", scale_path)


@pytest.mark.parametrize("donor_policy", [False, True])
def test_cached_dense_slice_t2(cached_slice, tmp_path, donor_policy):
    from tessera.metadata import NVFP4_T2

    root, adopt, fresh = cached_slice
    manifest = json.loads((root / "rooted").read_text())
    for key, record in manifest["units"].items():
        del record["identity"]["input_global_scale"]
        adoption = manifest["encoder_adoptions"][key]
        for field in ("candidate_encoding_identity", "reference_encoding_identity"):
            del adoption[field]["input_global_scale"]
    if not donor_policy:
        manifest.update(served_activation_policy=None, served_activations={})
    bundle = tmp_path / "t2-bundle.json"
    bundle.write_text(json.dumps(manifest))
    plan = tmp_path / "t2-plan.json"
    plan.write_text(json.dumps({"model.layers.0.feed_forward.w2.weight": {
        "grid": "E2M1x2", "q256": 896, "activation_contract": NVFP4_T2}}))
    assert adopt(bundle, "--plan-json", plan, "--allow-unserveable") == fresh


@pytest.mark.parametrize("part", ["x", {}, {"tensor": "donor.weight"}])
def test_served_scale_rejects_whole_unit_slice(part):
    from tessera.cached_unit import CachedUnitBundle

    bundle = types.SimpleNamespace(units={"whole": {"identity": {"dense_slice": part, "input_global_scale": 2.}}},
                                   served_activations={"whole": {"input_global_scale": 2.}})
    with pytest.raises(ValueError, match="whole.*dense_slice"):
        CachedUnitBundle.require_served_scales(bundle, {"donor.input_global_scale": 2.}, slice_scales={})


@pytest.mark.parametrize("part", ["x", {}])
def test_served_scale_requires_slice_tensor(part):
    from tessera.cached_unit import CachedUnitBundle

    name = "proj.weight[0:64]"
    bundle = types.SimpleNamespace(units={name: {"identity": {"dense_slice": part}}},
                                   served_activations={name: {"input_global_scale": 2.}})
    with pytest.raises(ValueError, match=r"proj\.weight\[0:64\].*dense_slice"):
        CachedUnitBundle.require_served_scales(bundle, {}, slice_scales={name: None})


@pytest.mark.parametrize("scale", [None, 2.], ids=["scale_free", "missing_static_receipt_scale"])
def test_sliced_donor_policy(scale):
    from tessera.cached_unit import CachedUnitBundle

    key = "proj.weight[0:64]"
    bundle = types.SimpleNamespace(units={key: {"identity": {"dense_slice": {"tensor": "proj.weight"}}}},
                                   served_activations={key: {"input_global_scale": 2.}})
    if scale is None:
        CachedUnitBundle.require_served_scales(bundle, {}, slice_scales={key: None})
    else:
        with pytest.raises(ValueError, match="exported activation scale"):
            CachedUnitBundle.require_served_scales(bundle, {}, slice_scales={key: scale})


def test_cached_mixed_dense_partitions(tmp_path, monkeypatch):
    from export_serving_support import mixed_dense_checkpoint, written_scheme
    from tessera import cached_unit
    from tessera.fused import parse_fused
    from tessera.serving.dense_ownership import Member

    out, module, tensors = mixed_dense_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    export.main()
    for record in (_part_manifest(out)["modules"][module], written_scheme(out, module)):
        assert record["tp_axis"] == "column"
        assert "native_library" not in record  # 32 columns require Triton.
    key = module + ".wire_bytes"
    fresh = safetensors_torch.load_file(out / "model.safetensors")[key]
    members = parse_fused(fresh.numpy().tobytes())
    assert [m.name for m in members] == ["gate_proj.0", "gate_proj.1", "gate_proj.2", "up_proj"]
    records = {}
    for member in members:
        leaf, _, index = member.name.partition(".")
        tensor = module.rsplit(".", 1)[0] + "." + leaf + ".weight"
        weight = tensors[tensor]
        start = int(index or 0) * 32
        part = Member(member.name, tensor, start, 32)
        inputs = cached_unit.encoding_input_identity(weight[start:start + 32], tensor, export.grid_for("BF16"),
                                                     1024 if index else 896)
        identity = cached_unit.dense_role_input_identity(inputs, part, len(weight), input_global_scale=None)
        filename = member.name + ".wire"
        blob = inline_unit(out, member)
        (tmp_path / filename).write_bytes(blob)
        records[identity["unit"]] = cached_unit.make_unit_record(blob, identity, filename=filename)
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, units=records,
                                    source=parts.source_identity(tmp_path / "src"))))
    cached = tmp_path / "cached"
    monkeypatch.setattr(sys, "argv", [*sys.argv[:2], str(cached), *sys.argv[3:], "--cached-units", str(path)])
    monkeypatch.setattr(export, "encode_dense_role", lambda *a, **kw: pytest.fail("cache encoded a role"))
    export.main()
    assert torch.equal(safetensors_torch.load_file(cached / "model.safetensors")[key], fresh)


def test_a_size_bound_cached_part_refuses_a_source_replaced_after_binding(tmp_path, monkeypatch):
    """tessera#3157 R2: a cached part bound by size records each source shard's file
    identity, so a same-size replacement after the cache is bound is refused at staging."""
    from export_serving_support import mixed_dense_checkpoint
    from tessera import cached_unit
    from tessera.fused import parse_fused
    from tessera.serving.dense_ownership import Member

    out, module, tensors = mixed_dense_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    export.main()
    key = module + ".wire_bytes"
    fresh = safetensors_torch.load_file(out / "model.safetensors")[key]
    records = {}
    for member in parse_fused(fresh.numpy().tobytes()):
        leaf, _, index = member.name.partition(".")
        tensor = module.rsplit(".", 1)[0] + "." + leaf + ".weight"
        weight = tensors[tensor]
        start = int(index or 0) * 32
        inputs = cached_unit.encoding_input_identity(weight[start:start + 32], tensor, export.grid_for("BF16"),
                                                     1024 if index else 896, verify_digests=False)
        identity = cached_unit.dense_role_input_identity(inputs, Member(member.name, tensor, start, 32),
                                                         len(weight), input_global_scale=None)
        blob = inline_unit(out, member)
        (tmp_path / (member.name + ".wire")).write_bytes(blob)
        records[identity["unit"]] = cached_unit.make_unit_record(blob, identity, filename=member.name + ".wire")
    src = tmp_path / "src"
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps(dict(schema=cached_unit.CACHE_SCHEMA, units=records,
                                      source=parts.source_identity(src, verify_digests=False))))
    raw = (src / "model.safetensors").read_bytes()
    (tmp_path / "replacement.safetensors").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))  # same header and size
    bind = cached_unit.CachedUnitBundle

    def bind_then_replace(*args, **kwargs):
        accepted = bind(*args, **kwargs)
        (tmp_path / "replacement.safetensors").replace(src / "model.safetensors")
        return accepted

    monkeypatch.setattr(cached_unit, "CachedUnitBundle", bind_then_replace)
    cached = tmp_path / "cached"
    monkeypatch.setattr(sys, "argv", [*sys.argv[:2], str(cached), *sys.argv[3:], "--cached-units", str(bundle),
                                      *PART_ARGV])
    with pytest.raises(ValueError, match="source shard identity mismatch"):
        export.main()
    assert not (cached / "tessera_serving_manifest.json").exists()


@pytest.mark.parametrize("destination", ["part", "stock-twin", "existing-wire", "existing-twin", "index-wire", "index-twin"])
def test_split_fused_roles_write_only_indexed_shards(tmp_path, monkeypatch, destination):
    partition = destination == "part"
    _declare_fixture_geometry(monkeypatch, mlp_inter=32)
    tensors = _checkpoint(experts=0)
    src = tmp_path / "source"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(_config()))
    root = "model.language_model.layers.0.mlp"
    weight_map = {}
    for i, role in enumerate(("gate_proj", "up_proj"), 1):
        name = f"{root}.{role}.weight"
        shard = f"model-0000{i}-of-00002.safetensors"
        safetensors_torch.save_file({name: tensors[name][:32, :32].contiguous()}, str(src / shard))
        weight_map[name] = shard
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    out, twin = tmp_path / "wire", tmp_path / "twin"
    extra = PART_ARGV if partition else ("--stock-twin", str(twin))
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--grid", "E4M3", "--q256", "256",
                                      "--device", "cpu", "--passthrough-unrouted", *extra])
    source_shards = tuple(weight_map.values())
    if destination.startswith(("existing", "index")):
        reused = out if destination.endswith("wire") else twin
        reused.mkdir()
        index_name = "model.safetensors.index.json"
        prior_files = (index_name,) if destination.startswith("index") else source_shards
        for name in prior_files:
            shutil.copyfile(src / name, reused / name)
        (reused / "notes.txt").write_text("keep")
        with pytest.raises(SystemExit, match="existing checkpoint"):
            export.main()
        for name in prior_files:
            assert (reused / name).read_bytes() == (src / name).read_bytes()
        assert (reused / "notes.txt").read_text() == "keep"
        for folder in (out, twin):
            assert not (folder / ".tessera-export.lock").exists()
            assert not (folder / "config.json").exists()
            assert (folder / index_name).exists() == (folder == reused and index_name in prior_files)
            if folder != reused:
                assert all(not (folder / name).exists() for name in source_shards)
        return
    export.main()
    manifest = _part_manifest(out)
    for folder in [out] if partition else [out, twin]:
        index = json.loads((folder / "model.safetensors.index.json").read_text())
        written = {name for name in source_shards if (folder / name).is_file()}
        assert len(written) == 1
        assert written == set(index["weight_map"].values())
        assert index["metadata"]["total_size"] == sum((folder / s).stat().st_size for s in written)
    if partition:
        assert set(manifest["export_partition"]["output_sizes"]) == written
        parts.merge_serving_parts([out], tmp_path / "merged", src)


@pytest.mark.parametrize("contender", ["wire", "stock-twin"])
def test_whole_export_claims_both_destinations(tmp_path, monkeypatch, contender):
    tensor = "model.language_model.layers.0.mlp.down_proj.weight"
    src = _write(tmp_path, {tensor: _checkpoint(experts=0)[tensor][:32, :32]})
    _declare_fixture_geometry(monkeypatch, hidden=32)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    wire, twin, other = (tmp_path / name for name in ("wire", "twin", "other"))
    options = ["--grid", "E4M3", "--q256", "256", "--device", "cpu", "--passthrough-unrouted"]
    owner = ["export", str(src), str(wire), "--stock-twin", str(twin), *options]
    second = (["export", str(src), str(wire)] if contender == "wire"
              else ["export", str(src), str(other), "--stock-twin", str(twin)])
    save_shard = export.save_serving_shard
    attempted = []

    def contend(payload, destination):
        if destination.parent == wire:
            with monkeypatch.context() as inner:
                inner.setattr(export, "save_serving_shard", save_shard)
                inner.setattr(sys, "argv", second + options)
                with pytest.raises(SystemExit, match="export claim"):
                    export.main()
                attempted.append(destination)
            for dest in (wire, twin, other):
                assert not (dest / "model.safetensors").exists()
                assert not (dest / "config.json").exists()
        save_shard(payload, destination)

    wire.mkdir()
    note = wire / "notes.txt"
    note.write_text("keep")
    monkeypatch.setattr(export, "save_serving_shard", contend)
    monkeypatch.setattr(sys, "argv", owner)
    export.main()
    assert attempted == [wire / "model.safetensors"]
    from tessera.serving.scheme import validate_tessera_scheme
    from export_serving_support import written_scheme
    name = tensor.removesuffix(".weight")
    scheme = written_scheme(wire, name)
    assert scheme["tp_axis"] == _part_manifest(wire)["modules"][name]["tp_axis"] == "row"
    assert validate_tessera_scheme(scheme, name)["tp_axis"] == "row"
    with pytest.raises(ValueError, match="tp_axis"):
        validate_tessera_scheme(dict(scheme, tp_axis="rows"), name)
    assert note.read_text() == "keep"
    for dest in (wire, twin, other):
        assert not (dest / ".tessera-export.lock").exists()
    for dest in (wire, twin):
        assert (dest / "model.safetensors").is_file()
    # The next export can replace a single shard in a directory of the same role.
    monkeypatch.setattr(export, "save_serving_shard", save_shard)
    export.main()
    prior = {folder / name: (folder / name).read_bytes() for folder, manifest in (
        (wire, "tessera_serving_manifest.json"), (twin, "tessera_stock_twin_manifest.json"))
        for name in ("model.safetensors", "config.json", manifest)}
    reuse = ([str(twin), "--stock-twin", str(other)] if contender == "wire"
             else [str(other), "--stock-twin", str(wire)])
    monkeypatch.setattr(sys, "argv", ["export", str(src), *reuse, *options])
    with pytest.raises(SystemExit, match="opposite export role"):
        export.main()
    assert all(path.read_bytes() == content for path, content in prior.items())
    assert not (other / "model.safetensors").exists()
    assert not (other / "config.json").exists()
    assert all(not (dest / ".tessera-export.lock").exists() for dest in (wire, twin, other))


@pytest.mark.parametrize("role", ["wire", "stock-twin"])
def test_export_does_not_inherit_source_role_manifest(tmp_path, monkeypatch, role):
    tensor = "model.language_model.layers.0.mlp.down_proj.weight"
    src = _write(tmp_path, {tensor: _checkpoint(experts=0)[tensor][:32, :32]})
    _declare_fixture_geometry(monkeypatch, hidden=32)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    wire, twin = tmp_path / "wire", tmp_path / "twin"
    destination, own, opposite = (
        (wire, export.WIRE_MANIFEST_NAME, export.STOCK_TWIN_MANIFEST_NAME) if role == "wire" else
        (twin, export.STOCK_TWIN_MANIFEST_NAME, export.WIRE_MANIFEST_NAME))
    (src / opposite).write_text('{"prior_export": true}')
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(wire), "--stock-twin", str(twin),
                                      "--grid", "E4M3", "--q256", "256", "--device", "cpu",
                                      "--passthrough-unrouted"])
    export.main()
    assert (destination / own).is_file()
    copied = (destination / opposite).exists()
    retry_error = None
    try:
        export.main()
    except SystemExit as error:
        retry_error = str(error)
    assert (copied, retry_error) == (False, None)


def test_a_stock_twin_keeps_a_host_pinned_table_as_a_plain_passthrough(tmp_path, monkeypatch):
    """tessera#3169: only the wire export carries the placement; its stock twin stays a stock checkpoint."""
    tensor, embed = "model.language_model.layers.0.mlp.down_proj.weight", "model.embed_tokens.weight"
    table = torch.randn(130, HIDDEN, generator=torch.Generator().manual_seed(3169)).bfloat16()
    config = _config()
    config["text_config"].update(vocab_size=130, tie_word_embeddings=False)
    src = _write(tmp_path, {tensor: _checkpoint(experts=0)[tensor][:32, :32], embed: table,
                            "lm_head.weight": table.flip([0])}, config)
    _declare_fixture_geometry(monkeypatch, hidden=32)
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({embed: {"passthrough": "BF16", "placement": "host_pinned"}}))
    out, twin = tmp_path / "wire", tmp_path / "twin"
    monkeypatch.setattr(sys, "argv", ["export", str(src), str(out), "--grid", "E4M3", "--q256", "256",
                                      "--device", "cpu", "--passthrough-unrouted", "--plan-json", str(plan),
                                      "--stock-twin", str(twin)])
    export.main()
    owner = embed.removesuffix(".weight")
    assert json.loads((out / "config.json").read_text())["quantization_config"]["embed_placement"] == {
        owner: "host_pinned"}
    record = json.loads((out / "tessera_serving_manifest.json").read_text())["host_pinned_modules"][owner]
    assert record["host_resident_bytes_by_rank"] == [table.nbytes]
    stock = json.loads((twin / "config.json").read_text()).get("quantization_config", {})
    assert "embed_placement" not in stock and owner in stock["ignore"]
    assert "host_pinned_modules" not in json.loads((twin / "tessera_stock_twin_manifest.json").read_text())
    assert torch.equal(safetensors_torch.load_file(str(twin / "model.safetensors"))[embed], table)
