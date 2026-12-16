"""The published serving-plan schema and the supported exporter entry point.

Tessera #687.  ``--plan-json`` used to be an exporter-internal convention: the
entry shape lived in ``PlanSnapshot``'s argument-time loop, and a producer
that wanted the fused-group rule before writing a plan had to import an
experiments driver to get ``module_scheme_key``.  This file pins what #687
publishes:

* ``tessera.serving_plan.v1`` -- the schema ``tessera.serving_plan`` validates
  a plan against, refusing an out-of-schema entry BY NAME;
* ``module_scheme_key`` and ``family_for`` importable from the package, with
  the same semantics the exporter's fused-group check applies;
* ``python -m tessera.export_serving`` as the supported entry point, exporting
  a small fixture checkpoint on CPU from a schema-valid plan.

The producer sidecar is a neutral ``producer_annotations`` object the schema
admits and the exporter copies through verbatim without reading (#691 item
6): whatever the producer's own accounting knows rides under the producer's
own names.  The ``prismaquant_charged_bits*`` field names the first #687 cut
published are retired -- a plan carrying them is refused as unknown fields.
Tessera names the fields a plan may carry, not the producer's modules --
nothing here imports or reads PrismaQuant (#599).

A plan may declare its schema under the reserved top-level ``"schema"`` key
(#691 item 5); the exporter records the declaration in the manifest beside
the published plan.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="the exporter imports torch at module level")
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BODY = "model.language_model.layers."
TENSOR = BODY + "0.mlp.down_proj.weight"
STACK = BODY + "3.mlp.experts"


#: The fixture checkpoint is a 32-row miniature. The pinned runtime attests
#: production partitions, so a bare subprocess export would refuse it at the
#: geometry gate. This shim declares the fixture's own list inside that
#: subprocess only, through startup import. The entry point argv is unchanged.
_FIXTURE_OUTPUT_SIZES = {
    "language_model.model.layers.*.mlp.down_proj": [32],
}


def _fixture_geometry_path(tmp_path: Path) -> Path:
    """Write the subprocess geometry declaration; return its directory."""
    shim = tmp_path / "fixture-geometry"
    shim.mkdir(exist_ok=True)
    (shim / "sitecustomize.py").write_text(
        "import copy\n"
        "def _declare_fixture_geometry():\n"
        "    from tessera.serving import contract\n"
        "    real = contract.load_serving_contract\n"
        "    payload = copy.deepcopy(real())\n"
        "    for entry in payload['construction']['architectures']:\n"
        "        if entry.get('architecture') == 'Glm5NextForConditionalGeneration':\n"
        f"            entry.setdefault('output_sizes', {{}}).update({_FIXTURE_OUTPUT_SIZES!r})\n"
        "    contract.load_serving_contract = lambda: payload\n"
        "_declare_fixture_geometry()\n")
    return shim


def _plan() -> dict:
    """One plan holding every documented entry shape at once."""
    return {
        TENSOR: {"grid": "E4M3", "q256": 1024},
        BODY + "1.mlp.down_proj.weight": "BF16",
        BODY + "2.mlp.down_proj.weight": "PASSTHROUGH",
        STACK: {"grid": "E2M1x2", "q256": 896,
                "source_layout": "out_first_chunked"},
    }


def _validate(entries):
    from tessera.serving_plan import validate_serving_plan
    return validate_serving_plan(entries)


def test_the_schema_accepts_every_documented_entry_shape():
    _validate(_plan())


def test_the_schema_accepts_neutral_producer_annotations():
    annotated = _plan()
    annotated[TENSOR]["producer_annotations"] = {
        "charged_bits": 4096.0, "charged_bits_exact": [4096, 1]}
    annotated[STACK]["producer_annotations"] = {"charged_bits": 1048576.0}
    _validate(annotated)


def test_producer_annotations_must_be_an_object():
    plan = _plan()
    plan[TENSOR]["producer_annotations"] = 4096.0
    with pytest.raises(ValueError, match="producer_annotations"):
        _validate(plan)


def test_the_retired_pq_named_fields_are_no_longer_schema():
    """#691 item 6 retired the ``prismaquant_*`` names the first #687 cut
    published: a plan carrying them is refused as unknown fields."""
    plan = _plan()
    plan[TENSOR]["prismaquant_charged_bits"] = 4096.0
    with pytest.raises(ValueError, match="prismaquant_charged_bits"):
        _validate(plan)


def test_a_plan_may_declare_its_schema():
    plan = _plan()
    plan["schema"] = "tessera.serving_plan.v1"
    _validate(plan)


def test_a_plan_declaring_another_schema_is_refused():
    plan = _plan()
    plan["schema"] = "tessera.serving_plan.v2"
    with pytest.raises(ValueError, match="schema"):
        _validate(plan)


def test_split_serving_plan_refuses_a_null_schema():
    from tessera.serving_plan import split_serving_plan

    entries = _plan()
    schema = "tessera.serving_plan.v1"
    assert split_serving_plan(entries) == (None, entries)
    assert split_serving_plan({"schema": schema, **entries}) == (schema, entries)
    with pytest.raises(ValueError, match="invalid 'schema' None"):
        split_serving_plan({"schema": None, **entries})


def test_schema_is_reserved_not_an_entry():
    """An object NAMED ``"schema"`` is read as the declaration, never as a
    tensor entry -- so a mistyped declaration is refused, not planned."""
    with pytest.raises(ValueError, match="schema"):
        _validate({"schema": {"grid": "E4M3", "q256": 1024}})


def test_a_plan_must_be_an_object():
    with pytest.raises(ValueError, match="object mapping tensor or stack names"):
        _validate([_plan()[TENSOR]])


@pytest.mark.parametrize(
    "entry, mutate, needle",
    [
        # An entry that is neither string nor object.
        (TENSOR, lambda p: p.__setitem__(TENSOR, ["E4M3", 1024]), TENSOR),
        # Missing owned fields.
        (TENSOR, lambda p: p[TENSOR].pop("grid"), "grid"),
        (TENSOR, lambda p: p[TENSOR].pop("q256"), "q256"),
        # A field the schema does not define -- a typo, not a sidecar.
        (TENSOR, lambda p: p[TENSOR].__setitem__("grdi", "E4M3"), "grdi"),
        # Values of the wrong type.
        (TENSOR, lambda p: p[TENSOR].__setitem__("q256", "1024"), "q256"),
        (TENSOR, lambda p: p[TENSOR].__setitem__("q256", 1024.0), "q256"),
        (TENSOR, lambda p: p[TENSOR].__setitem__("grid", "E5M3"), "E5M3"),
        # source_layout is a stack field: closed vocabulary, stacks only.
        (STACK, lambda p: p[STACK].__setitem__("source_layout", "diagonal"),
         "diagonal"),
        (TENSOR, lambda p: p[TENSOR].__setitem__("source_layout", "in_first_interleaved"),
         TENSOR),
    ])
def test_refusals_name_the_entry(entry, mutate, needle):
    plan = _plan()
    mutate(plan)
    with pytest.raises(ValueError, match=re.escape(needle)) as caught:
        _validate(plan)
    # The match above proves the needle; this proves the ENTRY (#691 item
    # 7): the old ``or needle in str(...)`` disjunct was already proven by
    # the match, so a refusal naming the wrong tensor still passed.
    assert entry in str(caught.value), (
        f"refusal names no entry: {caught.value}")


def test_a_dense_entry_may_state_its_tp_axis():
    """#2406 Option (c): the producer states each dense Linear's TP axis."""
    from tessera.serving_plan import TP_AXES

    for axis in TP_AXES:
        plan = _plan()
        plan[TENSOR]["tp_axis"] = axis
        _validate(plan)
    for value, needle in (("rows", "is not one of"), (None, "is not one of"), (1, "is not one of")):
        plan = _plan()
        plan[TENSOR]["tp_axis"] = value
        with pytest.raises(ValueError, match=needle) as caught:
            _validate(plan)
        assert TENSOR in str(caught.value)
    plan = _plan()
    plan[STACK]["tp_axis"] = "column"
    with pytest.raises(ValueError, match="tp_axis is a dense field") as caught:
        _validate(plan)
    assert STACK in str(caught.value)


def test_dense_rank_shape_cuts_the_stated_axis():
    from tessera.serving_plan import dense_rank_shape

    assert dense_rank_shape(32, 2048, "column", 2) == (16, 2048)
    assert dense_rank_shape(2048, 4096, "row", 2) == (2048, 2048)
    assert dense_rank_shape(32, 2048, "none", 2) == (32, 2048)
    assert dense_rank_shape(33, 2048, None, 2) == (33, 2048)
    assert dense_rank_shape(33, 2047, "column", 1) == (33, 2047)
    with pytest.raises(ValueError, match="cuts 33 rows 2 ways"):
        dense_rank_shape(33, 2048, "column", 2)
    with pytest.raises(ValueError, match="cuts 2047 columns 2 ways"):
        dense_rank_shape(32, 2047, "row", 2)


def test_module_scheme_key_is_importable_from_the_package():
    from tessera.alphabet import E4M3_GRID
    from tessera.export import served_recipe
    from tessera.serving.scheme import STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE
    from tessera.serving_plan import family_for, module_scheme_key

    grid, q256 = E4M3_GRID, 1024
    recipe = served_recipe(grid, q256, STRUCTURE_DENSE)
    assert module_scheme_key(grid, q256) == (
        family_for(grid), grid.name, recipe.body.name, recipe.scale_plane.name, "fp8_per_token_dynamic")
    assert family_for(grid) == "TESSERA_FP8"



def _write_checkpoint(tmp_path: Path) -> Path:
    import torch

    src = tmp_path / "src"
    src.mkdir()
    generator = torch.Generator().manual_seed(0)
    tensor = torch.randn(32, 32, generator=generator).bfloat16()
    save_file({TENSOR: tensor.contiguous()}, str(src / "model.safetensors"),
              metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"hidden_size": 32, "moe_intermediate_size": 32},
    }))
    return src


@pytest.mark.parametrize("schema", ["tessera.serving_plan.v1", None], ids=["v1", "null"])
def test_the_supported_entry_point_exports_a_fixture_on_cpu(tmp_path, schema):
    """``python -m tessera.export_serving`` -- the entry point #687 promotes.

    The smallest checkpoint the exporter's own tests use (one 32x32 Linear
    under a GLM text config), exported on CPU from a schema-valid plan, with
    PYTHONPATH pointing at this checkout so the module resolves from the tree
    under test and not from an installed Tessera.
    """
    src = _write_checkpoint(tmp_path)
    entries = {TENSOR: {"grid": "E4M3", "q256": 1024}}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"schema": schema, **entries}))
    out = tmp_path / "out"
    shim = _fixture_geometry_path(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(shim) + os.pathsep + str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "tessera.export_serving", str(src), str(out),
         "--grid", "E4M3", "--q256", "1024", "--device", "cpu", "--no-verify",
         "--plan-json", str(plan_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    if schema is None:
        assert proc.returncode != 0
        assert "invalid 'schema' None" in proc.stderr
        assert not (out / "tessera_serving_manifest.json").exists()
        return
    assert proc.returncode == 0, (
        f"python -m tessera.export_serving exited {proc.returncode}.\n"
        f"stderr:\n{proc.stderr[-4000:]}")
    manifest_path = out / "tessera_serving_manifest.json"
    assert manifest_path.is_file(), sorted(p.name for p in out.iterdir())
    manifest = json.loads(manifest_path.read_text())
    assert TENSOR in json.dumps(manifest)
    # The declaration is popped before the entry loop and recorded beside
    # the published plan (#691 item 5).
    assert manifest["plan"] == entries
    assert manifest["plan_schema"] == "tessera.serving_plan.v1"


def test_the_legacy_shim_path_drives_a_real_export_on_cpu(tmp_path):
    """The old path still drives a real export (#691 item 2).

    The shim is a separate namespace that re-exports the supported module,
    so this runs the fixture through ``experiments/export_tessera_serving.py``
    by path -- the legacy script shape -- and checks the manifest it wrote.
    A plan with no declaration records no schema: honest absence, not a
    default.
    """
    src = _write_checkpoint(tmp_path)
    entries = {TENSOR: {"grid": "E4M3", "q256": 1024}}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(entries))
    out = tmp_path / "out"
    env = dict(os.environ)
    shim = _fixture_geometry_path(tmp_path)
    env["PYTHONPATH"] = str(shim) + os.pathsep + str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "export_tessera_serving.py"),
         str(src), str(out), "--grid", "E4M3", "--q256", "1024",
         "--device", "cpu", "--no-verify", "--plan-json", str(plan_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, (
        f"the shim exited {proc.returncode}.\n"
        f"stderr:\n{proc.stderr[-4000:]}")
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["plan"] == entries
    assert manifest["plan_schema"] is None


FAKE_COMMIT = "f" * 40


def _write_fake_installation(target: Path) -> Path:
    """A synthetic installed layout: the tree's package plus a dist-info.

    ``target`` plays ``site-packages``: it holds ``tessera/`` with no
    checkout around it (no ``src/`` name, no ``experiments/`` sibling), and
    a dist-info whose ``direct_url.json`` records a git commit, which is
    what a non-editable pip install from git records.
    """
    import shutil

    target.mkdir()
    shutil.copytree(ROOT / "src" / "tessera", target / "tessera",
                      ignore=shutil.ignore_patterns("__pycache__"))
    # The dist-info must name the real distribution: ``_resolve_version``
    # (src/tessera/__init__.py) reads the version of ``DISTRIBUTION`` when no
    # pyproject sits beside the package, and refuses when it finds none.  A
    # made-up name ("tessera-fake") left nothing to read, so the driver died
    # in ``import tessera`` (#721).
    from tessera import DISTRIBUTION

    dist_info = target / f"{DISTRIBUTION.replace('-', '_')}-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {DISTRIBUTION}\nVersion: 0.1\n")
    (dist_info / "top_level.txt").write_text("tessera\n")
    (dist_info / "direct_url.json").write_text(json.dumps({
        "url": "https://example.invalid/tessera.git",
        "vcs_info": {"vcs": "git", "commit_id": FAKE_COMMIT}}))
    return target


def test_the_exporter_resolves_an_installed_layout(tmp_path):
    """#691 item 4: the entry point works from an installed wheel.

    From an install there is no checkout: two parents up from the module is
    ``lib/python3.x``, so the old code hashed that directory and stamped
    ``unknown``.  The driver below runs with ``PYTHONPATH`` pointing ONLY at
    a synthetic site-packages holding this tree's package (plus a commit in
    ``direct_url.json``), from a working directory outside any checkout, and
    checks the root derivation, the install-commit fallback and the
    installed ``export_identity`` walk.
    """
    fake = _write_fake_installation(tmp_path / "site-packages")
    work = tmp_path / "work"
    work.mkdir()
    program = (
        "import sys, json, pathlib\n"
        "import tessera\n"
        f"assert tessera.__file__.startswith({str(fake)!r}), tessera.__file__\n"
        "from tessera.export_serving import exporter_code_root, git_hash\n"
        "from tessera.serving_parts import export_identity\n"
        f"expected = pathlib.Path({str(fake)!r}).resolve()\n"
        "root = exporter_code_root(); assert root == expected, root\n"
        f"commit = git_hash(); assert commit == {FAKE_COMMIT!r}, commit\n"
        "import pathlib, torch\n"
        "from safetensors.torch import save_file\n"
        "srcdir = pathlib.Path('srcdir'); srcdir.mkdir()\n"
        "(srcdir / 'config.json').write_text('{}')\n"
        "save_file({'w': torch.zeros(4, 4)}, str(srcdir / 'model.safetensors'))\n"
        "identity = export_identity(srcdir, {}, "
        "'example/runtime@sha256:' + '0' * 64, root)\n"
        "assert len(identity['code_sha256']) == 64, identity\n"
        "print('INSTALLED_LAYOUT_OK')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake)
    env.pop("TESSERA_GIT", None)
    # ``git_hash`` asks git first, from the module's directory.  pytest's
    # basetemp can sit inside a checkout (PrismaBuild runs it under the
    # checkout), so without a ceiling git walks up out of the fake install
    # and answers with the enclosing checkout's commit instead of reaching
    # the install's ``direct_url.json`` (#721).  The ceiling makes the
    # synthetic install look like what it models: a tree with no git above it.
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path.parent)
    proc = subprocess.run(
        [sys.executable, "-c", program],
        cwd=work, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, (
        f"installed-layout driver exited {proc.returncode}.\n"
        f"stdout:\n{proc.stdout[-2000:]}\n"
        f"stderr:\n{proc.stderr[-4000:]}")
    assert "INSTALLED_LAYOUT_OK" in proc.stdout


@pytest.mark.parametrize("vcs", [None, "hg"], ids=["directory", "mercurial"])
def test_git_hash_refuses_an_install_without_a_tessera_git_commit(tmp_path, vcs):
    fake = _write_fake_installation(tmp_path / "site-packages")
    owner, = fake.glob("*.dist-info")
    if vcs is None:
        provenance = {"url": tmp_path.as_uri(), "dir_info": {}}
        neighbor = fake / "neighbor-0.1.dist-info"
        neighbor.mkdir()
        (neighbor / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: neighbor\nVersion: 0.1\n")
        (neighbor / "direct_url.json").write_text(json.dumps({
            "url": "https://example.invalid/neighbor.git",
            "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}))
    else:
        provenance = {"url": "https://example.invalid/tessera",
                      "vcs_info": {"vcs": vcs, "commit_id": FAKE_COMMIT}}
    (owner / "direct_url.json").write_text(json.dumps(provenance))

    env = dict(os.environ, PYTHONPATH=str(fake),
               GIT_CEILING_DIRECTORIES=str(tmp_path.parent))
    env.pop("TESSERA_GIT", None)
    program = (
        "import pytest\n"
        "from tessera.serving_parts import git_hash\n"
        "with pytest.raises(SystemExit, match='cannot stamp the Tessera commit'):\n"
        "    git_hash()\n")
    proc = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc


def test_no_prismaquant_import_under_src():
    """#599: the package never imports the producer it serves (#687 item 4)."""
    offenders = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:from|import)\s+prismaquant\b", text, re.MULTILINE):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, offenders


def test_per_class_scale_plan_fields():
    from tessera.serving_plan import split_serving_plan, validate_serving_plan

    unit = STACK + ".1.down_proj"
    choice = dict(grid="E2M1x2", q256=512, scale_group_k=256)
    plan = {STACK: dict(choice, unit_scale_group_k={unit: 64}), TENSOR: dict(choice, grid="E2M1")}
    assert split_serving_plan(plan) == (None, plan)
    for grid in ("E4M3", "BF16"):
        for field in ({"scale_group_k": 16}, {"unit_scale_group_k": {unit: 16}}):
            with pytest.raises(ValueError, match="scale_group_k"):
                validate_serving_plan({STACK: dict(grid=grid, q256=512, **field)})
    for bad in (None, True, 32., "16", 48, 512):
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_serving_plan({TENSOR: dict(choice, scale_group_k=bad)})
        with pytest.raises(ValueError, match="unit_scale_group_k"):
            validate_serving_plan({STACK: dict(choice, unit_scale_group_k={unit: bad})})
    for name, values in ((TENSOR, {}), (STACK, []), (STACK, {unit + ".weight": 16}),
                         (STACK, {STACK + ".x": 16}), (STACK, {"other.1.down_proj": 16})):
        with pytest.raises(ValueError, match="unit_scale_group_k"):
            validate_serving_plan({name: dict(choice, unit_scale_group_k=values)})


def test_mx_serving_plan():
    from tessera.alphabet import E4M3_GRID
    from tessera.manifest import MX_SCALE_GROUP_KS
    from tessera.serving_plan import module_scheme_key, planned_scale_group_k, validate_serving_plan

    stack = "model.layers.0.mlp.experts"
    unit = stack + ".1.down_proj"
    bare = dict(grid="E4M3", q256=1024)
    assert planned_scale_group_k(bare, unit) is None
    for k in MX_SCALE_GROUP_KS:
        entry = dict(bare, scale_group_k=256, unit_scale_group_k={unit: k})
        validate_serving_plan({stack: entry, "x.weight": dict(bare, scale_group_k=k)})
        assert planned_scale_group_k(entry, unit + ".weight") == k
        assert planned_scale_group_k(entry, stack + ".0.down_proj") == 256
        assert module_scheme_key(E4M3_GRID, 1024, scale_group_k=k)[3] == "MX"
    assert module_scheme_key(E4M3_GRID, 1024)[3] == "CHANNEL"
    for bad in (16, None, True, 32., "32", 96):
        for choice in (dict(bare, scale_group_k=bad), dict(entry, unit_scale_group_k={unit: bad})):
            with pytest.raises(ValueError, match="scale_group_k"):
                validate_serving_plan({stack: choice})
    for choice in (dict(bare, unit_scale_group_k={unit: 128}), dict(entry, grid="BF16")):
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_serving_plan({stack: choice})


def test_an_embedding_placement_entry_is_a_passthrough_that_states_where_it_is_served():
    """tessera#3169: ``{"passthrough", "placement"}`` beside the bare spellings, refused by name otherwise."""
    from tessera.serving_plan import EMBED_PLACEMENTS, is_passthrough_entry, passthrough_placement

    embed = "custom_backbone.tok_embeddings.weight"
    for passthrough in ("BF16", "PASSTHROUGH"):
        for placement in EMBED_PLACEMENTS:
            for extra in ({}, {"producer_annotations": {"freed_vram_bytes": 1}}):
                entry = {"passthrough": passthrough, "placement": placement, **extra}
                _validate({**_plan(), embed: entry})
                assert is_passthrough_entry(entry) and passthrough_placement(entry) == placement
    for entry, placement in (("BF16", None), ("PASSTHROUGH", None), (_plan()[TENSOR], None)):
        assert passthrough_placement(entry) is placement
        assert is_passthrough_entry(entry) == (entry in ("BF16", "PASSTHROUGH"))
    good = {"passthrough": "BF16", "placement": "host_pinned"}
    for name, entry, needle in (
        (embed, dict(good, grid="E4M3"), "['grid']"),
        (embed, dict(good, q256=1024), "['q256']"),
        (embed, dict(good, tp_axis="column"), "['tp_axis']"),
        (embed, {"passthrough": "BF16"}, "placement"),
        (embed, dict(good, placement="vram"), "'vram'"),
        (embed, dict(good, passthrough="FP8"), "'FP8'"),
        (embed, dict(good, producer_annotations=[]), "producer_annotations"),
        (TENSOR, {"grid": "E4M3", "q256": 1024, "placement": "host_pinned"}, "['placement']"),
        (STACK, good, ".experts stack"),
    ):
        with pytest.raises(ValueError, match=re.escape(needle)) as caught:
            _validate({**_plan(), name: entry})
        assert name in str(caught.value)
