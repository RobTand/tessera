"""A dense owner's roles are the runtime's output partitions (tessera#377).

RED FIRST.  LFM2.5-8B-A1B's ``short_conv.in_proj`` is ONE checkpoint tensor
that vLLM builds as ``MergedColumnParallelLinear(output_sizes=[dim] * 3)``.
The exporter's name rule (``tessera.metadata.fused_module``) sees one tensor and
declared one role; ``sharding.plan_shard`` pairs the declared roles with
``output_partition_sizes`` by position and refused the load::

    The checkpoint declares 1 roles ['in_proj'] but the layer asks for 3 output
    partitions [2048, 2048, 2048]

The gate was right and stays.  The fix is on the producer: the construction
census records each Linear's ``output_sizes``, the contract carries it, and the
exporter derives its roles from it -- cutting a single source tensor by row in
partition order, exactly as ``MergedColumnParallelLinear.weight_loader`` does
with ``loaded_shard_id=None``.  A census that predates the field attests
nothing, and the manifest says so.
"""
from __future__ import annotations

import copy
from functools import partial
import importlib.util
import json
from pathlib import Path

import pytest

from tessera.serving.contract import (
    construction_entry_from_receipt, load_serving_contract, output_partitions,
    validate_serving_contract)
from tessera.serving.dense_ownership import Member, partition_members

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "docs" / "measurements" / "construction"
LFM_RECEIPT = RECEIPTS / "lfm25-8b-a1b-eugr-0281rc1.json"
IN_PROJ = "model.layers.*.short_conv.in_proj"


def _receipt(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text())


def _receipt_before_the_field(name: str) -> dict:
    """The committed receipt as a census taken before tessera#377 wrote it.

    The LFM receipt was re-taken with ``output_sizes`` on 2026-09-06; these
    fixtures need the pre-field shape so they can attest exactly the rows a
    test names and nothing else.
    """
    receipt = _receipt(name)
    for row in receipt["linears"]:
        row.pop("output_sizes", None)
    return receipt


OUT_PROJ = "model.layers.*.short_conv.out_proj"


def _lfm_receipt_with_output_sizes(sizes=(2048, 2048, 2048), out_proj=(2048,)) -> dict:
    """The LFM receipt with ONLY the two ShortConv rows attested."""
    receipt = _receipt_before_the_field(LFM_RECEIPT.name)
    for row in receipt["linears"]:
        if row["prefix_pattern"] == IN_PROJ:
            row["output_sizes"] = list(sizes)
        elif row["prefix_pattern"] == OUT_PROJ:
            row["output_sizes"] = list(out_proj)
    return receipt


# --- the geometry rule --------------------------------------------------------

def test_one_source_tensor_over_several_partitions_is_cut_by_row_in_order():
    parts = partition_members("m.in_proj", ["m.in_proj.weight"], {"m.in_proj.weight": 6144},
                              [2048, 2048, 2048])
    assert parts == (
        Member("in_proj.0", "m.in_proj.weight", 0, 2048),
        Member("in_proj.1", "m.in_proj.weight", 2048, 2048),
        Member("in_proj.2", "m.in_proj.weight", 4096, 2048))


def test_as_many_partitions_as_tensors_keeps_the_tensors_as_roles():
    rows = {"a.q_proj.weight": 64, "a.k_proj.weight": 16, "a.v_proj.weight": 16}
    parts = partition_members("a.qkv_proj", list(rows), rows, [64, 16, 16])
    assert [(p.role, p.tensor, p.row_offset, p.rows) for p in parts] == [
        ("q_proj", "a.q_proj.weight", 0, 64), ("k_proj", "a.k_proj.weight", 0, 16),
        ("v_proj", "a.v_proj.weight", 0, 16)]


def test_unattested_geometry_declares_the_tensors_as_before():
    rows = {"a.q_proj.weight": 64, "a.k_proj.weight": 16, "a.v_proj.weight": 16}
    assert partition_members("a.qkv_proj", list(rows), rows, None) == \
        partition_members("a.qkv_proj", list(rows), rows, [64, 16, 16])
    assert partition_members("m.o_proj", ["m.o_proj.weight"], {"m.o_proj.weight": 64}, None) == (
        Member("o_proj", "m.o_proj.weight", 0, 64),)


def test_a_member_whose_rows_are_not_its_partition_is_refused():
    rows = {"a.q_proj.weight": 64, "a.k_proj.weight": 16, "a.v_proj.weight": 16}
    with pytest.raises(ValueError, match="a.k_proj.weight has 16 rows but the runtime builds"):
        partition_members("a.qkv_proj", list(rows), rows, [64, 32, 32])


def test_partitions_that_do_not_sum_to_the_tensor_are_refused():
    with pytest.raises(ValueError, match="sum to 6000"):
        partition_members("m.in_proj", ["m.in_proj.weight"], {"m.in_proj.weight": 6144},
                          [2000, 2000, 2000])


def test_several_tensors_cannot_be_recut_to_a_different_count():
    rows = {"a.q_proj.weight": 64, "a.k_proj.weight": 16, "a.v_proj.weight": 16}
    with pytest.raises(ValueError, match="cannot be paired"):
        partition_members("a.qkv_proj", list(rows), rows, [96])


# --- the census and the contract ----------------------------------------------

def test_receipts_attest_only_the_partition_sizes_they_observed():
    for path in sorted(RECEIPTS.glob("*.json")):
        receipt = json.loads(path.read_text())
        entry = construction_entry_from_receipt(receipt)
        for row in receipt["linears"]:
            expected = None if row.get("disagreements") else row.get("output_sizes")
            assert entry.get("output_sizes", {}).get(row["prefix_pattern"]) == expected, path.name
    entry = construction_entry_from_receipt(_receipt(LFM_RECEIPT.name))
    assert output_partitions(entry, "model.layers.0.conv.in_proj") == [2048, 2048, 2048]
    assert output_partitions(entry, "model.layers.0.self_attn.qkv_proj") == [2048, 512, 512]
    assert output_partitions(entry, "model.layers.0.feed_forward.w13") == [7168, 7168]
    assert entry["runtime"]["image"].startswith("eugr/spark-vllm@sha256:0afec8d4")
    stale = construction_entry_from_receipt(_receipt("qwen3-0.6b.json"))
    assert output_partitions(stale, "model.layers.0.self_attn.qkv_proj") is None


def test_a_receipt_that_records_output_sizes_attests_the_partitions_by_checkpoint_name():
    entry = construction_entry_from_receipt(_lfm_receipt_with_output_sizes())
    assert entry["output_sizes"] == {IN_PROJ: [2048, 2048, 2048], OUT_PROJ: [2048]}
    # The checkpoint spells it ``conv``; the runtime builds ``short_conv``.
    assert output_partitions(entry, "model.layers.0.conv.in_proj") == [2048, 2048, 2048]
    assert output_partitions(entry, "model.layers.0.conv.out_proj") == [2048]
    # A pattern the receipt did not attest is None, not [rows].
    assert output_partitions(entry, "model.layers.0.self_attn.out_proj") is None


def test_a_pattern_whose_members_disagree_on_geometry_attests_nothing():
    receipt = _lfm_receipt_with_output_sizes()
    row = next(r for r in receipt["linears"] if r["prefix_pattern"] == IN_PROJ)
    row.setdefault("disagreements", {})["output_sizes"] = ["model.layers.1.short_conv.in_proj"]
    entry = construction_entry_from_receipt(receipt)
    assert entry["output_sizes"] == {OUT_PROJ: [2048]}
    assert output_partitions(entry, "model.layers.0.conv.in_proj") is None


def _contract_with_lfm_entry(entry: dict) -> dict:
    contract = copy.deepcopy(load_serving_contract())
    rows = contract["construction"]["architectures"]
    for i, row in enumerate(rows):
        if row["architecture"] == entry["architecture"]:
            entry = dict(entry, receipt=row.get("receipt", "docs/measurements/construction/x.json"))
            rows[i] = entry
            break
    else:
        raise AssertionError("no LFM entry in the packaged contract")
    return contract


def test_the_validator_accepts_an_attested_table_and_refuses_one_a_gate_could_misread():
    good = construction_entry_from_receipt(_lfm_receipt_with_output_sizes())
    validate_serving_contract(_contract_with_lfm_entry(good))
    unknown = dict(good, output_sizes={"model.layers.*.no_such_proj": [1]})
    with pytest.raises(ValueError, match="walked no Linear"):
        validate_serving_contract(_contract_with_lfm_entry(unknown))
    empty = dict(good, output_sizes={IN_PROJ: []})
    with pytest.raises(ValueError, match="non-empty list of positive"):
        validate_serving_contract(_contract_with_lfm_entry(empty))
    disagreeing = dict(good, disagreements=[
        {"prefix_pattern": IN_PROJ, "fields": {"output_sizes": ["model.layers.1.short_conv.in_proj"]}}])
    disagreeing["offered"] = [p for p in disagreeing["offered"] if p != IN_PROJ]
    with pytest.raises(ValueError, match="members disagreed"):
        validate_serving_contract(_contract_with_lfm_entry(disagreeing))


# --- the export ---------------------------------------------------------------

torch = pytest.importorskip("torch")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from export_moe_write_support import _cpu_trellis_memo  # noqa: E402

exporter = importlib.import_module("tessera.export_serving")

@pytest.fixture(scope="module", autouse=True)
def _memoized_cpu_trellis():
    """Reuse the CPU solver's own states and ``nonfinite`` for identical trellis inputs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(*_cpu_trellis_memo())
        yield


LAYER = "model.layers.0."
IN_PROJ_TENSOR = LAYER + "conv.in_proj.weight"
OUT_PROJ_TENSOR = LAYER + "conv.out_proj.weight"


def _checkpoint(tmp_path: Path, architecture, conv, rows: int = 96, cols: int = 32) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    torch.manual_seed(0)
    save_file({LAYER + conv + ".in_proj.weight": torch.randn(rows, cols, dtype=torch.bfloat16),
               LAYER + conv + ".out_proj.weight": torch.randn(cols, cols, dtype=torch.bfloat16)},
              str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps({
        "architectures": [architecture], "model_type": "lfm2_moe",
        "hidden_size": cols, "num_hidden_layers": 1}))
    return src


def _export(tmp_path, monkeypatch, entry, *extra, conv="conv"):
    src = _checkpoint(tmp_path, entry["architecture"], conv)
    out = tmp_path / "out"
    contract = _contract_with_lfm_entry(entry)
    monkeypatch.setattr("tessera.serving.contract.load_serving_contract", lambda: contract)
    monkeypatch.setattr(
        "sys.argv", ["export_tessera_serving.py", str(src), str(out),
                     "--grid", "BF16", "--device", "cpu", "--no-verify", *extra])
    exporter.main()
    return out


def test_export_declares_the_attested_partitions_as_row_sliced_roles(tmp_path, monkeypatch):
    entry = construction_entry_from_receipt(_lfm_receipt_with_output_sizes((32, 32, 32), (32,)))
    out = _export(tmp_path, monkeypatch, entry)
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    scheme = next(g["scheme"] for g in config["config_groups"].values()
                  if g["targets"] == [LAYER + "conv.in_proj"])
    assert scheme["roles"] == [["in_proj.0", 32], ["in_proj.1", 32], ["in_proj.2", 32]]
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    module = manifest["modules"][LAYER + "conv.in_proj"]
    assert module["geometry_attested"] is True
    assert [(r["tensor"], r["role"], r["row_offset"], r["rows"], r["source_rows"])
            for r in module["roles"]] == [
        (IN_PROJ_TENSOR, "in_proj.0", 0, 32, 96), (IN_PROJ_TENSOR, "in_proj.1", 32, 32, 96),
        (IN_PROJ_TENSOR, "in_proj.2", 64, 32, 96)]
    assert manifest["modules"][LAYER + "conv.out_proj"]["roles"][0]["role"] == "out_proj"
    geometry = manifest["serving_gate"]["geometry"]
    assert geometry == {"attested_modules": 2, "unattested_modules": [],
                        "row_sliced_modules": [LAYER + "conv.in_proj"]}
    # Two owners, four roles: the manifest counts units as roles, and the
    # three row windows of one source tensor are three of them.
    assert manifest["totals"]["modules"] == 2 and manifest["totals"]["units"] == 4
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        keys = set(handle.keys())
    assert LAYER + "conv.in_proj.wire_bytes" in keys and IN_PROJ_TENSOR not in keys


def test_the_container_carries_three_members_that_decode_to_the_source_rows(tmp_path, monkeypatch):
    """What the runtime will parse: three members, in partition order, rows intact."""
    from tessera.fused import parse_fused
    entry = construction_entry_from_receipt(_lfm_receipt_with_output_sizes((32, 32, 32), (32,)))
    out = _export(tmp_path, monkeypatch, entry)
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        blob = bytes(handle.get_tensor(LAYER + "conv.in_proj.wire_bytes").numpy().tobytes())
    members = parse_fused(blob)
    assert [(m.name, m.rows) for m in members] == [("in_proj.0", 32), ("in_proj.1", 32), ("in_proj.2", 32)]


def test_an_unattested_census_declares_per_tensor_and_says_so(tmp_path, monkeypatch):
    entry = construction_entry_from_receipt(_receipt_before_the_field(LFM_RECEIPT.name))
    out = _export(tmp_path, monkeypatch, entry)
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    module = manifest["modules"][LAYER + "conv.in_proj"]
    assert module["geometry_attested"] is False
    assert [(r["role"], r["rows"]) for r in module["roles"]] == [("in_proj", 96)]
    geometry = manifest["serving_gate"]["geometry"]
    assert geometry["attested_modules"] == 0
    assert geometry["unattested_modules"] == [LAYER + "conv.in_proj", LAYER + "conv.out_proj"]
    assert geometry["row_sliced_modules"] == []


def test_a_checkpoint_that_disagrees_with_the_attested_geometry_is_refused_before_encoding(
        tmp_path, monkeypatch):
    entry = construction_entry_from_receipt(_lfm_receipt_with_output_sizes((40, 40, 40), (32,)))
    with pytest.raises(SystemExit) as excinfo:
        _export(tmp_path, monkeypatch, entry)
    message = str(excinfo.value)
    assert "conv.in_proj" in message and "sum to 120" in message
    assert not (tmp_path / "out" / "model.safetensors").exists()


def test_the_twin_refuses_a_row_sliced_module(tmp_path, monkeypatch):
    entry = construction_entry_from_receipt(_lfm_receipt_with_output_sizes((32, 32, 32), (32,)))
    entry["hf_to_vllm_mapper_unstacked"] = {}
    with pytest.raises(SystemExit, match=r"--stock-twin was given.*merged Linears"):
        _export(tmp_path, monkeypatch, entry, "--stock-twin", str(tmp_path / "twin"), conv="short_conv")


def test_the_geometry_gate_emptying_the_plan_is_refused_before_publication(
        tmp_path, monkeypatch):
    """tessera#387: the third way ``plan`` empties had no guard.

    Two guards already refuse an export that would publish an empty
    ``config_groups`` -- one after the per-tensor plan, one after
    ``--passthrough-unrouted``.  The geometry gate is a third way to empty
    ``plan``, it runs after both, and it demoted the last module without
    re-asking.  ``main`` then returned normally and wrote a checkpoint whose
    ``config_groups`` is ``{}``; ``TesseraConfig.from_config`` refuses that at
    load, hours later and on someone else's machine.

    The fixture is not uniformly 16: ``(16, 16, 64)`` and ``(16, 16)``.  What
    makes it empty the plan is that a module is demoted when *any* of its
    output partitions is not a whole number of tuples, and every module here
    has at least one 16-row partition, which a BF16 tuple of 32 rows does not
    divide.  The 64-row partition would have been fine on its own.  So no
    module survives, and before the fix this call did not raise at all.

    The guard is conditioned on ``args.layers != 0``, exactly as its two
    siblings are, so an explicit ``--layers 0`` remains exempt and still
    writes a passthrough copy -- see
    ``test_layers_zero_still_writes_a_passthrough_copy_when_geometry_demotes_everything``
    -- while a smoke bound does not; see the sibling below.
    """
    entry = construction_entry_from_receipt(
        _lfm_receipt_with_output_sizes((16, 16, 64), (16, 16)))
    with pytest.raises(SystemExit) as excinfo:
        _export(tmp_path, monkeypatch, entry)
    message = str(excinfo.value)
    assert "nothing is left to encode" in message, message
    assert "config_groups" in message and "--layers 0" in message, message
    out = tmp_path / "out"
    assert not out.exists() or not list(out.glob("*.safetensors")), (
        "the refusal fired only after writing the checkpoint")


def test_one_module_surviving_the_geometry_gate_is_still_exported(tmp_path, monkeypatch):
    """The guard must fire on an EMPTY plan, not on a demotion.

    ``in_proj``'s partitions are not whole tuples and it is passed through;
    ``out_proj``'s single 32-row partition is one BF16 tuple and it is not.
    A guard that refused here would turn a routine partial passthrough into a
    failed export.
    """
    entry = construction_entry_from_receipt(
        _lfm_receipt_with_output_sizes((16, 16, 64), (32,)))
    out = _export(tmp_path, monkeypatch, entry)
    config = json.loads((out / "config.json").read_text())["quantization_config"]
    declared = {t for g in config["config_groups"].values() for t in g["targets"]}
    assert declared == {LAYER + "conv.out_proj"}, declared
    assert LAYER + "conv.in_proj" in json.loads(
        (out / "config.json").read_text())["quantization_config"]["ignore"]


def test_layers_zero_still_writes_a_passthrough_copy_when_geometry_demotes_everything(
        tmp_path, monkeypatch):
    """``--layers 0`` is how a passthrough copy is asked for on purpose.

    Both sibling guards exempt it and this one must too, or the deliberate
    request becomes unreachable on exactly the models that need it.
    """
    entry = construction_entry_from_receipt(
        _lfm_receipt_with_output_sizes((16, 16, 64), (16, 16)))
    out = _export(tmp_path, monkeypatch, entry, "--layers", "0")
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        keys = set(handle.keys())
    assert IN_PROJ_TENSOR in keys and OUT_PROJ_TENSOR in keys


def test_a_smoke_bound_that_empties_the_plan_is_refused_like_the_default(
        tmp_path, monkeypatch):
    """A positive layer bound must produce at least one encoded unit.

    A zero layer bound requests a stock passthrough copy.
    Both cases use the same geometry-demotion fixture.
    """
    entry = construction_entry_from_receipt(
        _lfm_receipt_with_output_sizes((16, 16, 64), (16, 16)))
    with pytest.raises(SystemExit) as excinfo:
        _export(tmp_path, monkeypatch, entry, "--layers", "2")
    message = str(excinfo.value)
    assert "nothing is left to encode" in message, message
    assert "config_groups" in message and "--layers 0" in message, message
    out = tmp_path / "out"
    assert not out.exists() or not list(out.glob("*.safetensors")), (
        "the refusal fired only after writing the checkpoint")


@pytest.mark.parametrize("counts,sizes,expected", [
    ([8192, 4096], [2048, 2048, 4096, 4096],
     [("qkv.0", 0, 2048), ("qkv.1", 2048, 2048), ("qkv.2", 4096, 4096), ("z", 0, 4096)]),
    ([5, 7], [2, 3, 4, 3], [("qkv.0", 0, 2), ("qkv.1", 2, 3), ("z.0", 0, 4), ("z.1", 4, 3)]),
])
def test_contiguous_sources_round_trip(counts, sizes, expected):
    rows = dict(zip(("m.qkv.weight", "m.z.weight"), counts))
    parts = partition_members("m.packed", list(rows), rows, sizes)
    assert [(p.role, p.row_offset, p.rows) for p in parts] == expected
    source = torch.arange(sum(counts) * 2).reshape(-1, 2)
    weights = dict(zip(rows, source.split(counts)))
    assert torch.equal(torch.cat([exporter.dense_role_weight(weights[p.tensor], p) for p in parts]), source)


@pytest.mark.parametrize("counts,sizes,pad,member,reason", [
    ([3000, 5192], [2048, 2048, 4096], 0, "m.qkv.weight", "boundary"),
    ([4096, 4097], [2048, 2048, 4096], 0, "m.z.weight", "sum"),
    ([4095, 4096], [2048, 2048, 4096], 1, "m.qkv.weight", "padding"),
    ([64, 16], [64, 16, 16], 0, "m.z.weight", "1 partitions remain"),
])
def test_contiguous_sources_refuse_invalid_geometry(counts, sizes, pad, member, reason):
    rows = dict(zip(("m.qkv.weight", "m.z.weight"), counts))
    with pytest.raises(ValueError) as error:
        partition_members("m.packed", list(rows), rows, sizes, padding_rows={"m.qkv.weight": pad})
    for detail in ("m.packed", member, str(sizes), reason):
        assert detail in str(error.value)


def test_export_writes_one_rung_per_partition(tmp_path, monkeypatch):
    from export_serving_support import mixed_dense_checkpoint, written_scheme
    from tessera.serving.scheme import validate_tessera_scheme

    out, target, _ = mixed_dense_checkpoint(tmp_path, monkeypatch)
    exporter.main()
    scheme = written_scheme(out, target)
    declared = validate_tessera_scheme(scheme, target)
    assert declared["role_q256"] == [1024, 1024, 1024, 896]
    assert scheme["roles"] == [[f"gate_proj.{i}", 32] for i in range(3)] + [["up_proj", 32]]
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert manifest["modules"][target]["q256"] == declared["role_q256"]


QWEN4_LAYER = "model.language_model.layers.1."


def _qwen4_export(tmp_path, monkeypatch, groups, entry_for, *argv, tensors=None, plan=None):
    """Export one Qwen4 body layer. ``groups``: owner -> (members, partitions, rows[, cols])."""
    import torch
    from export_serving_support import _write

    arch = "Qwen4MoeForConditionalGeneration"
    tensors, plan, sizes = dict(tensors or {}), dict(plan or {}), {}
    for owner, (members, partitions, rows, *cols) in groups.items():
        sizes["language_model.model.layers.*." + owner] = partitions
        prefix = QWEN4_LAYER + owner.rsplit(".", 1)[0] + "."
        for i, (member, count) in enumerate(zip(members, rows)):
            name = prefix + member + ".weight"
            tensors[name] = torch.full((count, *(cols or [32])), i + 1, dtype=torch.bfloat16)
            plan[name] = entry_for(owner, member)
    config = {"architectures": [arch], "hidden_size": 32, "model_type": "qwen4_moe"}
    tmp_path.mkdir(exist_ok=True)
    src = _write(tmp_path, tensors, config)
    entry = {"architecture": arch, "supports_quant": False, "runtime": {"image": "fixture"}, "model": config,
             "hf_to_vllm_mapper_unstacked": {"orig_to_new_prefix": {"model.language_model.": "language_model.model."}},
             "output_sizes": sizes, "offered": list(sizes), "never_offered": [], "offered_non_linear": []}
    monkeypatch.setattr(exporter, "construction_entry", lambda architectures: entry)
    monkeypatch.setattr(exporter, "encode_linears_planes", partial(exporter.encode_linears_planes, scale_refit=0))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--plan-json", str(path), "--device", "cpu", *argv])
    exporter.main()
    return out


def test_qwen4_dense_export_preserves_source_order_and_indexer(tmp_path, monkeypatch):
    import torch
    from export_serving_support import written_scheme

    groups = {
        "linear_attn.in_proj_qkvz": (["in_proj_qkv", "in_proj_z"], [32, 32, 64, 64], [128, 64]),
        "linear_attn.in_proj_ba": (["in_proj_b", "in_proj_a"], [32, 32], [32, 32]),
        "ple.kv_proj": (["key_proj", "value_proj"], [128, 32], [128, 32]),
        "self_attn.qkv_proj": (["q_proj", "k_proj", "v_proj"], [128, 32, 32], [128, 32, 32]),
        "mlp.shared_expert.gate_up_proj": (["gate_proj", "up_proj"], [32, 32], [32, 32]),
        "mlp.shared_expert.down_proj": (["down_proj"], [32], [32]),
        "self_attn.o_proj": (["o_proj"], [32], [32]),
        "linear_attn.out_proj": (["out_proj"], [32], [32]),
    }
    indexer = QWEN4_LAYER + "self_attn.indexer.index_qk_proj"
    tensors = {indexer + ".weight": torch.arange(2048).reshape(64, 32).bfloat16()}
    out = _qwen4_export(tmp_path, monkeypatch, groups,
                        lambda owner, member: {"grid": "BF16", "q256": 896 if member == "in_proj_z" else 1024},
                        tensors=tensors, plan={indexer + ".weight": "PASSTHROUGH"})
    for owner, (members, partitions, _) in groups.items():
        scheme = written_scheme(out, QWEN4_LAYER + owner)
        roles = members
        if owner == "linear_attn.in_proj_qkvz":
            roles = ["in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2", "in_proj_z"]
            assert scheme["q256"] == [1024, 1024, 1024, 896]
        assert scheme["roles"] == [list(pair) for pair in zip(roles, partitions)]
    assert indexer in json.loads((out / "config.json").read_text())["quantization_config"]["ignore"]
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        assert torch.equal(handle.get_tensor(indexer + ".weight"), tensors[indexer + ".weight"])


#: Qwen4's TP2 layer at fixture size: column owners hold 64-row partitions,
#: row owners 32 columns of input.
QWEN4_TP_GROUPS = {
    "linear_attn.in_proj_ba": (["in_proj_b", "in_proj_a"], [64, 64], [64, 64]),
    "self_attn.qkv_proj": (["q_proj", "k_proj", "v_proj"], [128, 64, 64], [128, 64, 64]),
    "mlp.shared_expert.gate_up_proj": (["gate_proj", "up_proj"], [64, 64], [64, 64]),
    "mlp.shared_expert.down_proj": (["down_proj"], [32], [32]),
    "self_attn.o_proj": (["o_proj"], [32], [32]),
    "linear_attn.out_proj": (["out_proj"], [32], [32]),
}
QWEN4_ROW_OWNERS = ("self_attn.o_proj", "linear_attn.out_proj", "mlp.shared_expert.down_proj")


def test_qwen4_tp2_export_with_stated_axes_writes_the_bytes_of_an_unstated_plan(tmp_path, monkeypatch):
    """#2406 Option (c): stated axes on which every rank keeps its module's lane change no byte."""
    def bf16(axis):
        return lambda owner, member: {"grid": "BF16", "q256": 1024, **(
            {} if axis is None else {"tp_axis": "row" if owner in QWEN4_ROW_OWNERS else "column"})}

    stated = _qwen4_export(tmp_path / "stated", monkeypatch, QWEN4_TP_GROUPS, bf16("stated"), "--fit-tp-size", "2")
    unstated = _qwen4_export(tmp_path / "unstated", monkeypatch, QWEN4_TP_GROUPS, bf16(None), "--fit-tp-size", "2")
    for name in ("model.safetensors", "config.json"):
        assert (stated / name).read_bytes() == (unstated / name).read_bytes(), name
    published = json.loads((stated / "tessera_serving_manifest.json").read_text())["plan"]
    assert published[QWEN4_LAYER + "self_attn.o_proj.weight"]["tp_axis"] == "row"
    assert published[QWEN4_LAYER + "linear_attn.in_proj_b.weight"]["tp_axis"] == "column"


GDN_BA = {"linear_attn.in_proj_ba": (["in_proj_b", "in_proj_a"], [32, 32], [32, 32], 2048)}


@pytest.mark.parametrize("groups, entry_for, tp, refusal", [
    # One TP2 rank holds 16 of the 32 GDN b/a rows: no native E2M1 launch takes them.
    (GDN_BA, lambda owner, member: {"grid": "E2M1x2", "q256": 896, "tp_axis": "column"}, 2,
     r"linear_attn.in_proj_ba \(tp_axis 'column', --fit-tp-size 2\) role in_proj_b: rank tile \[16, 2048\]: 16 rows"),
    # One vLLM Linear cuts one axis; an unstated member is not an agreement.
    (GDN_BA, lambda owner, member: {"grid": "E2M1x2", "q256": 896,
                                    "tp_axis": "column" if member == "in_proj_b" else "row"}, 2,
     r"in_proj_ba: members .* state tp_axis \['column', 'row'\]"),
    (GDN_BA, lambda owner, member: {"grid": "E2M1x2", "q256": 896,
                                    **({"tp_axis": "column"} if member == "in_proj_b" else {})}, 1,
     r"in_proj_ba: members .* state tp_axis \['None', 'column'\]"),
    # A row owner is K-sharded: a full-logical-K operator has no collective.
    ({"self_attn.o_proj": (["o_proj"], [64], [64], 128)},
     lambda owner, member: {"grid": "E4M3", "q256": 1024, "tp_axis": "row",
                            "activation_contract": "e4m3_per_row_unfloored_t2"}, 2,
     r"self_attn.o_proj \(tp_axis 'row', --fit-tp-size 2\): e4m3_per_row_unfloored_t2 requires a full-logical-K"),
    ({"linear_attn.out_proj": (["out_proj"], [64], [64], 512)},
     lambda owner, member: {"grid": "E2M1x2", "q256": 896, "tp_axis": "row",
                            "activation_contract": "e2m1_group16_ue4m3_dynamic_t2"}, 2,
     r"linear_attn.out_proj \(tp_axis 'row', --fit-tp-size 2\): e2m1_group16_ue4m3_dynamic_t2 requires a full-logical-K"),
    # A cut that does not divide is refused on the axis that does not divide.
    (QWEN4_TP_GROUPS, lambda owner, member: {"grid": "BF16", "q256": 1024, "tp_axis": "column"}, 3,
     r"role in_proj_b: tp_axis 'column' cuts 64 rows 3 ways"),
    ({"self_attn.o_proj": (["o_proj"], [32], [32], 64)},
     lambda owner, member: {"grid": "BF16", "q256": 1024, "tp_axis": "row"}, 3,
     r"role o_proj: tp_axis 'row' cuts 64 columns 3 ways"),
], ids=["gdn-ba-e2m1-column", "siblings-disagree", "sibling-unstated", "o-proj-fp8-t2",
        "out-proj-e2m1-t2", "column-indivisible", "row-indivisible"])
def test_qwen4_tp_export_refuses_what_a_rank_cannot_serve(tmp_path, monkeypatch, groups, entry_for, tp, refusal):
    with pytest.raises(SystemExit, match=refusal):
        _qwen4_export(tmp_path, monkeypatch, groups, entry_for, "--fit-tp-size", str(tp))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("lanes, refusal", [
    ((), None),
    (("--require-lane", "tessera_routed_fused_e4m3"),
     r"--require-lane tessera_routed_fused_e4m3: .*in_proj_ba \(tp_axis 'column', --fit-tp-size 16\) role in_proj_b: "
     r"rank tile \[2, 2048\]: lane 'tessera_routed_fused_e4m3': 2 rows"),
], ids=["triton-serves-two-rows", "required-fused-lane"])
def test_qwen4_tp_export_holds_a_required_lane_to_the_rank_tile(tmp_path, monkeypatch, lanes, refusal):
    entry = lambda owner, member: {"grid": "E4M3", "q256": 1024, "tp_axis": "column"}
    run = partial(_qwen4_export, tmp_path, monkeypatch, GDN_BA, entry, "--fit-tp-size", "16", *lanes)
    if refusal is None:
        run()
        return
    with pytest.raises(SystemExit, match=refusal):
        run()
    assert not (tmp_path / "out").exists()
