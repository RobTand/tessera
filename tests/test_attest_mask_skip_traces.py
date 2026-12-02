"""Check the eager dispatch audit and its link to the emitter."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "tessera_attest.py"
EMITTER = ROOT / "src/tessera/serving/mla_sparse_sm120.py"
TELEMETRY = ROOT / "src/tessera/serving/telemetry.py"


@pytest.fixture(scope="module")
def attest():
    spec = importlib.util.spec_from_file_location("_tessera_attest_mask_skip", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def traces(tmp_path):
    paths = []
    for rank in (0, 1):
        payload = {
            "schema": "tessera.route_trace/1",
            "rank": rank,
            "world_size": 2,
            "rank_conflict": None,
            "dispatch_coverage": {
                "python_dispatches_counted": True,
                "cuda_graph_replays_counted": False,
                "torch_compile_tracing_counted": False,
            },
            "entries": [
                dict(kind="attention_backend", policy="mla_mask_skip_eager_dispatch",
                     contract="stock_kernel_overrides", decoder=decoder, symbol=symbol,
                     launches=count + rank)
                for decoder, symbol, count in (
                    ("native_mg_mask_skip", "tessera_mla_prefill_mg_l0", 44),
                    ("stock", "stock", 12),
                )
            ],
        }
        path = tmp_path / f"rank{rank}.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
    return paths


def test_cli_accepts_both_ranks(attest, traces, tmp_path, capsys):
    out = tmp_path / "audit.json"
    assert attest.main([
        "--mask-skip-traces", str(traces[1]), "--mask-skip-traces", str(traces[0]),
        "--expect-world-size", "2", "--audit-out", str(out),
    ]) == 0
    audit = json.loads(out.read_text())
    assert audit["schema"] == "tessera.mask-skip-audit/1"
    assert audit["passed"] is True
    assert audit["problems"] == []
    assert audit["ranks"] == [
        {"rank": rank, "path": str(path), "native_launches": 44 + rank,
         "stock_launches": 12 + rank}
        for rank, path in enumerate(traces)
    ]
    assert "Stock counts show stock fallback presence only" in audit["evidence_limit"]
    assert "Decode execution is unverified." in capsys.readouterr().out


@pytest.mark.parametrize(("keys", "value", "problem"), [
    pytest.param(("schema",), "foreign", "schema", id="foreign-schema"),
    pytest.param(("rank",), None, "no rank", id="missing-rank-header"),
    pytest.param(("rank",), 0, "already audited", id="duplicate-rank"),
    pytest.param(("rank",), 2, "rank 2", id="out-of-range-rank"),
    pytest.param(("rank",), True, "rank True", id="boolean-rank"),
    pytest.param(("rank",), 1.0, "rank 1.0", id="float-rank"),
    pytest.param(("rank",), [], "rank []", id="list-rank"),
    pytest.param(("rank",), {}, "rank {}", id="object-rank"),
    pytest.param(("rank_conflict",), {}, "rank_conflict", id="rank-conflict"),
    pytest.param(("world_size",), 1, "world_size 1", id="world-mismatch"),
    pytest.param(("world_size",), None, "world_size", id="missing-world"),
    pytest.param(("dispatch_coverage", "cuda_graph_replays_counted"), True,
                 "graph replays", id="counted-graph-replays"),
    pytest.param(("dispatch_coverage",), {"torch_compile_tracing_counted": False,
                                          "python_dispatches_counted": True},
                 "graph replays", id="unknown-graph-coverage"),
    pytest.param(("dispatch_coverage",), {"cuda_graph_replays_counted": False,
                                          "python_dispatches_counted": True},
                 "compile tracing", id="unknown-compile-coverage"),
    pytest.param(("dispatch_coverage",), {"cuda_graph_replays_counted": False,
                                          "torch_compile_tracing_counted": False},
                 "python_dispatches_counted", id="absent-python-coverage"),
    pytest.param(("dispatch_coverage", "python_dispatches_counted"), False,
                 "python_dispatches_counted", id="false-python-coverage"),
    pytest.param(("dispatch_coverage", "python_dispatches_counted"), 1,
                 "python_dispatches_counted", id="integer-python-coverage"),
    pytest.param(("entries", 0, "decoder"), "foreign", "decoder 'foreign'", id="unknown-decoder"),
    pytest.param(("entries", 0, "symbol"), "stock", "native entry", id="wrong-native-symbol"),
    pytest.param(("entries", 1, "symbol"), "foreign", "stock entry", id="wrong-stock-symbol"),
    pytest.param(("entries", 0, "contract"), "foreign", "contract 'foreign'", id="wrong-contract"),
    pytest.param(("entries", 0, "launches"), True, "launches True", id="bad-launch-count"),
    pytest.param(("entries", 0, "launches"), 0, "no native_mg_mask_skip launch",
                 id="missing-native-launch"),
    pytest.param(("entries", 1, "launches"), 0, "no stock fallback launch",
                 id="missing-stock-launch"),
])
def test_audit_names_bad_trace(attest, traces, keys, value, problem):
    path = traces[1]
    trace = json.loads(path.read_text())
    parent = trace
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = value
    path.write_text(json.dumps(trace))
    record = attest.audit_mla_mask_skip_traces(traces, world_size=2)
    assert record["passed"] is False
    assert any(str(path) in item and problem in item for item in record["problems"])


@pytest.mark.parametrize("case", ["duplicate-key", "deep-nesting"])
def test_audit_refuses_ambiguous_or_deep_json(attest, traces, tmp_path, case):
    path = traces[1]
    if case == "duplicate-key":
        key = '"cuda_graph_replays_counted": false'
        path.write_text(path.read_text().replace(key, '"cuda_graph_replays_counted": true, ' + key))
        detail = "duplicate JSON object key: cuda_graph_replays_counted"
    else:
        depth = 10_000
        path.write_text("[" * depth + "null" + "]" * depth)
        detail = "recursion"
    out = tmp_path / "audit.json"
    assert attest.main([
        "--mask-skip-traces", ",".join(map(str, traces)),
        "--expect-world-size", "2", "--audit-out", str(out),
    ]) == 1
    record = json.loads(out.read_text())
    assert record["passed"] is False
    assert any(str(path) in item and detail in item for item in record["problems"])


@pytest.mark.parametrize("alias", ["same-path", "symlink", "linked-parent", "hardlink"])
def test_cli_protects_input_trace(attest, traces, tmp_path, capsys, alias):
    trace = traces[1]
    original = trace.read_bytes()
    out = tmp_path / "alias"
    if alias == "same-path":
        out = trace
    elif alias == "hardlink":
        out.hardlink_to(trace)
    elif alias == "symlink":
        out.symlink_to(trace)
    else:
        out.symlink_to(tmp_path, target_is_directory=True)
        out = out / trace.name
    assert attest.main([
        "--mask-skip-traces", ",".join(map(str, traces)),
        "--expect-world-size", "2", "--audit-out", str(out),
    ]) == 2
    assert "--audit-out aliases input trace" in capsys.readouterr().err
    assert trace.read_bytes() == out.read_bytes() == original


@pytest.mark.parametrize("failure", ["partial-write", "replace"])
def test_cli_keeps_previous_report_on_output_failure(
    attest, traces, tmp_path, monkeypatch, capsys, failure,
):
    out = tmp_path / "audit.json"
    original = b'{"previous": true}\n'
    out.write_bytes(original)
    temporary = []

    def interrupted_dump(record, handle, **kwargs):
        temporary.append(Path(handle.name))
        handle.write('{"partial":')
        raise OSError("injected output failure")

    def refused_replace(source, target):
        temporary.append(Path(source))
        assert Path(target) == out
        assert json.loads(Path(source).read_text())["passed"] is True
        assert out.read_bytes() == original
        raise OSError("injected output failure")

    if failure == "partial-write":
        monkeypatch.setattr(attest.json, "dump", interrupted_dump)
    else:
        monkeypatch.setattr(attest.os, "replace", refused_replace)
    assert attest.main([
        "--mask-skip-traces", ",".join(map(str, traces)),
        "--expect-world-size", "2", "--audit-out", str(out),
    ]) == 2
    assert "injected output failure" in capsys.readouterr().err
    assert out.read_bytes() == original
    path, = temporary
    assert path.parent == out.parent and not path.exists()


@pytest.mark.parametrize(("case", "problem"), [
    ("missing-file", "rank1.json"),
    ("invalid-json", "unreadable trace"),
    ("missing-rank", "one trace per rank"),
    ("empty-world", "world_size must be a positive integer"),
    ("boolean-world", "world_size must be a positive integer"),
    ("float-world", "world_size must be a positive integer"),
])
def test_cli_refuses_incomplete_input(attest, traces, tmp_path, case, problem):
    world = {"empty-world": 0, "boolean-world": True, "float-world": 2.0}.get(case, 2)
    if type(world) is not int:
        record = attest.audit_mla_mask_skip_traces(traces, world_size=world)
    else:
        if case == "missing-file":
            traces[1].unlink()
        elif case == "invalid-json":
            traces[1].write_text("{")
        elif case == "missing-rank":
            traces.pop()
        out = tmp_path / "audit.json"
        assert attest.main([
            "--mask-skip-traces", ",".join(map(str, traces)),
            "--expect-world-size", str(world), "--audit-out", str(out),
        ]) == 1
        record = json.loads(out.read_text())
    assert record["passed"] is False
    assert any(problem in item for item in record["problems"])


@pytest.mark.parametrize(("options", "problem"), [
    ([], "--expect-world-size"),
    (["--expect-world-size", "2"], "--audit-out"),
    (["--out", "receipt.json"], "--out cannot be used with --mask-skip-traces"),
])
def test_cli_refuses_bad_options(attest, capsys, options, problem):
    assert attest.main(["--mask-skip-traces", "rank0.json", *options]) == 2
    assert problem in capsys.readouterr().err


def test_receipt_accepts_existing_platform_abbreviation(attest, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(attest, "probe_identity", lambda: {"platform": "gfx1201"})
    assert attest.main(["--out", str(tmp_path / "receipt.json"), "--expect", "gfx1151"]) == 2
    assert "this device reads 'gfx1201'" in capsys.readouterr().err


def _assert_emitter_roles(attest, source):
    methods = {node.name: node for node in ast.walk(ast.parse(source))
               if isinstance(node, ast.FunctionDef)}

    def calls(method, receiver, name):
        return [node for node in ast.walk(methods[method])
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == receiver
                and node.func.attr == name]

    emit, = calls("_emit", "telemetry", "emit_route")
    fields = {kw.arg: kw.value for kw in emit.keywords}
    assert isinstance(fields["symbol"], ast.Name) and fields["symbol"].id == "symbol"
    assert isinstance(fields["reason"], ast.Name) and fields["reason"].id == "reason"
    assert tuple(methods["_emit"].args.args[i].arg for i in (2, 3)) == ("symbol", "reason")
    assert ast.literal_eval(methods["_emit"].args.defaults[0]) is None
    for field, expected in (("kind", attest.MASK_SKIP_KIND), ("policy", attest.MASK_SKIP_POLICY),
                            ("contract", attest.MASK_SKIP_CONTRACT)):
        assert ast.literal_eval(fields[field]) == expected
    for field, stock, native in (
        ("decoder", attest.STOCK_DECODER, attest.NATIVE_DECODER),
        ("kernel_schedule", attest.STOCK_SCHEDULE, attest.NATIVE_SCHEDULE),
    ):
        choice = fields[field]
        assert isinstance(choice, ast.IfExp)
        assert isinstance(choice.test, ast.Name) and choice.test.id == "reason"
        assert ast.literal_eval(choice.body) == stock
        assert ast.literal_eval(choice.orelse) == native
    dispatches = calls("_run_mqa_kernel", "self", "_emit")
    for call in dispatches:
        assert not call.keywords and len(call.args) in (2, 3)
        if len(call.args) == 3:
            reason = call.args[2]
            assert (isinstance(reason, ast.Name) and reason.id == "refusal"
                    or isinstance(reason, ast.Constant)
                    and isinstance(reason.value, str) and reason.value)
    assert {ast.literal_eval(call.args[1]) for call in dispatches if len(call.args) == 3} == {
        attest.STOCK_SYMBOL,
    }
    assert {ast.literal_eval(call.args[1]) for call in dispatches if len(call.args) == 2} == {
        attest.NATIVE_SYMBOL,
    }


def test_source_pins_emitter_roles_and_trace_schema(attest):
    _assert_emitter_roles(attest, EMITTER.read_text())
    schema, = [node.value for node in ast.parse(TELEMETRY.read_text()).body
               if isinstance(node, ast.Assign) and any(
                   isinstance(target, ast.Name) and target.id == "ROUTE_TRACE_SCHEMA"
                   for target in node.targets)]
    assert ast.literal_eval(schema) == attest.MASK_SKIP_TRACE_SCHEMA


@pytest.mark.parametrize("role", [
    '"stock" if reason', '"native_mg_mask_skip"', '"stock_mg"', '"mg_mask_skip_pass_buffers"',
    'self._emit(q, "stock", refusal)', 'self._emit(q,"stock",',
    'self._emit(q,"tessera_mla_prefill_mg_l0")', 'symbol=symbol',
])
def test_source_pin_refuses_emitter_role_changes(attest, role):
    source = EMITTER.read_text()
    _assert_emitter_roles(attest, source)
    changed = role.replace('"stock"', '"changed"').replace("symbol=symbol", "symbol=changed")
    if changed == role:
        start = role.index('"') + 1
        changed = role[:start] + "changed" + role[role.index('"', start):]
    assert source.count(role) == 1
    with pytest.raises(AssertionError):
        _assert_emitter_roles(attest, source.replace(role, changed))


@pytest.mark.parametrize("reason", [
    '"stock", refusal',
    '"stock","stock resolver selected another numerical route"',
])
def test_source_pin_refuses_missing_fallback_reason(attest, reason):
    source = EMITTER.read_text()
    _assert_emitter_roles(attest, source)
    assert source.count(reason + ")") == 1
    with pytest.raises(AssertionError):
        _assert_emitter_roles(attest, source.replace(reason + ")", '"stock", None)'))
