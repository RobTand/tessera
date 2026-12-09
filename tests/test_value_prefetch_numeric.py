"""CPU controls only: synthetic two-arm orchestration is not CUDA proof."""
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import zipfile
import pytest
import torch
import torch.utils.cpp_extension
from experiments.t8r_speed import value_prefetch_numeric as numeric
import routed_fused_window_support as helpers
from tessera import routed_fused as rf
from tessera.errors import GrammarError
from declared_inputs_support import manifest_value, write_manifest


def _numeric_entries(tmp_path):
    # Deliberately absent artifacts: validation may open only the manifest.
    return [dict(path=str(tmp_path / "bank.pt"), offset=0, bytes=32, sha256="0" * 64),
            dict(path=str(tmp_path / "source.so"), offset=0, bytes=16, sha256="1" * 64)]


@pytest.mark.parametrize("schema,variant", [
    ("v1", "whole"), ("v1", "trailing-zero"), ("v1", "v1-advisory-bytes"),
])
def test_whole_phase_declared_schema_and_read_order(tmp_path, schema, variant):
    entries = _numeric_entries(tmp_path)
    path = write_manifest(tmp_path / "declared.json",
                          manifest_value(entries, "whole-synthetic-bank", schema, variant))
    manifest, ranges = numeric.validate_readset(path)
    assert manifest["entries"] == entries
    assert ranges == [{"name": "whole-synthetic-bank", "start_bytes": 0, "end_bytes": 48}]


@pytest.mark.parametrize("schema", ["v1"])
@pytest.mark.parametrize("variant", ["missing", "wrong", "split", "multiple", "incomplete", "leading-zero"])
def test_whole_phase_declared_phase_refusals(tmp_path, schema, variant):
    entries = _numeric_entries(tmp_path)
    path = write_manifest(tmp_path / "declared.json",
                          manifest_value(entries, "whole-synthetic-bank", schema))
    numeric.validate_readset(path)
    write_manifest(path, manifest_value(entries, "whole-synthetic-bank", schema, variant))
    with pytest.raises(ValueError):
        numeric.validate_readset(path)


def test_whole_phase_requires_plain_json(tmp_path):
    import gzip
    path = write_manifest(tmp_path / "declared.json",
                          manifest_value(_numeric_entries(tmp_path), "whole-synthetic-bank", "v1"))
    numeric.validate_readset(path)
    path.write_bytes(gzip.compress(path.read_bytes()))
    with pytest.raises(ValueError):
        numeric.validate_readset(path)


def test_repair_and_validator_preserve_phase_ranges(tmp_path, monkeypatch, capsys):
    """Synthetic metadata probe only; do not bypass the real frozen-bank gate."""
    import json

    entries = _numeric_entries(tmp_path)
    original_value = manifest_value(entries, "whole-synthetic-bank", "v1")
    original_value["annotations"]["phases"][0]["cumulative_bytes"] -= 1
    original = write_manifest(tmp_path / "original.json", original_value)
    output = tmp_path / "repaired.json"
    real_digest = numeric.digest
    # Exercise repair with synthetic metadata, not the unavailable frozen bank.
    # Only its original-file admission digest is substituted; output hashing,
    # parsing, validation, exclusive creation and reporting are real.
    monkeypatch.setattr(numeric, "digest", lambda path:
                        "f8f880774c06a4bb8fa0f99d73469645f5521827b34928c8983d0dd33fe20dc5"
                        if Path(path) == original else real_digest(path))
    numeric.repair_readset(original, output)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    checked = json.loads(output.read_text())
    assert checked["entries"] == entries == original_value["entries"]
    assert report == {"scope": numeric.SCOPE, "readset": str(output),
                      "sha256": real_digest(output), "entry_count": 2,
                      "total_bytes": 48,
                      "phases": [{"name": "whole-synthetic-bank", "start_bytes": 0,
                                  "end_bytes": 48}],
                      "retained_entries_unchanged": True}
    manifest, ranges = numeric.validate_readset(output)
    assert manifest == checked
    assert ranges == report["phases"]


@pytest.mark.parametrize("bad_source", [False, True], ids=["short-phase", "foreign-source"])
def test_native_preflight_rejects_input_before_native_load_and_releases_reader(tmp_path, monkeypatch, bad_source):
    """CPU gate model only; actual DSO FD mapping is a separate admitted action."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    class Reader:
        entries = {("source", 0): {}}
        manifest = {"total_bytes": 4 if bad_source else 5}
        closed = False
        def read(self, path, offset=0):
            return b"bad!"
        def close(self):
            self.closed = True
    reader = Reader()
    monkeypatch.setattr(numeric, "DeclaredInputs", lambda manifest: reader)
    with pytest.raises(ValueError, match="retained source" if bad_source else "byte total"):
        numeric.native_preflight(tmp_path / "bank", tmp_path / "readset", tmp_path / "out")
    assert reader.closed


def test_native_preflight_rejects_visible_cuda_before_output(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="CPU-only"):
        numeric.native_preflight(tmp_path / "bank", tmp_path / "readset", tmp_path / "out")
    assert not (tmp_path / "out").exists()



def test_exact_comparator_rejects_signed_zero_and_metadata():
    numeric.compare_bits(torch.tensor([1.0]), torch.tensor([1.0]))
    with pytest.raises(ValueError, match='bits'):
        numeric.compare_bits(torch.tensor([0.0]), torch.tensor([-0.0]))
    with pytest.raises(ValueError, match='metadata'):
        numeric.compare_bits(torch.tensor([1.0]), torch.tensor([1.0], dtype=torch.float64))


@pytest.mark.parametrize("failure", ["existing-directory", "file-parent"])
def test_sanitizer_output_initialization_failure_releases_reader(tmp_path, monkeypatch, failure):
    """Causal CPU lease model with real filesystem refusal, not GPU proof."""
    class Reader:
        closed = False
        def close(self):
            self.closed = True
    reader = Reader()
    monkeypatch.setattr(numeric, "DeclaredInputs", lambda manifest: reader)
    out = tmp_path / "out"
    if failure == "existing-directory":
        (out / "sanitizer").mkdir(parents=True)
    else:
        out.write_text("not a directory")
    with pytest.raises(OSError):
        numeric.sanitize(tmp_path / "bank", tmp_path / "manifest.json", out)
    assert reader.closed



def test_sanitizer_uses_only_pinned_bytes_and_propagates_failure(tmp_path, monkeypatch):
    bank = Path('/forbidden/synthetic-bank')
    tool_bytes = b'sealed sanitizer control'
    monkeypatch.setattr(numeric, 'SANITIZER_SHA', hashlib.sha256(tool_bytes).hexdigest())
    class Reader:
        entries = {(str(bank / 'sanitizer/compute-sanitizer'), 0): {},
                   (str(bank / 'sanitizer/libsanitizer-public.so'), 0): {}}
        closed = False
        def read(self, path, offset=0):
            assert (path, offset) in self.entries
            return tool_bytes
        def close(self):
            self.closed = True
    reader = Reader()
    monkeypatch.setattr(numeric, 'DeclaredInputs', lambda manifest: reader)
    calls = []
    def run(command, check):
        calls.append(command)
        assert check
        raise subprocess.CalledProcessError(99, command)
    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(subprocess.CalledProcessError):
        numeric.sanitize(bank, tmp_path / 'manifest.json', tmp_path / 'out')
    assert reader.closed
    assert calls[0][1:7] == ['--tool', 'memcheck', '--error-exitcode', '99', '--target-processes', 'all']
    assert 'consume' in calls[0]
    assert calls[0][0] == str(tmp_path / 'out/sanitizer/compute-sanitizer')


def test_synthetic_matrix_covers_every_routed_run_pair():
    assert numeric.MS == [1, 7, 71]
    assert {q // 256 for q in numeric.Q256_CASES if q % 256 == 0} == set(range(1, 9))
    assert {q // 256 for q in numeric.Q256_CASES if q % 256} == set(range(1, 8))
    assert numeric.SCOPE == "syntheticgeometry/nonshipping"


@pytest.mark.parametrize("complete_phase", [False, True])
def test_declared_readset_and_whole_bank_phase_contract(tmp_path, complete_phase):
    import json
    manifest = {"schema": "tessera.declared_inputs.v1",
                "produced_by": {"tool": "test"}, "mount_prefix": str(tmp_path),
                "annotations": {"phases": [{"name": "whole-synthetic-bank", "bytes": 32, "cumulative_bytes": 32 if complete_phase else 31}]},
                "entries": [{"path": str(tmp_path / "synthetic.pt"), "offset": 0, "bytes": 32, "sha256": "0" * 64}],
                "entry_count": 1, "total_bytes": 32}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    if complete_phase:
        checked, phases = numeric.validate_readset(path)
        assert checked == manifest
        assert phases == [{"name": "whole-synthetic-bank", "start_bytes": 0, "end_bytes": 32}]
    else:
        with pytest.raises(ValueError, match="staging phase"):
            numeric.validate_readset(path)


@pytest.mark.parametrize("history", ["none", "zero", "fallback", "declared-wins"])
def test_fixture_transfer_preserves_native_history_precedence_and_prefix(history):
    import dataclasses
    from window_gemm_grouped_support import Expert, _states
    from tessera.window_gemm import _resolve_initial_state
    initial = None if history == "none" else torch.zeros(32, dtype=torch.int32)
    if history in ("fallback", "declared-wins"):
        initial = torch.arange(32, dtype=torch.int32) + 101
    expert = Expert(64, 32, (1,) * 32, 874, family="value", init=initial, device="cpu")
    unit = expert.unit
    if history == "declared-wins":
        unit = dataclasses.replace(unit, initial_state=initial)
        unit.rep.initial_state = torch.full((32,), 999, dtype=torch.int32)
    rep_history = getattr(unit.rep, "initial_state", None)
    declared_history = unit.initial_state
    # The old recursive replacement drops the dynamic rep history.
    old_transfer = dataclasses.replace(unit, rep=dataclasses.replace(unit.rep))
    old_states = _states(expert.body, expert.rates, 14, _resolve_initial_state(old_transfer, None))
    transferred = numeric.move(unit, "cpu")
    resolved = _resolve_initial_state(transferred, None)
    decoded = _states(expert.body, expert.rates, 14, resolved)
    assert torch.equal(decoded, expert.states)
    assert torch.equal(old_states[13:], expert.states[13:])
    if history == "fallback":
        assert not torch.equal(old_states[:13], expert.states[:13])
    else:
        assert torch.equal(old_states, expert.states)
    assert unit.initial_state is declared_history
    assert getattr(unit.rep, "initial_state", None) is rep_history
    if initial is None:
        assert resolved is None
    else:
        assert torch.equal(resolved, initial)
    for items, _ in transferred.items_by_mt.values():
        assert items.device == transferred.rep.words.device


def test_actual_retained_fixture_histories_through_declared_reader():
    import io, json, os
    from window_gemm_grouped_support import _states
    from tessera.window_gemm import _resolve_initial_state
    manifest = os.environ.get("T16_SYNTHETIC_READSET")
    if manifest is None:
        pytest.skip("explicit admitted synthetic bank proof only")
    reader = numeric.DeclaredInputs(manifest)
    units, histories = 0, 0
    try:
        packet_path = next(path for path, offset in reader.entries if Path(path).name == "packet.json")
        packet = json.loads(reader.read(packet_path))
        assert packet["scope"] == numeric.SCOPE
        assert [case["q256"] for case in packet["cases"]] == numeric.Q256_CASES
        for case in packet["cases"]:
            payload = torch.load(io.BytesIO(reader.read(case["path"])), map_location="cpu", weights_only=False)
            for stack in payload["stacks"]:
                for expert in stack:
                    original = _resolve_initial_state(expert.unit, None)
                    transferred = numeric.move(expert.unit, "cpu")
                    resolved = _resolve_initial_state(transferred, None)
                    if original is None:
                        assert resolved is None
                    else:
                        assert torch.equal(resolved, original)
                        histories += 1
                    assert torch.equal(_states(expert.body, expert.rates, 14, resolved), expert.states)
                    assert _resolve_initial_state(expert.unit, None) is original
                    units += 1
        assert (units, histories) == (270, 108)
        print(f"RETAINED_SYNTHETIC_CPU_STATE_PROOF units={units} histories={histories} readset={reader.manifest_sha256}")
    finally:
        reader.close()


# CPU build-owner controls for the default-off folded BF16 arm (#874).

@pytest.mark.parametrize("distance", ["0", "4"])
@pytest.mark.parametrize("fp4_distance", ["0", "4"])
def test_value_prefetch_build_identity(monkeypatch, distance, fp4_distance):
    rf._ext.cache_clear()
    monkeypatch.setenv("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", distance)
    monkeypatch.setenv("TESSERA_ROUTED_FUSED_FP4_A_PREFETCH", fp4_distance)
    calls = []
    def load(**kw):
        calls.append(kw)
        return SimpleNamespace()
    monkeypatch.setattr("torch.utils.cpp_extension.load", load)
    def build(module, source_module, compile_fn):
        assert source_module == rf.MODULE_NAME_VALUE
        assert module == (rf.MODULE_NAME_VALUE if distance == "0" else "tessera_routed_fused_value_prefetch4")
        compile_fn("source.cu", "build", "sm_121", False)
        # Stop before runtime ABI checks; this test checks the actual loader arguments.
        raise RuntimeError("captured build")
    monkeypatch.setattr(rf, "build_library", build)
    with pytest.raises(RuntimeError, match="captured build"):
        rf._ext("value")
    assert calls[0]["name"] == (rf.MODULE_NAME_VALUE if distance == "0" else "tessera_routed_fused_value_prefetch4")
    assert ("-DTESSERA_ROUTED_FUSED_VALUE_A_PREFETCH=4" in calls[0]["extra_cuda_cflags"]) == (distance == "4")
    rf._ext.cache_clear()


@pytest.mark.parametrize("distance", ["1", "2", "-1", "bad"])
def test_value_prefetch_rejects_unqualified_distance(monkeypatch, distance):
    rf._ext.cache_clear()
    monkeypatch.setenv("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", distance)
    with pytest.raises(GrammarError, match="must be 0 or 4"):
        rf._ext("value")


# CPU orchestration model only; real PyBind and CUDA proof are separate.

@pytest.mark.parametrize('fail', [False, True], ids=['two-whole-arm-epochs', 'failure-fences-before-release'])
def test_matrix_epoch_loads_each_arm_once_and_releases_after_fences(tmp_path, monkeypatch, fail):
    bank, out = tmp_path / 'bank', tmp_path / 'out'
    qs = list(numeric.Q256_CASES)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda value: value)
    monkeypatch.setattr(helpers, '_bundles', lambda *args: None)
    events, owners, loads = [], [], []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('fence'))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w'):
        pass
    files = {str(bank / 'runner.zip'): archive.getvalue()}
    cases = [{'q256': q, 'path': str(bank / f'q{q}.pt'), 'ms': numeric.MS} for q in qs]
    files[str(bank / 'packet.json')] = json.dumps({'scope': numeric.SCOPE, 'source_sha256': numeric.SOURCE_SHA,
                                                 'arms': numeric.ARMS, 'cases': cases}).encode()
    for q in qs:
        samples = [{'m': m, 'x': torch.tensor([[float(q), float(m)]]),
                    'ids': torch.zeros(1, 1, dtype=torch.int32), 'weights': torch.ones(1, 1)} for m in numeric.MS]
        stream = io.BytesIO()
        torch.save({'scope': numeric.SCOPE, 'q256': q, 'stacks': [[], [], []], 'samples': samples}, stream)
        files[str(bank / f'q{q}.pt')] = stream.getvalue()
    class Reader:
        manifest_sha256 = 'model-only'
        def __init__(self, path):
            pass
        def read(self, path):
            return files[str(path)]
        def close(self):
            for owner in owners:
                with pytest.raises(OSError):
                    os.fstat(owner.fd)
            events.append('release')
    monkeypatch.setattr(numeric, 'DeclaredInputs', Reader)
    class Owner:
        def __init__(self, reader, path, rf, directory, **kwargs):
            directory.mkdir(parents=True)
            self.fd = os.open(__file__, os.O_RDONLY)
            self.module = None
            self.record = {"expected_sha256": kwargs["expected_sha256"], "proof_scope": "CPU orchestration model, not native ELF proof"}
            owners.append(self)
        def attest_mapped(self, module):
            assert module is self.module
            os.fstat(self.fd)
        def finish(self, fence, *, keep_load_fd):
            assert keep_load_fd
            os.fstat(self.fd)
            fence()
            events.append('finish')
    monkeypatch.setattr(numeric, 'NativeCallback', Owner)
    @functools.lru_cache(None)
    def ext(library):
        loads.append(library)
        module = SimpleNamespace(VALUE_A_PREFETCH=int(os.environ['TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH']))
        owners[-1].module = module
        return module
    monkeypatch.setattr(numeric.rf, '_ext', ext)
    def stage(stacks, bundles, x, ids, weights, family, what, **kwargs):
        # Exercise the owner's ordinary cache at every model cell.
        assert numeric.rf._ext('value') is owners[-1].module
        if fail and x[0, 0].item() == 384 and x[0, 1].item() == 7:
            raise RuntimeError('model stage failure')
        return (x.clone(), x.clone(), x.clone(), x.clone())
    monkeypatch.setattr(helpers, '_staged_check', stage)
    if fail:
        with pytest.raises(RuntimeError, match='model stage failure'):
            numeric.consume(bank, tmp_path / 'manifest.json', out)
        assert len(loads) == len(owners) == 1
        assert not (out / 'numeric.json').exists()
    else:
        numeric.consume(bank, tmp_path / 'manifest.json', out)
        result = json.loads((out / 'numeric.json').read_text())
        assert len(loads) == len(owners) == 2
        assert len(result["results"]) == 54
        assert {(r["q256"], r["m"]) for r in result["results"]} == {(q, m) for q in qs for m in numeric.MS}
        assert all(r["stages"] == ["mode1", "activation", "mode2", "mode0"] and r["bitwise"] for r in result["results"])
        assert len(result["owners"]) == 2
        assert all(len(owner["completed_cases"]) == 54 for owner in result["owners"])
    assert events[-2:] == ['fence', 'release']
    assert events.count('finish') == len(owners)
