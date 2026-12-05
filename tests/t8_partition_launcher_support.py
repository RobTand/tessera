"""Shared fixtures for t8 partition launcher tests."""
import hashlib
import json
import os
import subprocess
import struct
from pathlib import Path
from tessera import serving_parts as parts
CHECKOUT = Path(__file__).resolve().parents[1]
T8_LAUNCHER = CHECKOUT / "experiments/t8_census/export_routed_part.sh"
T16_LAUNCHER = CHECKOUT / "experiments/t16_census/export_census_stub.sh"
STUB = "T8R2"  # plan-T8R2.json ships in the checkout, so no repo writes
IMG = "localhost/prismaquant/spark-vllm-nccl230@sha256:" + "ab" * 32
STUB_SHA = "b770" * 16
STUB_HEAD = "5" * 40
PLAN_PATH = Path("experiments/t8_census/plan-T8R2.json")
#: The receipt the stub producer answers with; source_root comes from the
#: TESSERA_PRODUCER_SOURCE the launcher passes through, so receipt equality
#: across a re-run proves the reference travelled unchanged.
STUB_RECEIPT_CODE = '''import json, os
print(json.dumps({
    "schema": "tessera.producer_python.v1",
    "selection": "TESSERA_PRODUCER_PYTHON",
    "requested_interpreter": "stub-producer",
    "interpreter": "stub-producer",
    "executable_sha256": "%s",
    "sys_prefix": "stub",
    "python_version": "stub",
    "torch_version": "stub",
    "source": "TESSERA_PRODUCER_SOURCE",
    "source_root": os.environ.get("TESSERA_PRODUCER_SOURCE", "<unset>"),
    "git_head": "%s",
    "descends_from": "b770727c50eef822132518bdc4fd6efe84359c9e",
    "installed_package": "stub",
    "expected_package_sha256": "%s",
    "package_sha256": "%s",
    "shipped_files": 0,
    "runtime_contract_sha256": "%s",
}))''' % ("e" * 64, STUB_HEAD, STUB_SHA, STUB_SHA, "0" * 64)
AUTH_SENTINEL = "authenticate_producer_python"
_STUB_COMMON = (
    "import json, os, sys\n"
    "args = sys.argv[1:]\n"
    "if args[:2] == ['-m', 'tessera.export_serving']:\n"
    "    dump = os.environ.get('TESSERA_ENV_DUMP')\n"
    "    if dump:\n"
    "        open(dump, 'w').write(json.dumps(dict(os.environ)))\n"
    "    raise SystemExit(0)\n"
    "if args[:1] == ['-c']:\n"
    "    code = args[1]\n"
)
_STUB_RECEIPT_INDENTED = "".join(
    "        " + line + "\n" for line in STUB_RECEIPT_CODE.splitlines())
STUB_SCRIPT = (
    _STUB_COMMON
    + f"    if {AUTH_SENTINEL!r} in code:\n"
    + _STUB_RECEIPT_INDENTED
    + "        raise SystemExit(0)\n"
    + "    sys.argv = ['stub-producer'] + args[2:]\n"
    + "    exec(compile(code, '<launcher-verification>', 'exec'))\n"
    + "    raise SystemExit(0)\n"
    + "raise SystemExit(2)\n"
)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tensor_file(path, names):
    header = {n: {'dtype': 'BF16', 'shape': [1], 'data_offsets': [2*i, 2*i+2]}
              for i, n in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0\0' * len(names))


def bundle(tmp_path, producer, source_ref, *, input_scales=None):
    source = tmp_path / 'checkpoint'
    source.mkdir()
    names = ['model.layers.0.norm.weight', 'model.layers.1.norm.weight', 'lm_head.weight']
    tensor_file(source / 'model.safetensors', names)
    (source / 'config.json').write_text(json.dumps({'architectures': ['Example']}))
    authority = tmp_path / 'producer_authority.py'
    capture = tmp_path / 'capture.json'
    capture.write_text('{}\n')
    plan_path = tmp_path / PLAN_PATH
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(json.dumps({names[0]: 'PASSTHROUGH'}))
    stamp = _full_stamp(tmp_path, producer, source_ref, input_scales=input_scales, plan_path=plan_path)
    out = tmp_path / 'census' / 'stubs' / f'parts-{STUB}' / 'part-0'
    out.mkdir(parents=True)
    owned = [n for n in names if parts.partition_owner(n, 8) == 0]
    tensor_file(out / 'model.safetensors', owned)
    (out / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {n: 'model.safetensors' for n in owned}}))
    (out / 'tessera_part_config.json').write_text(json.dumps({'architectures': ['Example'], 'quantization_config': {
        'quant_method': 'tessera', 'format': 'mixed-precision', 'config_groups': {}, 'ignore': []}}))
    receipt = stamp['producer_receipt']
    opts = {'plan': json.loads(plan_path.read_text()), 'hessian_sha256': parts.sha256_file(capture),
            'producer_authority_sha256': parts.sha256_file(authority),
            'input_scales_sha256': stamp['content']['input_scales_sha256'], 'encode_batch': 1}
    opts['plan_sha256'] = stamp['content']['plan_sha256']
    manifest = {'schema': parts.SCHEMA, 'producer': receipt, 'encode_batch': 1, 'modules': {},
                'requires_lanes': [],
                'plan_sha256': opts['plan_sha256'],
                'totals': {'passthrough_bytes': 2 * len(owned)},
                'export_partition': {'schema': parts.SCHEMA, 'index': 0, 'count': 8, 'source_tensors': owned,
                    'identity': {'source': parts.source_part_identity(source), 'producer': receipt, 'options': opts},
                    'output_sha256': {'model.safetensors': parts.sha256_file(out / 'model.safetensors')}}}
    return source, out, stamp, manifest


def _receipt(producer_python, source):
    """The exact receipt the stub answers with for this source reference."""
    env = dict(os.environ, TESSERA_PRODUCER_SOURCE=str(source))
    done = subprocess.run([str(producer_python), "-c", STUB_RECEIPT_CODE],
                          env=env, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def _launch_env(tmp_path, **over):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("TESSERA_PRODUCER")
           and k not in ("INPUT_SCALES", "PART_BOUND_S", "ENCODE_BATCH",
                         "BEST_FORM", "PROFILE", "PRODUCER_AUTHORITY",
                         "PART_IMAGE", "CENSUS_ROOT", "TESSERA_ENV_DUMP")}
    env["PRODUCER_AUTHORITY"] = str(tmp_path / "producer_authority.py")
    (tmp_path / "producer_authority.py").write_text("authority-placeholder\n")
    env["PART_IMAGE"] = IMG
    env["CENSUS_ROOT"] = str(tmp_path / "census")
    env["HESSIAN_CAPTURE"] = str(tmp_path / "capture.json")
    env.update({k: str(v) for k, v in over.items()})
    return env


def _full_stamp(tmp_path, producer, source, *, input_scales=None, plan_path=CHECKOUT / PLAN_PATH):
    """Read the stamp inputs from this test directory."""
    authority = tmp_path / "producer_authority.py"
    # The authority file the launcher will be handed; same bytes _launch_env
    # writes, created here so the stamp's digest is over a real file.
    authority.write_text("authority-placeholder\n")
    stamp = {
        "stub": STUB, "partition": "0/8",
        "producer_python": str(producer),
        "producer_source": str(source),
        "image": IMG, "encode_batch": 1, "window_best_form": None,
        "input_scales": str(input_scales) if input_scales else None,
        "content": {
            "plan_sha256": sha_file(plan_path),
            "hessian_sha256": sha_file(tmp_path / "capture.json"),
            "authority_sha256": sha_file(authority),
            "input_scales_sha256": sha_file(input_scales) if input_scales else None,
        },
        "producer_receipt": _receipt(producer, source),
    }
    return stamp


def _write_marker(tmp_path, stamp, manifest_bytes=None):
    parts = Path(tmp_path, "census", "stubs", f"parts-{STUB}")
    parts.mkdir(parents=True, exist_ok=True)
    part_out = parts / "part-0"
    part_out.mkdir(exist_ok=True)
    manifest = part_out / "tessera_serving_manifest.json"
    manifest.write_bytes(manifest_bytes if manifest_bytes is not None else b"{}\n")
    stamp = dict(stamp)
    stamp.setdefault("output", {"manifest_sha256": sha_file(manifest)})
    mark = parts / "part-0.done.json"
    mark.write_text(json.dumps(stamp, indent=1) + "\n")
    return mark, manifest


def _run_t8(tmp_path, env, *, cwd=CHECKOUT):
    return subprocess.run(
        ["bash", str(T8_LAUNCHER), STUB, "0", "8"],
        env=env, cwd=cwd, capture_output=True, text=True, timeout=900)


def part_env(tmp_path, producer, source_ref, source, **over):
    return _launch_env(tmp_path, TESSERA_PRODUCER_PYTHON=producer,
                       TESSERA_PRODUCER_SOURCE=source_ref, SOURCE_CHECKPOINT=source,
                       PYTHONPATH=CHECKOUT / 'src', **over)


def verified_marker(tmp_path, stamp, manifest, env):
    mark, _ = _write_marker(tmp_path, stamp, json.dumps(manifest).encode())
    proc = _run_t8(tmp_path, env, cwd=tmp_path)
    text = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"expected verified marker, got rc={proc.returncode}\n{text}"
    assert 'already done and verified' in proc.stdout, text
    return mark
