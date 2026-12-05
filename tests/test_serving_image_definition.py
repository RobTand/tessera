"""The serving image keeps the patch files and their licenses."""
import ast
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_imported_patch_licenses_reach_the_image():
    license_root = ROOT / "images/serving/patches"
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in (license_root / "LICENSE").read_text()
    assert "GNU Affero General Public License v3.0" in (license_root / "LICENSE.MIT").read_text()
    dockerfile = (ROOT / "images/serving/Dockerfile").read_text()
    assert "COPY images/serving/patches/LICENSE images/serving/patches/LICENSE.MIT /opt/tessera-image/licenses/" in dockerfile


def _patch_case(tmp_path):
    source = (ROOT / "images/serving/patches/glm53_sm121.py").read_text()
    tree = ast.parse(source)
    calls = [node for node in tree.body if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == "replace_once"]
    edits = [(ast.literal_eval(node.value.args[0]), ast.literal_eval(node.value.args[1])) for node in calls]
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id.startswith("old_")}
    pairs = next(ast.literal_eval(node.iter) for node in tree.body if isinstance(node, ast.For)
                 and isinstance(node.target, ast.Tuple))
    files = {
        "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py": "\n".join(old for old, new in edits),
        "models/glm5next/nvidia/model.py": constants["old_width"],
        "models/glm5next/nvidia/mtp.py": constants["old_width"],
        "v1/attention/backends/mla/flashinfer_mla_sparse.py": constants["old_block_sizes"],
        "platforms/cuda.py": constants["old_align"] + constants["old_pdl"],
        "model_executor/layers/sparse_attn_indexer_kpool.py": "\n".join(old for old, new in pairs),
        "model_executor/warmup/kernel_warmup.py": constants["old_sparse_warmup"] + constants["old_autotune"],
    }
    for name, text in files.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    source = source.replace("/usr/local/lib/python3.12/dist-packages/vllm", str(tmp_path))
    return source, edits


def test_extracted_patch_applies_every_edit(tmp_path):
    source, edits = _patch_case(tmp_path)
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    target = tmp_path / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py"
    assert all(new in target.read_text() for old, new in edits)
    assert "return major in (9, 10)" in (tmp_path / "platforms/cuda.py").read_text()
    assert "pool_ids[:, : select_k - 1]" in (tmp_path / "model_executor/layers/sparse_attn_indexer_kpool.py").read_text()


def test_extracted_patch_refuses_a_missing_target(tmp_path):
    source, edits = _patch_case(tmp_path)
    target = tmp_path / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py"
    original = target.read_text().replace(edits[0][0], "", 1)
    target.write_text(original)
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert result.returncode != 0 and "expected exactly one patch target" in result.stderr
    assert target.read_text() == original


def test_qwen4_layer_applies_the_mapper_patch_and_installs_its_regression():
    recipe = (ROOT / "images/serving/Containerfile.qwen4").read_text()
    patch = ROOT / "images/serving/patches/qwen4_gdn.py"
    regression = ROOT / "images/serving/patches/check_qwen4_gdn.py"
    assert patch.is_file() and regression.is_file()
    assert f"apply_patches.py --patch-files {patch.name}" in recipe
    assert f"install -m 644 {regression.relative_to(ROOT)} /opt/tessera/{regression.name}" in recipe
    assert "> /opt/tessera/vllm-gdn-attn.diff" in recipe
    assert "test -s /opt/tessera/vllm-gdn-attn.diff" in recipe


@pytest.mark.parametrize(("snippet", "edits"), [(None, 1)] + [
    (snippet, edits) for snippet in ("qkv", "z", "b", "a", "core_attn_out") for edits in (0, 2)
])
def test_qwen4_patch_checks_both_files_before_writing(tmp_path, monkeypatch, snippet, edits):
    import importlib.metadata
    import runpy

    mapper = tmp_path / "vllm/model_executor/models/qwen3_5.py"
    attention = tmp_path / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    mappings = {
        member: f'".in_proj_{member}": (".in_proj_{owner}", {shard}),\n'
        for member, owner, shard in (
            ("qkv", "qkvz", (0, 1, 2)), ("z", "qkvz", 3), ("b", "ba", 0), ("a", "ba", 1)
        )
    }
    standard = (
        "        # Uninitialized like the other attention backends: _forward_core\n"
        "        # writes every row up to num_actual_tokens. Padding rows behind it\n"
        "        # are only read by row-wise ops and never reach sampled outputs.\n"
        "        core_attn_out = torch.empty(\n"
        "            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),\n"
        "            dtype=hidden_states.dtype,\n"
        "            device=hidden_states.device,\n"
        "        )\n"
    )
    fused = "            # Uninitialized like the non-fused path below.\n            core_attn_out = torch.empty(\n"
    mapper_source = "".join(text * (edits if name == snippet else 1) for name, text in mappings.items())
    attention_source = fused + standard * (edits if snippet == "core_attn_out" else 1)
    for path, source in ((mapper, mapper_source), (attention, attention_source)):
        path.parent.mkdir(parents=True)
        path.write_text(source)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: SimpleNamespace(locate_file=tmp_path.joinpath))
    patch = ROOT / "images/serving/patches/qwen4_gdn.py"
    if edits == 1:
        runpy.run_path(str(patch))
        assert attention.read_text() == fused + standard.replace("torch.empty", "torch.zeros")
        assert mapper.read_text() == mapper_source.replace('":', '.":').replace('",', '.",')
    else:
        with pytest.raises(ValueError, match="Expected one"):
            runpy.run_path(str(patch))
        assert mapper.read_text() == mapper_source
        assert attention.read_text() == attention_source
