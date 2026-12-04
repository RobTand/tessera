"""The serving image keeps the patch files and their licenses."""
import ast
from pathlib import Path
import subprocess
import sys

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
