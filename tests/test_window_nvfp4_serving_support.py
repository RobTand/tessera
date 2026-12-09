"""The vLLM protocol stubs keep an installed vLLM's own names (tessera#2709)."""
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")  # the probe imports the torch-lane helper

# The import that failed on GB10: vllm/model_executor/parameter.py:16 takes
# copy_weight_ from vllm.model_executor.utils.
INSTALLED_VLLM = {
    "vllm/__init__.py": "",
    "vllm/model_executor/__init__.py": "",
    "vllm/model_executor/utils.py": (
        "def copy_weight_(dst, src):\n    dst.copy_(src)\n\n\n"
        "def set_weight_attrs(weight, attrs):\n    raise AssertionError('the protocol stub replaces this name')\n"),
    "vllm/model_executor/parameter.py": "from vllm.model_executor.utils import copy_weight_\n",
}

PROBE = textwrap.dedent("""
    import types

    import pytest

    from window_nvfp4_serving_support import install_moe_protocol

    with pytest.MonkeyPatch.context() as patch:
        install_moe_protocol(patch)
        from vllm.model_executor import parameter, utils

        assert parameter.copy_weight_ is utils.copy_weight_
        weight = types.SimpleNamespace()
        utils.set_weight_attrs(weight, {"output_dim": 0})
        assert weight.output_dim == 0
    print("installed vLLM kept")
""")


def test_moe_protocol_keeps_an_installed_vllm_module(tmp_path):
    for relative, text in INSTALLED_VLLM.items():
        path = tmp_path / "site" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path / "site"), *sys.path])}
    result = subprocess.run([sys.executable, "-c", PROBE], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "installed vLLM kept"
