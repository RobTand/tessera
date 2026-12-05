"""Model the inspected ShortConv profile and serving calls on CPU."""
import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch

from tessera.serving import short_conv_profile


@pytest.fixture
def short_conv(monkeypatch, tmp_path):
    class ShortConv:
        def forward_cuda(self, hidden_states, output):
            if hidden_states is not None:
                return hidden_states
            output[0] = 4

    name = "vllm.model_executor.layers.mamba.short_conv"
    path = tmp_path / "short_conv.py"
    path.write_bytes(b"inspected ShortConv fixture")
    module = SimpleNamespace(__file__=str(path), ShortConv=ShortConv)
    monkeypatch.setitem(sys.modules, name, module)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(short_conv_profile, "_DIGEST", pin)
    conv = ShortConv()
    context = {"conv": conv, "alias": conv, "other": object()}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(get_current_vllm_config_or_none=lambda: config))
    return conv


def assert_profile_output(short_conv, wrapped):
    states, output = torch.tensor([1., 2.]), torch.full((2,), float("nan"))
    assert short_conv.forward_cuda(states, output) is states
    if not wrapped:
        assert "forward_cuda" not in vars(short_conv) and output.isnan().all()
        return
    assert torch.equal(output, states), "ShortConv left the profile output unwritten"
    installed = short_conv.forward_cuda
    short_conv_profile.install_short_conv_profile_output()
    assert short_conv.forward_cuda is installed
    assert installed.__wrapped__.__self__ is short_conv
    assert installed(None, output) is None
    assert output.tolist() == [4., 2.]
