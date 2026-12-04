"""The vLLM row mask identifies the padding IDs in a local expert batch."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tessera.expert_classes import storage_expert_ids
from tessera.serving import padding_mask


def test_local_routed_inputs_preserve_live_rows_and_zero_padding(monkeypatch):
    envs = SimpleNamespace(VLLM_MOE_SKIP_PADDING=True)
    vllm = ModuleType("vllm")
    vllm.envs = envs
    mask = torch.tensor([False, True, False])
    context = SimpleNamespace(is_padding=mask)
    forward = SimpleNamespace(get_forward_context=lambda: context, is_forward_context_available=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward)
    moe = SimpleNamespace(dp_size=1, pcp_size=1, is_sequence_parallel=False)
    x = torch.tensor([[1.], [float("nan")], [3.]])
    ids = torch.tensor([[1], [-1], [0]])
    weights = torch.tensor([[0.5], [0.75], [1.]])
    inputs = (x, ids, weights)
    values, selected, scales = padding_mask.local_routed_inputs(moe, *inputs)
    assert values.tolist() == [[1.], [0.], [3.]]
    assert storage_expert_ids(torch.tensor([1, 0]), selected).tolist() == [[0], [1], [1]]
    assert scales.tolist() == [[0.5], [0.], [1.]]

    mask[1] = False
    _, selected, _ = padding_mask.local_routed_inputs(moe, *inputs)
    with pytest.raises((IndexError, RuntimeError)):
        storage_expert_ids(torch.tensor([1, 0]), selected)

    for enabled, dp_size in ((False, 1), (True, 2)):
        envs.VLLM_MOE_SKIP_PADDING = enabled
        moe.dp_size = dp_size
        assert all(got is original for got, original in zip(padding_mask.local_routed_inputs(moe, *inputs), inputs))


@pytest.mark.parametrize("x,ids,weights", [
    ((3,), (3, 2), (3, 2)), ((3, 4), (3,), (3,)),
    ((3, 4), (1, 2), (1, 2)), ((3, 4), (3, 2), (1, 2)),
])
def test_require_routing_shape_rejects_malformed_inputs(x, ids, weights):
    with pytest.raises(ValueError, match="tokens|routing_weights"):
        padding_mask.require_routing_shape(SimpleNamespace(experts_per_token=2), torch.empty(x), torch.empty(ids), torch.empty(weights))
