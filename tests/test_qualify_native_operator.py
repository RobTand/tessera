"""CPU regression for the qualification fixture; the owner build is a fake, never GPU evidence."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_qualification_fixture_records_its_unit_and_expects_the_declared_launch(monkeypatch):
    """experiments/qualify_native_operator.py builds a wire and panel that serve (#2968).

    The wire encode, cached-unit record and verify, decode, framing and launch
    table are real; only the owner build and runtime observation are CPU fakes.
    A wire named by its format fails make_unit_record, and a panel that expects
    the retired torch.mm/torch_window pair is refused at measurement.
    """
    from tessera.serving import bf16_route, lane
    from experiments import qualify_native_operator as qualify
    from experiments import bench_native_operator as module

    def build(scheme, unit, mode):
        def create_weights(layer, **kwargs):
            layer.register_buffer("wire_bytes", torch.empty(0, dtype=torch.uint8))

        def process_weights_after_loading(layer):
            del layer.wire_bytes
            layer.register_buffer("weight_bf16", torch.zeros(scheme["rows"], scheme["columns"],
                                                             dtype=torch.bfloat16))
            layer.tessera_activation_contract = "bf16_unquantized"
            layer.tessera_symbol, layer.tessera_decoder = bf16_route.DENSE_LAUNCH

        return SimpleNamespace(create_weights=create_weights,
                               process_weights_after_loading=process_weights_after_loading)

    monkeypatch.setattr(module, "_require_cuda_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(lane, "build_tessera_method", build)
    monkeypatch.setattr(module, "observe_runtime", lambda image: {"schema": module.RUNTIME_SCHEMA})
    collector = SimpleNamespace(library_sha256="0" * 64)
    blob, record, _, _, prepared, panel, tensors = qualify.fixture("fixture image", collector, device="cpu")
    assert record["identity"]["unit"] == panel["unit"] == "fixture.dense"
    declared = prepared["operator"]["declared_route"]
    assert (declared["symbol"], declared["decoder"]) == bf16_route.DENSE_LAUNCH
    for phase in module.PHASES:
        assert panel["phases"][phase]["expected_route"] == declared
    module.validate_panel(panel)
    module._check_phase_tensors(panel, tensors)
