"""Shared fixtures for native operator receipt tests."""
from __future__ import annotations
import copy
import hashlib
import importlib
import json
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")


def _module():
    return importlib.import_module("experiments.bench_native_operator")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _json_sha(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _tensor_identity(tensor):
    tensor = tensor.detach().cpu().contiguous()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "logical_bytes": tensor.numel() * tensor.element_size(),
            "content_sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def _panel_fixture():
    unit = "model.layers.0.mlp.down_proj"
    fmt = "TESSERA_BF16_K1_R1792"
    execution = {"owner_kind": "single_dense", "mode": "resident",
                 "execution_mode": "eager", "tensor_parallel": 1, "bias": False}
    runtime = {"schema": "tessera.native_dense_runtime.v1", "fixture": "CPU mocks; not GPU evidence",
               "execution": execution, "source_sha256": _sha("fake runtime source"),
               "arithmetic": _module().observe_arithmetic()}
    weight = torch.arange(128 * 256, dtype=torch.float32).reshape(128, 256).remainder(7).to(torch.bfloat16)
    activation = {"schema": "prismaquant.joint_aura.activation.v1", "quantizes_input": False,
                  "act_bits": 16, "act_dtype_name": None, "act_group_size": None,
                  "quantizer": None, "static_contract": None, "activation_max_abs": None,
                  "input_global_scale": None, "clip_enabled": False, "served_scales_enabled": False}
    operator = {"schema": "prismaquant.joint_aura.operator.v1", "qname": unit, "format": fmt,
                "probe_identity_sha256": _sha("probe"), "source_weight": _tensor_identity(weight),
                "rendered_weight": _tensor_identity(weight), "activation": activation,
                "arithmetic": {"dtype": "torch.bfloat16"}}
    blob_sha = _sha("retained original wire bytes")
    record = {"file": "unit.tessera", "blob_sha256": blob_sha, "blob_bytes": 4096,
              "identity": {"schema": "tessera.encoding_inputs.v1", "unit": unit,
                           "source": {"shape": [128, 256], "dtype": "torch.bfloat16",
                                      "algorithm": "sha256.dtype_shape_contiguous.v1", "sha256": _sha("source")},
                           "calibration": None,
                           "recipe": {"grid": "BF16", "body": "WINDOW", "plane": "CHANNEL", "q256": 1792},
                           "encoder_source_sha256": _sha("encoder"), "encoder_fixture_id": "ab" * 16}}
    scheme = {"family": "TESSERA_BF16", "grid": "BF16", "body": "WINDOW", "plane": "CHANNEL",
              "q256": 1792, "rows": 128, "columns": 256, "wire_bytes": 4096,
              "roles": [["weight", 128]], "role_q256": [1792]}
    # The launch the BF16 dense route makes: the packed native window GEMM on
    # raw values with the FP32 row-scale epilogue. It was ``torch.mm``/``torch_window``
    # until ``scheme.ROUTE_LAUNCHES`` stopped carrying the retired window-GEMV
    # lane's rows (tessera#538); the bench resolves this pair from that table, so
    # the expectation moves with it. The BF16 pair has no served census for this source.
    route = {"kind": "dense", "policy": "TESSERA_BF16:resident",
             "symbol": "tessera::window_gemm_dense",
             "decoder": "native_window_gemm_bf16", "contract": "bf16_unquantized"}
    native = {"weight": _tensor_identity(weight)}
    observed_operator = {"wire_sha256": blob_sha, "wire_record_sha256": _json_sha(record),
                         "source_weight": _tensor_identity(weight),
                         "rendered_weight": _tensor_identity(weight), "activation_contract": route["contract"],
                         "input_global_scale": None, "clip_enabled": False, "scheme": scheme,
                         "scheme_sha256": _json_sha(scheme), "native_tensors": native}
    phases, tensors = {}, {}
    for name, m in (("prefill", 4), ("decode", 1)):
        x = torch.arange(m * 256, dtype=torch.float32).reshape(m, 256).remainder(3).to(torch.bfloat16)
        output = torch.mm(x.float(), weight.float().T).to(torch.bfloat16)
        phases[name] = {"m": m, "input": _tensor_identity(x), "reference_qdq": _tensor_identity(x),
                        "reference_output": _tensor_identity(output), "expected_route": copy.deepcopy(route)}
        tensors[name] = {"input": x, "reference_qdq": x.clone(), "reference_output": output}
    panel = {"schema": "tessera.native_dense_panel.v1", "unit": unit, "format": fmt,
             "shape": [128, 256], "source_sha256": _sha("model"), "calibration_sha256": _sha("calibration"),
             "cost_sha256": _sha("cost"), "probe_identity_sha256": _sha("probe"),
             "joint_operator_identity_sha256": _json_sha(operator), "joint_operator_identity": operator,
             "wire": {"blob_sha256": blob_sha, "blob_bytes": 4096, "record": record},
             "execution": execution, "runtime": runtime, "native_tensors_sha256": _json_sha(native),
             "scheme_sha256": _json_sha(scheme), "numerics": {"atol": 0.0, "rtol": 0.0},
             "numerics_derivation": {"schema": "prismaquant.native_gemm_tolerance.v1",
                                     "bound": "(4*u_bf16 + 2*K*u_fp32) * max_j sum_i |qx_i||w_ij|",
                                     "u_bf16": 2.0 ** -9, "u_fp32": 2.0 ** -24, "k": 256,
                                     "coefficient": 0.0, "operand_magnitude": 0.0},
             # BF16 does not quantise its input, so the producer's stamp is None.
             "activation_quantizer_attestation": None,
             "phases": phases}
    return panel, observed_operator, weight, tensors


def _fake_lifecycle(monkeypatch, *, bad_output=False, bad_route=False):
    """Explicit CPU substitution only: does not prepare/load any native wire."""
    from tessera.serving.telemetry import emit_route

    module = _module()
    panel, observed, weight, tensors = _panel_fixture()
    layer = torch.nn.Module()
    layer.register_buffer("weight", weight)
    layer.tessera_family = "TESSERA_BF16"
    layer.tp_size, layer.tp_rank = 1, 0
    layer.tessera_mode = "resident"
    layer.tessera_scheme = copy.deepcopy(observed["scheme"])
    trace = []

    def apply(actual_layer, x, bias=None):
        assert actual_layer is layer
        assert bias is None
        trace.append(("apply", x.shape[0]))
        route = copy.deepcopy(panel["phases"]["prefill"]["expected_route"])
        emit_route(layer, **route, shape=f"M{x.shape[0]}:N128:K256",
                   state="fallback" if bad_route else "served",
                   reason="fake fallback" if bad_route else None)
        output = torch.mm(x.float(), layer.weight.float().T).to(torch.bfloat16)
        if bad_output and x.shape[0] == 1:
            output = output.clone()
            output[0, 0] += 32
        return output

    def timed_apply(apply, *, warmup_iterations, iterations):
        trace.append(("time", None))
        apply()  # Exercise the phase's route; the observations below are fake.
        # No actual timing exists in this CPU fixture. The dedicated event test
        # above verifies time_apply's scope independently.
        return {"method": "cuda_events", "sample_unit": "single_apply",
                "warmup_iterations": warmup_iterations, "samples_ms": [0.3, 0.1, 0.2]}

    monkeypatch.setattr(module, "_require_cuda_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_require_eager_context", lambda: None)
    monkeypatch.setattr(module, "_check_native_library_scope", lambda runtime: None)
    # Real storage admission rejects CPU. This explicit fake observes unique
    # CPU backing bytes solely to exercise the incomplete-resource schema.
    monkeypatch.setattr(module, "_resident_bytes", lambda layer: sum({
        value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
        for value in layer.buffers()}.values()))
    monkeypatch.setattr(module, "time_apply", timed_apply)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args, **kwargs: 1024)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 1536)
    prepared = {"method": SimpleNamespace(apply=apply), "layer": layer,
                "operator": observed, "runtime": copy.deepcopy(panel["runtime"])}
    return module, panel, prepared, tensors, trace


def _fake_preparation(monkeypatch):
    """Mock wire/kernel boundaries while exercising the real lifecycle driver."""
    from tessera import cached_unit, fused, unit_artifact
    from tessera.serving import lane

    module = _module()
    panel, _, source, _ = _panel_fixture()
    rendered = source.clone()
    blob, container = b"actual retained fixture wire", b"framed fixture wire"
    record = copy.deepcopy(panel["wire"]["record"])
    record["blob_sha256"] = hashlib.sha256(blob).hexdigest()
    record["blob_bytes"] = len(blob)
    record["identity"]["source"] = cached_unit.tensor_identity(source)
    trace = []

    def verify(actual_blob, actual_record, expected_identity):
        assert actual_blob is blob
        assert actual_record == record
        assert expected_identity == record["identity"]
        trace.append("verify retained wire")
        return SimpleNamespace(manifest=SimpleNamespace(body=SimpleNamespace(name="WINDOW"),
                              scale_plane=SimpleNamespace(kind=SimpleNamespace(name="CHANNEL"))))

    def read(actual_blob, *, device):
        assert actual_blob is blob
        assert device == "cpu"
        trace.append("bytes-only decode")
        return rendered.clone()

    def pack(members):
        assert members == [("weight", 128, blob)]
        trace.append("single-role frame")
        return container

    def build(scheme, unit, mode):
        assert scheme["roles"] == [("weight", 128)]
        assert scheme["rows"] == 128 and scheme["columns"] == 256
        assert scheme["family"] == "TESSERA_BF16"
        assert unit == panel["unit"] and mode == "resident"
        trace.append("build owner")

        def create_weights(layer, **kwargs):
            assert kwargs == {"input_size_per_partition": 256, "output_partition_sizes": [128],
                              "input_size": 256, "output_size": 128, "params_dtype": torch.bfloat16}
            assert layer.tp_rank == 0 and layer.tp_size == 1
            layer.register_buffer("wire_bytes", torch.zeros(len(container), dtype=torch.uint8))
            trace.append("create weights")

        def process_weights_after_loading(layer):
            assert bytes(layer.wire_bytes.tolist()) == container
            assert not torch.is_grad_enabled()
            assert not torch.is_inference_mode_enabled()
            del layer.wire_bytes
            layer.register_buffer("weight_bf16", rendered.clone())
            layer.tessera_family = "TESSERA_BF16"
            layer.tessera_activation_contract = "bf16_unquantized"
            # A loaded owner declares the launch it prepared, as the real
            # route's process_weights_after_loading stamps the prepared
            # module's own pair.  Since contract v43 (tessera#692) the BF16
            # dense route admits two launches, so a fixture that declared
            # nothing would leave the bench unable to name one.
            layer.tessera_symbol = "tessera::window_gemm_dense"
            layer.tessera_decoder = "native_window_gemm_bf16"
            trace.append("process loaded original wire")

        return SimpleNamespace(create_weights=create_weights,
                               process_weights_after_loading=process_weights_after_loading)

    def observe(image):
        assert image == "fixture image declared by launcher"
        trace.append("observe runtime after native load")
        return panel["runtime"]

    monkeypatch.setattr(module, "_require_cuda_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(cached_unit, "verify_cached_unit", verify)
    monkeypatch.setattr(unit_artifact, "read_unit_artifact", read)
    monkeypatch.setattr(fused, "pack_fused", pack)
    monkeypatch.setattr(lane, "build_tessera_method", build)
    monkeypatch.setattr(module, "observe_runtime", observe)
    kwargs = {"unit": panel["unit"], "format_name": panel["format"],
              "runtime_image": "fixture image declared by launcher"}
    return module, blob, record, source, rendered, kwargs, trace
