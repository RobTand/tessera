"""Original-wire whole-expert research receipts, never summed leaf timings.

The supported owners are versioned: an LFM 32-expert E4M3 K1 R1024 stack
(unchanged), and GLM-5.3-Flash's 288-expert top-8 stack under its own captured
routing -- `noaux_tc` selection with a live FP32 correction bias,
`norm_topk_prob`, routed scale 2.5 and the SwiGLU clamp the served kernels read.
Actual captured routing tensors enter the existing resident/eager method
unchanged; selecting experts is outside this operator's measured scope. The
GLM geometry declares its tensor-parallel cut, and the receipt prices the
rank-local widths that cut produces; a TP1 owner and a TP2 rank-local owner are
different geometries with different member shapes, never one averaged price.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import dataclasses
from enum import Enum
import hashlib
import json
import math
import re
from pathlib import Path

from experiments import bench_native_operator as dense

PANEL_SCHEMA = "tessera.native_moe_panel.v1"
RECEIPT_SCHEMA = "tessera.native_moe_operator_receipt.v1"
RAW_PANEL_SCHEMA = "tessera.native_moe_execution_panel.v1"
RAW_RECEIPT_SCHEMA = "tessera.native_moe_execution_receipt.v1"
REQUEST_SCHEMA = "tessera.native_moe_request.v1"
RUNTIME_SCHEMA = "tessera.native_moe_runtime.v1"
WORKSPACE_SCHEMA = "tessera.native_moe_workspace.v1"
OWNER_WIRE_SCHEMA = "tessera.native_moe_owner_wire.v1"
FORMAT = "TESSERA_E4M3_K1_R1024"
MODE_RESIDENT = "resident"
#: The one place vLLM's own runner reduces a routed owner's output, and the op
#: it uses.  A whole-owner receipt prices one apply including this; a local
#: matmul priced as the module is the leaf timing this refuses to be.
RUNTIME_COLLECTIVE_OP = "tensor_model_parallel_all_reduce"
#: The name the runtime's runner module imports and calls.  The probe wraps the
#: module attribute, because that is the object the reduction actually invokes.
RUNTIME_COLLECTIVE_MODULE = "vllm.model_executor.layers.fused_moe.runner.moe_runner"
RUNTIME_COLLECTIVE_ATTR = "tensor_model_parallel_all_reduce"
RUNTIME_COLLECTIVE_METHOD = "_maybe_reduce_final_output"
#: The site a receipt prints is DERIVED from the module the probe wraps and the
#: method the runner publishes, so the named callsite cannot drift from the
#: object whose calls are counted (it did: the site said `vllm.fused_moe.runner`,
#: an import path this runtime does not have).
RUNTIME_COLLECTIVE_SITE = f"{RUNTIME_COLLECTIVE_MODULE}:{RUNTIME_COLLECTIVE_METHOD}"
#: The context one operator receipt is produced in, and the reason no engine
#: term may be charged from it.  This process constructs the routed owner with
#: the factory under test and runs captured phases through it: there is no
#: engine scheduler and no KV cache here, so `fixed_KV` and the full-engine
#: fixed terms come from the stock-engine capture
#: (`experiments/capture_full_engine_resources.py`), never from this receipt.
OPERATOR_CONTEXT_SCOPE = "standalone_factory_context_not_full_engine"
ROLE_ORDER = ("w1", "w3", "w2")

#: Where each geometry keeps the width its own members actually carry.
def _parse_owner_format(name):
    """``TESSERA_<BASE>_K<arity>_R<q256>`` -> base grid and rung, or refuse.

    The returned family is the base grid the wire recipe reports
    (``E2M1``/``E4M3``/``BF16``), which is what ``identity["recipe"]["grid"]``
    carries -- not the family label from the format name alone.  The base is
    spelled as the checkpoint vocabulary spells it, so the multi-grid NVFP4
    wire's ``E2M1x2`` is one grid name here rather than a second parse.
    """
    match = re.fullmatch(r"TESSERA_([A-Za-z0-9]+)_K([0-9]+)_R([0-9]+)", name or "")
    if match is None:
        raise ValueError(f"owner format {name!r} is not a Tessera format name")
    return match.group(1), int(match.group(3))


def owner_wire(shape):
    """The one route this owner's members are, read from its own format name.

    A whole routed owner holds exactly one format, and that format names the
    grid and the rung its members are encoded at; the family, body, plane and
    activation contract follow from that grid through the plugin's own
    ``ROUTES`` table.  Nothing here is a second copy of that table: a grid no
    route decodes, or one more than one route holds, is refused by
    ``route_for_grid`` in its own words.
    """
    name = _owner_format(shape)
    grid, rung = _parse_owner_format(name)
    from tessera.serving.scheme import ROUTES, route_for_grid
    family = route_for_grid(grid)
    if family is None:
        raise ValueError(f"owner format {name!r} names grid {grid!r}, and this build has "
                         "no route that decodes it")
    route = ROUTES[family]
    return {"schema": OWNER_WIRE_SCHEMA, "format": name, "family": family, "grid": grid,
            "q256": rung, "body": route["body"], "plane": route["plane"],
            "activation_contract": route["activation_contract"], "mode": MODE_RESIDENT,
            "policy": f"{family}:{MODE_RESIDENT}"}





def owner_needs_selected(wire, world):
    """Does this operator harness require explicit research topology?

    Its FP8 multi-rank measurement request still declares the topology/eager
    research block. Both ordinary and research requests execute the same native
    WINDOW class path; this policy does not choose a decoder or fallback.
    """
    return wire["family"] == "TESSERA_FP8" and int(world) > 1


def census_symbol_base(symbol):
    """``scheme.moe_census_symbol_base`` -- the launch entry point without its
    runtime-selected backend suffix.  Comparison only; receipts keep the exact
    symbol.  Imported here because that module imports torch."""
    from tessera.serving.scheme import moe_census_symbol_base
    return moe_census_symbol_base(symbol)


def owner_launch_pairs(wire):
    """Current native entries at the selected library, without a served-cell promotion."""
    from tessera.serving.scheme import TESSERA_FP8, TESSERA_BF16, launch_pairs
    if wire["family"] in (TESSERA_FP8, TESSERA_BF16):
        from tessera.routed_fused import library_for
        from tessera.serving.scheme import routed_class_launch_pair
        lane = "value" if wire["family"] == TESSERA_BF16 else "e4m3"
        return {routed_class_launch_pair(library_for(lane), uniform=uniform) for uniform in (False, True)}
    return set(launch_pairs(wire["family"], structure="routed_moe", include_experimental=True))


def owner_research_selected(shape, wire, request_block):
    """The explicit selected-owner block this stack needs, or None.

    This harness requires the versioned ``research_selected_moe`` owner for
    an FP8 stack above one rank.  That is its own selection rule, not a
    single-rank limit in the ordinary expert builder, which reads the live
    degree and rank.  A family with its own expert builder keeps it.  For
    ``TESSERA_NVFP4`` the selected block refuses
    to name a target it does not serve, so attaching one to an A4 owner is a
    refusal rather than a wider admission.  ``TESSERA_BF16`` is refused here
    by name (tessera#613): the plugin's selected owner still serves it, but
    the served checkpoint carries no block, so a receipt priced through one
    would price an object that is not the served one.
    """
    from tessera.moe_execution import ResearchSelectedMoeConfig
    family, world = wire["family"], int(shape.get("tensor_parallel", 1))
    needs = owner_needs_selected(wire, world)
    if request_block is None:
        if needs:
            raise ValueError(
                f"{family} routed experts at TP{world} require the explicit "
                "research_selected_moe block: this harness serves this stack only through "
                "the explicit selected owner at this cut, and a production owner is not a "
                "fallback for it")
        return None
    if family == "TESSERA_BF16":
        raise ValueError(
            "a TESSERA_BF16 routed owner is priced on its production builder (the compact "
            "native lane, FP32 row-scale epilogue), which is the served owner; drop the "
            "research_selected_moe block from this request")
    selected = ResearchSelectedMoeConfig.from_checkpoint(request_block)
    if not ResearchSelectedMoeConfig.applies_to(wire):
        raise ValueError(f"research_selected_moe does not serve a {wire['family']}/{wire['grid']} "
                         "stack; this owner takes its own production builder")
    if selected.expected_tensor_parallel_size != world:
        raise ValueError(
            "research_selected_moe declares expected_tensor_parallel_size="
            f"{selected.expected_tensor_parallel_size}, and this owner declares TP{world}")
    return selected


def _owner_format(shape):
    """The one format this whole owner holds; a whole routed owner is single-format."""
    name = shape.get("format") if isinstance(shape, dict) else None
    return name if isinstance(name, str) and name else FORMAT


def _roster_shape(shape):
    """The roster's view: one ``experts`` key and the rank-local intermediate.

    The two geometries spell the expert count differently (``experts`` for LFM,
    ``n_routed_experts`` for GLM); the roster walks one key, so the view
    normalizes it rather than making every caller branch on the geometry.
    """
    if is_glm_geometry(shape):
        return {**shape, "experts": shape["n_routed_experts"],
                "intermediate_size": shape["intermediate_size"] // shape["tensor_parallel"]}
    return dict(shape)


def is_glm_geometry(shape):
    """One predicate, read by producer and consumer alike."""
    return (isinstance(shape, dict) and "geometry_version" in shape
            and shape.get("source_id") == GLM_SOURCE_ID)


GLM_SOURCE_ID = "glm5_next"
GLM_GEOMETRY_VERSION = 1
#: The frozen source facts a GLM owner must state. Values the served route reads
#: are compared, so a stack that is not this source cannot be priced as it.
GLM_SOURCE_FACTS = {
    "n_routed_experts": 288, "top_k": 8, "scoring_func": "sigmoid",
    "topk_method": "noaux_tc", "norm_topk_prob": True, "routed_scaling_factor": 2.5,
    "swiglu_limit": 10.0, "n_group": 1, "topk_group": 1, "gated": True,
    "shared_experts": 1, "intermediate_size": 2048, "hidden_size": 4096,
}
EXECUTION = {"owner_kind": "complete_routed_moe", "mode": "resident",
             "execution_mode": "eager", "tensor_parallel": 1, "expert_parallel": 1,
             "include_router": False, "topk_selection": "external",
             "shared_experts": False, "monolithic": False, "bias": False}
PHASES = dense.PHASES
TENSOR_KEYS = ("input", "topk_ids", "topk_weights", "reference_qdq", "reference_output")
DTYPE_BYTES = {"torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4, "torch.int64": 8}


def tensor_record(record, shape, dtypes, where):
    dense._fields(record, ("shape", "dtype", "logical_bytes", "content_sha256"), where)
    if record["shape"] != shape or record["dtype"] not in dtypes:
        raise ValueError(where + ": tensor shape or dtype differs from its contract")
    dense._integer(record["logical_bytes"], where + ".logical_bytes")
    if record["logical_bytes"] != math.prod(shape) * DTYPE_BYTES[record["dtype"]]:
        raise ValueError(where + ": logical byte count differs from tensor geometry")
    dense._sha(record["content_sha256"], where)


GLM_ROUTING_FIELDS = ("activation", "scoring_func", "renormalize", "routed_scaling_factor",
    "apply_router_weight_on_input", "expert_map", "input_dtype", "topk_weights_dtype",
    "topk_ids_dtype", "device", "weights_contract", "source_protocol", "swiglu_limit",
    "n_group", "topk_group", "topk_method")


def validate_routing(routing, *, glm=False):
    if glm:
        dense._fields(routing, GLM_ROUTING_FIELDS, "routing")
        if routing["topk_method"] != GLM_SOURCE_FACTS["topk_method"]:
            raise ValueError(f"GLM owner top-k method is {routing['topk_method']!r}, and this source is "
                             f"{GLM_SOURCE_FACTS['topk_method']!r}")
        if routing["swiglu_limit"] != GLM_SOURCE_FACTS["swiglu_limit"]:
            raise ValueError(f"GLM owner SwiGLU clamp is {routing['swiglu_limit']!r}, and this source is "
                             f"{GLM_SOURCE_FACTS['swiglu_limit']!r}")
        if routing["routed_scaling_factor"] != GLM_SOURCE_FACTS["routed_scaling_factor"]:
            raise ValueError(f"GLM owner routed scale is {routing['routed_scaling_factor']!r}, and this "
                             f"source is {GLM_SOURCE_FACTS['routed_scaling_factor']!r}")
        if routing["n_group"] != GLM_SOURCE_FACTS["n_group"] or routing["topk_group"] != GLM_SOURCE_FACTS["topk_group"]:
            raise ValueError("GLM owner group selection differs from the captured source")
    else:
        dense._fields(routing, ("activation", "scoring_func", "renormalize", "routed_scaling_factor",
            "apply_router_weight_on_input", "expert_map", "input_dtype", "topk_weights_dtype",
            "topk_ids_dtype", "device", "weights_contract", "source_protocol"), "routing")
    if (routing["activation"] != "silu" or routing["scoring_func"] != "sigmoid"
            or type(routing["renormalize"]) is not bool
            or type(routing["routed_scaling_factor"]) not in (int, float)
            or (not glm and routing["routed_scaling_factor"] != 1.0)
            or routing["apply_router_weight_on_input"] is not False
            or routing["expert_map"] is not None
            or routing["input_dtype"] != "torch.bfloat16"
            or routing["topk_weights_dtype"] not in ("torch.bfloat16", "torch.float32")
            or routing["topk_ids_dtype"] not in ("torch.int32", "torch.int64")
            or routing["device"] != "cuda:0"
            or routing["weights_contract"] != "post_renormalization_and_routed_scaling"):
        raise ValueError("routing is outside the captured external-topk LFM scope" if not glm
                         else "routing is outside the captured external-topk GLM scope")
    if glm:
        # GLM's routed scale is 2.5, applied post-renormalization; the LFM
        # unit-scale rule below is a different capture and does not apply.
        pass
    elif routing["routed_scaling_factor"] != 1:
        raise ValueError("LFM routing requires the unit routed scale")
    protocol = routing["source_protocol"]
    if glm:
        # GLM's selection rule is `noaux_tc`: the correction bias is live FP32
        # and takes part in the selection, and the top-k weights are
        # renormalized before the routed scale is applied. Both are read here
        # rather than assumed, because a receipt that priced a different
        # mixture would still say "GLM" in its own metadata.
        dense._fields(protocol, ("router_class", "router_source_sha256", "scoring_func",
                                "topk_method", "normalization_epsilon", "correction_bias",
                                "expert_bias_affects", "norm_topk_prob"), "source routing protocol")
        if not isinstance(protocol["router_class"], str) or not protocol["router_class"]:
            raise ValueError("source router class is missing")
        dense._sha(protocol["router_source_sha256"], "router source")
        if (type(protocol["normalization_epsilon"]) is not float
                or protocol["normalization_epsilon"] != 1e-20
                or protocol["expert_bias_affects"] != "selection_only"):
            raise ValueError("unsupported source routing normalization or bias protocol")
        if protocol["scoring_func"] != "sigmoid" or protocol["topk_method"] != GLM_SOURCE_FACTS["topk_method"]:
            raise ValueError("GLM source protocol names a different selection rule")
        if protocol["norm_topk_prob"] is not True:
            raise ValueError("GLM owner requires norm_topk_prob: the served route applies normalized "
                             "top-k weights before the routed scale")
        # The bias is MANDATORY: `noaux_tc` selects on it, so a capture without
        # it prices a different mixture even when every other field matches.
        correction = protocol["correction_bias"]
        if not isinstance(correction, dict):
            raise ValueError("GLM owner requires its live FP32 correction bias; "
                             "None is a different source's protocol")
        dense._fields(correction, ("content_sha256", "dtype"), "correction bias")
        dense._sha(correction["content_sha256"], "source correction bias")
        if correction["dtype"] != "torch.float32":
            raise ValueError("GLM correction bias is the source's FP32 bias, not a cast")
        # Two statements of one fact must agree, and both must be true.
        if routing["renormalize"] is not True:
            raise ValueError("GLM owner requires renormalize true: the served route applies "
                             "normalized top-k weights before the routed scale")
        if routing["renormalize"] is not protocol["norm_topk_prob"]:
            raise ValueError("GLM owner capture is internally inconsistent: renormalize "
                             f"{routing['renormalize']!r} against source norm_topk_prob "
                             f"{protocol['norm_topk_prob']!r}")
    else:
        dense._fields(protocol, ("router_class", "router_source_sha256", "selection_bias",
                                "normalization_epsilon", "expert_bias_affects"), "source routing protocol")
        if not isinstance(protocol["router_class"], str) or not protocol["router_class"]:
            raise ValueError("source router class is missing")
        dense._sha(protocol["router_source_sha256"], "router source")
        if (type(protocol["normalization_epsilon"]) is not float
                or protocol["normalization_epsilon"] != 1e-6
                or protocol["expert_bias_affects"] != "selection_only"):
            raise ValueError("unsupported source routing normalization or bias protocol")
        if protocol["selection_bias"] is not None:
            tensor_record(protocol["selection_bias"], [32], ("torch.bfloat16", "torch.float32"), "selection bias")
    dense.identity_sha256(routing)
    return routing


def validate_transport(record, supplied, *, key):
    """Verify raw captured hashes by exact dtype reconstruction and roundtrip."""
    import torch
    dense._fields(record, ("source", "supplied", "operation"), key + " transport")
    allowed = ("torch.int32", "torch.int64") if key == "topk_ids" else ("torch.bfloat16", "torch.float32")
    for name in ("source", "supplied"):
        tensor_record(record[name], list(supplied.shape), allowed, key + "." + name)
    if dense.tensor_identity(supplied) != record["supplied"]:
        raise ValueError(key + ": supplied tensor differs from transport identity")
    expected_operation = "identity" if record["source"]["dtype"] == record["supplied"]["dtype"] else "lossless_dtype_conversion"
    if record["operation"] != expected_operation:
        raise ValueError(key + ": transport operation disagrees with the actual dtype change")
    if record["operation"] == "identity":
        if record["source"] != record["supplied"]:
            raise ValueError(key + ": identity transport changed tensor bytes or dtype")
    elif record["operation"] == "lossless_dtype_conversion":
        source_dtype = getattr(torch, record["source"]["dtype"].removeprefix("torch."))
        reconstructed = supplied.to(source_dtype)
        if (dense.tensor_identity(reconstructed) != record["source"]
                or not torch.equal(reconstructed.to(supplied.dtype), supplied)):
            raise ValueError(key + ": transport is not a lossless reconstruction of captured bytes")
    else:
        raise ValueError(key + ": unsupported transport operation")


def _require_cuda(value):
    import torch
    if (not isinstance(value, torch.Tensor)
            or value.device != torch.device("cuda", torch.cuda.current_device())
            or value.device.index != 0 or torch.cuda.is_current_stream_capturing()
            or torch.compiler.is_compiling()):
        raise ValueError("whole native receipt requires actual eager CUDA:0 tensors")


def validate_phase_values(phase_tensors, shape, routing, *, require_references):
    import torch
    dense._fields(phase_tensors, PHASES, "phases")
    for phase, values in phase_tensors.items():
        keys = TENSOR_KEYS if require_references else ("input", "topk_ids", "topk_weights")
        if set(values) != set(keys) and not (not require_references and set(values) == set(TENSOR_KEYS)):
            raise ValueError(phase + ": unknown or missing phase tensors")
        x = values["input"]
        _require_cuda(x)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != shape["hidden_size"]:
            raise ValueError(phase + ": input must be nonempty [M,hidden_size]")
        for key, value in values.items():
            _require_cuda(value)
            expected_shape = (x.shape[0], shape["top_k"] if key in ("topk_ids", "topk_weights") else shape["hidden_size"])
            expected_dtype = routing[key + "_dtype"] if key in ("input", "topk_ids", "topk_weights") else "torch.bfloat16"
            if tuple(value.shape) != expected_shape or str(value.dtype) != expected_dtype:
                raise ValueError(phase + ": phase tensor shape/dtype differs from routing contract")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(phase + ": nonfinite phase tensor")
        ids, weights = values["topk_ids"], values["topk_weights"]
        if bool((ids < 0).any()) or bool((ids >= shape["experts"]).any()) or bool((weights < 0).any()):
            raise ValueError(phase + ": expert IDs or routing weights are out of range")
        sorted_ids = ids.sort(dim=-1).values
        if sorted_ids.shape[1] > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
            raise ValueError(phase + ": duplicate expert selection in a token")
        # Captured BF16 routing can have sum errors after its sum+epsilon
        # normalization. Never renormalize it or substitute a sum==1 axiom.


def validate_shape(shape):
    """The versioned owner geometry; LFM's shape is unchanged, field for field."""
    if is_glm_geometry(shape):
        return validate_glm_shape(shape)
    dense._fields(shape, ("experts", "hidden_size", "intermediate_size", "top_k"), "shape")
    for key, value in shape.items():
        dense._integer(value, "shape." + key)
    if shape["experts"] != 32 or shape["top_k"] > shape["experts"]:
        raise ValueError("only a complete 32-expert owner with valid top-k is supported")
    return dict(shape)


GLM_SHAPE_FIELDS = ("geometry_version", "geometry_id", "source_id", "n_routed_experts",
                    "top_k", "hidden_size", "intermediate_size", "shared_experts", "n_group",
                    "topk_group", "topk_method", "scoring_func", "norm_topk_prob",
                    "routed_scaling_factor", "swiglu_limit", "gated", "tensor_parallel",
                    "tensor_parallel_cut_axis")


def validate_glm_shape(shape):
    """GLM-5.3-Flash's routed stack, with the coordinates the route reads checked.

    `intermediate_size` is the SOURCE width; the rank-local width the members
    carry is `intermediate_size // tensor_parallel`, because the serving route
    cuts that axis (`nvfp4_moe_route.py:374-381`). Stating it once, here, is
    what keeps the producer's member shapes and the consumer's expectation from
    being two independent readings of the same cut.

    The owner's format is NOT part of this field set; it travels beside the
    geometry (see `_owner_format`), because a whole routed owner holds exactly
    one format for all of its members and that format is a parameter of the
    measurement, not a fact about the model. The returned dict therefore keeps
    whatever owner-view keys the caller attached.
    """
    declared = {key: shape[key] for key in GLM_SHAPE_FIELDS if key in shape}
    dense._fields(declared, GLM_SHAPE_FIELDS, "shape")
    for key in ("geometry_version", "n_routed_experts", "top_k", "hidden_size",
                "intermediate_size", "shared_experts", "n_group", "topk_group",
                "tensor_parallel"):
        if type(shape[key]) is not int or shape[key] < 1:
            raise ValueError(f"GLM owner {key} must be a positive integer, not {shape[key]!r}")
    if declared["geometry_version"] != GLM_GEOMETRY_VERSION:
        raise ValueError(f"GLM owner geometry version {shape['geometry_version']!r} is not {GLM_GEOMETRY_VERSION}")
    for key, expected in GLM_SOURCE_FACTS.items():
        if shape[key] != expected:
            raise ValueError(
                f"GLM owner {key} is {shape[key]!r}, and this captured source is {expected!r}")
    if declared["tensor_parallel"] not in (1, 2):
        raise ValueError(f"GLM owner tensor_parallel {shape['tensor_parallel']!r} is outside the supported cuts")
    if declared["tensor_parallel_cut_axis"] != "intermediate":
        raise ValueError("GLM owner declares a tensor-parallel cut this operator does not implement")
    if declared["intermediate_size"] % declared["tensor_parallel"]:
        raise ValueError("GLM owner intermediate is not divisible by its TP cut")
    if declared["top_k"] > declared["n_routed_experts"]:
        raise ValueError("GLM owner top_k exceeds its expert count")
    return dict(shape)  # keeps any owner-view keys the caller attached


def validate_execution(execution, role_order, *, shape=None):
    """The execution record for this geometry, not one hardcoded TP.

    `EXECUTION` is the LFM record and stays byte-identical for an LFM owner. A
    GLM owner states its own tensor-parallel size, because the member widths it
    prices are that rank's own: an owner declaring `tensor_parallel: 2` while
    the validator demanded the literal TP1 record would have been refused, and
    a TP2 owner stamped with the TP1 record would have misdeclared its own
    execution (root review of 266f80e52f).
    """
    expected = owner_execution(shape)
    if dense.identity_sha256(execution) != dense.identity_sha256(expected):
        raise ValueError("only complete routed eager resident EP1 with external top-k is supported, "
                         "at this geometry's own tensor-parallel size")
    if role_order != list(ROLE_ORDER):
        raise ValueError("explicit profile role order must be w1 gate, w3 up, w2 down")


def owner_execution(shape):
    """The execution record this owner runs, from the geometry it declares.

    One home for the record, so the validator, the prepared operator and the
    frozen panel cannot disagree about which cut was measured.  ``EXECUTION``
    remains the LFM owner's record, field for field.
    """
    if shape is not None and is_glm_geometry(shape):
        return {**EXECUTION, "tensor_parallel": shape["tensor_parallel"],
                "tensor_parallel_cut_axis": shape["tensor_parallel_cut_axis"]}
    return dict(EXECUTION)


def owner_route_shape(shape):
    """The ``M:N:K`` a served record carries for THIS rank.

    ``N`` is the rank-local gate/up stack (``2 * intermediate // tp``) and
    ``K`` is the hidden size, which is what ``moe_route.create_weights`` stores
    on the layer the route record reads (``layer.tessera_rows``/
    ``tessera_columns``).  At TP1 this is the whole module and the string is
    unchanged.
    """
    return ("N" + str(2 * shape["intermediate_size"] // shape["tensor_parallel"])
            + ":K" + str(shape["hidden_size"])) if is_glm_geometry(shape) else (
                "N" + str(2 * shape["intermediate_size"]) + ":K" + str(shape["hidden_size"]))


def validate_member_order_public(members, shape):
    """`validate_member_order` for callers that do not carry wire blobs.

    The production validator is the same function; this entry point exists so a
    cross-repository test can drive the real roster check without inventing
    wire records it does not have.
    """
    return validate_member_order(members, shape)


def validate_member_order(members, shape):
    """The declared sequence is semantic; sorting member names is forbidden."""
    shape = validate_shape(shape)
    expected_members = _roster_shape(shape)["experts"] * len(ROLE_ORDER)
    if not isinstance(members, list) or len(members) != expected_members:
        raise ValueError(
            f"the owner must bind all {expected_members} expert-role members")
    units = set()
    for index, member in enumerate(members):
        if not isinstance(member, dict):
            raise ValueError("member must be an object")
        if type(member.get("expert")) is not int or member["expert"] != index // len(ROLE_ORDER):
            raise ValueError("expert members are missing, reordered or duplicated")
        if member.get("role") != ROLE_ORDER[index % len(ROLE_ORDER)]:
            raise ValueError("member role differs from the explicit profile order")
        unit = member.get("unit")
        if not isinstance(unit, str) or not unit or unit in units:
            raise ValueError("member units must be nonempty and unique")
        units.add(unit)
        owner_format = _owner_format(shape)
        if member.get("format") != owner_format:
            raise ValueError(
                f"member format {member.get('format')!r} differs from the owner's "
                f"{owner_format!r}")
    return members


def _member_shape(shape, role):
    roster = _roster_shape(shape)
    n, k = roster["intermediate_size"], roster["hidden_size"]
    return [k, n] if role == "w2" else [n, k]


def _declared_member_shape(shape, role):
    """The shape the WHOLE container frames for one expert role.

    A Tessera checkpoint holds one whole unit per role whatever world serves
    it (``sharding``: the artifact is tensor-parallel agnostic), so these are
    the MODULE's dimensions.  ``_member_shape`` is this rank's slice of them,
    and the two agree at TP1, where the slice is the whole.
    """
    if role == "w2":
        return [shape["hidden_size"], shape["intermediate_size"]]
    return [shape["intermediate_size"], shape["hidden_size"]]


def _declared_member_rows(shape, role):
    """The rows the WHOLE container frames for one expert role."""
    return _declared_member_shape(shape, role)[0]


def member_unit_spellings(owner_unit, expert, role):
    """Every name ONE member role is written under, across the two vocabularies.

    This harness's grammar names a member by its ROLE
    (``<owner>.<expert>.w1``), and a producer whose source checkpoint names the
    same member by its PROJECTION (``<owner>.<expert>.gate_proj``) writes the
    name the export wrote.  That name is not cosmetic: the wire record's own
    ``identity.unit`` is checked against the member's unit in
    ``prepare_native_moe_operator``, so a member renamed to the role spelling
    could no longer be verified against the wire it names.  The role is
    resolved through the one table the loader uses (``MOE_SHARD_PROJECTIONS``)
    rather than a second spelling table here.
    """
    from tessera.serving.scheme import MOE_SHARD_PROJECTIONS
    return (f"{owner_unit}.{expert}.{role}",
            f"{owner_unit}.{expert}.{MOE_SHARD_PROJECTIONS[role]}")


def check_member_geometries(shape, member, source_shape, rendered_shape):
    """One member's two widths, each checked where its own claim lives.

    The SOURCE container is the MODULE's: a Tessera checkpoint is
    tensor-parallel agnostic, every rank is handed the whole unit, and the wire
    identity binds it there whatever world serves it.  The RENDER is this
    rank's own cut of that container, which is the width the loader will hold.
    Comparing one against the other's geometry passes at TP1, where the cut is
    the whole, and cannot pass at TP2 -- so the two are named separately and a
    rank-local source or a module-wide render is a refusal rather than a
    silently different measurement.
    """
    declared = _declared_member_shape(shape, member["role"])
    rank_local = _member_shape(shape, member["role"])
    if list(source_shape) != declared:
        raise ValueError(
            f"{member['unit']}: source container geometry {list(source_shape)} is not the "
            f"module's {declared}")
    if list(rendered_shape) != rank_local:
        raise ValueError(
            f"{member['unit']}: rendered geometry {list(rendered_shape)} is not this rank's "
            f"cut {rank_local}")


def owner_member_map(shape, scheme, *, unit, rank, world):
    """The exact slice of every member role THIS rank loads, per role.

    A unit name is not enough for a consumer that has to check per-rank
    ownership: the container holds the MODULE's rows and the loader takes a
    range of them, so the range is a fact of the run.  Read off the same plan
    the cut uses -- one home, so a member map cannot describe a cut the loader
    does not make.
    """
    from tessera.serving.moe_route import _packed_group_shard_plan
    from tessera.serving.scheme import MOE_SHARD_PROJECTIONS
    from tessera.serving.sharding import AXIS_COLUMNS
    entries = {}
    for role in ROLE_ORDER:
        group = "w2" if role == "w2" else "w13"
        plan = _packed_group_shard_plan(scheme, group, unit, rank, world)
        shard = plan.role(MOE_SHARD_PROJECTIONS[role])
        declared = _declared_member_shape(shape, role)
        if plan.axis == AXIS_COLUMNS:
            local = [declared[0], shard.hi - shard.lo]
        elif plan.axis is None:
            local = list(declared)
        else:
            local = [shard.hi - shard.lo, declared[1]]
        entries[role] = {"container_shape": list(declared), "rank_local_shape": local,
                         "axis": plan.axis, "shard_lo": shard.lo, "shard_hi": shard.hi,
                         "shards": shard.shards, "rank": int(rank), "world_size": int(world)}
    return entries


def owner_scheme(shape, wire, *, strides, unit):
    """The sidecar the loader validates these containers against.

    Every module fact comes from the owner's own wire: family, grid, body,
    plane and rung are read once by ``owner_wire`` and carried here, so an A4,
    A8 or A16 owner is the same code path at its own recipe rather than a
    branch.  The geometry is the module's, for the reason ``_declared_member_rows``
    gives; ``wire_stride`` is the maximum container this rank was handed,
    which is the width the parameter rows are copied into.
    """
    from tessera.serving.scheme import MOE_SHARD_PROJECTIONS, validate_tessera_moe_scheme
    n, k = shape["intermediate_size"], shape["hidden_size"]
    # The roster's own expert key: the two geometries spell the count
    # differently and the sidecar is the roster's, the same view
    # ``validate_member_order`` walks.
    experts = _roster_shape(shape)["experts"]
    return validate_tessera_moe_scheme({
        "family": wire["family"], "structure": "routed_moe", "grid": wire["grid"],
        "body": wire["body"], "plane": wire["plane"], "experts": experts,
        "expert_ids": list(range(experts)),
        "expert_classes": [{"start": 0, "end": experts,
                            "q256": {"w13": [wire["q256"], wire["q256"]], "w2": [wire["q256"]]}}],
        "groups": {
            "w13": {"rows": 2 * n, "columns": k, "q256": wire["q256"],
                    "wire_stride": strides["w13"],
                    "roles": [[MOE_SHARD_PROJECTIONS[role], n] for role in ROLE_ORDER[:2]]},
            "w2": {"rows": k, "columns": n, "q256": wire["q256"],
                   "wire_stride": strides["w2"],
                   "roles": [[MOE_SHARD_PROJECTIONS["w2"], k]]}}}, unit)


def verify_rank_local_member_renders(member_inputs, tensors, shape, scheme, *, unit, rank, world):
    """Every original container decodes to THIS rank's own PWC render.

    The artifact holds the WHOLE unit -- a Tessera checkpoint is
    tensor-parallel agnostic -- so what this rank must hold is the cut the
    loader will make, taken through the loader's own seam:
    ``sharding.shard_parsed_roles`` on the group's own plan, which asks
    ``tessera.slicing.can_shard`` and calls ``slice_unit``.  Comparing the whole
    container against a rank-local render would compare two different widths
    and pass only at a world of one.

    At ``tp_size == 1`` the plan is whole, the seam returns the SAME parsed
    object and ``slice_unit`` is never reached, so this is the whole decode the
    receipt has always made.
    """
    from tessera import unit_artifact
    from tessera.serving.moe_route import _packed_group_shard_plan
    from tessera.serving.scheme import MOE_SHARD_PROJECTIONS
    from tessera.serving.sharding import shard_parsed_roles
    plans = {group: _packed_group_shard_plan(scheme, group, unit, rank, world)
             for group in ("w13", "w2")}
    for member in member_inputs:
        role = member["role"]
        projection = MOE_SHARD_PROJECTIONS[role]
        group = "w2" if role == "w2" else "w13"
        rendered = tensors["rendered_weight/" + member["unit"]]
        # The decode happens on the TARGET the render lives on -- the device
        # that will run the operator.  The source container is a CPU artifact
        # in the shared-source request and reading its device here would parse
        # the wire on the host and compare it against a device tensor.
        parsed = unit_artifact.parse_unit_artifact(member["blob"], str(rendered.device))
        piece = shard_parsed_roles([(projection, parsed)], plans[group])[0][1]
        decoded = unit_artifact.reconstruct_unit(piece.unit, piece.forests, piece.code).bfloat16()
        # One statement, not two: the tensor this rank's PWC holds IS the
        # expectation, shape and bytes together.  Restating the width from the
        # geometry would be a second home for the same fact, which is the class
        # of defect this seam exists to close.
        if dense.tensor_identity(decoded) != dense.tensor_identity(rendered):
            raise ValueError("original wire decode differs from the actual PWC member render")
        del decoded


def _plain(value):
    """Observe configuration values without unstable repr/address fallbacks."""
    import torch
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, Enum):
        return {"enum": type(value).__module__ + "." + type(value).__qualname__, "value": _plain(value.value)}
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite native configuration")
        return value
    if isinstance(value, torch.Tensor):
        return dense.tensor_identity(value)
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_plain(item) for item in value]
        return {type(value).__name__: sorted(items, key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))}
    raise ValueError("unobserved native configuration type: " + type(value).__qualname__)


def _storage_layout(tensor):
    import torch
    if tensor.device != torch.device("cuda", torch.cuda.current_device()):
        raise ValueError("native storage differs from the observed CUDA device")
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device),
            "storage_bytes": tensor.untyped_storage().nbytes(),
            "logical_bytes": tensor.numel() * tensor.element_size(),
            "stride": list(tensor.stride()), "storage_offset": tensor.storage_offset()}


def observe_workspace():
    """Observe the runtime's existing owner, including storage outside the layer."""
    from vllm.v1.worker.workspace import current_workspace_manager
    manager = current_workspace_manager()
    if manager._num_ubatches != 1 or manager._num_lanes != 1 or not manager.is_locked():
        raise ValueError("workspace must be warmed and locked at one ubatch/lane")
    slots, storages, pointers = [], {}, []
    for index, tensor in enumerate(manager._current_workspaces):
        if tensor is None:
            slots.append({"index": index, "allocation": None})
            pointers.append(None)
            continue
        layout = _storage_layout(tensor)
        pointer = tensor.untyped_storage().data_ptr()
        slots.append({"index": index, **layout})
        storages[(str(tensor.device), pointer)] = layout["storage_bytes"]
        pointers.append(pointer)
    result = {"schema": WORKSPACE_SCHEMA, "owner": "vllm.WorkspaceManager",
              "num_ubatches": 1, "num_lanes": 1, "locked": True,
              "slots": slots, "resident_bytes": sum(storages.values())}
    return result, tuple(pointers)


@contextmanager
def native_runtime_context(vllm_config, *, distributed=None):
    """The actual context at this owner's own world size, plus its workspace.

    One rank keeps the engine's stand-alone context unchanged, so an LFM
    owner's context is the one it has always been.  A world above one needs
    the explicit meeting point ``owner_distributed`` validated and the
    ordinary ``initialize_model_parallel`` at that world: the harness never
    invents a rendezvous, and a group of two that quietly became two groups
    of one would price half a module and call it the whole.
    """
    import torch
    distributed = distributed or {"world_size": 1, "rank": 0, "init_method": None,
                                  "timeout_seconds": None}
    if int(distributed["world_size"]) == 1:
        with dense.native_runtime_context(vllm_config):
            yield from _workspace_context(torch)
        return
    from datetime import timedelta
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
        destroy_model_parallel, destroy_distributed_environment)
    if torch.distributed.is_initialized():
        raise ValueError("standalone native receipt requires a fresh distributed context")
    torch.cuda.set_device(0)   # one visible device per explicitly configured host
    timeout = timedelta(seconds=int(distributed["timeout_seconds"]))
    with set_current_vllm_config(vllm_config, check_compile=False):
        try:
            init_distributed_environment(world_size=int(distributed["world_size"]),
                rank=int(distributed["rank"]), local_rank=0,
                distributed_init_method=distributed["init_method"], backend="nccl",
                timeout=timeout)
            initialize_model_parallel(int(distributed["world_size"]), 1)
            yield from _workspace_context(torch)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _workspace_context(torch):
    """The engine's ordinary workspace owner, fresh, at one ubatch and lane."""
    from vllm.v1.worker.workspace import (
        init_workspace_manager, is_workspace_manager_initialized, reset_workspace_manager)
    if is_workspace_manager_initialized():
        raise ValueError("routed receipt requires a fresh workspace owner")
    init_workspace_manager(torch.device("cuda", torch.cuda.current_device()),
                           num_ubatches=1, num_lanes=1)
    try:
        yield
    finally:
        reset_workspace_manager()


def owner_distributed(shape, block):
    """The world this owner runs in, and the meeting point a world of two needs.

    The declaration is explicit and versioned, and it must agree with the
    geometry: a receipt's world size is not something to discover at run time.
    """
    declared = int(shape["tensor_parallel"]) if is_glm_geometry(shape) else 1
    return validate_distributed(declared, block)


def validate_distributed(declared, block):
    """Shared explicit rendezvous grammar for dense and routed owners."""
    dense._integer(declared, "declared tensor parallel")
    if block is None:
        if declared != 1:
            raise ValueError(f"this owner declares TP{declared} and carries no distributed block; "
                             "a world above one needs an explicit rank and meeting point")
        return {"world_size": 1, "rank": 0, "init_method": None, "timeout_seconds": None}
    dense._fields(block, ("world_size", "rank", "init_method", "timeout_seconds"), "distributed")
    if type(block["world_size"]) is not int or block["world_size"] != declared:
        raise ValueError(f"distributed declares world_size={block['world_size']!r} and this "
                         f"geometry declares TP{declared}")
    if type(block["rank"]) is not int or not 0 <= block["rank"] < declared:
        raise ValueError(f"distributed rank {block['rank']!r} is not one of 0..{declared - 1}")
    if not isinstance(block["init_method"], str) or not block["init_method"].startswith("tcp://"):
        raise ValueError("distributed init_method must be an explicit tcp:// rendezvous: a "
                         "world of two cannot meet at a temp file")
    dense._integer(block["timeout_seconds"], "distributed.timeout_seconds")
    return dict(block)


def bind_owner_rank(distributed):
    """The live group's own answer, checked against the declared one.

    Asked of ``torch.distributed``, never of the configuration: an owner that
    cannot name its rank must refuse rather than assume rank 0, and an owner
    whose live group disagrees with its declaration is a mismatch, not a
    choice to make.
    """
    import torch
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise ValueError("no distributed world is initialized: a routed owner refuses rather "
                         "than assume which rank it is")
    live_world = int(torch.distributed.get_world_size())
    live_rank = int(torch.distributed.get_rank())
    if live_world != int(distributed["world_size"]) or live_rank != int(distributed["rank"]):
        raise ValueError(
            f"the live world is rank {live_rank} of {live_world} and this owner declared rank "
            f"{distributed['rank']} of {distributed['world_size']}")
    if live_world < 1 or not 0 <= live_rank < live_world:
        raise ValueError(f"the live world reports an impossible rank {live_rank} of {live_world}")
    return live_rank, live_world


def agree_output_across_ranks(value, *, distributed, where):
    """Every rank's RETURNED tensor is the whole module's output, or refuse.

    At TP>1 each rank computes a partial sum over the intermediate dimension
    and the runtime's own runner all-reduces it before returning.  Comparing
    what the ranks returned is what separates "the collective ran inside this
    operator" from "each rank measured its own half": two different partials
    are each finite and plausible, so a tolerance would not tell them apart.
    """
    import torch
    if int(distributed["world_size"]) == 1:
        return {"world_size": 1, "checked": False, "reason": "single_rank_owner"}
    local = value.detach().to(torch.float32).contiguous()
    gathered = [torch.empty_like(local) for _ in range(int(distributed["world_size"]))]
    torch.distributed.all_gather(gathered, local)
    identity = dense.tensor_identity(gathered[0])
    for rank, other in enumerate(gathered[1:], start=1):
        if dense.tensor_identity(other) != identity:
            raise ValueError(
                f"{where}: rank {rank}'s returned output differs from rank 0's, so the "
                "runtime's final all-reduce did not run inside this operator")
    return {"world_size": int(distributed["world_size"]), "checked": True,
            "output_sha256": identity["content_sha256"],
            "detail": "every rank returned the reduced whole-module output"}


def _native_config(layer):
    method = layer.quant_method
    fields = ("activation", "renormalize", "scoring_func", "routed_scaling_factor",
              "apply_router_weight_on_input", "expert_map", "global_num_experts", "local_num_experts",
              "top_k", "use_grouped_topk", "num_expert_group", "topk_group", "custom_routing_function",
              "e_score_correction_bias", "swiglu_limit", "swiglu_alpha", "swiglu_beta",
              "expert_placement_strategy", "is_fused_checkpoint_transposed")
    return {"layer": {key: _plain(getattr(layer, key)) for key in fields},
            "moe_config": _plain(layer.moe_config), "quant_config": _plain(method.moe_quant_config),
            "backend": str(getattr(layer, "tessera_backend", getattr(method, "fp8_backend", None))),
            "experts_class": (None if getattr(method, "experts_cls", None) is None else
                              method.experts_cls.__module__ + "." + method.experts_cls.__qualname__),
            "kernel_class": (type(method).__module__ + "." + type(method).__qualname__
                if getattr(method, "experts_cls", None) is None else
                type(method.moe_kernel).__module__ + "." + type(method.moe_kernel).__qualname__),
            "is_monolithic": bool(method.is_monolithic)}


#: The topology fields the shared full-engine document declares for a
#: two-rank world (tessera#657).  Each is a NAMED closed field bound to the
#: declared world in ``resolve_serving_config`` -- never a generic ignore.
_TOPOLOGY_FIELDS = ("nnodes", "node_rank", "distributed_executor_backend",
                    "master_addr", "master_port")

#: The engine-selection fields the shared full-engine document carries beside
#: the operator's own settings.  Named and validated, in the same closed way.
_ENGINE_SELECTION_FIELDS = ("attention_backend", "kv_cache_dtype", "language_model_only",
                            "trust_remote_code", "moe_backend")

#: The MoE backends the native harness EXECUTES from a shared document
#: (tessera#657 option 1).  ``triton`` is the backend the demonstrated GLM
#: image-X engine runs; anything else -- ``auto`` included -- refuses by name
#: instead of falling back.
_SHARED_MOE_BACKENDS = ("triton",)


def _validate_shared_engine_selection(args, *, tensor_parallel):
    """Validate the shared document's named fields, bound to the declared world.

    Every field is checked by name; none is ignored (tessera#657 option 1).
    The refusals are structured so a wrong document says what is wrong, the
    topology cannot describe a run this receipt cannot claim, and the declared
    MoE backend is executed or refused -- never silently substituted.
    """
    if args["attention_backend"] != "CUSTOM":
        raise ValueError(f"shared serving configuration attention_backend "
                         f"{args['attention_backend']!r} is outside the demonstrated GLM lane (CUSTOM)")
    if args["kv_cache_dtype"] != "fp8_ds_mla":
        raise ValueError(f"shared serving configuration kv_cache_dtype {args['kv_cache_dtype']!r} "
                         "is outside the demonstrated GLM lane (fp8_ds_mla)")
    if args["language_model_only"] is not True:
        raise ValueError("shared serving configuration language_model_only must be true")
    if args["trust_remote_code"] is not True:
        raise ValueError("shared serving configuration trust_remote_code must be true")
    backend = args["moe_backend"]
    if backend == "auto":
        raise ValueError("shared serving configuration moe_backend 'auto' is a fallback the native "
                         "harness never takes; declare the backend the engine runs")
    if backend not in _SHARED_MOE_BACKENDS:
        raise ValueError(f"shared serving configuration moe_backend {backend!r} is not a backend "
                         f"the native harness executes {_SHARED_MOE_BACKENDS}")
    kernel = args["kernel_config"]
    if (not isinstance(kernel, dict) or set(kernel) != {"enable_flashinfer_autotune"}
            or type(kernel["enable_flashinfer_autotune"]) is not bool):
        raise ValueError("shared serving configuration kernel_config must be exactly "
                         "enable_flashinfer_autotune: bool")
    if tensor_parallel == 2:
        if type(args["nnodes"]) is not int or args["nnodes"] != 2:
            raise ValueError("shared serving configuration nnodes must equal the declared "
                             "two-rank world")
        if type(args["node_rank"]) is not int or args["node_rank"] != 0:
            raise ValueError("shared serving configuration node_rank must be 0: the native "
                             "harness drives the head")
        if args["distributed_executor_backend"] != "mp":
            raise ValueError("shared serving configuration distributed_executor_backend must be 'mp'")
        if not isinstance(args["master_addr"], str) or not args["master_addr"]:
            raise ValueError("shared serving configuration master_addr must be a non-empty string")
        if type(args["master_port"]) is not int or not 1 <= args["master_port"] <= 65535:
            raise ValueError("shared serving configuration master_port must be an integer "
                             "in [1, 65535]")


def resolve_serving_config(path, runtime_image, *, tensor_parallel):
    """Derive the factory context from explicit versioned engine settings.

    This config supplies the whole-operator factory only. It does not claim
    to instantiate or measure the complete engine or its KV allocations.

    ``tensor_parallel`` is the OWNER's declared cut, and the document has to
    say the same thing: a configuration is not a place to discover the world
    size the receipt will claim.

    Two exact closed shapes resolve (tessera#657): the legacy operator shape
    (``kernel_config == {"moe_backend": "auto"}``, no engine-selection or
    topology fields) and the shared full-engine shape the TP2 observer freezes
    in ONE document for both legs.  The shared shape's engine-selection and
    topology fields are named closed fields bound to the declared world, and
    the declared MoE backend is executed or refused by name -- the harness
    never falls back to ``auto``.
    """
    import os
    from vllm.config import (VllmConfig, CacheConfig, ParallelConfig,
        SchedulerConfig, KernelConfig, CompilationConfig)
    dense._integer(tensor_parallel, "tensor_parallel")
    if tensor_parallel not in (1, 2):
        raise ValueError(f"a routed owner's tensor-parallel cut is 1 or 2, not {tensor_parallel}")
    path = Path(path)
    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get("schema") != "tessera.first_model_serving_config.v1":
        raise ValueError("versioned serving configuration is required")
    if document.get("runtime_image") != runtime_image:
        raise ValueError("serving configuration image differs from requested runtime")
    args = document["engine_args"]
    base = {"data_parallel_size", "dtype", "enable_chunked_prefill", "enable_expert_parallel",
        "enable_prefix_caching", "enforce_eager", "gpu_memory_utilization", "kernel_config",
        "max_model_len", "max_num_batched_tokens", "max_num_seqs", "pipeline_parallel_size",
        "tensor_parallel_size"}
    optional = {"kv_cache_memory_bytes"} & set(args) if isinstance(args, dict) else set()
    legacy_fields = base | optional
    # The document's own declared cut decides which shared shape is closed, so
    # offering a different owner cut still refuses on scope, not on field shape.
    declared = args.get("tensor_parallel_size") if isinstance(args, dict) else None
    world = declared if type(declared) is int and declared in (1, 2) else tensor_parallel
    shared_fields = (base | optional | set(_ENGINE_SELECTION_FIELDS)
                     | (set(_TOPOLOGY_FIELDS) if world == 2 else set()))
    if isinstance(args, dict) and set(args) == set(legacy_fields):
        shape = "legacy"
    elif isinstance(args, dict) and set(args) == set(shared_fields):
        shape = "shared"
    else:
        raise ValueError("serving engine arguments: missing or unknown fields")
    if "kv_cache_memory_bytes" in args:
        dense._integer(args["kv_cache_memory_bytes"], "kv_cache_memory_bytes", 1)
    if shape == "shared":
        _validate_shared_engine_selection(args, tensor_parallel=world)
    if (args["dtype"] != "bfloat16" or args["enforce_eager"] is not True
            or args["enable_expert_parallel"] is not False
            or any(type(args[key]) is not int or args[key] != 1 for key in
                   ("data_parallel_size", "pipeline_parallel_size"))
            or type(args["tensor_parallel_size"]) is not int
            or args["tensor_parallel_size"] not in (1, 2)
            or args["tensor_parallel_size"] != tensor_parallel
            or (shape == "legacy" and args["kernel_config"] != {"moe_backend": "auto"})
            or document["environment"].get("TESSERA_SERVE_MODE") != MODE_RESIDENT
            or os.environ.get("TESSERA_SERVE_MODE") != MODE_RESIDENT):
        raise ValueError(
            f"serving configuration is outside resident eager BF16 TP{tensor_parallel}/EP1 scope")
    for key in ("max_model_len", "max_num_batched_tokens", "max_num_seqs"):
        dense._integer(args[key], key)
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    kernel_args = args["kernel_config"] if shape == "legacy" else {
        **args["kernel_config"], "moe_backend": args["moe_backend"]}
    try:
        kernel_config = KernelConfig(**kernel_args)
    except Exception as exc:
        declared_backend = args["kernel_config"].get("moe_backend", args.get("moe_backend"))
        raise ValueError(f"declared moe_backend {declared_backend!r} cannot be constructed in "
                         f"the native factory: {exc}") from exc
    config = VllmConfig(
        scheduler_config=SchedulerConfig(max_model_len=args["max_model_len"], is_encoder_decoder=False,
            max_num_batched_tokens=args["max_num_batched_tokens"], max_num_seqs=args["max_num_seqs"],
            enable_chunked_prefill=args["enable_chunked_prefill"]),
        cache_config=CacheConfig(gpu_memory_utilization=args["gpu_memory_utilization"],
            kv_cache_memory_bytes=args.get("kv_cache_memory_bytes"),
            enable_prefix_caching=args["enable_prefix_caching"]),
        parallel_config=ParallelConfig(tensor_parallel_size=args["tensor_parallel_size"],
            pipeline_parallel_size=1, data_parallel_size=1, enable_expert_parallel=False),
        kernel_config=kernel_config,
        compilation_config=CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE))
    return config, {"file_sha256": hashlib.sha256(raw).hexdigest(), "document": document,
        "scope": OPERATOR_CONTEXT_SCOPE,
        "resolved": {key: _plain(getattr(config, key)) for key in
                     ("scheduler_config", "cache_config", "parallel_config", "kernel_config",
                      "compilation_config", "device_config")}}


def operator_context_scope(serving_config):
    """Name the context an operator receipt came from, in the receipt itself.

    A whole-owner receipt prices ONE routed owner in a standalone factory
    context.  That context has no engine scheduler and owns no KV cache, so it
    cannot answer a full-engine question: `fixed_KV`, the engine's own fixed
    resident/activation/scratch terms and the served capacity are the
    stock-engine capture's to observe
    (`experiments/capture_full_engine_resources.py`, `experiments/full_engine_kv.py`),
    and a consumer that charged them from this receipt would be composing terms
    from two different environments.  The scope is checked rather than echoed,
    so a receipt cannot be relabelled into an engine observation by editing a
    config.
    """
    scope = serving_config["scope"]
    if scope != OPERATOR_CONTEXT_SCOPE:
        raise ValueError(
            f"an operator receipt may only be produced in {OPERATOR_CONTEXT_SCOPE}, not {scope!r}")
    return {"context_scope": scope,
            "engine_scope": "standalone factory context: no engine scheduler and no KV cache, so "
                            "fixed_KV and the full-engine fixed terms cannot be charged from this "
                            "receipt; the stock-engine capture observes those"}


def verify_routing_bias(routing, bias):
    """The captured selection bias, in whichever grammar the protocol declares.

    LFM's protocol block carries the whole tensor record (``selection_bias``);
    PQ's GLM block carries the mandatory FP32 correction bias as
    ``{dtype, content_sha256}``, which is an IDENTITY rather than a tensor.
    Both are checked against the payload this process was handed: for GLM the
    declared dtype and digest must be the supplied tensor's own bytes, and it
    must be as wide as the captured source's expert count.  Nothing here
    rebuilds the record from the declaration -- a block whose protocol and
    payload disagree is a different mixture, not a cheaper one.
    """
    import torch
    protocol = routing["source_protocol"]
    if "correction_bias" in protocol:
        declared = protocol["correction_bias"]
        dense._fields(declared, ("content_sha256", "dtype"), "source correction bias")
        width = GLM_SOURCE_FACTS["n_routed_experts"]
        if (bias is None or str(bias.dtype) != declared["dtype"]
                or list(bias.shape) != [width] or not bool(torch.isfinite(bias).all())):
            raise ValueError(
                f"the captured correction bias must be the source's {declared['dtype']} "
                f"[{width}] tensor with finite values")
        if dense.tensor_identity(bias)["content_sha256"] != declared["content_sha256"]:
            raise ValueError("the supplied correction bias is not the captured source's bytes")
        return bias
    expected = protocol["selection_bias"]
    if expected is None:
        if bias is not None:
            raise ValueError("unexpected routing bias")
        return None
    width = expected.get("width") if isinstance(expected, dict) else None
    if width is None:
        width = GLM_SOURCE_FACTS["n_routed_experts"] if routing.get("topk_method") == GLM_SOURCE_FACTS["topk_method"] else 32
    if bias is None or bias.dtype != torch.float32 or list(bias.shape) != [width] or not bool(torch.isfinite(bias).all()):
        raise ValueError("captured selection bias must supply actual FP32 factory values")
    source_dtype = getattr(torch, expected["dtype"].removeprefix("torch."))
    original = bias.to(source_dtype)
    if dense.tensor_identity(original) != expected or not torch.equal(original.float(), bias):
        raise ValueError("factory selection bias differs from the captured source")
    return bias


def verify_native_configuration(layer, shape, routing, max_tokens, *, wire, rank=None, world=None):
    """Validate the factory's observed owner instead of trusting its arguments."""
    expected = {"renormalize": routing["renormalize"], "scoring_func": routing["scoring_func"],
        "routed_scaling_factor": routing["routed_scaling_factor"], "apply_router_weight_on_input": False,
        "expert_map": None, "global_num_experts": shape["experts"], "local_num_experts": shape["experts"],
        "top_k": shape["top_k"], "use_grouped_topk": True, "num_expert_group": 1, "topk_group": 1,
        "custom_routing_function": None, "swiglu_limit": routing.get("swiglu_limit"),
        "swiglu_alpha": None, "swiglu_beta": None,
        "is_fused_checkpoint_transposed": False, "tessera_mode": MODE_RESIDENT,
        "tessera_family": wire["family"]}
    for key, value in expected.items():
        if dense.identity_sha256(_plain(getattr(layer, key))) != dense.identity_sha256(value):
            raise ValueError("factory actual " + key + " differs from supported routed owner "
                             f"(expected {value!r})")
    if getattr(layer.activation, "value", layer.activation) != routing["activation"]:
        raise ValueError("factory actual activation differs from captured operator")
    verify_routing_bias(routing, layer.e_score_correction_bias)
    world = int(world) if world is not None else int(shape.get("tensor_parallel", 1))
    config = layer.moe_config
    config_expected = {"num_experts": shape["experts"], "num_local_experts": shape["experts"],
        "num_logical_experts": shape["experts"], "experts_per_token": shape["top_k"],
        "hidden_dim": shape["hidden_size"], "intermediate_size": shape["intermediate_size"],
        "intermediate_size_per_partition": shape["intermediate_size"] // world,
        "max_num_tokens": max_tokens,
        "has_bias": False, "is_lora_enabled": False}
    for key, value in config_expected.items():
        if dense.identity_sha256(_plain(getattr(config, key))) != dense.identity_sha256(value):
            raise ValueError("factory actual MoE " + key + " differs from serving configuration "
                             f"(expected {value!r})")
    import torch
    device = torch.device(config.device)
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if str(config.in_dtype) != routing["input_dtype"] or device.type != "cuda" or device_index != 0:
        raise ValueError("factory actual dtype/device differs from captured operator")
    for key in ("ep_size", "dp_size", "pcp_size", "sp_size"):
        value = getattr(config.moe_parallel_config, key)
        if type(value) is not int or value != 1:
            raise ValueError("factory actual parallel configuration is outside EP1/DP1/PCP1/SP1")
    parallel_world = getattr(config.moe_parallel_config, "tp_size")
    parallel_rank = getattr(config.moe_parallel_config, "tp_rank")
    if (type(parallel_world) is not int or parallel_world != world
            or type(parallel_rank) is not int or parallel_rank != (0 if rank is None else int(rank))
            or not 0 <= parallel_rank < parallel_world):
        raise ValueError(
            f"factory actual tensor-parallel coordinates are rank {parallel_rank} of "
            f"{parallel_world}, and this owner is rank {rank} of {world}")
    if world > 1:
        # The routed output of one rank is a partial sum over the intermediate
        # dimension; the runtime's MoERunner all-reduces it unless the config
        # says the model reduces later.  A TP owner whose output is not reduced
        # inside the operator is a half-answer, not a cheaper one.
        if getattr(config, "skip_final_all_reduce", None) is not False:
            raise ValueError(
                "a TP" + str(world) + " routed owner requires the runtime's own final "
                "all-reduce (skip_final_all_reduce False); without it this rank returns "
                "its own partial sum and the operator is not the whole module")
        if getattr(config, "is_sequence_parallel", False) is not False:
            raise ValueError("sequence-parallel execution owns its own reduction; "
                             "this operator measures the stock late all-reduce")
    if layer.quant_method.is_monolithic:
        raise ValueError("factory selected unsupported monolithic execution")


@dataclasses.dataclass(frozen=True)
class WholeOwner:
    """A routed layer and the runtime RUNNER that owns its output reduction.

    Two fields rather than an attribute on the layer, because the relationship
    is the other way round: the runner holds this layer as its
    ``routed_experts`` child.  Hanging the parent off the child would register
    the runner as a submodule of its own submodule -- a cycle every ``.to()``,
    ``.train()`` and ``state_dict()`` walk would follow -- so the runner is kept
    here instead, which is also the strong reference the receipt needs: the
    expert method returns a partial sum, and only this owner can reduce it.
    """
    layer: object
    runner: object


def verify_owner_topology(owner):
    """Refuse a runner registered inside the layer it owns, or a mismatch."""
    import torch
    layer, runner = owner.layer, owner.runner
    if not isinstance(runner, torch.nn.Module):
        return
    if isinstance(layer, torch.nn.Module) and any(child is runner for child in layer.modules()):
        raise ValueError(
            "the runtime runner is registered inside the layer it owns; that cycle makes "
            ".to()/.train()/state_dict() recurse and the late all-reduce unreachable")
    holder = getattr(runner, "routed_experts", None)
    if holder is not None and holder is not layer:
        raise ValueError("the runtime runner owns a different routed layer than the one prepared")


def _build_layer(scheme, shape, routing, *, unit, device, bias, wire, selected=None):
    """Use the same FusedMoEFactory arguments as the stock model, at its own cut."""
    import torch
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from tessera.serving.config import TesseraConfig
    document = {"quant_method": "tessera", "format": "tessera", "ignore": [],
        "config_groups": {"native_receipt_experts": {"format": "TESSERA", "targets": [unit],
                                                     "scheme": scheme}}}
    if selected is not None:
        document["research_selected_moe"] = selected.as_checkpoint()
    config = TesseraConfig.from_config(document)
    runner = FusedMoEFactory(num_experts=shape["experts"], top_k=shape["top_k"],
        hidden_size=shape["hidden_size"], intermediate_size=shape["intermediate_size"],
        params_dtype=torch.bfloat16, renormalize=routing["renormalize"], quant_config=config,
        use_grouped_topk=True, num_expert_group=1, topk_group=1, prefix=unit,
        enable_eplb=False, num_redundant_experts=0, scoring_func=routing["scoring_func"],
        e_score_correction_bias=bias, routed_scaling_factor=routing["routed_scaling_factor"],
        swiglu_limit=routing.get("swiglu_limit"), tp_size=int(shape.get("tensor_parallel", 1)),
        reduce_results=True, ckpt_names=("w1", "w2", "w3"))
    # The expert method computes routed output only; the RUNNER owns the final
    # all-reduce, so the receipt keeps it -- beside the layer, never registered
    # as a child of it.
    return WholeOwner(layer=runner.routed_experts.to(device), runner=runner)


def prepare_native_moe_operator(member_inputs, tensors, phase_tensors, *, unit, shape, routing,
                                runtime_image, execution, profile_role_order, serving_config, routing_capture_sha256,
                                phase_transport, routing_bias=None, warmup_iterations=8,
                                selected=None, distributed=None, source_reader=None, observation=None):
    """Verify all original PWC wires, then load one complete native owner.

    ``source_reader`` is the shared-source request's per-unit reader.  The
    source containers then arrive on the CPU one member at a time and the
    ``tensors`` mapping carries only the renders, the bias and the phase
    tensors; a legacy monolithic request passes no reader and keeps every tensor
    in one CUDA file, unchanged.
    """
    import torch
    from tessera.cached_unit import verify_cached_unit, tensor_identity as producer_tensor_identity
    from tessera.fused import pack_fused
    from tessera.serving.scheme import MOE_SHARD_PROJECTIONS
    from vllm.v1.worker.workspace import lock_workspace
    shape = validate_shape(shape)
    wire = owner_wire(shape)
    declared_world = int(shape.get("tensor_parallel", 1))
    distributed = owner_distributed(shape, distributed)
    rank, world = bind_owner_rank(distributed)
    if int(world) != declared_world:
        raise ValueError(f"the bound owner is {int(world)} ranks wide and this geometry declares "
                         f"TP{declared_world}")
    validate_execution(execution, profile_role_order, shape=shape)
    validate_member_order(member_inputs, shape)
    validate_routing(routing, glm=is_glm_geometry(shape))
    dense._integer(warmup_iterations, "warmup_iterations")
    dense._sha(routing_capture_sha256, "routing_capture_sha256")
    dense._fields(phase_transport, PHASES, "phase transport")
    for phase in PHASES:
        dense._fields(phase_transport[phase], ("topk_ids", "topk_weights"), "routing transport")
        for key in ("topk_ids", "topk_weights"):
            validate_transport(phase_transport[phase][key], phase_tensors[phase][key], key=key)
    bias = verify_routing_bias(routing, routing_bias)
    if bias is not None:
        _require_cuda(bias)
    validate_phase_values(phase_tensors, shape, routing, require_references=False)
    expected_tensor_names = {f"{kind}/{member['unit']}" for member in member_inputs
                             for kind in ("source_weight", "rendered_weight")}
    if source_reader is not None:
        expected_tensor_names = {f"rendered_weight/{member['unit']}" for member in member_inputs}
    if set(tensors) != expected_tensor_names:
        raise ValueError("source/render tensor roster differs from the complete owner"
                         if source_reader is None else
                         "render tensor roster differs from the complete owner")
    members, wires, strides = [], [], {"w13": 0, "w2": 0}
    for member in member_inputs:
        dense._fields(member, ("unit", "expert", "role", "format", "blob", "record",
            *(("input_global_scale",) if wire["family"] == "TESSERA_NVFP4" else ())), "member input")
        original, record = member["blob"], member["record"]
        source = (tensors["source_weight/" + member["unit"]] if source_reader is None
                  else source_reader(member["unit"]))
        rendered = tensors["rendered_weight/" + member["unit"]]
        # The render IS this rank's resident tensor, so it must be the compute
        # device's.  The source container is read only to re-derive the wire's
        # sealed identity and to frame the member's declared geometry -- both
        # CPU facts -- so a shared source stays on the host instead of being
        # copied to the device to be hashed back.
        dense._require_cuda_tensor(rendered)
        _require_source_tensor(source)
        # The source is the container the module frames; the render is this
        # rank's cut of it.  Checked together, because the two agree only at a
        # world of one and the wire identity below binds the container.
        check_member_geometries(shape, member, source.shape, rendered.shape)
        identity = record["identity"]
        if identity["unit"] != member["unit"].removesuffix(".weight"):
            raise ValueError("wire producer unit differs from its declared member")
        if identity["source"] != producer_tensor_identity(source):
            raise ValueError("wire source differs from the actual source member")
        accepted = verify_cached_unit(original, record, identity)
        recipe, manifest = identity["recipe"], accepted.manifest
        # The grid and rung are the OWNER's, read from its format name, not
        # constants: an A4/A16 owner is a different recipe and was unreachable
        # while this compared against E4M3 K1 R1024 in every case.
        if (recipe["grid"] != wire["grid"] or recipe["q256"] != wire["q256"]):
            raise ValueError(
                f"wire recipe {recipe['grid']} q{recipe['q256']} is not the owner's "
                f"{wire['grid']} q{wire['q256']}")
        projection = MOE_SHARD_PROJECTIONS[member["role"]]
        # The container is the WHOLE unit this rank's rank of the artifact
        # carries: the cut is the loader's, and the rows a container frames are
        # the module's, not this rank's slice of them.
        container = pack_fused([(projection, _declared_member_rows(shape, member["role"]), original)])
        group = "w2" if member["role"] == "w2" else "w13"
        strides[group] = max(strides[group], len(container))
        wires.append((f"{member['expert']}.{member['role']}.wire",
                      torch.frombuffer(bytearray(container), dtype=torch.uint8).clone()))
        if wire["family"] == "TESSERA_NVFP4":
            scale = member["input_global_scale"]
            if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("A4 native member requires its executed positive input scale")
            wires.append((f"{member['expert']}.{member['role']}.input_global_scale",
                          torch.tensor(float(scale), dtype=torch.float32)))
        members.append({key: member[key] for key in ("unit", "expert", "role", "format")})
        if wire["family"] == "TESSERA_NVFP4":
            members[-1]["input_global_scale"] = float(member["input_global_scale"])
        members[-1].update(shape=list(source.shape), source_weight=dense.tensor_identity(source),
            rendered_weight=dense.tensor_identity(rendered), wire_sha256=hashlib.sha256(original).hexdigest(),
            wire_record_sha256=dense.identity_sha256(record))
    scheme = owner_scheme(shape, wire, strides=strides, unit=unit)
    verify_rank_local_member_renders(member_inputs, tensors, shape, scheme, unit=unit,
                                     rank=rank, world=world)
    geometry = owner_member_map(shape, scheme, unit=unit, rank=rank, world=world)
    member_map = [{"unit": member["unit"], "expert": member["expert"], "role": member["role"],
                   "format": member["format"], **geometry[member["role"]]} for member in members]
    device = phase_tensors["prefill"]["input"].device
    if max(v["input"].shape[0] for v in phase_tensors.values()) > serving_config["document"]["engine_args"]["max_num_batched_tokens"]:
        raise ValueError("actual phase exceeds the explicit serving scheduler token limit")
    owner = _build_layer(scheme, shape, routing, unit=unit, device=device, bias=bias, wire=wire,
                         selected=selected)
    verify_owner_topology(owner)
    layer = owner.layer
    with torch.no_grad():
        loaded = list(layer.load_weights(wires))
        if len(loaded) != len(wires):
            raise ValueError("native RoutedExperts loader did not consume every member")
        selection = nullcontext()
        if observation is not None:
            from tessera.native_window_moe import PackedWindowMoeBundles
            selection = observation.selection(PackedWindowMoeBundles,
                lambda point: observation.sample(point, torch.cuda, device))
        with selection:
            layer.quant_method.process_weights_after_loading(layer)
    del wires
    if observation is not None:
        observation.sample("after_selection", torch.cuda, device)
    if wire["family"] == "TESSERA_NVFP4":
        for member in members:
            scale = layer.tessera_a4_gs2 if member["role"] == "w2" else layer.tessera_a4_gs13
            if float(scale) != member["input_global_scale"]:
                raise ValueError("runtime executed A4 group scale differs from member identity")
    verify_native_configuration(layer, shape, routing,
        serving_config["document"]["engine_args"]["max_num_batched_tokens"],
        wire=wire, rank=rank, world=world)
    # Warm actual phases before the panel freezes lazy native libraries and
    # the runtime's preexisting workspace. No output comparison or price here.
    initial_tensors = phase_identities(phase_tensors)
    native_before = dense._native_tensors(layer)
    with torch.inference_mode():
        for phase in PHASES:
            for _ in range(warmup_iterations):
                apply_whole(owner, phase_tensors[phase])
        torch.cuda.synchronize()
    if phase_identities(phase_tensors) != initial_tensors or dense._native_tensors(layer) != native_before:
        raise ValueError("native preparation mutated input or loaded expert tensors")
    lock_workspace()
    workspace, pointers = observe_workspace()
    config = _native_config(layer)
    if config["is_monolithic"]:
        raise ValueError("native runtime selected unsupported monolithic execution")
    # The route this owner ACTUALLY dispatched, read back from the runtime's own
    # record made during warmup -- never composed here from the arguments, which
    # is how a compact lane would have been stamped with a backend suffix its
    # record does not carry.
    from tessera.serving.telemetry import read_route
    observed_route = read_route(layer)
    if (not isinstance(observed_route, dict) or observed_route.get("state") != "served"
            or observed_route.get("reason") is not None
            or observed_route.get("policy") != wire["policy"]
            or observed_route.get("contract") != wire["activation_contract"]
            or (census_symbol_base(observed_route.get("symbol") or ""), observed_route.get("decoder"))
            not in owner_launch_pairs(wire)):
        raise ValueError(
            f"the native owner dispatched {observed_route!r}, which is not this "
            f"{wire['family']}/{wire['grid']} owner's own route")
    route = {key: observed_route[key] for key in dense.ROUTE_KEYS}
    operator = {"members": members, "member_map": member_map, "shape": shape, "routing": routing,
                "profile_role_order": list(profile_role_order), "routing_capture_sha256": routing_capture_sha256,
                "serving_config_sha256": serving_config["file_sha256"], "serving_config": serving_config,
                "phases": {phase: {"transport": phase_transport[phase]} for phase in PHASES},
                "owner_wire": wire, "scheme": scheme, "scheme_sha256": dense.identity_sha256(scheme),
                "native_tensors": native_before,
                "config": config, "config_sha256": dense.identity_sha256(config),
                "declared_route": route}
    runtime = dense.observe_runtime(runtime_image)
    runtime.update(schema=RUNTIME_SCHEMA, execution=owner_execution(shape))
    # The timed call is one whole-owner apply on THIS rank.  At a world above
    # one the runtime's own runner all-reduces the routed output before
    # returning it, and that collective is inside the timed region -- pricing
    # the local matmul and calling it the module's latency would be a leaf
    # timing wearing a whole-owner's name.  The declaration is read off the
    # config the layer actually carries, not asserted.
    # What the runtime DECLARES about this owner's output reduction.  This is a
    # requirement, not evidence that the collective ran: the callsite is
    # counted during the priced apply, and that count is what the receipt's
    # `latency_scope` is built from.
    runtime["collective"] = {
        "op": RUNTIME_COLLECTIVE_OP,
        "site": RUNTIME_COLLECTIVE_SITE,
        "required_by_this_owner": world > 1,
        "runtime_declares_skip_final_all_reduce":
            config["moe_config"].get("skip_final_all_reduce"),
        "world_size": int(world)}
    runtime["source"]["routed_harness_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {"owner": owner, "operator": operator, "runtime": runtime, "distributed": distributed,
            "workspace": workspace, "workspace_pointers": pointers}


def apply_whole(owner, tensors):
    """One whole routed owner's apply, INCLUDING the runtime's reduction.

    The expert method returns routed output only: the runner owns the final
    all-reduce (`moe_runner._maybe_reduce_final_output`, and the method's own
    docstring says so at ``NATIVE-MOE-RUNTIME-BOUNDARY``).  Calling the method
    alone at a world above one prices this rank's partial sum and calls it the
    module, which is exactly the leaf timing a whole-owner receipt must not be.
    """
    layer = owner.layer
    hidden = layer.quant_method.apply(layer, tensors["input"], tensors["topk_weights"],
                                      tensors["topk_ids"], None, None)
    return reduce_routed_output(owner, hidden)


def reduce_routed_output(owner, hidden):
    """Hand a routed partial to the RUNTIME's own late reduction, or refuse.

    At a world of one there is nothing to reduce and the tensor is returned
    unchanged, which is what keeps the TP1 receipt byte-identical.  Above one,
    the runtime's own seam is called; a build that no longer publishes it is a
    refusal rather than a harness reimplementation of the serving arithmetic.
    """
    layer, runner = owner.layer, owner.runner
    parallel = getattr(getattr(layer, "moe_config", None), "moe_parallel_config", None)
    world = int(getattr(parallel, "tp_size", 1) or 1)
    if world <= 1:
        return hidden
    reduce_final = getattr(runner, "_maybe_reduce_final_output", None)
    if not callable(reduce_final):
        raise ValueError(
            "this runtime no longer publishes the routed runner's own late all-reduce "
            "(_maybe_reduce_final_output); a TP owner cannot be priced without it and the "
            "harness does not reimplement the serving arithmetic")
    return reduce_final(hidden, None)


@contextmanager
def observe_output_collective():
    """Count REAL calls at the runner's own all-reduce callsite.

    ``moe_runner`` imports the symbol into its own namespace, so the name to
    wrap is the one the reduction actually calls.  A config flag says what the
    runtime intends; this says what ran, and it is the count the receipt keeps.
    """
    import importlib
    module = importlib.import_module(RUNTIME_COLLECTIVE_MODULE)
    if not hasattr(module, RUNTIME_COLLECTIVE_ATTR):
        raise ValueError(
            f"the routed runner no longer imports {RUNTIME_COLLECTIVE_ATTR}; the callsite "
            "this receipt counts has moved and is not being observed")
    original = getattr(module, RUNTIME_COLLECTIVE_ATTR)
    calls: "list[int]" = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    setattr(module, RUNTIME_COLLECTIVE_ATTR, counted)
    try:
        yield calls
    finally:
        setattr(module, RUNTIME_COLLECTIVE_ATTR, original)


def phase_identities(phase_tensors):
    return {phase: {key: dense.tensor_identity(value) for key, value in values.items()}
            for phase, values in phase_tensors.items()}


def request_tensor_roster(routing, members, *, shared_source=False):
    """The safetensors keys this request must carry, from its own declarations.

    A live selection bias is declared under the geometry's own spelling --
    ``selection_bias`` for LFM, ``correction_bias`` for a GLM ``noaux_tc``
    owner -- and either declaration means the payload has to be there.  Asking
    only the LFM name is how a GLM request would have passed the roster check
    and then been refused (or worse, checked against nothing) one step later.

    ``shared_source`` is the split request: the source containers live in ONE
    file of their own, so this roster no longer carries them and
    :func:`shared_source_roster` is what the source file is checked against.
    The legacy LFM request has no source file and is unchanged key for key.
    """
    names = {f"{phase}.{key}" for phase in PHASES for key in TENSOR_KEYS}
    names.update(f"rendered_weight/{member['unit']}" for member in members)
    if not shared_source:
        names.update(f"source_weight/{member['unit']}" for member in members)
    protocol = routing["source_protocol"]
    if protocol.get("selection_bias") is not None or protocol.get("correction_bias") is not None:
        names.add("routing_bias")
    return names


def shared_source_roster(members):
    """The keys the ONE shared source container must carry, one per member."""
    return {f"source_weight/{member['unit']}" for member in members}


@contextmanager
def open_shared_source(path):
    """Read one shared CPU source container, one member at a time.

    The source tensors are the WHOLE container per member, and the only two
    things the harness does with them are CPU facts: re-derive the wire's
    sealed ``identity["source"]`` and frame the member's declared geometry.
    Copying a layer's source to the device to hash it back is redundant work,
    and a per-rank, per-rate request that carries the whole source in its own
    GPU tensor file duplicates it once for every rate and every rank.

    ``safe_open`` is the format's own reader and it is opened once here; one
    member is materialized per ``read`` and the process holds that unit rather
    than the file.  This is not a cache: nothing is retained between reads, and
    the handle is closed with the context.
    """
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        yield SharedSourceFile(keys=frozenset(handle.keys()),
                               read=lambda unit: handle.get_tensor(f"source_weight/{unit}"))


@dataclasses.dataclass(frozen=True)
class SharedSourceFile:
    """One opened shared source container: its roster and a per-unit reader."""

    keys: frozenset
    read: object


def validate_shared_source(source, members):
    """The shared file carries exactly this owner's members, and nothing else."""
    expected = frozenset(shared_source_roster(members))
    if source.keys != expected:
        missing = sorted(expected - source.keys)
        extra = sorted(source.keys - expected)
        raise ValueError(
            f"shared source roster is not this owner's members (missing {missing[:2]}, "
            f"extra {extra[:2]})")
    return source


def _require_source_tensor(tensor):
    """The shared source arrives on the CPU; a legacy request keeps it on CUDA.

    Both are accepted because the two request shapes are different inputs, not
    two device policies for one input: the shared file is read on the host, and
    a legacy monolithic request is already resident on the compute device.
    Either way the tensor is the container's own bf16 2-D bytes.
    """
    import torch
    if (tensor.device.type not in ("cpu", "cuda") or tensor.dtype != torch.bfloat16
            or tensor.ndim != 2):
        raise ValueError("source container must be an actual 2-D BF16 tensor on the CPU or device")


def release_verification_tensors(tensors, members):
    """Drop the source/render PROOF tensors once every member is qualified.

    ``prepare_native_moe_operator`` verifies each wire against the actual
    source slice and each container against this rank's own render, and after
    that neither tensor is read again: the owner holds the loaded wire
    containers, the phases hold their own inputs and reference outputs, and the
    captured routing bias is the layer's.  Keeping the verification population
    alive through the timed measurement would charge every benchmark for the
    renders it only had to prove.

    Nothing here is a claim about the owner: the caller's own identity check
    (``dense._native_tensors``) is what establishes the owner's bytes did not
    move.  This returns the evidence of what was dropped, so a receipt can say
    what the process released and what it kept.
    """
    dropped = {"tensors": [], "bytes": 0}
    for kind in ("source_weight/", "rendered_weight/"):
        for member in members:
            key = kind + member["unit"]
            value = tensors.pop(key, None)
            if value is None:
                continue
            dropped["tensors"].append(key)
            dropped["bytes"] += value.numel() * value.element_size()
    dropped["tensors"].sort()
    return {"scope": "source and render verification tensors released after qualification",
            "dropped_bytes": dropped["bytes"], "dropped_tensors": len(dropped["tensors"]),
            "retained": sorted(tensors)}


def validate_panel(panel):
    """Check the independently frozen whole-owner join before CUDA execution."""
    source_fields = ("source_execution", "source_execution_qualification_sha256")
    optional = source_fields if isinstance(panel, dict) and any(key in panel for key in source_fields) else ()
    if isinstance(panel, dict) and "reference_served_quantizer" in panel:
        optional += ("reference_served_quantizer",)
    if isinstance(panel, dict) and "source_acquisition" in panel:
        optional += ("source_acquisition",)
        if (not isinstance(panel["source_acquisition"],dict)
                or panel["source_acquisition"].get("dev_uncertified") is not True):
            raise ValueError("source acquisition must retain its DEV uncertified scope")
    raw = isinstance(panel, dict) and panel.get("schema") == RAW_PANEL_SCHEMA
    cost_fields = () if raw else ("cost_sha256", "probe_identity_sha256")
    dense._fields(panel, ("schema", "unit", "format", "shape", "members", "profile_role_order",
        "routing", "routing_capture_sha256", "source_sha256", "calibration_sha256", *cost_fields,
        "probe_scope", "runtime_binding", "execution", "runtime", "native_tensors_sha256",
        "scheme_sha256", "config_sha256", "serving_config_sha256", "workspace", "workspace_sha256",
        "numerics", "phases", *optional), "panel")
    if any(key in panel for key in source_fields):
        source = panel["source_execution"]
        dense._fields(source, ("schema", "modules"), "source execution")
        if (source["schema"] != "prismaquant.joint_aura.source_execution.v1"
                or not isinstance(source["modules"], dict) or "" not in source["modules"]):
            raise ValueError("source execution requires the explicit root configuration")
        for path, selectors in source["modules"].items():
            if (not isinstance(path, str) or "\0" in path or not isinstance(selectors, dict)
                    or not selectors or set(selectors) - {"attention", "experts"}):
                raise ValueError("source execution module/selectors are malformed")
            if any(value is not None and not isinstance(value, (str, dict)) for value in selectors.values()):
                raise ValueError("source execution selector must be a string, mapping or null")
        try:
            dense.identity_sha256(source)
        except (TypeError, ValueError) as exc:
            raise ValueError("source execution must contain finite JSON values") from exc
        qualification = panel["source_execution_qualification_sha256"]
        if qualification is not None:
            dense._sha(qualification, "source execution qualification")
    if panel["schema"] not in (PANEL_SCHEMA, RAW_PANEL_SCHEMA):
        raise ValueError("whole MoE panel schema unsupported")
    if not isinstance(panel["format"], str) or not panel["format"]:
        raise ValueError("whole MoE panel must name the one format its owner holds")
    if not isinstance(panel["unit"], str) or not panel["unit"]:
        raise ValueError("whole owner unit is missing")
    shape = validate_shape(panel["shape"])
    validate_execution(panel["execution"], panel["profile_role_order"], shape=shape)
    validate_member_order(panel["members"], shape)
    validate_routing(panel["routing"], glm=is_glm_geometry(shape))
    for key in ("routing_capture_sha256", "source_sha256", "calibration_sha256", *cost_fields,
                "native_tensors_sha256", "scheme_sha256", "config_sha256",
                "serving_config_sha256", "workspace_sha256"):
        dense._sha(panel[key], key)
    scope = panel["probe_scope"]
    if scope is not None:
        dense._fields(scope, ("schema", "parent_calibration_sha256", "subset_calibration_sha256",
                              "sample_indices", "scope"), "probe scope")
        if (scope["schema"] != "prismaquant.native_probe_subset.v1"
                or scope["scope"] != "first_sequence_integration_screen"
                or dense.identity_sha256(scope["sample_indices"]) != dense.identity_sha256([0])
                or scope["subset_calibration_sha256"] != panel["calibration_sha256"]):
            raise ValueError("probe subset scope differs from the explicit first-sequence screen")
        for key in ("parent_calibration_sha256", "subset_calibration_sha256"):
            dense._sha(scope[key], key)
    binding = panel["runtime_binding"]
    identity_key = "member_execution_identity_sha256" if raw else "member_operator_identity_sha256"
    dense._fields(binding, ("member_formats", identity_key, "member_shapes", "operator_route"), "runtime binding")
    names = {member["unit"] for member in panel["members"]}
    for key in ("member_formats", identity_key, "member_shapes"):
        if not isinstance(binding[key], dict) or set(binding[key]) != names:
            raise ValueError("runtime binding must include exactly every original member")
    for member in panel["members"]:
        dense._fields(member, ("unit", "expert", "role", "format", "shape", "source_weight",
                               "rendered_weight", "activation", "wire"), "panel member")
        # The member's `shape` is its SOURCE container's, which is the module's
        # at every world; the rank's own cut is the `runtime_binding`'s
        # separate statement (`member_shapes`), which `_check_prepared` reads
        # against the plan.  A name is accepted in either vocabulary -- the
        # harness's role spelling or the projection the producer wrote -- and
        # the role is resolved through the loader's own table.
        declared = _declared_member_shape(shape, member["role"])
        geometry = _member_shape(shape, member["role"])
        if (member["unit"] not in member_unit_spellings(panel["unit"], member["expert"], member["role"])
                or member["shape"] != declared
                or binding["member_shapes"][member["unit"]] != geometry
                or binding["member_formats"][member["unit"]] != panel["format"]):
            raise ValueError("member name/shape/format differs from its explicit owner role")
        dense._sha(binding[identity_key][member["unit"]], "member identity")
        if raw:
            identity = {"qname": member["unit"], **{key: member[key] for key in
                ("format", "source_weight", "rendered_weight", "activation")}}
            if dense.identity_sha256(identity) != binding[identity_key][member["unit"]]:
                raise ValueError("raw member execution identity differs")
        tensor_record(member["source_weight"], declared, ("torch.bfloat16",), "source_weight")
        tensor_record(member["rendered_weight"], geometry, ("torch.bfloat16",), "rendered_weight")
        activation = member["activation"]
        if activation.get("clip_enabled") is not False:
            raise ValueError("whole MoE refuses clipped member activations")
        scale = activation.get("input_global_scale")
        if owner_wire(shape)["family"] == "TESSERA_NVFP4":
            if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("whole A4 MoE requires executed positive member scales")
            stage = "w2" if member["role"] == "w2" else "w13"
            peers = [m["activation"]["input_global_scale"] for m in panel["members"]
                     if ("w2" if m["role"] == "w2" else "w13") == stage]
            if any(value != scale for value in peers):
                raise ValueError("whole A4 MoE member scales differ within the executed stage")
        elif scale is not None:
            raise ValueError("dynamic/identity MoE must not carry static activation scales")
        wire = member["wire"]
        dense._fields(wire, ("blob_sha256", "blob_bytes", "record"), "member wire")
        dense._sha(wire["blob_sha256"], "member wire")
        dense._integer(wire["blob_bytes"], "member wire bytes")
        if wire["record"]["blob_sha256"] != wire["blob_sha256"] or wire["record"]["blob_bytes"] != wire["blob_bytes"]:
            raise ValueError("member wire record differs from wire identity")
    workspace = panel["workspace"]
    dense._fields(workspace, ("schema", "owner", "num_ubatches", "num_lanes", "locked", "slots", "resident_bytes"), "workspace")
    if (workspace["schema"] != WORKSPACE_SCHEMA or workspace["owner"] != "vllm.WorkspaceManager"
            or workspace["locked"] is not True or any(type(workspace[k]) is not int or workspace[k] != 1
                for k in ("num_ubatches", "num_lanes")) or not isinstance(workspace["slots"], list)
            or dense.identity_sha256(workspace) != panel["workspace_sha256"]):
        raise ValueError("workspace is not the frozen single-lane runtime owner")
    dense._integer(workspace["resident_bytes"], "workspace bytes", 0)
    for index, slot in enumerate(workspace["slots"]):
        if type(slot.get("index")) is not int or slot["index"] != index:
            raise ValueError("workspace slots are missing or reordered")
        if slot == {"index": index, "allocation": None}:
            continue
        dense._fields(slot, ("index", "shape", "dtype", "device", "storage_bytes", "logical_bytes", "stride", "storage_offset"), "workspace slot")
        if slot["device"] != "cuda:0" or len(slot["shape"]) != len(slot["stride"]):
            raise ValueError("workspace device/geometry unsupported")
        for n in (*slot["shape"], *slot["stride"], slot["storage_bytes"], slot["logical_bytes"], slot["storage_offset"]):
            dense._integer(n, "workspace dimension", 0)
    runtime = panel["runtime"]
    if (runtime.get("schema") != RUNTIME_SCHEMA
            or dense.identity_sha256(runtime.get("execution")) != dense.identity_sha256(owner_execution(shape))):
        raise ValueError("runtime manifest differs from whole MoE execution")
    # This owner's own output reduction, and that it is inside the priced
    # region.  A panel that priced a partial sum, or that left the collective
    # out of the timed call, is a different measurement with the same name.
    world = int(runtime["execution"]["tensor_parallel"])
    collective = runtime.get("collective")
    dense._fields(collective, ("op", "site", "required_by_this_owner",
        "runtime_declares_skip_final_all_reduce", "world_size"), "runtime collective")
    if (collective["op"] != RUNTIME_COLLECTIVE_OP or collective["site"] != RUNTIME_COLLECTIVE_SITE
            or type(collective["required_by_this_owner"]) is not bool
            or collective["required_by_this_owner"] != (world > 1)
            or type(collective["world_size"]) is not int or collective["world_size"] != world
            or collective["runtime_declares_skip_final_all_reduce"] is not False):
        raise ValueError("runtime collective differs from this owner's own reduction")
    dense._fields(panel["numerics"], ("atol", "rtol"), "numerics")
    for key, value in panel["numerics"].items():
        dense._number(value, key)
    dense._fields(panel["phases"], PHASES, "phases")
    wire = owner_wire(shape)
    panel_pairs = owner_launch_pairs(wire)
    for phase, item in panel["phases"].items():
        dense._fields(item, ("m", *TENSOR_KEYS, "transport", "expected_route"), phase)
        dense._integer(item["m"], phase + ".m")
        for key in TENSOR_KEYS:
            width = shape["top_k"] if key in ("topk_ids", "topk_weights") else shape["hidden_size"]
            dtype = panel["routing"][key + "_dtype"] if key in ("input", "topk_ids", "topk_weights") else "torch.bfloat16"
            tensor_record(item[key], [item["m"], width], (dtype,), phase + "." + key)
        dense._fields(item["transport"], ("topk_ids", "topk_weights"), "transport")
        for key, record in item["transport"].items():
            dense._fields(record, ("source", "supplied", "operation"), "transport record")
            allowed = ("torch.int32", "torch.int64") if key == "topk_ids" else ("torch.bfloat16", "torch.float32")
            tensor_record(record["source"], item[key]["shape"], allowed, "captured routing source")
            operation = "identity" if record["source"]["dtype"] == record["supplied"]["dtype"] else "lossless_dtype_conversion"
            if (record["supplied"] != item[key] or record["operation"] != operation
                    or operation == "identity" and record["source"] != record["supplied"]):
                raise ValueError("phase transport does not preserve captured routing identity")
        route = item["expected_route"]
        dense._fields(route, dense.ROUTE_KEYS, "route")
        symbol_base = census_symbol_base(route["symbol"]) if isinstance(route["symbol"], str) else None
        if (route["kind"] != "moe" or route["policy"] != wire["policy"]
                or route["contract"] != wire["activation_contract"]
                or not isinstance(route["symbol"], str)
                or (symbol_base, route["decoder"])
                not in panel_pairs
                or route["symbol"] == str(symbol_base) + ":"
                or binding["operator_route"] not in (
                    (json.dumps(route, sort_keys=True, separators=(",", ":"), allow_nan=False),)
                    if raw else (route["symbol"], json.dumps(route, sort_keys=True,
                        separators=(",", ":"), allow_nan=False)))):
            raise ValueError("route differs from native whole MoE binding")
    if panel["phases"]["prefill"]["expected_route"] != panel["phases"]["decode"]["expected_route"]:
        raise ValueError("whole MoE phases must use the same resident route")
    return json.loads(json.dumps(panel, allow_nan=False))


def _check_phase_tensors(panel, phase_tensors):
    validate_phase_values(phase_tensors, panel["shape"], panel["routing"], require_references=True)
    for phase in PHASES:
        for key, value in phase_tensors[phase].items():
            if dense.tensor_identity(value) != panel["phases"][phase][key]:
                raise ValueError(phase + ": actual " + key + " differs from independent panel")
        for key in ("topk_ids", "topk_weights"):
            validate_transport(panel["phases"][phase]["transport"][key], phase_tensors[phase][key], key=key)


def _check_prepared(prepared, panel):
    dense._require_eager_context()
    operator, owner = prepared["operator"], prepared["owner"]
    verify_owner_topology(owner)
    layer = owner.layer
    execution = panel["runtime"]["execution"]
    if int(prepared["distributed"]["world_size"]) != int(execution["tensor_parallel"]):
        raise ValueError("prepared world size differs from the panel's execution record")
    bind_owner_rank(prepared["distributed"])
    if prepared["runtime"] != panel["runtime"] or dense.observe_arithmetic() != panel["runtime"]["arithmetic"]:
        raise ValueError("actual runtime/arithmetic differs from independent panel")
    dense._check_native_library_scope(panel["runtime"])
    for key in ("shape", "routing", "profile_role_order", "routing_capture_sha256", "serving_config_sha256"):
        if operator[key] != panel[key]:
            raise ValueError("native " + key + " differs from independent panel")
    for key in ("native_tensors", "scheme", "config"):
        if dense.identity_sha256(operator[key]) != panel[key + "_sha256"]:
            raise ValueError("native " + key + " identity differs from independent panel")
    if dense._native_tensors(layer) != operator["native_tensors"] or _native_config(layer) != operator["config"]:
        raise ValueError("native expert state/configuration changed after preparation")
    if layer.tessera_mode != "resident" or layer.quant_method.is_monolithic:
        raise ValueError("native execution changed from resident modular MoE")
    expected_members = [{**{key: member[key] for key in ("unit", "expert", "role", "format", "shape", "source_weight", "rendered_weight")},
                         "wire_sha256": member["wire"]["blob_sha256"],
                         "wire_record_sha256": dense.identity_sha256(member["wire"]["record"])} for member in panel["members"]]
    if owner_wire(panel["shape"])["family"] == "TESSERA_NVFP4":
        for expected, member in zip(expected_members, panel["members"]):
            expected["input_global_scale"] = member["activation"]["input_global_scale"]
    if operator["members"] != expected_members:
        raise ValueError("native original-wire members differ from independent panel")
    # The member map is the producer's plan's answer for this rank; the panel's
    # `member_shapes` is the consumer's independent statement of what this rank
    # holds.  They are two repositories' answers to one question, so a
    # disagreement is refused here rather than reconciled downstream.
    binding = panel["runtime_binding"]
    for entry in operator.get("member_map", ()):
        if entry["rank_local_shape"] != binding["member_shapes"].get(entry["unit"]):
            raise ValueError(
                f"{entry['unit']}: the rank-local slice this rank plans to load is "
                f"{entry['rank_local_shape']} and the panel declares this rank's member "
                f"{binding['member_shapes'].get(entry['unit'])}")
    workspace, pointers = observe_workspace()
    if workspace != panel["workspace"] or pointers != prepared["workspace_pointers"]:
        raise ValueError("runtime workspace layout or process storage changed after preparation")
    for phase in PHASES:
        if operator["phases"][phase]["transport"] != panel["phases"][phase]["transport"]:
            raise ValueError("native routing transport differs from independent panel")
        if operator["declared_route"] != panel["phases"][phase]["expected_route"]:
            raise ValueError("native backend differs from independent panel")


def measure_prepared_operator(prepared, panel, phase_tensors, *, warmup_iterations, iterations,
                              resource_collector=None):
    """Gate BOTH phases/QDQ before any timings; retain explicit resource gaps."""
    import torch
    from tessera.serving.telemetry import read_route
    panel = validate_panel(panel)
    dense._integer(warmup_iterations, "warmup_iterations")
    dense._integer(iterations, "iterations", 3)
    dense._fields(phase_tensors, PHASES, "phase tensors")
    _check_phase_tensors(panel, phase_tensors)
    _check_prepared(prepared, panel)
    distributed = prepared["distributed"]
    if bind_owner_rank(distributed) != (int(distributed["rank"]), int(distributed["world_size"])):
        raise ValueError("the live group moved under a prepared owner")
    owner = prepared["owner"]
    layer = owner.layer
    observations, resource_phases = {}, {}
    with torch.inference_mode():
        for phase in PHASES:
            tensors, expected = phase_tensors[phase], panel["phases"][phase]
            _check_phase_tensors(panel, phase_tensors)
            x = tensors["input"]
            qdq = dense.represented_native_input(layer, x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            # Counted at the runner's own callsite during THIS apply.  A world
            # above one must show exactly one reduction and a world of one
            # must show none, either way from what ran rather than what the
            # config intended.
            with observe_output_collective() as collective_calls:
                output = apply_whole(owner, tensors)
            torch.cuda.synchronize()
            collective = agree_output_across_ranks(output, distributed=distributed,
                                                   where=phase + " routed output")
            expected_calls = 1 if int(distributed["world_size"]) > 1 else 0
            if len(collective_calls) != expected_calls:
                raise ValueError(
                    f"{phase}: the runtime's own output reduction ran "
                    f"{len(collective_calls)} time(s) and this owner needs {expected_calls} at "
                    f"world size {distributed['world_size']}")
            collective["callsite_calls"] = len(collective_calls)
            peak = max(0, torch.cuda.max_memory_allocated() - before)
            route = read_route(layer)
            wanted = expected["expected_route"]
            if (not isinstance(route, dict) or any(route.get(k) != v for k, v in wanted.items())
                    or route.get("state") != "served" or route.get("reason") is not None
                    or route.get("shape")
                    != "M" + str(expected["m"]) + ":" + owner_route_shape(panel["shape"])):
                raise ValueError(f"{phase}: actual route differs from independent panel")
            qdq_error = dense.compare_tensors(qdq, tensors["reference_qdq"], **panel["numerics"])
            error = dense.compare_tensors(output, tensors["reference_output"], **panel["numerics"])
            if not bool(torch.isfinite(x).all()):
                for record in (qdq_error, error):
                    record.update(status="failed", finite=False)
            observations[phase] = {"m": expected["m"], "input": dense.tensor_identity(x),
                "topk_ids": dense.tensor_identity(tensors["topk_ids"]),
                "topk_weights": dense.tensor_identity(tensors["topk_weights"]),
                "transport": expected["transport"],
                "reference_qdq": dense.tensor_identity(tensors["reference_qdq"]), "qdq": dense.tensor_identity(qdq),
                "qdq_numerics": qdq_error, "reference_output": dense.tensor_identity(tensors["reference_output"]),
                "output": dense.tensor_identity(output), "route": route, "numerics": error,
                "collective": collective, "measurement": None}
            resource_phases[phase] = {"input_bytes": x.untyped_storage().nbytes(),
                "output_bytes": output.untyped_storage().nbytes(), "torch_peak_increment_bytes": peak}
            del output, qdq
            _check_phase_tensors(panel, phase_tensors)
        passed = all(observations[p][key]["status"] == "passed" for p in PHASES for key in ("numerics", "qdq_numerics"))
        if passed:
            _check_prepared(prepared, panel)
            for phase in PHASES:
                _check_prepared(prepared, panel)
                _check_phase_tensors(panel, phase_tensors)
                if resource_collector is None:
                    observations[phase]["measurement"] = dense.time_apply(
                        lambda phase=phase: apply_whole(owner, phase_tensors[phase]),
                        warmup_iterations=warmup_iterations, iterations=iterations)
                else:
                    # Warm the allocator with real applies, but do not price
                    # calls while CUPTI memory/API collection is active.
                    for _ in range(warmup_iterations):
                        apply_whole(owner, phase_tensors[phase])
                    torch.cuda.synchronize()
                _check_prepared(prepared, panel)
                _check_phase_tensors(panel, phase_tensors)
                observed = read_route(layer)
                if observed != observations[phase]["route"]:
                    raise ValueError(f"{phase}: native route changed during timing")
            if resource_collector is not None:
                for phase in PHASES:
                    _check_prepared(prepared, panel)
                    _check_phase_tensors(panel, phase_tensors)
                    output, allocation = resource_collector.observe_apply(
                        lambda phase=phase: apply_whole(owner, phase_tensors[phase]),
                        phase, device=phase_tensors[phase]["input"].device.index)
                    error = dense.compare_tensors(output, phase_tensors[phase]["reference_output"], **panel["numerics"])
                    if error["status"] != "passed" or read_route(layer) != observations[phase]["route"]:
                        raise ValueError(f"{phase}: resource invocation numerical/route mismatch")
                    resource_phases[phase]["torch_observation"] = allocation
                    resource_phases[phase]["numerics"] = error
                    del output
                    _check_prepared(prepared, panel)
                    _check_phase_tensors(panel, phase_tensors)
        _check_prepared(prepared, panel)
    status = ("resources_observed" if resource_collector is not None else "timing_admissible") if passed else "numerical_refused"
    # Derived from the counted callsite, never from the config's intent: a
    # receipt may only say its samples include the output collective when the
    # runtime actually reduced on every phase it priced.
    observed_inclusion = passed and all(
        observations[phase].get("collective", {}).get("callsite_calls") == 1 for phase in PHASES)
    return {"schema": RAW_RECEIPT_SCHEMA if panel["schema"] == RAW_PANEL_SCHEMA else RECEIPT_SCHEMA, "status": status,
            "panel": panel, "panel_sha256": dense.identity_sha256(panel), "runtime": prepared["runtime"],
            "runtime_sha256": dense.identity_sha256(prepared["runtime"]), "operator": prepared["operator"],
            "latency_scope": {"kind": "one_whole_owner_apply", "per_rank": True,
                "includes_output_collective": observed_inclusion,
                "collective_callsite": RUNTIME_COLLECTIVE_SITE,
                "collective_calls_per_phase": {
                    phase: observations[phase].get("collective", {}).get("callsite_calls")
                    for phase in PHASES},
                "collective_evidence": "counted at the runtime runner's own imported symbol "
                                       "during the priced apply, and required to be 1 at a "
                                       "world above one and 0 at a world of one",
                "collective": prepared["runtime"]["collective"]["op"],
                "never": "a sum of leaf timings, or a local matmul priced as the module"},
            "phases": observations, "resources": {"status": "incomplete", "scope": "torch_allocator_observation",
                "rank": int(prepared["distributed"]["rank"]),
                "world_size": int(prepared["distributed"]["world_size"]), "peers": None,
                "resident_bytes": dense._resident_bytes(layer), "phases": resource_phases,
                "workspace_resident_bytes": prepared["workspace"]["resident_bytes"],
                "workspace_sha256": dense.identity_sha256(prepared["workspace"]),
                **operator_context_scope(prepared["operator"]["serving_config"]),
                "unknown": ["native_and_library_scratch_outside_torch_allocator", "fixed_and_full_model_resources"]}}


def time_after_resource_collection(prepared, panel, phase_tensors, receipt, *, collector,
                                   warmup_iterations, iterations):
    """Price only after allocation profiling is closed and its bound passed."""
    from tessera.serving.telemetry import read_route
    if not collector._finished:
        raise ValueError("resource collector must be closed before decision timing")
    if (receipt["status"] != "resources_observed"
            or receipt["resources"]["status"] != "complete_operator_bound"):
        raise ValueError("complete operator resource bounds required before decision timing")
    if receipt["panel_sha256"] != dense.identity_sha256(panel):
        raise ValueError("timing panel differs from resource panel")
    import torch
    with torch.inference_mode():
        for phase in PHASES:
            _check_prepared(prepared, panel)
            _check_phase_tensors(panel, phase_tensors)
            receipt["phases"][phase]["measurement"] = dense.time_apply(
                lambda phase=phase: apply_whole(prepared["owner"], phase_tensors[phase]),
                warmup_iterations=warmup_iterations, iterations=iterations)
            _check_prepared(prepared, panel)
            _check_phase_tensors(panel, phase_tensors)
            if read_route(prepared["owner"].layer) != receipt["phases"][phase]["route"]:
                raise ValueError(f"{phase}: native route changed during decision timing")
    receipt["status"] = "timing_admissible"
    receipt["timing_scope"] = "cuda_events_after_resource_collector_stop"
    return receipt


attach_resource_trace = dense.attach_resource_trace


def per_rank_resource_identity(receipt, distributed):
    """This rank's resource bound, plus every other rank's, or a refusal.

    A collector measures one process.  A whole-owner resource claim is
    therefore per RANK, and a run that priced its own rank's bound and called
    it the operator's would be claiming a number it never saw.  The peers are
    gathered, not assumed, and their identities are carried in the receipt.
    """
    world = int(distributed["world_size"])
    record = {"rank": int(distributed["rank"]), "world_size": world,
              "bound_sha256": dense.identity_sha256(receipt["resources"])}
    if world == 1:
        return {"self": record, "peers": []}
    import torch
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, record)
    if any(not isinstance(entry, dict) or "rank" not in entry for entry in gathered):
        raise ValueError("a peer returned no resource identity")
    peers = sorted((entry for entry in gathered if entry["rank"] != record["rank"]),
                   key=lambda entry: entry["rank"])
    if [entry["rank"] for entry in peers] != [r for r in range(world) if r != record["rank"]]:
        raise ValueError(
            "a whole-owner resource claim at a world above one requires every rank's own "
            "bound; this group returned " + repr([entry.get("rank") for entry in gathered]))
    return {"self": record, "peers": peers}


def profile_prepared_operator(prepared, panel, phase_tensors, *, output_prefix,
                              warmup_iterations, iterations):
    """Separate-process profiling evidence; never a resource or price receipt."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    gate = measure_prepared_operator(prepared, panel, phase_tensors,
        warmup_iterations=warmup_iterations, iterations=iterations)
    result = {"schema": "tessera.native_moe_profile.v1", "status": "numerical_refused",
              "panel_sha256": gate["panel_sha256"], "runtime_sha256": gate["runtime_sha256"],
              "scope": "separate_process_torch_profiler_replay_not_resource_or_price_receipt",
              "phases": {}}
    if gate["status"] != "timing_admissible":
        return result
    for phase in PHASES:
        # Both phases already passed the strict unprofiled gate. Profiler
        # instrumentation may map extra libraries of its own after entry.
        if dense._native_tensors(prepared["owner"].layer) != prepared["operator"]["native_tensors"]:
            raise ValueError("native tensors changed before profiling")
        if dense.observe_arithmetic() != panel["runtime"]["arithmetic"]:
            raise ValueError("arithmetic changed before profiling")
        _check_phase_tensors(panel, phase_tensors)
        with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                             record_shapes=True, profile_memory=True) as prof:
            output = apply_whole(prepared["owner"], phase_tensors[phase])
            torch.cuda.synchronize()
        numerics = dense.compare_tensors(output, phase_tensors[phase]["reference_output"], **panel["numerics"])
        if numerics["status"] != "passed":
            raise ValueError(f"{phase}: profiled invocation failed numerical gate")
        del output
        _check_phase_tensors(panel, phase_tensors)
        events = prof.key_averages()
        kernels = [{"name": e.key, "calls": e.count, "self_device_us": e.self_device_time_total}
                   for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        if not kernels or sum(e["self_device_us"] for e in kernels) <= 0:
            raise ValueError(f"{phase}: profiler recorded no CUDA kernel work")
        trace = Path(str(output_prefix) + f".{phase}.trace.json")
        prof.export_chrome_trace(str(trace))
        result["phases"][phase] = {"numerics": numerics, "qdq_numerics": gate["phases"][phase]["qdq_numerics"],
            "kernels": sorted(kernels, key=lambda row: -row["self_device_us"]),
            "cpu": [{"name": e.key, "calls": e.count, "self_cpu_us": e.self_cpu_time_total}
                    for e in sorted(events, key=lambda e: -e.self_cpu_time_total)
                    if e.device_type == torch.autograd.DeviceType.CPU][:20],
            "trace_file": trace.name, "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest()}
    result["status"] = "profiled"
    result["instrumentation_libraries"] = sorted(
        {str(path) for path in dense._mapped_shared_libraries()} - set(panel["runtime"]["native_libraries"]))
    return result



def main(argv=None):
    """Explicit artifact transport; preflight never silently becomes a panel."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--panel", type=Path, help="independent frozen panel; omit only with --prepare")
    parser.add_argument("--prepare", action="store_true", help="emit untimed native/runtime facts for panel preparation")
    parser.add_argument("--profile", action="store_true", help="separate-process Torch profiler replay; no resource collector or price receipt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warmup-iterations", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--resource-library", type=Path, help="CUPTI collector built before this fresh process starts")
    from experiments.routed_owner_observation import ARMS, Observation
    parser.add_argument("--owner-retirement-arm", choices=ARMS)
    parser.add_argument("--owner-retirement-run", help="Launch ID shared by both ranks of one arm.")
    args = parser.parse_args(argv)
    if bool(args.owner_retirement_arm) != bool(args.owner_retirement_run):
        parser.error("Supply the owner retirement arm and launch ID together.")
    observation = Observation(args.owner_retirement_arm) if args.owner_retirement_arm else None
    if args.prepare == (args.panel is not None):
        parser.error("supply exactly one of --prepare or --panel")
    if args.profile and args.prepare:
        parser.error("--profile requires --panel")
    request = json.loads(args.request.read_text())
    request_optional = {"distributed", "research_selected_moe", "source_path"} & set(request)
    dense._fields(request, ("schema", "unit", "members", "shape", "routing", "execution", "runtime_image",
        "tensors_path", "profile_role_order", "routing_capture_sha256", "phases", "serving_config_path",
        *request_optional), "request")
    if request["schema"] != REQUEST_SCHEMA:
        raise ValueError("native request schema unsupported")
    # The owner's own geometry decides its world, its route and its recipe; all
    # three are resolved before anything is loaded, and a mismatch between the
    # request's explicit blocks and that geometry is a refusal here rather
    # than a surprise at construction.
    request_shape = validate_shape(request["shape"])
    request_wire = owner_wire(request_shape)
    request_execution = owner_execution(request_shape)
    if dense.identity_sha256(request["execution"]) != dense.identity_sha256(request_execution):
        raise ValueError("request execution record differs from this geometry's own")
    request_distributed = owner_distributed(request_shape, request.get("distributed"))
    if observation is not None and (request_execution["tensor_parallel"] != 2 or
                                    request_wire["family"] != "TESSERA_FP8"):
        parser.error("Owner retirement observation requires the FP8 TP2 path.")
    request_selected = owner_research_selected(request_shape, request_wire,
                                               request.get("research_selected_moe"))
    def artifact(key):
        path = Path(request[key])
        return path if path.is_absolute() else args.request.parent / path
    protected = {args.request.resolve(), *(artifact(key).resolve() for key in
                  ("serving_config_path", "tensors_path", "source_path") if key in request)}
    for member in request["members"]:
        for key in ("wire_path", "wire_record_path"):
            path = Path(member[key])
            protected.add((path if path.is_absolute() else args.request.parent / path).resolve())
    if args.panel is not None:
        protected.add(args.panel.resolve())
    if args.out.resolve() in protected:
        raise ValueError("receipt output would overwrite an input artifact")
    if args.profile and any(Path(str(args.out) + f".{phase}.trace.json").resolve() in protected for phase in PHASES):
        raise ValueError("profile output would overwrite an input artifact")
    collector = None
    collector_finished = False
    collector_library_sha256 = None
    profiling_library = None
    trace_path = args.out.with_suffix(args.out.suffix + ".memory.json")
    if args.resource_library:
        protected.add(args.resource_library.resolve())
        if trace_path.resolve() in protected or args.out.resolve() in protected:
            raise ValueError("resource output would overwrite an input artifact")
        from experiments.native_operator_resources import NativeMemoryCollector
        if args.profile:
            # Load the exact observer binary for runtime identity, but never
            # register its CUPTI callbacks while Kineto owns collection.
            import ctypes
            profiling_library = ctypes.CDLL(str(args.resource_library.resolve(strict=True)))
            collector_library_sha256 = hashlib.sha256(args.resource_library.read_bytes()).hexdigest()
        else:
            collector = NativeMemoryCollector(args.resource_library)
            collector_library_sha256 = collector.library_sha256
    observation_path = args.out.with_suffix(args.out.suffix + ".owner-retirement.json")
    if observation is not None and observation_path.resolve() in protected:
        raise ValueError("Owner retirement output would overwrite an input artifact.")
    def run():
        nonlocal collector_finished
        from safetensors.torch import load_file
        # One shared source container (optional) is the split request: the
        # source is a CPU artifact read one member at a time, and this file
        # carries the renders, the captured bias and the phase tensors.  A
        # legacy monolithic request names only tensors_path and is unchanged.
        shared_source_path = request.get("source_path")
        if observation is not None:
            import torch
            observation.sample("before_load", torch.cuda, torch.cuda.current_device())
        tensors = load_file(str(artifact("tensors_path")), device="cuda")
        phase_tensors = {phase: {key: tensors[f"{phase}.{key}"] for key in TENSOR_KEYS} for phase in PHASES}
        expected_names = request_tensor_roster(request["routing"], request["members"],
                                              shared_source=shared_source_path is not None)
        if set(tensors) != expected_names:
            raise ValueError("request safetensors roster differs from the complete routed owner"
                             if shared_source_path is None else
                             "render/phase tensor roster differs from the complete routed owner")
        member_inputs = []
        for member in request["members"]:
            dense._fields(member, ("unit", "expert", "role", "format", "wire_path", "wire_record_path"), "request member")
            def member_path(key):
                path = Path(member[key])
                return path if path.is_absolute() else args.request.parent / path
            member_inputs.append({**{key: member[key] for key in ("unit", "expert", "role", "format")},
                "blob": member_path("wire_path").read_bytes(),
                "record": json.loads(member_path("wire_record_path").read_text())})
        dense._fields(request["phases"], PHASES, "request phases")
        for phase in PHASES:
            dense._fields(request["phases"][phase], ("transport",), "request phase")

        def prepare(source_reader=None):
            return prepare_native_moe_operator(member_inputs,
                {key: value for key, value in tensors.items()
                 if key.startswith(("source_weight/", "rendered_weight/"))},
                phase_tensors, unit=request["unit"], shape=request["shape"], routing=request["routing"],
                runtime_image=request["runtime_image"], execution=request["execution"],
                profile_role_order=request["profile_role_order"], serving_config=serving_config,
                routing_capture_sha256=request["routing_capture_sha256"],
                routing_bias=tensors.get("routing_bias"),
                phase_transport={phase: request["phases"][phase]["transport"] for phase in PHASES},
                warmup_iterations=args.warmup_iterations, selected=request_selected,
                distributed=request_distributed, source_reader=source_reader, observation=observation)

        if shared_source_path is None:
            prepared = prepare()
        else:
            with open_shared_source(artifact("source_path")) as source:
                validate_shared_source(source, request["members"])
                prepared = prepare(source.read)
        # Qualification is over: the source containers and the renders were read
        # to prove the wires, not to serve, so releasing them here keeps the
        # verification temporaries out of the timed measurement.  The owner's
        # own bytes are re-checked below and again by the priced path.
        released = release_verification_tensors(tensors, request["members"])
        native_after_release = dense._native_tensors(prepared["owner"].layer)
        if native_after_release != prepared["operator"]["native_tensors"]:
            raise ValueError("releasing the verification tensors changed the native owner")
        if observation is not None:
            del member_inputs
            observation.sample("after_verification", torch.cuda, torch.cuda.current_device())
        if collector_library_sha256 is not None:
            prepared["runtime"]["resource_collector"] = {
                "library_sha256": collector_library_sha256,
                "analysis_source_sha256": hashlib.sha256(
                    Path(__file__).with_name("native_operator_resources.py").read_bytes()).hexdigest()}
        if args.prepare:
            result = {"schema": "tessera.native_moe_preflight.v1", "status": "untimed_preparation",
                      "operator": prepared["operator"], "runtime": prepared["runtime"],
                      "distributed": prepared["distributed"],
                      "native_tensors_sha256": dense.identity_sha256(prepared["operator"]["native_tensors"]),
                      "scheme_sha256": prepared["operator"]["scheme_sha256"],
                      "workspace": prepared["workspace"],
                      "workspace_sha256": dense.identity_sha256(prepared["workspace"]),
                      "runtime_sha256": dense.identity_sha256(prepared["runtime"]),
                      "verification_tensors_released": released}
        else:
            if args.profile:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                result = profile_prepared_operator(prepared, json.loads(args.panel.read_text()), phase_tensors,
                    output_prefix=args.out, warmup_iterations=args.warmup_iterations, iterations=args.iterations)
            else:
                result = measure_prepared_operator(prepared, json.loads(args.panel.read_text()), phase_tensors,
                    warmup_iterations=args.warmup_iterations, iterations=args.iterations,
                    resource_collector=collector)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if collector is not None:
            collector_finished = True
            trace = collector.finish(trace_path)
            if not args.prepare:
                attach_resource_trace(result, trace)
                if result["status"] == "resources_observed" and result["resources"]["status"] == "complete_operator_bound":
                    # Per-rank, and every rank's, before the bound may be priced.
                    result["resources"].update(
                        per_rank_resource_identity(result, request_distributed))
                    time_after_resource_collection(prepared, json.loads(args.panel.read_text()), phase_tensors,
                        result, collector=collector, warmup_iterations=args.warmup_iterations, iterations=args.iterations)
        args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
        # The job's stdout is a separate retained stream. Bind the retained
        # artifact bytes to that result, rather than relying on an external path alone.
        published = {"schema": "tessera.native_moe_publication.v1",
                     "status": result["status"], "receipt_path": str(args.out),
                     "receipt_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
        if collector is not None:
            published["memory_trace_path"] = str(trace_path)
            published["memory_trace_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        if observation is not None:
            observation.publish(observation_path, prepared, result, published,
                run=args.owner_retirement_run, allocator_backend=torch.cuda.get_allocator_backend(),
                iterations=[args.warmup_iterations, args.iterations],
                shared_source=shared_source_path is not None)
        print(json.dumps(published, sort_keys=True), flush=True)
        admissible = (result["status"] == "profiled" if args.profile else result["status"] == "timing_admissible" and
                      (collector is None or result["resources"]["status"] == "complete_operator_bound"))
        return 0 if args.prepare or admissible else 2
    try:
        vllm_config, serving_config = resolve_serving_config(
            artifact("serving_config_path"), request["runtime_image"],
            tensor_parallel=request_execution["tensor_parallel"])
        with native_runtime_context(vllm_config, distributed=request_distributed):
            return run()
    finally:
        # Refused preparation/measurement keeps the raw failure trace too.
        if collector is not None and not collector_finished:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            collector.finish(trace_path)


if __name__ == "__main__":
    raise SystemExit(main())
