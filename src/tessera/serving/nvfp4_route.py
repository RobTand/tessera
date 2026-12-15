"""Dense NVFP4 weights with W4A4 or RDNA BF16 inputs.

E2M1x2 WINDOW L14 wires over LUT16 are prepared into rank-local packed
inputs. RDNA can read BF16 activations directly. Each fused
role retains its LUT. T1 uses the ratio of the weight and activation globals.
T2 uses the weight global and two dynamic activation multipliers per row.

Dense roles are frozen at load, including column descriptors and carried
row-cut start states. The same native launch runs eagerly and under CUDA
graph replay. Dispatch capability is not serving attestation: only an actual
receipt earns a runtime-contract cell.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from .short_conv_profile import install_short_conv_profile_output
from .scheme import BF16_ACTIVATION_CONTRACT, MODES, checkpoint_shared_tables
from .residency import layer_resident_tensors
from ..kernel_a4 import a4_quantize_activation
from ..kernel_buffers import require_resolved
from ..e2m1_scale_groups import e2m1_plane_half
from ..routed_fused_e2m1 import (DenseE2M1Role, DenseE2M1RoleT2, _dense_forward_quantized,
                                 _dense_forward_quantized_t2, dense_k_split, e2m1_tail, prepare_dense_roles)
from .dispatch_spec import DENSE_WINDOW_NVFP4_T2
from .scheme import (FUSED_WINDOW_DENSE_E2M1_SYMBOL, GROUP_SIZE, ROUTES, STRUCTURE_DENSE,
                     TESSERA_NVFP4, e2m1_shape_reason, launch_pairs,
                     parse_compact_blob_for_scheme, require_full_activation_k, window_nvfp4_two_term, validate_tessera_scheme)
from .sharding import plan_shard_for_layer, require_axis_supported
from .telemetry import DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1, emit_route, record_platform, route_shape

__all__ = [
    "ACTIVATION_CONTRACT",
    "blocked_scales",
    "build_tessera_nvfp4_method",
    "census_expected",
]

ACTIVATION_CONTRACT = ROUTES[TESSERA_NVFP4]["activation_contract"]

# Prepared roles declare their packed planes and epilogue tensors by reference.
RESIDENT_ATTRIBUTES = ("tessera_a4_roles",)
GEMM_SYMBOL = FUSED_WINDOW_DENSE_E2M1_SYMBOL


def census_expected(*, compiled: bool = False, platform=None) -> dict:
    """The native dense dispatch pairs, derived from the shared launch table.

    Eager and compiled forwards stamp the same FP4 launch; this expectation
    does not attest a serving cell or a rung that has not been measured.
    """
    del compiled
    decode = launch_pairs(TESSERA_NVFP4, structure=STRUCTURE_DENSE,
                          regime="decode", include_experimental=True)
    batch = launch_pairs(TESSERA_NVFP4, structure=STRUCTURE_DENSE,
                         regime="batch", include_experimental=True)
    from .contract import platform_expectation

    return platform_expectation("TESSERA_E2M1_K2", platform,
                                {"decode": decode, "batch": batch})

#: cuBLAS block-scaling tile.  Not tunable -- it is the hardware's layout.
_SF_ROW_TILE = 128
_SF_COL_TILE = 4


def blocked_scales(plane: torch.Tensor) -> torch.Tensor:
    """Rearrange a ``[rows, groups]`` scale plane into the cuBLAS 128x4 layout.

    This is the layout documented at cuBLAS 3.1.4.3.2 and implemented by
    ``torch.testing._internal.common_quantized.to_blocked`` (not importable
    here -- that module pulls in ``expecttest``), and byte-for-byte equal to it
    on every shape checked.  It is NOT optional and NOT a padding: an
    unswizzled plane is accepted by ``_scaled_mm`` and silently miscomputes by
    67-70%, at aligned shapes as well as unaligned ones.
    """
    if plane.dim() != 2:
        raise ValueError(f"scale plane must be 2-D, got {tuple(plane.shape)}")
    rows, cols = plane.shape
    n_row_blocks = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    n_col_blocks = (cols + _SF_COL_TILE - 1) // _SF_COL_TILE
    padded_rows = n_row_blocks * _SF_ROW_TILE
    padded_cols = n_col_blocks * _SF_COL_TILE
    padded = plane
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros((padded_rows, padded_cols), device=plane.device, dtype=plane.dtype)
        padded[:rows, :cols] = plane
    blocks = padded.view(n_row_blocks, _SF_ROW_TILE,
                         n_col_blocks, _SF_COL_TILE).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16) \
                 .flatten()


def _project(x, gs, rows, tile_words, slot_words, words, codes, init, has_init, plane, lut, scales, runs, desc):
    require_resolved(x, "x")
    require_resolved(gs, "gs")
    halves = [e2m1_plane_half(n, init[i].shape[1], plane[i]) for i, n in enumerate(rows)]
    y = x.new_empty((x.shape[0], sum(rows)), dtype=torch.bfloat16)
    if not x.shape[0]:
        return y
    if gs is None:
        from .nvfp4_quant import quantize_nvfp4_multi_term_cuda

        quantized = quantize_nvfp4_multi_term_cuda(x.contiguous(), 2)
        forward = _dense_forward_quantized_t2
    else:
        quantized = a4_quantize_activation(x.contiguous(), gs)
        forward = _dense_forward_quantized
    first = 0
    for i, width in enumerate(rows):
        weights = dict(rows=width, cols=init[i].shape[1], half=halves[i], words=words[i], codes=codes[i], init=init[i],
                       has_init=has_init[i], plane=plane[i], lut=lut[i], runs=runs[i], desc=desc[i],
                       tile_words=tile_words[i], slot_words=slot_words[i])
        role = (DenseE2M1RoleT2(**weights, weight_global=scales[i]) if gs is None
                else DenseE2M1Role(**weights, gs=gs, ratio=scales[i]))
        forward(role, *quantized, k_split=dense_k_split(int(x.shape[0]), role), out=y.narrow(1, first, width))
        first += width
    return y


@torch.library.custom_op("tessera::fused_window_dense_e2m1", mutates_args=())
def _dense(x: torch.Tensor, gs: torch.Tensor, rows: list[int], tile_words: list[int], slot_words: list[int],
           words: list[torch.Tensor], codes: list[torch.Tensor], init: list[torch.Tensor], has_init: list[torch.Tensor],
           plane: list[torch.Tensor], lut: list[torch.Tensor], ratios: list[torch.Tensor],
           runs: list[torch.Tensor], desc: list[torch.Tensor]) -> torch.Tensor:
    return _project(x, gs, rows, tile_words, slot_words, words, codes, init, has_init, plane, lut, ratios, runs, desc)


@torch.library.custom_op(DENSE_WINDOW_NVFP4_T2[0], mutates_args=())
def _dense_t2(x: torch.Tensor, rows: list[int], tile_words: list[int], slot_words: list[int],
              words: list[torch.Tensor], codes: list[torch.Tensor], init: list[torch.Tensor], has_init: list[torch.Tensor],
              plane: list[torch.Tensor], lut: list[torch.Tensor], globals_: list[torch.Tensor],
              runs: list[torch.Tensor], desc: list[torch.Tensor]) -> torch.Tensor:
    return _project(x, None, rows, tile_words, slot_words, words, codes, init, has_init, plane, lut, globals_, runs, desc)


@_dense.register_fake
def _dense_fake(x, gs, rows, *args):
    return x.new_empty((x.shape[0], sum(rows)), dtype=torch.bfloat16)


@_dense_t2.register_fake
def _dense_t2_fake(x, rows, *args):
    return x.new_empty((x.shape[0], sum(rows)), dtype=torch.bfloat16)


def build_tessera_nvfp4_method(scheme, prefix: str, mode: str):
    """Construct the vLLM linear method serving a Tessera NVFP4 module.

    Reached through ``lane.build_tessera_method``, which owns the residency
    mode; this builder takes the resolved ``mode``.  ``scheme`` is the
    checkpoint's declaration for this target, validated here so an unserveable
    geometry is refused at method construction rather than at the first forward.
    """
    if mode not in MODES:
        raise ValueError(f"unknown residency mode {mode!r}")
    declared = validate_tessera_scheme(scheme, prefix)
    if declared["family"] != TESSERA_NVFP4:
        raise ValueError(f"{prefix}: the NVFP4 route serves {TESSERA_NVFP4}, not {declared['family']}")
    operator = declared["activation_contract"]
    two_term = window_nvfp4_two_term(declared, prefix, mode)
    w4a16 = operator == BF16_ACTIVATION_CONTRACT
    has_scale = operator == ACTIVATION_CONTRACT or scheme.get("load_input_global_scale", False)
    columns, wire_bytes = declared["columns"], declared["wire_bytes"]
    assert columns % GROUP_SIZE == 0

    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.parameter import BasevLLMParameter

    from . import native_ops

    class TesseraNvfp4LinearMethod(LinearMethodBase):
        """Tessera linear with E2M1 weights."""

        note_dispatch = None

        def __init__(self, mode: str) -> None:
            self._mode = mode

        # -- load -------------------------------------------------------
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, **extra_weight_attrs):
            # The layer's global shape and TP coordinates determine each
            # member's rank-local range. Row cuts carry the WINDOW start
            # state; a fused container never cuts its roles as one matrix.
            plan = plan_shard_for_layer(prefix, layer, roles=declared["roles"], columns=columns,
                                        input_size_per_partition=input_size_per_partition,
                                        output_partition_sizes=output_partition_sizes,
                                        input_size=input_size, output_size=output_size)
            require_full_activation_k(prefix, operator, plan.axis == "column")
            require_axis_supported(TESSERA_NVFP4, plan)
            for name, whole_rows in declared["roles"]:
                shard = plan.role(name)
                local_rows = shard.hi - shard.lo if plan.axis == "row" else whole_rows
                reason = e2m1_shape_reason(local_rows, plan.shard_columns)
                if reason is not None:
                    raise ValueError(f"{prefix}: role {name!r} rank {plan.tp_rank}: {reason}")
            weight_loader = extra_weight_attrs.get("weight_loader")
            layer.register_parameter("wire_bytes", BasevLLMParameter(
                data=torch.empty(wire_bytes, dtype=torch.uint8), weight_loader=weight_loader))
            if has_scale:
                layer.register_parameter("trellis_input_global_scale", BasevLLMParameter(
                    data=torch.full((1,), math.nan, dtype=torch.float32), weight_loader=weight_loader))
            layer.tessera_shard_plan = plan
            layer.tessera_rows = plan.shard_rows
            layer.tessera_columns = plan.shard_columns
            layer.tessera_groups = plan.shard_columns // GROUP_SIZE
            layer.tessera_mode = self._mode
            layer.tessera_family = TESSERA_NVFP4
            layer.tessera_activation_contract = operator

        def process_weights_after_loading(self, layer) -> None:
            """Prepare the rank-local WINDOW roles for the checkpoint operator."""
            device = layer.wire_bytes.device
            gs = None
            scale = layer.trellis_input_global_scale if has_scale else None
            if has_scale:
                gs = float(scale.data.reshape(-1)[0])
                if not (gs > 0.0 and math.isfinite(gs)):
                    raise ValueError(f"{prefix}: trellis_input_global_scale must be a finite positive scalar, got {gs!r}")
            if two_term:
                from .nvfp4_quant import extension

                scale = None
                native_ops.require_window_nvfp4_t2_device(device, prefix)
                extension(device)
            elif device.type != "cuda" and (not w4a16 or torch.cuda.is_available()):
                device = torch.device("cuda")
            blob = layer.wire_bytes.detach().cpu()
            from ..compact_prep import prepare_window_lut_compact

            from . import rdna_a4_dispatch as rd_a4
            from . import rdna_target as rd_target

            on_rdna = rd_target.is_rdna_device(device)
            if w4a16 and not on_rdna:
                raise ValueError(f"{prefix}: {operator} with NVFP4 weights requires an RDNA device")
            members = parse_compact_blob_for_scheme(
                blob.contiguous().numpy().tobytes(), scheme, prefix, device=device,
                shared_tables=checkpoint_shared_tables(), rdna=on_rdna)
            plan = layer.tessera_shard_plan
            if not two_term:
                if on_rdna:
                    native_ops._require_platform_backs(
                        "TESSERA_E2M1_K2", f"{prefix}: the Tessera NVFP4 route's A side")
                else:
                    native_ops.require_native_fp4_quant(f"{prefix}: the Tessera NVFP4 route's A side")

            def local_units():
                for name, member in members:
                    shard = plan.role(name)
                    cut = (shard.lo, shard.hi)
                    yield (name, prepare_window_lut_compact(member, rows=cut if plan.axis == "row" else None,
                                                            cols=cut if plan.axis == "column" else None, device=device,
                                                            tail=e2m1_tail(on_rdna)))

            if on_rdna:
                prepared = rd_a4.prepare_rdna_a4_dense(
                    list(local_units()), device=device, input_global=None if w4a16 else gs, context=prefix, w4a16=w4a16,
                )
                layer.tessera_a4_roles = prepared
                layer.tessera_symbol, layer.tessera_decoder = prepared.launch_pair
            else:
                layer.tessera_a4_roles = prepare_dense_roles(
                    (unit for _name, unit in local_units()), scale, two_term_act=two_term,
                )
                layer.tessera_symbol, layer.tessera_decoder = (
                    DENSE_WINDOW_NVFP4_T2 if two_term else (GEMM_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE_E2M1))
            layer.tessera_roles = [name for name, _wire in members]
            if self.note_dispatch:
                self.note_dispatch(prefix, layer.tessera_symbol, layer.tessera_decoder, record_platform(), torch.uint8)
            del layer.wire_bytes
            if two_term:
                install_short_conv_profile_output()
            if has_scale:
                del layer.trellis_input_global_scale

        # -- residency declaration (#580) -------------------------------
        def resident_tensors(self, layer):
            """The prepared tensors this route holds for ``layer`` outside
            registered state, by reference (``serving.residency``)."""
            return layer_resident_tensors(layer, RESIDENT_ATTRIBUTES)

        # -- forward ----------------------------------------------------
        def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            orig = x.shape
            x2 = x.reshape(-1, orig[-1])
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            roles = layer.tessera_a4_roles
            if hasattr(roles, "apply"):
                y = roles.apply(x2.contiguous())
            else:
                operands = ([r.rows for r in roles], [r.tile_words for r in roles], [r.slot_words for r in roles],
                            [r.words for r in roles], [r.codes for r in roles], [r.init for r in roles],
                            [r.has_init for r in roles], [r.plane for r in roles], [r.lut for r in roles],
                            [r.weight_global if two_term else r.ratio for r in roles],
                            [r.runs for r in roles], [r.desc for r in roles])
                y = _dense_t2(x2, *operands) if two_term else _dense(x2, roles[0].gs, *operands)
            symbol = getattr(layer, "tessera_symbol", GEMM_SYMBOL)
            try:
                emit_route(
                    layer, kind="dense", policy=f"{TESSERA_NVFP4}:{layer.tessera_mode}",
                    symbol=symbol, tile_m=0,
                    shape=route_shape(x2, layer.tessera_rows, layer.tessera_columns),
                    contract=layer.tessera_activation_contract, state="served", reason=None,
                    decoder=layer.tessera_decoder, kernel_schedule=symbol,
                )
            except Exception:  # noqa: BLE001 -- telemetry never breaks a request
                pass
            if bias is not None:
                y = y + bias
            return y.reshape(*orig[:-1], layer.tessera_rows)

    return TesseraNvfp4LinearMethod(mode)
