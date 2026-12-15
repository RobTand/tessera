"""The Tessera FP8 dense route with packed windows and resident prefill.

The compact reader loads E4M3 WINDOW with CHANNEL or MX scales.
Only CHANNEL can enter the current kernels. It retains FP32 row scales.
The checkpoint selects vLLM's per-token E4M3 quantizer or the fused two-term row quantizer.
Two-term activations require resident weights and the fused WINDOW kernel.
The route records the symbol and decoder that each forward uses.

Under TESSERA_E4M3_DECODE_ONCE=1 (default off), each resident module with an
eager forward decodes once at load and serves large-M prefill through
serving.e4m3_prefill with the same E4M3 values and row scales. Smaller inputs
and streamed modules use the prepared window lane. A compiled resident forward
refuses the flag at load.

Blob parsing reuses scheme.parse_compact_blob_for_scheme and compact_prep.
Container, role, digest, slack and geometry checks remain unchanged.
The layer's ShardPlan defines the rank cut. No reference preparation runs
from this serving path. The materialized preparation and Torch decoder
remain test oracles for the native window lane.

Resident accounting includes the decoded copy when the module holds one.
Streamed modules retain only the packed representation.
The route trace remains eager-only. A compiled forward records no launch
counts instead of counts from compilation.

THE ACTIVATION SIDE IS PRICED.  The stock arm of the same encoder measured KL
0.470 against an image-matched BF16 teacher on Qwen3-0.6B
(``docs/measurements/tessera-stock-lane-served-2026-09-02.md``) under the same
``fp8_per_token_dynamic`` contract this route executes (the same quantizer, the
same per-token scale on the epilogue).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .short_conv_profile import install_short_conv_profile_output
from ..alphabet import require_hardware_byte_grid
from ..rdna_regdirect_launch import LANE_RDNA_REGDIRECT, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR
from .compile_identity import declared_forward_is_compiled, note_traced_dispatch
from .scheme import DENSE_WINDOW_FP8_F16, DENSE_WINDOW_FP8_E4M3MMA_T2, DENSE_WINDOW_FP8_T2, FP8_T2, MODES
from . import e4m3_prefill
from .native_window import prepare_dense_native_module
from .residency import layer_resident_tensors
from .scheme import (DECODE_ONCE_DENSE_SYMBOL, FUSED_WINDOW_DENSE_SYMBOL, ROUTES, TESSERA_FP8, WINDOW_GEMM_SYMBOL,
                     checkpoint_shared_tables, dense_scale_groups, parse_compact_blob_for_scheme, require_full_activation_k,
                     validate_tessera_scheme, window_fp8_two_term)
from .sharding import AXIS_COLUMNS, plan_shard_for_layer, require_axis_supported
from .telemetry import (DECODER_NATIVE_FUSED_WINDOW_DENSE,
                        DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA, DECODER_NATIVE_WINDOW_GEMM,
                        DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3,
                        DECODER_TORCH_WINDOW, emit_route, record_platform, route_shape)
from .window import (PreparedModuleAxis, PreparedWindow, _fingerprint, prepare_window,
                     require_expert_ids)

__all__ = [
    "ACTIVATION_CONTRACT",
    "DENSE_LAUNCH",
    "DENSE_FUSED_LAUNCH",
    "DENSE_FUSED_MMA_E4M3_LAUNCH",
    "DENSE_LAUNCHES", "DENSE_FUSED_T2_LAUNCH", "DENSE_FUSED_MMA_E4M3_T2_LAUNCH",
    "DENSE_RDNA_LAUNCH", "DENSE_RDNA_T2_LAUNCH",
    "PreparedTesseraFp8Module",
    "PreparedTesseraFp8Batch",
    "prepare_tessera_fp8_module",
    "build_tessera_fp8_method",
]

ACTIVATION_CONTRACT = ROUTES[TESSERA_FP8]["activation_contract"]

# What ``process_weights_after_loading`` leaves on the layer outside registered
# state: the slotted native bundle.  ``resident_tensors`` declares it (#580).
RESIDENT_ATTRIBUTES = ("tessera_native",)
GEMM_SYMBOL = ROUTES[TESSERA_FP8]["gemm_symbol"]

#: THE dense launches this route makes, owned where the dispatch is.  ``apply``
#: below stamps the prepared module's own ``launch_pair`` at its one
#: ``emit_route`` call and ``process_weights_after_loading`` refuses a module
#: whose pair is not in this tuple, so the route cannot stamp a launch these
#: constants do not name, and ``tests/test_serving_contract.py`` asserts
#: ``scheme.ROUTE_LAUNCHES``' dense entry for ``TESSERA_FP8`` is exactly this
#: set.
#:
#: That tie is the one #538 was missing.  Until it existed the launch table was
#: checked against ``fp8_gemv.census_expected`` -- a second table, in a module
#: this route no longer imports -- so when ``1b767a207`` retired the
#: decode-to-global branches and left one launch here, the table kept
#: publishing the window-GEMV lane's three and the ``lane_eligibility`` cells
#: derived from it kept naming arithmetic the build cannot launch.
#:
#: ``DENSE_LAUNCH`` uses native E4M3 MMA. Below sm_89, Triton uses FP16 MMA.
#: ``DENSE_FUSED_LAUNCH`` (contract v43) is the fused window kernel's dense
#: identity, which ``native_window.prepare_dense_native_module`` takes for
#: every module whose roles ``routed_fused.fused_dense_window_supported``
#: admits unless ``TESSERA_DENSE_FUSED=0``.
DENSE_LAUNCH = (WINDOW_GEMM_SYMBOL, DECODER_NATIVE_WINDOW_GEMM)
#: ``DENSE_FUSED_MMA_E4M3_LAUNCH`` is the same identity on the E4M3
#: instruction's library (the default on sm_89 and later; ``TESSERA_FUSED_E4M3_MMA=f16`` takes
#: the 16-bit library's pair instead), a third pair; it entered
#: ``scheme.EXPERIMENTAL_LAUNCHES`` at contract v46 and left it at v47, when
#: served censuses on both E4M3 cell images earned it the dense cells.
DENSE_FUSED_LAUNCH = (FUSED_WINDOW_DENSE_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE)
DENSE_FUSED_MMA_E4M3_LAUNCH = (FUSED_WINDOW_DENSE_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA)
#: DENSE_DECODE_ONCE_LAUNCH is the default-off experimental prefill lane.
#: With ``TESSERA_E4M3_DECODE_ONCE=1``, an eager resident module decodes once
#: to E4M3 and serves M at or above
#: ``e4m3_prefill.MIN_M`` with ``torch._scaled_mm``; ``apply`` stamps
#: ``launch_pair_for(M)``, the pair that ran.
DENSE_DECODE_ONCE_LAUNCH = (DECODE_ONCE_DENSE_SYMBOL, DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3)
DENSE_FUSED_T2_LAUNCH = DENSE_WINDOW_FP8_T2
DENSE_FUSED_MMA_E4M3_T2_LAUNCH = DENSE_WINDOW_FP8_E4M3MMA_T2
DENSE_RDNA_LAUNCH = RDNA_DENSE_FP8_PAIR
DENSE_RDNA_T2_LAUNCH = RDNA_DENSE_FP8_T2_PAIR
DENSE_LAUNCHES = (DENSE_LAUNCH, DENSE_FUSED_LAUNCH, DENSE_FUSED_MMA_E4M3_LAUNCH,
                  DENSE_DECODE_ONCE_LAUNCH, DENSE_FUSED_T2_LAUNCH, DENSE_FUSED_MMA_E4M3_T2_LAUNCH,
                  DENSE_WINDOW_FP8_F16, DENSE_RDNA_LAUNCH, DENSE_RDNA_T2_LAUNCH)


class _Fp8Role:
    __slots__ = ("name", "row_offset", "rows", "window")

    def __init__(self, name: str, row_offset: int, rows: int, window: PreparedWindow):
        self.name = str(name)
        self.row_offset = int(row_offset)
        self.rows = int(rows)
        self.window = window


class PreparedTesseraFp8Module:
    """Private, once-prepared device owner for one vLLM module's E4M3 roles."""

    __slots__ = ("__roles", "__rows", "__columns", "__scale", "__device")

    def __init__(self, roles: Sequence[_Fp8Role], *, rows: int, columns: int,
                 scale: torch.Tensor, device: torch.device):
        self.__roles = tuple(roles)
        self.__rows = int(rows)
        self.__columns = int(columns)
        self.__scale = scale
        self.__device = device
        if sum(r.rows for r in self.__roles) != self.__rows:
            raise ValueError("prepared roles do not stack to the module's rows")
        if any(r.window.cols != self.__columns for r in self.__roles):
            raise ValueError("every role of a module shares its input width")
        if tuple(scale.shape) != (self.__rows,) or scale.dtype != torch.float32:
            raise ValueError("the row scale is one fp32 per module row")

    @property
    def rows(self): return self.__rows
    @property
    def columns(self): return self.__columns
    @property
    def device(self): return self.__device
    @property
    def decoder(self): return DECODER_TORCH_WINDOW
    @property
    def role_names(self): return tuple(r.name for r in self.__roles)

    def row_scale(self) -> torch.Tensor:
        """A copy of the per-row fp32 scale (the reader's expression), ``[rows]``."""
        return self.__scale.clone()

    def wire_bytes_resident(self) -> int:
        """Device bytes the prepared planes occupy (the streamed footprint's wire half)."""
        return sum(r.window.resident_bytes() for r in self.__roles)

    def decode(self) -> torch.Tensor:
        """A fresh ``uint8 [rows, columns]`` of E4M3 bytes: the forward's entry."""
        if len(self.__roles) == 1:
            return self.__roles[0].window.decode()
        return torch.cat([r.window.decode() for r in self.__roles], 0)

    @classmethod
    def concatenate(cls, modules: Sequence[PreparedTesseraFp8Module]) -> PreparedTesseraFp8Module:
        """Join already prepared roles without copying their packed windows."""
        modules = tuple(modules)
        if not modules:
            raise ValueError("concatenating needs at least one prepared FP8 module")
        first = modules[0]
        if any((m.columns, m.device) != (first.columns, first.device) for m in modules):
            raise ValueError("concatenated FP8 roles must share columns and device")
        roles, offset, names = [], 0, set()
        for module in modules:
            for role in module.__roles:
                if role.name in names:
                    raise ValueError("concatenated FP8 roles must have distinct names")
                names.add(role.name)
                roles.append(_Fp8Role(role.name, offset + role.row_offset, role.rows, role.window))
            offset += module.rows
        return cls(roles, rows=offset, columns=first.columns,
                   scale=torch.cat([m.__scale for m in modules]), device=first.device)

    def _axis_slot(self):
        """What ``PreparedModuleAxis`` places: the stacking layout, the roles'
        windows in row order, and the row scale."""
        return ((self.__rows, self.__columns, self.__device,
                 tuple((r.name, r.row_offset, r.rows) for r in self.__roles)),
                tuple(r.window for r in self.__roles), self.__scale)

    @classmethod
    def axis(cls, experts: int, parts: Optional[int] = None, *,
             heterogeneous: bool = False) -> PreparedModuleAxis:
        """An empty expert axis these modules are placed on as they are prepared."""
        return PreparedModuleAxis(experts, PreparedTesseraFp8Batch, "FP8", parts,
                                  heterogeneous=heterogeneous)

    @classmethod
    def stack(cls, modules: Sequence[PreparedTesseraFp8Module]) -> PreparedTesseraFp8Batch:
        """Own packed expert windows for an explicit research selection path."""
        modules = tuple(modules)
        if not modules:
            raise ValueError("stacking needs at least one prepared FP8 module")
        layout = modules[0]._axis_slot()[0]
        if any(module._axis_slot()[0] != layout for module in modules):
            raise ValueError("stacked FP8 modules must share roles and geometry")
        axis = cls.axis(len(modules))
        for expert, module in enumerate(modules):
            axis.put(expert, module)
        return axis.finish()


class PreparedTesseraFp8Batch:
    """Packed research expert owner, decoding only supplied device IDs.

    No production route selects this owner. Its outputs are fresh temporary
    FP8 byte tensors; the stock MoE kernel still owns its normal workspaces.
    """

    def __init__(self, windows, scales, role_names, rows, columns, device):
        self.__windows = tuple(windows)
        self.__scales = scales
        self.__scale_fingerprint = _fingerprint(scales)
        self.role_names, self.rows, self.columns, self.device = role_names, rows, columns, scales.device
        self.experts = scales.shape[0]

    def row_scale(self, expert_ids):
        require_expert_ids(expert_ids, self.device)
        if _fingerprint(self.__scales) != self.__scale_fingerprint:
            raise RuntimeError("prepared Tessera FP8 batch scale changed after preparation")
        return self.__scales.index_select(0, expert_ids)

    def wire_bytes_resident(self):
        return sum(w.resident_bytes() for w in self.__windows)

    def resident_bytes(self):
        return self.wire_bytes_resident() + self.__scales.numel() * self.__scales.element_size()

    def decode(self, expert_ids, *, max_experts_per_chunk, backend="torch"):
        parts = [w.decode(expert_ids, max_experts_per_chunk=max_experts_per_chunk,
                          backend=backend)
                 for w in self.__windows]
        return parts[0] if len(parts) == 1 else torch.cat(parts, 1)


def prepare_tessera_fp8_module(parsed_roles, device=None) -> PreparedTesseraFp8Module:
    """``[(role, ParsedUnit)]`` in stacking order -> a prepared module.

    Every role must be the grids, body, plane and span
    ``scheme.ROUTES[TESSERA_FP8]`` names -- read off that entry, never
    restated here, so a fourth family is one ROUTES entry.  (The arity-1 /
    256-code / hardware-native half of the grid check stays: it describes what
    a scalar hardware grid IS, off the grid object itself, not which grids
    this route holds -- and it is read off the grid, via
    ``alphabet.require_hardware_byte_grid``, rather than spelled here
    (tessera#277).  It keeps this route's ``ValueError``, which is the class
    every other refusal in this loop raises.)  Each role is packed for the
    in-forward decoder and decoded once through it and once through
    ``tessera.decode.materialize_fp8``; the two must agree byte for byte
    or the module is refused.  The per-row scale is the reference decoder's
    (``scale_rows * global`` in fp32).
    """
    from tessera.decode import materialize_fp8

    device = torch.device("cuda" if device is None else device)
    if not parsed_roles:
        raise ValueError("a Tessera module needs at least one role")
    # Derived from the route table, the way validate_tessera_scheme derives
    # its grid/plane checks: a hand-written literal here is a second place to
    # remember, and the one that fails at LOAD, hours after the ROUTES-derived
    # export gate already accepted the wire.
    route = ROUTES[TESSERA_FP8]
    roles = []
    scales = []
    offset = 0
    columns = None
    for name, parsed in parsed_roles:
        unit, grid = parsed.unit, parsed.grid
        if grid.name not in route["grids"]:
            raise ValueError(
                f"role {name!r}: the FP8 route decodes {route['grid_kind']} grid "
                f"{route['grids']} (tessera.serving.scheme.ROUTES[{TESSERA_FP8!r}]), "
                f"not {grid.name}")
        require_hardware_byte_grid(
            grid, purpose=f"role {name!r}: the FP8 route", error=ValueError)
        if parsed.body.name != route["body"]:
            raise ValueError(
                f"role {name!r}: the FP8 route decodes the {route['body']} body "
                f"(tessera.serving.scheme.ROUTES[{TESSERA_FP8!r}]); this unit carries "
                f"{parsed.body.name}, which has no in-forward decoder here")
        plane = getattr(getattr(unit, "scale_plane", None), "name", None)
        if plane != route["plane"]:
            raise ValueError(
                f"role {name!r}: the FP8 tile takes the {route['plane']} plane "
                f"(tessera.serving.scheme.ROUTES[{TESSERA_FP8!r}]); this unit carries "
                f"{plane}")
        span = int(getattr(unit, "span", 1))
        if span != route["span"]:
            raise ValueError(
                f"role {name!r}: the FP8 route decodes span-{route['span']} "
                f"{route['body']} (tessera.serving.scheme.ROUTES[{TESSERA_FP8!r}]); "
                f"this unit carries span {span}")
        steps, cols = unit.body_bits.shape
        if columns is None:
            columns = int(cols)
        elif int(cols) != columns:
            raise ValueError(f"role {name!r} has {cols} input columns, the module {columns}")
        code_map = torch.tensor(grid.native, dtype=torch.uint8)
        # A ROW shard's first surviving step does not start from the pinned zero
        # register, and the window body's L-bit pad IS that start state
        # (``lane_planes.pack_window_planes``).  Threading it is what makes a
        # tensor-parallel rank decode its own rows rather than a plausible wrong
        # set; a whole unit carries None and takes exactly the path it always
        # did.  The ``torch.equal`` check below is against ``materialize_fp8``,
        # which reads the same field, so a threading error cannot pass here.
        window = prepare_window(unit.body_bits, unit.rates, unit.window_bits, unit.window_codes,
                                device, code_map=code_map,
                                initial_state=getattr(unit, "initial_state", None))
        reference, scale = materialize_fp8(unit, parsed.forests, parsed.code)
        reference = reference.to(device)
        decoded = window.decode()
        if not torch.equal(decoded, reference):
            wrong = int((decoded != reference).sum())
            raise RuntimeError(
                f"role {name!r}: the packed-window decoder disagrees with tessera.decode."
                f"materialize_fp8 on {wrong} of {reference.numel()} bytes; refusing to serve bytes "
                "the reference decoder would not produce")
        scales.append(scale.to(device, torch.float32).reshape(-1))
        roles.append(_Fp8Role(name, offset, steps, window))
        offset += int(steps)
    return PreparedTesseraFp8Module(roles, rows=offset, columns=columns,
                                    scale=torch.cat(scales).contiguous(), device=device)


def build_tessera_fp8_method(scheme, prefix: str, mode: str):
    """Construct the vLLM linear method serving a Tessera FP8 module.

    Reached through ``lane.build_tessera_method``, which owns the residency
    mode; this builder takes the resolved ``mode`` and validates the scheme so
    an unserveable geometry is refused at method construction.
    """
    resolved = mode
    if resolved not in MODES:
        raise ValueError(f"unknown residency mode {resolved!r}")
    declared = validate_tessera_scheme(scheme, prefix)
    if declared["family"] != TESSERA_FP8:
        raise ValueError(f"{prefix}: the FP8 route serves {TESSERA_FP8}, not {declared['family']}")
    operator = declared["activation_contract"]
    two_term = window_fp8_two_term(declared, prefix, resolved)
    columns, wire_bytes = declared["columns"], declared["wire_bytes"]

    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.parameter import BasevLLMParameter

    # A module, not a symbol, so a test can substitute the A-side quantiser and
    # a probe can see which one ran.
    from . import native_ops

    class TesseraFp8LinearMethod(LinearMethodBase):
        """W8A8 Tessera linear (FP8 route)."""

        def __init__(self, mode: str) -> None:
            self._mode = mode

        # -- load -------------------------------------------------------
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, **extra_weight_attrs):
            # See ``sharding``: the plan is the whole module at TP=1 and is the
            # shape check it replaces; at TP>1 it names the axis to cut on.  The
            # window body's L-bit pad IS state_{-1}, so this route cuts BOTH
            # axes; the gate is asked anyway, from the one table, so a route
            # that stops cutting an axis stops serving it in one edit.
            # The LISTS, not their sums: ``output_partition_sizes`` is the
            # per-member answer and the declared roles are its counterpart, and
            # a fused container's members are cut independently (#32).  The
            # LAYER, not the tile: its global ``input_size``/``output_size``,
            # its own TP coordinates and its declared KV replication decide
            # whether a wire is the module or one rank's share; the tile's
            # numbers alone cannot tell the two apart (tessera#303).
            if declared.get("plane") == "MX":
                dense_scale_groups(scheme, input_size_per_partition, len(declared["roles"]))
            plan = plan_shard_for_layer(prefix, layer, roles=declared["roles"], columns=columns,
                                        input_size_per_partition=input_size_per_partition,
                                        output_partition_sizes=output_partition_sizes,
                                        input_size=input_size, output_size=output_size)
            require_full_activation_k(prefix, operator, plan.axis == AXIS_COLUMNS)
            require_axis_supported(TESSERA_FP8, plan)
            weight_loader = extra_weight_attrs.get("weight_loader")
            # The whole container as one opaque blob: a blob has no output axis
            # to split.  No static input scale: the A side is per-token dynamic,
            # so the checkpoint carries none.
            layer.register_parameter("wire_bytes", BasevLLMParameter(
                data=torch.empty(wire_bytes, dtype=torch.uint8), weight_loader=weight_loader))
            layer.tessera_shard_plan = plan
            layer.tessera_rows = plan.shard_rows
            layer.tessera_columns = plan.shard_columns
            layer.tessera_mode = self._mode
            layer.tessera_family = TESSERA_FP8
            layer.tessera_activation_contract = declared["activation_contract"]

        def process_weights_after_loading(self, layer) -> None:
            """Parse the container compactly and freeze this rank's packed bundles.

            The compact reader runs the same container/role/digest/slack checks
            through the same helpers as the materialising one and expands no
            weight plane; each role is then cut to this rank off the layer's
            plan and frozen into a ``PreparedWindowGemm``.  No reference decode
            runs here -- the retained ``prepare_tessera_fp8_module`` path (with
            its load-time ``materialize_fp8`` agreement) stays as the test
            oracle and is no longer reached from a serve.
            """
            mx = declared.get("plane") == "MX"
            if (two_term or mx) and e4m3_prefill.enabled():
                raise RuntimeError(f"{prefix}: {e4m3_prefill.FLAG}=1 is not supported with "
                                   f"{'E4M3 MX' if mx else operator}")
            blob = layer.wire_bytes.data
            if blob.device.type != "cpu":
                blob = blob.cpu()
            device = layer.wire_bytes.device
            if device.type != "cuda":
                device = torch.device("cuda")
            from .backend import probed_platform_token

            roles = parse_compact_blob_for_scheme(
                blob.contiguous().numpy().tobytes(), scheme, prefix, device=device,
                shared_tables=checkpoint_shared_tables(),
                platform=probed_platform_token(device) if mx else None)
            prepared = prepare_dense_native_module(
                roles, layer.tessera_shard_plan, family=TESSERA_FP8, device=device, two_term=two_term,
                native_library=declared.get("native_library"))
            if prepared.launch_pair not in DENSE_LAUNCHES:
                # ``apply`` stamps the module's pair; a module on a launch this
                # route does not publish would serve one function and record
                # another.
                raise RuntimeError(
                    f"{prefix}: the prepared Tessera FP8 module runs {prepared.launch_pair!r}, "
                    f"the route publishes {DENSE_LAUNCHES!r}")
            # Decode-once (explicit 1) adds a resident copy; a compiled
            # forward refuses it here, at load.
            from .rdna_target import is_rdna_device

            if e4m3_prefill.enabled() and (
                    prepared.lane == LANE_RDNA_REGDIRECT or is_rdna_device(prepared.device)):
                raise RuntimeError(
                    f"{prefix}: {e4m3_prefill.FLAG}=1 is not supported on RDNA")
            if e4m3_prefill.enabled() and layer.tessera_mode == "resident":
                if declared_forward_is_compiled():
                    raise RuntimeError(
                        f"{prefix}: {e4m3_prefill.FLAG}=1 serves an eager-only lane, and "
                        "vLLM's compilation mode is not NONE; serve with compilation mode "
                        f"NONE (--enforce-eager) or set {e4m3_prefill.FLAG}=0")
                prepared.attach_decoded(e4m3_prefill.decode_e4m3(prepared))
            layer.tessera_native = prepared
            layer.tessera_decoder = prepared.decoder
            layer.tessera_symbol = prepared.symbol
            layer.tessera_lane = prepared.lane
            layer.tessera_lane_reason = prepared.lane_reason
            layer.tessera_roles = prepared.role_names
            # The per-row scale, derived from the wire, never loaded beside it;
            # the same fp32 expression the reference decoder applies.  An MX
            # module's UE8M0 blocks stay in its fused roles, and the price holds no row scale.
            if not mx:
                layer.register_buffer("scale_b",
                                      prepared.row_scale().view(1, layer.tessera_rows).contiguous(),
                                      persistent=False)
            if not two_term:
                if prepared.lane == LANE_RDNA_REGDIRECT:
                    native_ops._require_platform_backs(
                        "TESSERA_E4M3_K1", f"{prefix}: the Tessera FP8 route's A side")
                else:
                    native_ops.require_native_fp8_quant(f"{prefix}: the Tessera FP8 route's A side")
            del layer.wire_bytes
            symbol = (prepared.symbol if prepared.decoded is None
                      else f"{prepared.symbol}|{DECODE_ONCE_DENSE_SYMBOL}")
            dtype = (prepared.fused_roles[0].table16.dtype if prepared.lane == "fused"
                     else torch.float16 if prepared.launch_pair == DENSE_WINDOW_FP8_F16 else torch.uint8)
            note_traced_dispatch(prefix, symbol, prepared.decoder, record_platform(), dtype)
            if two_term:
                install_short_conv_profile_output()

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
            native = getattr(layer, "tessera_native", None)
            if native is None:
                raise RuntimeError(
                    f"{prefix}: the Tessera FP8 module was not prepared "
                    "(tessera_native missing); refusing to fall back to a "
                    "materialised weight path this build no longer wires")
            if layer.tessera_activation_contract == FP8_T2 or getattr(native, "lane", None) == LANE_RDNA_REGDIRECT:
                y = native.apply(x2.contiguous())
            else:
                a_q, a_scale = native_ops.native_fp8_quant(x2.contiguous())
                y = native.apply(a_q, a_scale)
            # Only a module holding a decode-once copy (eager-only) has a pair
            # that depends on M; every other module stamps its one pair without
            # reading the token count, which ``int()`` would pin under compile
            # (``telemetry.route_shape``).
            pair = (native.launch_pair if native.decoded is None
                    else native.launch_pair_for(int(x2.shape[0])))
            (symbol, decoder), tile_m = pair, 0
            try:
                emit_route(
                    layer, kind="dense", policy=f"{TESSERA_FP8}:{layer.tessera_mode}",
                    symbol=symbol, tile_m=tile_m,
                    shape=route_shape(x2, layer.tessera_rows, layer.tessera_columns),
                    contract=layer.tessera_activation_contract, state="served", reason=None,
                    decoder=decoder, kernel_schedule=symbol,
                )
            except Exception:  # noqa: BLE001 -- telemetry never breaks a request
                pass
            if bias is not None:
                y = y + bias
            return y.reshape(*orig[:-1], layer.tessera_rows)

    return TesseraFp8LinearMethod(resolved)
