"""The serving plan one producer writes and the exporter holds to.

``tessera.serving_plan.v1`` is the published shape of the ``--plan-json``
object (tessera#687): the plan is Tessera-defined, so the producer that
allocates a checkpoint writes it directly instead of a translation layer in
this repository parsing the producer's own records (#599).  The schema:

* a JSON OBJECT mapping tensor or stack names to entries;
* per TENSOR: ``"PASSTHROUGH"`` or ``"BF16"`` (the negative spellings -- copy
  the source tensor, quantise nothing), or an object ``{"grid", "q256"}``;
* per input EMBEDDING tensor: ``{"passthrough": "BF16", "placement": P}`` -- a
  passthrough that also states where the table is served, ``P`` in
  ``EMBED_PLACEMENTS``: ``host_pinned`` (mapped pinned host memory on a
  discrete GPU, 0 B of VRAM) or ``device`` (stock VRAM, no automatic offload).
  A bare passthrough keeps the automatic topology rule;
* per input EMBEDDING tensor: an MCW1 entry ``{"body": "MCW1", "kind", ...}``,
  the E8 row gather; ``tessera.mcw1_plan`` states its fields and refusals. It
  shares no field with a passthrough or a ``{"grid", "q256"}`` entry;
* per ``<moe>.experts`` STACK: ``{"grid", "q256", "source_layout"}``
  with optional ``unit_q256`` overrides keyed by canonical projected unit
  name (without ``.weight``). The executed module remains the stack; the
  priced/plannable unit is one expert projection.

``grid`` is one of the four grid names (``E2M1``, ``E2M1x2``, ``E4M3``,
``BF16``); ``q256`` is an integer rung; ``source_layout`` is OPTIONAL, one of
the three closed conventions when present, and meaningful only on a stack
entry. ``unit_q256`` is an optional stack mapping of canonical projected
names to positive integer rungs. E2M1 and E4M3 entries can select a weight group
width with ``scale_group_k``. A stack can override it per projection with
``unit_scale_group_k``. E4M3 overrides require an explicit MX width for the stack.
CUDA NVFP4 serves one schedule per class.
Each grid entry can select an ``activation_contract`` or a closed ``activation_operators`` map. Omission
selects the family's legacy operator. Fused members share one operator,
and one routed stack selects the operator for both GEMMs.
A dense entry may state its ``tp_axis`` (``TP_AXES``): the axis the vLLM
Linear that serves it cuts at tensor-parallel degree above one. The producer
states it (#2406 Option (c)); the exporter checks each rank's tile against it.
One field name -- ``producer_annotations`` -- is the PRODUCER
ANNOTATION: a JSON object the exporter copies through to the published plan
verbatim and never reads (#691 item 6).  It carries whatever sidecar the
producer's own accounting already knows, under the producer's own names, so
this schema names no producer and no producer field: nothing here imports or
reads PrismaQuant (#599).

A plan may declare its schema under the reserved top-level ``"schema"`` key
(#691 item 5).  The key is not an entry -- a tensor is never named
``"schema"`` -- and its value must be ``SERVING_PLAN_SCHEMA``; a plan
declaring anything else is refused.  The key is optional, so plans written
before it existed still validate; the exporter records what the plan
declared (or nothing) in the manifest beside the published plan.

This module also owns the fused-group rule ``module_scheme_key`` -- moved out
of the exporter (#687) so a producer can check the groups it allocates BEFORE
writing a plan, without importing an entry point -- and ``family_for``, the
grid-to-family statement that rule and the exporter share.
"""

import re

from .e2m1_scale_groups import E2M1_SCALE_GROUPS
from .metadata import TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4, module_activation_contract, module_activation_selection
from .manifest import MX_SCALE_GROUP_KS
from .mcw1_plan import is_mcw1_entry as is_mcw1_entry, normalize_mcw1_entry as normalize_mcw1_entry
from .structure import (EMBED_PLACEMENTS as EMBED_PLACEMENTS, MOE_SHARD_PROJECTIONS,
                        ROUTED_UNIT_ASSIGNMENT as ROUTED_UNIT_ASSIGNMENT, STRUCTURE_DENSE,
                        TP_AXES as TP_AXES, declared_tp_axis)

#: The schema identity a plan object declares, or is validated against.
SERVING_PLAN_SCHEMA = "tessera.serving_plan.v1"

#: The reserved top-level key a plan declares its schema under (#691 item
#: 5).  Not an entry: no tensor or stack is ever named ``"schema"``.
SCHEMA_KEY = "schema"

#: The neutral producer-annotation field an entry may carry (#691 item 6).
#: A JSON object, copied through verbatim and never read.
PRODUCER_ANNOTATIONS = "producer_annotations"

#: The plan key suffix that names a routed expert STACK rather than a tensor.
STACK_SUFFIX = ".experts"

_PASSTHROUGH = ("PASSTHROUGH", "BF16")
_OWNED_FIELDS = ("grid", "q256", "source_layout", "unit_q256", "scale_group_k", "unit_scale_group_k",
                 "activation_contract", "activation_operators", "tp_axis")

_SOURCE_LAYOUTS = ("unpacked_per_expert", "out_first_chunked", "in_first_interleaved")


def dense_tp_axis(module: str, explicit: str | None = None) -> str:
    """Use the plan axis when given. Otherwise use the vLLM Linear owner."""
    if explicit is not None:
        return explicit
    *parents, leaf = module.split(".")
    if "hyper_connection_mixer" in parents:
        return "none"
    if parents and parents[-1] == "feed_forward" and leaf in ("w1", "w3", "w13", "w2"):
        return "row" if leaf == "w2" else "column"
    if leaf == "in_proj" and parents and parents[-1] in ("conv", "short_conv"):
        return "column"
    if leaf in ("lm_head", "embed_tokens", "q_proj", "k_proj", "v_proj", "qkv_proj", "qkv",
                "gate_proj", "up_proj", "gate_up_proj", "in_proj_qkvz", "in_proj_qkv", "in_proj_z",
                "in_proj_b", "in_proj_a", "in_proj_ba", "in_proj_qkvbfg_a", "kv_proj", "key_proj",
                "value_proj", "q_b_proj", "kv_b_proj", "fc_embedding", "fc_hidden",
                "input_mix_weight_down", "block_inject_weight", "input_mix_weight_down_block_inject"):
        return "column"
    return "row" if leaf in ("o_proj", "out_proj", "down_proj") else "none"


def passthrough_placement(spec) -> str | None:
    """The placement a passthrough entry states, or None (bare passthrough or quantized entry)."""
    return spec.get("placement") if isinstance(spec, dict) and "passthrough" in spec else None


def is_passthrough_entry(spec) -> bool:
    """Whether a valid entry copies its source tensor: a bare spelling or a placement object."""
    return spec in _PASSTHROUGH or isinstance(spec, dict) and "passthrough" in spec


def split_serving_plan(document) -> tuple[str | None, dict]:
    """Validate a plan document and return its schema and entries."""
    validate_serving_plan(document)
    entries = dict(document)
    return entries.pop(SCHEMA_KEY, None), entries


def planned_scale_group_k(spec, tensor):
    """Only NVFP4 permits an override map with an implicit K16 baseline."""
    if "unit_scale_group_k" in spec:
        if spec.get("grid") == "E4M3" and "scale_group_k" not in spec:
            raise ValueError("E4M3 unit_scale_group_k requires a stack scale_group_k")
        return spec["unit_scale_group_k"].get(tensor.removesuffix(".weight"), spec.get("scale_group_k", 16))
    return spec.get("scale_group_k")


def validate_serving_plan(entries) -> None:
    """Refuse a plan outside ``tessera.serving_plan.v1``, naming the entry.

    This is the argument-time half of the plan contract; the publication gate
    (``tessera.serving_parts.validate_explicit_plan``) holds the plan to the
    same entry shape again when it checks the export's obligations against
    it.  A refusal here names the offending entry (and field), because a
    malformed entry is a typo in the run's instructions and finding it after
    the first encode costs the encode.
    """
    if not isinstance(entries, dict):
        raise ValueError(
            "the serving plan must be a JSON object mapping tensor or stack "
            "names to entries")
    if SCHEMA_KEY in entries:
        declared = entries[SCHEMA_KEY]
        if type(declared) is not str or declared != SERVING_PLAN_SCHEMA:
            raise ValueError(
                f"has an invalid {SCHEMA_KEY!r} {declared!r}: this validator reads "
                f"{SERVING_PLAN_SCHEMA}")
    for name, spec in entries.items():
        if name == SCHEMA_KEY:
            continue
        if spec in _PASSTHROUGH:
            continue
        if not isinstance(spec, dict):
            raise ValueError(
                f"has an invalid entry {name!r}: an entry is "
                f'"PASSTHROUGH"/"BF16" or an object carrying "grid" and "q256"')
        annotations = spec.get(PRODUCER_ANNOTATIONS)
        if annotations is not None and not isinstance(annotations, dict):
            raise ValueError(
                f"has an invalid entry {name!r}: {PRODUCER_ANNOTATIONS!r} "
                f"must be an object, got {annotations!r}")
        if "body" in spec:
            try:
                normalize_mcw1_entry(spec, name)
            except ValueError as exc:
                raise ValueError(f"has an invalid entry {name!r}: {exc}") from exc
            continue
        if "passthrough" in spec:
            unknown = sorted(set(spec) - {"passthrough", "placement", PRODUCER_ANNOTATIONS})
            if unknown:
                raise ValueError(f"has an invalid entry {name!r}: field(s) {unknown} are not in a placement "
                                 f"entry, which carries passthrough, placement and {PRODUCER_ANNOTATIONS}")
            if spec["passthrough"] not in _PASSTHROUGH or spec.get("placement") not in EMBED_PLACEMENTS:
                raise ValueError(f"has an invalid entry {name!r}: passthrough must be one of {_PASSTHROUGH} "
                                 f"and placement one of {EMBED_PLACEMENTS}, got {spec['passthrough']!r} "
                                 f"and {spec.get('placement')!r}")
            if not isinstance(name, str) or name.endswith(STACK_SUFFIX):
                raise ValueError(f"has an invalid entry {name!r}: placement is an input embedding field, "
                                 f"never a {STACK_SUFFIX} stack field")
            continue
        unknown = sorted(set(spec) - set(_OWNED_FIELDS) - {PRODUCER_ANNOTATIONS})
        if unknown:
            raise ValueError(
                f"has an invalid entry {name!r}: field(s) {unknown} are not in "
                f"the {SERVING_PLAN_SCHEMA} schema")
        missing = [field for field in ("grid", "q256") if field not in spec]
        if missing:
            raise ValueError(
                f"has an invalid entry {name!r}: missing {missing}")
        if type(spec["q256"]) is not int:
            raise ValueError(
                f"has an invalid entry {name!r}: q256 must be an integer, "
                f"got {spec['q256']!r}")
        if not isinstance(spec["grid"], str):
            raise ValueError(
                f"has an invalid entry {name!r}: grid must be one of the four "
                f"grid names, got {spec['grid']!r}")
        # Torch-free homes: the control imports the encoder (torch), so the
        # validator resolves grid names through the alphabet (CI ``pure``).
        from .alphabet import grid_for_name
        from .errors import GrammarError
        try:
            grid = grid_for_name(spec["grid"])
        except GrammarError as exc:
            raise ValueError(
                f"has an invalid entry {name!r}: {exc}") from exc
        module_activation_selection(family_for(grid), spec, name)
        layout = spec.get("source_layout")
        if layout is not None:
            if not isinstance(name, str) or not name.endswith(STACK_SUFFIX):
                raise ValueError(
                    f"has an invalid entry {name!r}: source_layout is a stack "
                    f"field, carried only on a {STACK_SUFFIX} entry")
            if layout not in _SOURCE_LAYOUTS:
                raise ValueError(
                    f"has an invalid entry {name!r}: source_layout "
                    f"{layout!r} is not one of {_SOURCE_LAYOUTS}")
        if "tp_axis" in spec:
            if not isinstance(name, str) or name.endswith(STACK_SUFFIX):
                raise ValueError(
                    f"has an invalid entry {name!r}: tp_axis is a dense field; a "
                    f"{STACK_SUFFIX} stack cuts each expert on its own fixed axes")
            declared_tp_axis(spec, name)
        if "scale_group_k" in spec or "unit_scale_group_k" in spec:
            if grid.name not in ("E2M1", "E2M1x2", "E4M3"):
                raise ValueError(f"{name!r}: scale_group_k requires E2M1, E2M1x2 or E4M3")
            allowed = MX_SCALE_GROUP_KS if grid.name == "E4M3" else E2M1_SCALE_GROUPS
            k = spec.get("scale_group_k", 16)
            if type(k) is not int or k not in allowed:
                raise ValueError(f"{name!r}: scale_group_k must be an integer in {allowed}")
        for field in ("unit_q256", "unit_scale_group_k"):
            if field not in spec:
                continue
            if not isinstance(name, str) or not name.endswith(STACK_SUFFIX):
                raise ValueError(f"{name!r}: {field} is a routed stack field")
            if not isinstance(spec[field], dict):
                raise ValueError(f"{name!r}: {field} must be an object")
            for unit, value in spec[field].items():
                valid = (isinstance(unit, str) and unit.startswith(name + ".")
                         and not unit.endswith(".weight") and type(value) is int and value > 0)
                if valid and field == "unit_scale_group_k":
                    expert, _, role = unit[len(name) + 1:].partition(".")
                    valid = (re.fullmatch(r"0|[1-9][0-9]*", expert) and value in allowed
                             and (role in MOE_SHARD_PROJECTIONS or role in MOE_SHARD_PROJECTIONS.values()))
                if not valid:
                    expected = "a positive integer rung" if field == "unit_q256" else f"a width in {allowed}"
                    raise ValueError(f"{name!r}: {field}[{unit!r}] must name a canonical projected "
                                     f"unit with {expected}, got {value!r}")


def dense_rank_shape(rows: int, cols: int, tp_axis: "str | None", tp_size: int) -> tuple[int, int]:
    """One rank's ``(rows, cols)`` of a dense Linear cut ``tp_size`` ways on ``tp_axis``."""
    if tp_size == 1 or tp_axis in (None, "none"):
        return rows, cols
    cut = TP_AXES.index(tp_axis)
    shape = [rows, cols]
    if shape[cut] % tp_size:
        raise ValueError(f"tp_axis {tp_axis!r} cuts {shape[cut]} {('rows', 'columns')[cut]} "
                         f"{tp_size} ways, which does not divide")
    shape[cut] //= tp_size
    return shape[0], shape[1]


def family_for(grid) -> str:
    """The stock tile family a grid decodes to."""
    if grid.name == "BF16":
        return TESSERA_BF16
    return TESSERA_FP8 if grid.name == "E4M3" else TESSERA_NVFP4


def module_scheme_key(grid, q256: int, structure: str = STRUCTURE_DENSE, *,
                      activation_contract: str | None = None, scale_group_k=None) -> tuple:
    """The facts every role of one vLLM-fused module must agree on.

    NOT ``(grid, q256)`` (#37).  vLLM builds one quant method per module, so
    what has to be shared is what that method is built from -- the family, and
    with it the grid, body and scale plane its route decodes to one tile.  The
    RATE is not one of them: every decoder in ``tessera.serving`` reads a role
    from that role's OWN manifest, and the runtime says so in a value
    (``runtime_contract.json``'s ``fused_module.fields``, checked against
    ``scheme.FUSED_MODULE_FIELDS``).  The old key compared the rate too, so a
    group whose members took different rungs -- which is exactly what a
    producer's group knapsack allocates, folded ON by default -- was passed
    through at source precision by the exporter, and the allocator's chosen
    point had no Tessera export at all.

    The key reads body and plane from ``served_recipe`` rather than from
    the research recipe. Dense and routed E2M1x2 units share WINDOW L14.
    The exporter joins roles with the same grid, body, scale plane, and activation operator. ``check_recipe`` owns reader admission.
    """
    # Lazy: ``tessera.export`` imports torch, and this module stays on the
    # torch-free side of that boundary (CI ``pure``) -- the key needs the
    # served recipe only here, never at import time.
    from .export import served_recipe
    recipe = served_recipe(grid, q256, structure, scale_group_k=scale_group_k)
    family = family_for(grid)
    fields = {} if activation_contract is None else {"activation_contract": activation_contract}
    return (family, grid.name, recipe.body.name, recipe.scale_plane.name,
            module_activation_contract(family, fields, grid.name))
