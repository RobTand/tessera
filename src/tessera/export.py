"""Write a Tessera checkpoint, and read one back.

``build_unit_artifact`` already turns one encoded Linear into bytes that
``read_unit_artifact`` inverts exactly.  This module is the model-level walk
around that seam: encode the Linears a plan names, copy everything else
verbatim, and record the identity a reader needs to accept the result.

**Rungs are addressed by ``(grid, q256)``, not by name.**  A rung *name* like
``TESSERA_E2M1_K2_R896`` is PrismaQuant's label for an allocator candidate; the
thing the wire commits to is ``encoder_profile_id``, which hashes the code, the
forest construction, the rate set, the grid digest and -- since schema minor
5, conditionally -- the reach spellings that move bytes.  Keeping the parser on
the producer side and the identity on the wire means a mislabelled artifact is
still *unambiguous* -- the reader rebuilds the grid from the profile id and
refuses anything it cannot reproduce.  Two spellings of one spec is the failure
that identity discipline exists to prevent, so there is deliberately only one
place the grid is decided.

**Rendering identity is asserted, not assumed** (principle 8).  Every unit is
read back off its own bytes and compared to the encoder's reconstruction before
it is written.  The surrogate that priced the Linear, the KL that validated it,
and the bytes that ship are then the same tensor by construction rather than by
three code paths agreeing.

**The artifact declares itself unbacked** (principle 9).  This library path
writes ``route_status: "unbacked"``: it runs no serving-gate check, so nothing
downstream can mistake "exportable" for "servable".  Servable wires are
decided at the serving boundary by ``tessera.serving.scheme``
(``refuse_unserveable_wire`` over the packaged ``runtime_contract.json``),
which the serving exporter applies before encoding; the runtime that decodes
these bytes ships in this package as ``tessera.serving``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import os
from pathlib import Path
from typing import Sequence

import torch

from .alphabet import PayloadGrid, grid_digest, grid_for_name
from . import decode
from .encode import InitialLutScales, identity_v1_unit, prepare_initial_lut_scales
from .checkpoint_identity import _file_stamp, output_part_stamp, sha256_file, source_part_identity
from .container import SCHEMA_MINOR
from .errors import GrammarError
# The TP-agnosticism rule lives with the cutter (``tessera.slicing``); the
# exporter reads it rather than restating it.
from .slicing import tp_agnostic_at_minor
from .hessian_capture import CAPTURE_CONTEXT, HESSIAN_IDENTITY
from .manifest import (BodyKind, IDENTITY_V1_SHA256, RotationState, ScalePlaneKind,
                       require_mx_scale_group_k, resolve_mx_scale_group)
from .trellis import ConvCode
from .encoder_identity import _resolve_fixture_id, encoder_fixture_id, stamped_fixture_id
from .unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact

from .activation_source import (
    ActivationSource, DEFAULT_LDLQ_BLOCK, DEFAULT_LDLQ_SIGMA, DEFAULT_REFIT_OBJECTIVE,
    _SEAL_PREFETCH_ENV, _prefetch_seal_digests, _tensor_signature, device_fingerprint,
    HoutDiagsSubset, build_hout_diags_index, load_hout_diags_subset,
)
from .wire_recipes import (
    BF16_CHANNEL_SIGMA, BF16_RECIPE, BF16_WINDOW_BITS, DEFAULT_BODY, DEFAULT_CHANNEL_SIGMA,
    DEFAULT_SCALE_PLANE, DEFAULT_SPAN, DEFAULT_WINDOW_BITS, DEFAULT_WINDOW_SEED,
    DEFAULT_WINDOW_SIGMA, E2M1X2_SERVED_RECIPE, E2M1X2_SERVED_WINDOW_BITS, E2M1X2_SUBCAP_RECIPE,
    E2M1X2_SUBCAP_WINDOW_BITS, E4M3_RECIPE, E4M3_WINDOW_BITS, PER_RUNG, RecipeRange, TCQ_RECIPE,
    WireRecipe, _BODY_NAMES, _PLANE_NAMES, _plane_name, _recipe_kwargs, _resolve_recipe, recipe_at, recipe_table,
    rung_ceiling, served_recipe, tcq_cap_q256, wire_recipe,
)
from .linear_encoding import (
    DEFAULT_CODE, DEFAULT_GROUP, DEFAULT_HALF, DEFAULT_SCALE_REFIT, DEFAULT_TRELLIS_WEIGHTING,
    ExportedUnit, SHARED_PER_UNIT_SETTINGS, _plan_for, plan_cache_bound,
    ColumnImportanceScores, prepare_column_importance_scores,
)
from . import linear_encoding

__all__ = [
    "CONTAINER_VERSION",
    "DEFAULT_SPAN",
    "DEFAULT_SCALE_PLANE",
    "ExportReport",
    "ExportedUnit",
    "ColumnImportanceScores",
    "prepare_column_importance_scores",
    "WireRecipe",
    "wire_recipe",
    "served_recipe",
    "E2M1X2_SERVED_RECIPE",
    "E2M1X2_SERVED_WINDOW_BITS",
    "DEFAULT_LDLQ_SIGMA",
    "DEFAULT_LDLQ_BLOCK",
    "DEFAULT_REFIT_OBJECTIVE",
    "HESSIAN_IDENTITY",
    "ActivationSource",
    "HoutDiagsSubset",
    "build_hout_diags_index",
    "load_hout_diags_subset",
    "E4M3_RECIPE",
    "BF16_RECIPE",
    "E2M1X2_SUBCAP_RECIPE",
    "E4M3_WINDOW_BITS",
    "BF16_WINDOW_BITS",
    "BF16_CHANNEL_SIGMA",
    "E2M1X2_SUBCAP_WINDOW_BITS",
    "tcq_cap_q256",
    "RecipeRange",
    "recipe_table",
    "recipe_at",
    "rung_ceiling",
    "PER_RUNG",
    "plan_for",
    "encode_linear",
    "repack_mxfp4", "unpack_mxfp4",
    "encode_settings_from_config",
    "export_checkpoint",
    "export_checkpoint_streaming",
    "grid_from_config",
    "load_tessera_weight",
    "read_checkpoint_config",
]

#: Bumped when the on-disk *container* changes shape.  The per-unit wire has
#: its own identity (``encoder_profile_id``); this versions the checkpoint
#: layout around it -- the tensor suffix, the config schema, the plan encoding.
CONTAINER_VERSION = 1

#: The suffix a quantized Linear's bytes are stored under.  A reader that does
#: not know Tessera sees an opaque uint8 tensor under a name that is not the
#: original, so it cannot silently load the blob *as* a weight.
BLOB_SUFFIX = ".tessera"

@dataclass(frozen=True)
class ExportReport:
    """What was written, and what it weighs."""

    units: "tuple[ExportedUnit, ...]"
    passthrough_bytes: int
    quantized_bytes: int
    quantized_params: int
    grid_digest: str

    @property
    def body_bpp(self) -> Fraction:
        """bpp over *quantizable* parameters only (principle 12).

        Passthrough tensors -- embeddings, norms, anything the plan left alone
        -- are excluded from the denominator and reported separately, because
        a bpp that silently averages them in is not comparable to anyone's.
        """
        if not self.quantized_params:
            return Fraction(0)
        return Fraction(self.quantized_bytes * 8, self.quantized_params)

    @property
    def total_bytes(self) -> int:
        return self.passthrough_bytes + self.quantized_bytes


def repack_mxfp4(packed: torch.Tensor, scales: torch.Tensor, *, name: str = "unit") -> bytes:
    """Write an exact K32 unit. The complete transition table is this recipe's fixture."""
    unit = identity_v1_unit(packed, scales)
    return build_unit_artifact(unit, name, grid_for_name("E2M1x2"), 2048,
                               fixture_id=IDENTITY_V1_SHA256)[2]


def unpack_mxfp4(blob: bytes, *, shared_tables=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return horizontal packed bytes and E8M0 words on the CPU."""
    return decode.unpack_mxfp4(parse_unit_artifact(blob, shared_tables=shared_tables))


def encode_linear_planes(weight: torch.Tensor, *, grid: PayloadGrid, q256: int, **kwargs):
    """Encode one weight and stamp the manifest with this encoder's identity."""
    return linear_encoding.encode_linear_planes(
        weight, grid=grid, q256=q256, stamp=_resolve_fixture_id, **kwargs
    )


def encode_linears_planes(weights: Sequence[torch.Tensor], *, grid: PayloadGrid, q256: int, **kwargs):
    """Encode a batch and stamp each manifest with this encoder's identity."""
    return linear_encoding.encode_linears_planes(
        weights, grid=grid, q256=q256, stamp=_resolve_fixture_id, **kwargs
    )


def encode_linears(weights: "Sequence[torch.Tensor]", **kwargs) -> "list[ExportedUnit]":
    """``encode_linears_planes`` returning the serialised units alone.

    The batched ``encode_linear``: the keyword surface is
    ``encode_linears_planes``'s, and each returned blob is the blob
    ``encode_linear`` would write for that weight alone.
    """
    return [exported for exported, _, _ in encode_linears_planes(weights, **kwargs)]


def encode_linear(weight: torch.Tensor, **kwargs) -> ExportedUnit:
    """``encode_linear_planes`` returning the serialised unit alone.

    The keyword surface is ``encode_linear_planes``'s, unchanged: ``grid``
    and ``q256`` are required, the wire fields default to the recipe.
    """
    return encode_linear_planes(weight, **kwargs)[0]


_CONFIG = "tessera_config.json"
_INDEX = "model.safetensors.index.json"


def _destination(directory, source=None):
    out = Path(directory)
    if source is not None and out.exists() and out.samefile(source):
        raise ValueError(f"export destination aliases the source directory: {out}")
    for name in (_CONFIG, _INDEX):
        if os.path.lexists(out / name):
            raise FileExistsError(f"{out} already holds {name}. Export into a fresh directory.")
    return out


def _check_plan(tensors, plan):
    missing = sorted(set(plan) - tensors.keys())
    if missing:
        raise KeyError(f"plan names {len(missing)} tensor(s) not present: {missing[:5]}")
    for name in plan:
        key = name + BLOB_SUFFIX
        if key in tensors and key not in plan:
            raise ValueError(f"output key collision between {name!r} and passthrough tensor {key!r}")


class ShardDigests:
    """Bind the parallel hash pass and the safetensors mapping to one file identity."""

    def __init__(self, cache=None):
        self.cache = cache
        self.stamps = {}

    def sha256(self, path):
        with path.open("rb") as handle:
            self.stamps[path] = _file_stamp(os.fstat(handle.fileno()))
            digest = (self.cache.sha256(path) if self.cache is not None
                      else sha256_file(self.verified_path(handle)))
            self.verified_path(handle)
            return digest

    def verified_path(self, handle):
        path = Path(handle.name)
        if _file_stamp(os.fstat(handle.fileno())) != self.stamps[path]:
            raise ValueError(f"source shard changed during export: {path}")
        return Path(f"/dev/fd/{handle.fileno()}")

    @contextmanager
    def open(self, path):
        from safetensors import safe_open

        with path.open("rb") as reader, safe_open(str(self.verified_path(reader)), framework="pt") as shard:
            yield shard
            self.verified_path(reader)

    def require_unchanged(self):
        for path in self.stamps:
            with path.open("rb") as reader:
                self.verified_path(reader)


def export_checkpoint(
    tensors: "dict[str, torch.Tensor]",
    plan: "dict[str, int]",
    out_dir: "str | Path",
    *,
    grid: PayloadGrid,
    code: ConvCode = DEFAULT_CODE,
    group: int = DEFAULT_GROUP,
    half: int = DEFAULT_HALF,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    extra_config: "dict | None" = None,
    verify: bool = True,
    scale_refit: int = DEFAULT_SCALE_REFIT,
    span: "int | None" = None,
    scale_plane: "ScalePlaneKind | None" = None,
    scale_group_k: int | None = None,
    trellis_weighting: str = DEFAULT_TRELLIS_WEIGHTING,
    body: "BodyKind | None" = None,
    window_bits: "int | None" = None,
    window_seed: "int | None" = None,
    window_sigma: "float | None" = DEFAULT_WINDOW_SIGMA,
    channel_sigma: "float | None" = DEFAULT_CHANNEL_SIGMA,
    activation: "ActivationSource | None" = None,
) -> ExportReport:
    """Write ``tensors`` to ``out_dir``, encoding every name ``plan`` rates.

    The wire fields left ``None`` resolve to ``wire_recipe(grid, ...)``
    exactly as in ``encode_linear``; the config records the resolved recipe.

    ``plan`` maps tensor name -> per-position body rate in q256 units.  A name
    in ``plan`` that is absent from ``tensors`` is an error rather than a
    no-op: a plan that silently fails to apply is how an artifact ends up
    heavier than the allocation that justified it.

    ``activation`` supplies per-unit input Hessians and turns on the measured
    activation-aware recipe (LDLQ plus the full-Hessian row-scale refit).  It
    is refused, not ignored, when a planned unit has no Hessian: an encode
    that quietly falls back to weights-only raises nothing and ships a
    different artifact from the one that was priced.  The bytes stay on the
    same wire -- both levers are encoder-side -- and the config records which
    capture shaped them.
    """
    from safetensors.torch import save_file

    out = _destination(out_dir)
    _check_plan(tensors, plan)
    out.mkdir(parents=True, exist_ok=True)
    scale_plane, group, half = resolve_mx_scale_group(grid, scale_plane, scale_group_k, group, half)
    resolve = _resolve_recipe(
        grid, span, scale_plane, body, window_bits, window_seed, window_sigma,
        channel_sigma,
    )
    table = recipe_table(grid, lambda _grid, q: resolve(q))
    _require_config_spellable(table)

    payload: "dict[str, torch.Tensor]" = {}
    units: "list[ExportedUnit]" = []
    passthrough_bytes = 0
    for name, tensor in tensors.items():
        if name in plan:
            unit = encode_linear(
                tensor, grid=grid, q256=plan[name], name=name, code=code,
                group=group, half=half, rotation=rotation,
                with_diagonals=with_diagonals, verify=verify,
                scale_refit=scale_refit, trellis_weighting=trellis_weighting,
                **_recipe_kwargs(resolve(plan[name])),
                **(activation.for_unit(
                    name, tensor.shape[1], tensor.device,
                    scale_plane=resolve(plan[name]).scale_plane,
                    rotation=rotation, with_diagonals=with_diagonals,
                    weight=tensor)
                   if activation is not None else {}),
            )
            units.append(unit)
            payload[name + BLOB_SUFFIX] = torch.frombuffer(
                bytearray(unit.blob), dtype=torch.uint8
            )
        else:
            payload[name] = tensor.contiguous().cpu()
            passthrough_bytes += tensor.numel() * tensor.element_size()

    save_file(payload, str(out / "model.safetensors"))

    quantized_bytes = sum(u.exact_bytes for u in units)
    quantized_params = sum(u.params for u in units)
    report = ExportReport(
        units=tuple(units),
        passthrough_bytes=passthrough_bytes,
        quantized_bytes=quantized_bytes,
        quantized_params=quantized_params,
        grid_digest=grid_digest(grid),
    )

    _write_config(out, grid, code, group, half, rotation, with_diagonals,
                  report, plan, extra_config, scale_refit, trellis_weighting, table,
                  activation)
    return report


def _require_config_spellable(table: "tuple[RecipeRange, ...]") -> None:
    """Refuse, before a byte is written, a table the config could not record.

    Both exporters call this right after the recipe table resolves: a plane
    the config cannot spell (``_plane_name``) would otherwise be found by
    ``_write_config`` after the safetensors file is on disk.
    """
    for row in table:
        _plane_name(row.recipe.scale_plane)


def _projected(recipes: "tuple[WireRecipe, ...]", field, mixed=PER_RUNG):
    """A recipe field for the config's flat keys: its value when every recipe
    the checkpoint used agrees, else ``mixed`` -- the flat keys are a
    projection of ``wire.recipes`` over the plan's rungs, kept for readers
    of the earlier configs, and a projection that averaged two bodies into
    one would be a lie."""
    values = {field(recipe) for recipe in recipes}
    return next(iter(values)) if len(values) == 1 else mixed


def _used_recipes(table: "tuple[RecipeRange, ...]", rungs) -> "tuple[WireRecipe, ...]":
    """The distinct recipes the rungs in ``rungs`` resolve to on ``table``;
    every recipe of the table when no rung is known."""
    rungs = sorted(set(rungs))
    if not rungs:
        return tuple(dict.fromkeys(entry.recipe for entry in table))
    return tuple(dict.fromkeys(recipe_at(table, q) for q in rungs))


#: What ``_write_config`` writes, classified by whether two parts of ONE
#: shard-split export may legitimately differ on it.  Dotted paths, because the
#: config nests; ``accounting``, ``plan``, ``rungs_q256`` and
#: ``activation_aware`` are named at their top level and not descended into,
#: since their leaves are per-tensor or per-capture rather than fixed.
#:
#: This is not a roster beside the writer.  ``_check_config_fields`` compares it
#: against the dict ``_write_config`` just built, on every export, and refuses
#: when they disagree -- so a field added, renamed or dropped below shows up
#: here or the export stops.  That is what lets a merge guard *read* this list
#: instead of restating it: ``experiments/merge_tessera_parts.py`` used to name
#: three fields (``source_model``, ``prismaquant_plan``, ``inherits``) that
#: arrive through one GLM driver's ``extra_config`` and that no exporter
#: writes, so it refused every pair of parts a plain export produced and blamed
#: the exporter for it (tessera#137).
#:
#: ``CONFIG_ENCODING_FIELDS`` describe the ENCODING: identical across every
#: part of one export, or the parts are two artifacts.
CONFIG_ENCODING_FIELDS = (
    "quant_method", "container_version", "encoder_fixture_id", "blob_suffix",
    "grid.digest", "grid.name", "grid.base", "grid.partition", "grid.arity",
    "grid.size", "grid.rate_cap",
    "conv_memory", "conv_generators",
    "trellis.span", "trellis.weighting",
    "body.kind", "body.window_bits", "body.seed", "body.sigma",
    "scale.group", "scale.half", "scale.refit", "scale.schedule", "scale.plane",
    "scale.sigma",
    "wire.recipes",
    "rotation", "with_diagonals", "route_status", "requires_serve_flags",
    "schema_minor", "tp_agnostic",
)

#: Not compared across parts, and for two different reasons.  ``accounting``
#: and ``rungs_q256`` are per-part by construction -- a shard subset has its
#: own byte counts and its own rungs -- so a merge sums or unions them.
#: ``plan`` and ``source`` are the assembly contract (tessera#300), and a merge
#: PROVES them rather than comparing or unioning: every part stamps the whole
#: checkpoint's plan (the one it was cut to; ``export_checkpoint_streaming``
#: refuses a plan naming a tensor no shard of the source holds) and the
#: identity of the source it read (``tessera.checkpoint_identity.source_part_identity``:
#: config, auxiliary files, the whole tensor inventory and the sha256 of each
#: shard this part read; ``null`` from the in-memory ``export_checkpoint``,
#: which reads no checkpoint).  The merge requires one plan across the parts,
#: proves each part's shards against the source it publishes for, and proves
#: each part's owned slice of the plan against that part's actual output --
#: blob present, raw tensor absent, the blob's own manifest at the planned
#: rung -- before it copies a byte.
#:
#: ``output`` is the other half of that contract (tessera#337): the sha256 of
#: every shard THIS run wrote (``tessera.checkpoint_identity.output_part_identity``;
#: ``null`` from the in-memory ``export_checkpoint``, which is not a part).
#: ``source`` proves which checkpoint went in and cannot prove which bytes came
#: out, so a directory holding one run's shards under another run's seal passed
#: every check the merge had.  Per-part like ``source``, and proved the same
#: way: the merge hashes each part's shards and holds them to this stamp.
CONFIG_PER_PART_FIELDS = ("accounting", "output", "plan", "rungs_q256", "source")

#: The activation-aware block: ``null`` on a weights-only export and a dict
#: otherwise, so it is neither an encoding field that always resolves nor a
#: per-part one.  A merge compares the fields inside it that decide whether two
#: halves met the same Hessian.
CONFIG_ACTIVATION_FIELD = "activation_aware"


def _config_leaves(config: "dict", stop: "frozenset[str]") -> "set[str]":
    """The dotted paths of ``config``, not descending into ``stop``."""
    leaves = set()
    for key, value in config.items():
        if key in stop or not isinstance(value, dict):
            leaves.add(key)
            continue
        leaves.update(f"{key}.{tail}" for tail in _config_leaves(value, frozenset()))
    return leaves


def _check_config_fields(config: "dict") -> None:
    """Refuse a config whose fields are not the ones this module declares.

    Run on the dict ``_write_config`` built, before a driver's ``extra_config``
    is merged in -- those keys are the driver's and are not this module's to
    declare.  A guard elsewhere decides what two parts must agree on by reading
    the declaration above, and a list that can silently stop describing the
    writer is the bug this check exists to make impossible.
    """
    stop = frozenset(CONFIG_PER_PART_FIELDS) | {CONFIG_ACTIVATION_FIELD}
    declared = set(CONFIG_ENCODING_FIELDS) | stop
    written = _config_leaves(config, stop)
    if declared != written:
        raise GrammarError(
            "the exported config does not match what tessera.export declares "
            f"it writes: undeclared {sorted(written - declared)}, declared but "
            f"unwritten {sorted(declared - written)}. Update "
            "CONFIG_ENCODING_FIELDS / CONFIG_PER_PART_FIELDS beside the field "
            "you moved -- a merge guard reads them to decide which fields two "
            "parts must agree on.")


def _write_config(out: Path, grid, code, group, half, rotation, with_diagonals,
                  report: "ExportReport", plan: "dict[str, int]",
                  extra_config: "dict | None", scale_refit: int = 0,
                  trellis_weighting: str = "none",
                  table: "tuple[RecipeRange, ...] | None" = None,
                  activation: "ActivationSource | None" = None,
                  source: "dict | None" = None,
                  output: "dict | None" = None) -> None:
    if table is None:
        table = recipe_table(grid)
    used = _used_recipes(table, plan.values())
    span = _projected(used, lambda r: int(r.span), mixed=None)
    plane = _projected(used, lambda r: _plane_name(r.scale_plane))
    body = _projected(used, lambda r: _BODY_NAMES[BodyKind(r.body)])
    window_bits = _projected(used, lambda r: int(r.window_bits), mixed=None)
    window_seed = _projected(used, lambda r: int(r.window_seed), mixed=None)
    window_sigma = _projected(
        used, lambda r: None if r.window_sigma is None else float(r.window_sigma), mixed=None)
    channel_sigma = _projected(
        used, lambda r: None if r.channel_sigma is None else float(r.channel_sigma),
        mixed=None)
    config = {
        "quant_method": "tessera",
        "container_version": CONTAINER_VERSION,
        # Which *encoder* cut the bytes, derived from what it does rather than
        # declared by anyone (``encoder_identity``, tessera#101).  Written by
        # every part one exporter produces, which is what keeps the merge
        # guard from comparing a missing key against a missing key and
        # passing; the guard compares this stamped string and computes
        # nothing, so only a process that is about to encode ever pays for it.
        "encoder_fixture_id": encoder_fixture_id().hex(),
        "blob_suffix": BLOB_SUFFIX,
        "grid": {
            # The digest is the wire identity and the only field a reader may
            # trust.  The name and base are recorded so the config can be
            # *audited* -- a config that cannot say which grid it used forces
            # every reader to reverse a hash to answer "what format is this?".
            "digest": grid_digest(grid),
            "name": grid.name,
            "base": grid.name.split("x")[0],
            "partition": grid.partition,
            "arity": grid.arity,
            "size": grid.size,
            "rate_cap": grid.rate_cap,
        },
        "conv_memory": code.memory,
        # The generators are wire too (bound into the encoder profile id): a
        # code of the same memory order with different taps emits streams
        # that decode to other weights.  Octal strings, the notation the
        # code's own table uses; a config without this key means the table's
        # default for its memory order, which is what every earlier artifact
        # was written with.
        "conv_generators": [oct(g) for g in code.generators],
        # The trellis span is wire (manifest field, profile-id tag).  Recorded
        # here as well so a merge can refuse parts built at different spans
        # without opening a blob.
        # ``weighting`` is the Viterbi's branch-metric weight (an encoder
        # setting: ``none`` = per-half normalised error, ``scale`` = true
        # squared error); the merge guard compares it like ``scale.refit``.
        "trellis": {"span": span, "weighting": str(trellis_weighting)},
        # The BODY kind (schema minor 2).  ``window_bits`` is wire (manifest
        # field, profile-id tag); ``seed`` and ``sigma`` are the table's
        # construction parameters -- the table itself is on the plane, so a
        # reader never needs them, but a replay does and a merge must compare
        # them: two halves over different tables are two artifacts.  A config
        # without this key means the TCQ body, which is every artifact before
        # the field existed.  These flat keys, ``trellis.span`` and
        # ``scale.plane`` are projections of ``wire.recipes`` over the rungs
        # this checkpoint used: when those rungs' recipes differ they read
        # ``per-rung`` (``null`` for the numbers) and the table is the truth.
        "body": {"kind": body, "window_bits": window_bits, "seed": window_seed,
                 "sigma": window_sigma},
        # ``refit`` counts trellis passes (= refits); ``schedule`` says how they
        # interleave, because the same count meant a different encoder before
        # 61df165 (k refits BETWEEN k+1 passes) -- the merge guard compares both.
        # ``plane`` is the segment-2b kind: ``s6b`` (E8M0 base + nibble),
        # ``mx`` (UE8M0 per group), ``lut16`` (a nibble index) or
        # ``channel`` (schema minor 3: one fp16 word per output row on
        # DIAG_SV times a global; ``sigma`` is the source spread, in grid
        # units, the rows were scaled to and the table/forest modelled).
        "scale": {"group": group, "half": half, "refit": scale_refit,
                  "schedule": "amax" if scale_refit == 0 else "trailing-refit",
                  "plane": plane, "sigma": channel_sigma},
        # The recipe at every rung of the grid, as contiguous q256 ranges:
        # body, span, plane, window table parameters and modelled spreads.  A
        # function of the exporter's resolver alone, never of the plan, so
        # every part of one checkpoint carries the same table (the merge
        # guard compares it) and a replay of any rung finds its meaning here
        # (``encode_settings_from_config``).
        "wire": {"recipes": [entry.to_config() for entry in table]},
        "rotation": rotation.name,
        "with_diagonals": bool(with_diagonals),
        "route_status": "unbacked",
        "requires_serve_flags": [],
        # The container schema minor these bytes are written at, and what it
        # admits.  ``tp_agnostic`` is DERIVED from the minor beside it by
        # ``slicing.tp_agnostic_at_minor`` -- the one home of that rule, which
        # lives with the cutter -- and never typed: what the exporter knows is
        # whether the bytes it just wrote are sliceable at load, which is a
        # property of the wire (minor 4 appended the shard record and the
        # INITIAL_STATE plane) and not of any TP degree an operator passes.
        # The exporter never learns that degree.  ``serving.sharding.
        # require_a_cuttable_artifact`` reads this declaration back at load and
        # refuses a world size above one against bytes that cannot be cut,
        # which is the gate the ``tp_size: 1`` this replaces only described
        # (tessera#328).
        "schema_minor": SCHEMA_MINOR,
        "tp_agnostic": tp_agnostic_at_minor(SCHEMA_MINOR),
        "accounting": {
            "quantized_params": report.quantized_params,
            "quantized_bytes": report.quantized_bytes,
            "passthrough_bytes": report.passthrough_bytes,
            "body_bpp": float(report.body_bpp),
            "body_bpp_exact": [report.body_bpp.numerator,
                               report.body_bpp.denominator],
        },
        # Which Hessian shaped these bytes, and what was done with it.
        # ``null`` means a weights-only encode -- reproducible from the source
        # weights and this config alone.  A dict means it is NOT: the bytes
        # depend on the named capture, so the merge guard compares every field
        # here and refuses parts built against different Hessians, and
        # ``encode_settings_from_config`` refuses to hand back encode arguments
        # that would silently replay the unit weights-only.
        "activation_aware": None if activation is None else activation.config_block(),
        "plan": dict(plan),
        "rungs_q256": sorted({u.q256 for u in report.units}),
        # Which checkpoint these bytes were cut from: the content identity the
        # streaming exporter took of the shards it read (schema, config and
        # auxiliary hashes, the whole tensor inventory, sha256 per shard read;
        # ``tessera.checkpoint_identity.source_part_identity``).  ``null`` means the
        # in-memory exporter wrote tensors it was handed and read no
        # checkpoint, which is what a shard-split merge refuses to bind to.
        "source": source,
        # And which bytes this run WROTE: the sha256 of each shard it just
        # finished (``tessera.checkpoint_identity.output_part_identity``,
        # tessera#337).  Written last, because the config is the only file
        # that can hold the receipt for the others.  ``null`` from the
        # in-memory ``export_checkpoint``: it writes one file and replaces it
        # whole or not at all, so it has no partial-replacement window to
        # seal against, and it is not a part a merge assembles.
        "output": output,
    }
    _check_config_fields(config)
    if extra_config:
        # A driver's ``extra_config`` is its own vocabulary beside the
        # exporter's fields, never over them: a driver that could restate
        # ``source`` or ``plan`` would turn the receipt a merge proves into a
        # declaration.
        clash = sorted(set(extra_config) & set(config))
        if clash:
            raise GrammarError(
                f"extra_config restates field(s) the exporter writes: {clash}. "
                "Those are the exporter's receipt of what it did; a driver adds "
                "keys of its own beside them.")
        config.update(extra_config)
    data = json.dumps(config, indent=2)
    with (out / _CONFIG).open("x") as handle:
        handle.write(data)


def export_checkpoint_streaming(
    source_dir: "str | Path",
    out_dir: "str | Path",
    plan: "dict[str, int]",
    *,
    grid: PayloadGrid,
    code: ConvCode = DEFAULT_CODE,
    group: int = DEFAULT_GROUP,
    half: int = DEFAULT_HALF,
    rotation: RotationState = RotationState.NONE,
    with_diagonals: bool = False,
    device: "str | torch.device" = "cuda",
    extra_config: "dict | None" = None,
    verify: bool = True,
    scale_refit: int = DEFAULT_SCALE_REFIT,
    copy_aux: bool = True,
    progress=None,
    shard_filter: "set[str] | None" = None,
    span: "int | None" = None,
    scale_plane: "ScalePlaneKind | None" = None,
    scale_group_k: int | None = None,
    trellis_weighting: str = DEFAULT_TRELLIS_WEIGHTING,
    body: "BodyKind | None" = None,
    window_bits: "int | None" = None,
    window_seed: "int | None" = None,
    window_sigma: "float | None" = DEFAULT_WINDOW_SIGMA,
    channel_sigma: "float | None" = DEFAULT_CHANNEL_SIGMA,
    activation: "ActivationSource | None" = None,
) -> ExportReport:
    """Export shard-by-shard, holding one shard in memory at a time.

    The in-memory ``export_checkpoint`` cannot touch the models this format
    exists for: the target is a 100B-plus checkpoint whose weights never fit
    beside their own encoding.  One output shard is written per input shard, so
    the mapping stays 1:1 and a partial run is inspectable rather than opaque.

    Encoding runs on ``device``; the trellis is the whole cost of an export and
    it is a GPU job (principle 7).

    ``shard_filter`` restricts the run to a subset of input shards.  The 1:1
    shard mapping is what makes this safe: shards share no state -- the plan is
    per-tensor, the forests are rebuilt per (grid, rung, width) and cached, and
    nothing accumulates across shards except the report -- so N boxes each
    taking a disjoint subset produce exactly the files one box would have
    written, and the run becomes embarrassingly parallel across a fleet.  The
    index and accounting a filtered run writes cover **only its own shards**;
    ``experiments/merge_tessera_parts.py`` assembles the parts.  This exists
    because a 320B-parameter export is nine hours on one GB10 and the second
    one was idle at 4 W.

    What lets that merge *prove* the assembly rather than trust filenames
    (tessera#300): every part's config stamps the whole plan it was cut to
    (``plan``; a name no shard of the source holds is refused here, filtered
    or not, as a mistyped plan) and the content identity of the source it read
    (``source``: ``tessera.checkpoint_identity.source_part_identity`` -- config and
    auxiliary hashes, the whole tensor inventory as the shard headers
    reproduce it, and the sha256 of each shard this run read).  The stamp is
    taken before the first encode, against the index-verified inventory, and
    costs one pass over the part's own input.

    Both exporters refuse an existing index or config. A retry can replace
    partial shards in a directory without either file. The streaming report
    keeps the unit sizes and names. Its blobs are empty after publication.

    The shards this run does write are stamped in that config (``output``:
    ``tessera.checkpoint_identity.output_part_identity``, one sha256 per shard,
    taken as each is finished), and the merge proves them before assembly the
    way ``merge_serving_parts`` proves a serving part's ``output_sha256``.
    Immutability keeps this exporter from making a mixed directory; the stamp
    is what refuses one made any other way, since ``source`` hashes prove only
    what went in.

    ``activation`` supplies per-unit input Hessians and turns on the measured
    activation-aware recipe (LDLQ plus the full-Hessian row-scale refit).  It
    is refused, not ignored, when a planned unit has no Hessian: an encode
    that quietly falls back to weights-only raises nothing and ships a
    different artifact from the one that was priced.  The bytes stay on the
    same wire -- both levers are encoder-side -- and the config records which
    capture shaped them.
    """
    import shutil

    from safetensors.torch import save_file

    src = Path(source_dir)
    out = _destination(out_dir, src)
    digests = ShardDigests()
    source = source_part_identity(src, shard_filter, digest_cache=digests)
    _check_plan(source["tensors"], plan)
    auxiliary = set(source["auxiliary_sha256"]) - {_CONFIG, _INDEX} if copy_aux else set()
    if out.exists():
        inputs = {_file_stamp((src / name).stat())[:2]
                  for name in set(source["tensors"].values()) | source["auxiliary_sha256"].keys()}
        for name in source["files"].keys() | auxiliary:
            target = out / name
            if target.is_symlink() or (target.exists() and _file_stamp(target.stat())[:2] in inputs):
                raise ValueError(f"output file could overwrite a source file: {target}")
    shards: "dict[str, list[str]]" = {shard: [] for shard in source["files"]}
    for tensor_name, shard in sorted(source["tensors"].items()):
        if shard in shards:
            shards[shard].append(tensor_name)

    out.mkdir(parents=True, exist_ok=True)
    scale_plane, group, half = resolve_mx_scale_group(grid, scale_plane, scale_group_k, group, half)
    resolve = _resolve_recipe(
        grid, span, scale_plane, body, window_bits, window_seed, window_sigma,
        channel_sigma,
    )
    table = recipe_table(grid, lambda _grid, q: resolve(q))
    _require_config_spellable(table)

    units: "list[ExportedUnit]" = []
    passthrough_bytes = 0
    new_weight_map: "dict[str, str]" = {}
    written: "dict[str, str]" = {}

    for position, (shard, names) in enumerate(sorted(shards.items()), start=1):
        payload: "dict[str, torch.Tensor]" = {}
        with digests.open(src / shard) as handle:
            for name in names:
                tensor = handle.get_tensor(name)
                if name in plan:
                    unit = encode_linear(
                        tensor.to(device), grid=grid, q256=plan[name], name=name,
                        code=code, group=group, half=half, rotation=rotation,
                        with_diagonals=with_diagonals, verify=verify,
                        scale_refit=scale_refit,
                        trellis_weighting=trellis_weighting,
                        **_recipe_kwargs(resolve(plan[name])),
                        **(activation.for_unit(
                            name, tensor.shape[1], device,
                            scale_plane=resolve(plan[name]).scale_plane,
                            rotation=rotation, with_diagonals=with_diagonals,
                            weight=tensor.to(device))
                           if activation is not None else {}),
                    )
                    units.append(replace(unit, blob=b""))
                    key = name + BLOB_SUFFIX
                    payload[key] = torch.frombuffer(
                        bytearray(unit.blob), dtype=torch.uint8
                    )
                    del unit
                else:
                    payload[name] = tensor.contiguous()
                    passthrough_bytes += tensor.numel() * tensor.element_size()
                del tensor
            new_weight_map.update(dict.fromkeys(payload, shard))
            save_file(payload, str(out / shard), metadata={"format": "pt"})
            del payload
        written[shard] = sha256_file(out / shard)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress is not None:
            progress(position, len(shards), shard, len(units))

    report = ExportReport(
        units=tuple(units),
        passthrough_bytes=passthrough_bytes,
        quantized_bytes=sum(u.exact_bytes for u in units),
        quantized_params=sum(u.params for u in units),
        grid_digest=grid_digest(grid),
    )
    # ``total_size`` is what the loader reads to size the download: the bytes
    # of the shard files as written (headers included), never the payload
    # accountant's sum, which undercounts by every safetensors header (#138).
    for name in sorted(auxiliary):
        shutil.copy2(src / name, out / name)
        if sha256_file(out / name) != source["auxiliary_sha256"][name]:
            raise ValueError(f"source changed during export: {src / name}")
    digests.require_unchanged()
    (out / _INDEX).write_text(json.dumps(
        {"metadata": {"total_size": sum((out / shard).stat().st_size for shard in shards)},
         "weight_map": new_weight_map}, indent=2))
    _write_config(out, grid, code, group, half, rotation, with_diagonals,
                  report, plan, extra_config, scale_refit, trellis_weighting, table,
                  activation, source, output_part_stamp(written))
    return report


def read_checkpoint_config(out_dir: "str | Path") -> dict:
    return json.loads((Path(out_dir) / _CONFIG).read_text())


def encode_settings_from_config(config: dict, q256: "int | None" = None) -> dict:
    """The ``encode_linear`` keyword arguments that reproduce a written checkpoint.

    A config with a ``wire.recipes`` table resolves the body, span, plane and
    window parameters for rung ``q256`` from the table; when the rungs the
    checkpoint used (``rungs_q256``) share one recipe the rung may be
    omitted, and when they do not a caller that names no rung is refused
    rather than handed the wrong body.

    A config written before a setting existed means the value the exporter
    had *then*, not the value it defaults to now -- the exporter's defaults
    moved on 2026-09-01 (span 2, LUT plane, refit 4, scale-weighted trellis)
    while the 151 GiB GLM export on disk was built at span 1, S6b, refit 0,
    unweighted, under a config that names none of those fields.  Any replay
    that rebuilds encode arguments from a config goes through here, so a
    missing key resolves to its legacy meaning rather than to today's default.
    ``conv_generators`` is read when present and otherwise resolved from the
    memory order's table, which is what every earlier artifact used.

    A config whose ``activation_aware`` block is not ``null`` is **refused**.
    Those bytes were shaped by a named Hessian, and no dict of encode keywords
    can carry one: handing the caller the weights-only settings would replay
    the unit as a different artifact and raise nothing -- the same silent-RTN
    failure the export path refuses on a missing key.  A caller holding the
    capture builds an ``ActivationSource`` and passes it to the exporter; this
    function is not where a Hessian arrives.
    """
    activation_aware = config.get("activation_aware")
    if activation_aware is not None:
        identity = activation_aware.get("hessian", {})
        raise GrammarError(
            "this checkpoint was encoded activation-aware and cannot be replayed "
            "from its config alone: the bytes depend on the Hessian "
            f"{ {f: identity.get(f) for f in HESSIAN_IDENTITY} }. Rebuild that "
            "capture, wrap it in an ActivationSource and pass it to the exporter."
        )
    memory = int(config.get("conv_memory", DEFAULT_CODE.memory))
    generators = config.get("conv_generators")
    code = (ConvCode(memory=memory, generators=tuple(int(g, 8) for g in generators))
            if generators else ConvCode(memory=memory))
    scale = config.get("scale", {})
    trellis = config.get("trellis", {})
    plane = scale.get("plane", "s6b")
    planes = {name: kind for kind, name in _PLANE_NAMES.items()}
    if plane not in planes and plane != PER_RUNG:
        raise GrammarError(f"unknown scale plane {plane!r} in config")
    body = config.get("body", {"kind": "tcq"})
    kind = body.get("kind", "tcq")
    if kind not in ("tcq", "window", PER_RUNG):
        raise GrammarError(f"unknown body kind {kind!r} in config")
    wire = config.get("wire")
    if wire is not None:
        table = tuple(RecipeRange.from_config(e) for e in wire.get("recipes", ()))
        if not table:
            raise GrammarError("the config's wire.recipes table is empty")
        if q256 is None:
            # Without a rung, the checkpoint's own rungs decide: one recipe
            # across them replays without naming one; several refuse.
            rungs = config.get("rungs_q256") or list(config.get("plan", {}).values())
            recipes = _used_recipes(table, rungs)
            if len(recipes) != 1:
                raise GrammarError(
                    "this checkpoint's recipe varies with the rung "
                    f"({len(recipes)} recipes over its rungs); name the unit's q256 "
                    "to replay it"
                )
            recipe = recipes[0]
        else:
            recipe = recipe_at(table, int(q256))
    else:
        if plane == PER_RUNG:
            raise GrammarError("config says per-rung scale planes but carries no wire.recipes")
        if kind == PER_RUNG:
            raise GrammarError("config says per-rung bodies but carries no wire.recipes")
        channel_sigma = scale.get("sigma")
        sigma = body.get("sigma")
        recipe = WireRecipe(
            body=BodyKind.WINDOW if kind == "window" else BodyKind.TCQ,
            span=int(trellis.get("span", 1)) if kind != "window" else 1,
            scale_plane=planes[plane],
            window_bits=int(body.get("window_bits", 0)),
            window_seed=int(body.get("seed", 0)),
            window_sigma=None if sigma is None else float(sigma),
            channel_sigma=None if channel_sigma is None else float(channel_sigma),
        )
    group = scale.get("group", DEFAULT_GROUP)
    return dict(
        code=code,
        group=require_mx_scale_group_k(group) if recipe.scale_plane is ScalePlaneKind.MX else int(group),
        half=int(scale.get("half", DEFAULT_HALF)),
        rotation=RotationState[config.get("rotation", "NONE")],
        with_diagonals=bool(config.get("with_diagonals", False)),
        scale_refit=int(scale.get("refit", 0)),
        trellis_weighting=str(trellis.get("weighting", "none")),
        **_recipe_kwargs(recipe),
    )


def grid_from_config(config: dict) -> PayloadGrid:
    """Resolve the payload grid a config names, and check it against the digest."""
    from .alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, grid_digest, tuple_grid

    spec = config["grid"]
    base = {"E2M1": E2M1_GRID, "E4M3": E4M3_GRID, "BF16": BF16_GRID}.get(spec.get("base"))
    if base is None:
        raise GrammarError(f"unknown grid base {spec.get('base')!r} in config")
    arity = int(spec.get("arity", 1))
    grid = base if arity == 1 else tuple_grid(base, arity, spec.get("partition", "coset"))
    if grid_digest(grid) != spec["digest"]:
        raise GrammarError(
            f"config names grid {spec.get('name')!r} but its digest does not match "
            "the grid this exporter builds from that name; refusing to replay"
        )
    return grid


def _shard_holding(out: Path, key: str) -> Path:
    """Locate the shard holding ``key``, honouring a written index.

    ``export_checkpoint_streaming`` writes one shard per input shard plus an
    index; only the in-memory ``export_checkpoint`` writes a lone
    ``model.safetensors``.  A reader that assumes the single-file layout can
    read back nothing this format actually exports at scale, so the index is
    consulted first and the single file is the fallback, not the rule.
    """
    index_path = out / _INDEX
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if key not in weight_map:
            raise KeyError(f"{key!r} is not in this checkpoint's index")
        return out / weight_map[key]
    return out / "model.safetensors"


def load_tessera_weight(
    out_dir: "str | Path", name: str, device: "str | torch.device" = "cpu"
) -> torch.Tensor:
    """Decode one Linear back out of a written checkpoint."""
    from safetensors import safe_open

    out = Path(out_dir)
    config = read_checkpoint_config(out)
    key = name + config.get("blob_suffix", BLOB_SUFFIX)
    with safe_open(str(_shard_holding(out, key)), framework="pt") as handle:
        if key not in handle.keys():
            raise KeyError(f"{name!r} is not a quantized unit in this checkpoint")
        blob = handle.get_tensor(key)
    return read_unit_artifact(bytes(blob.numpy().tobytes()), device=device)


#: The rate schedule and forests ``encode_linear`` hands the encoder for a
#: grid at a rung, under a public name: a render leg that must stay
#: bit-identical to the exporter builds its plan here and nowhere else.
plan_for = _plan_for
