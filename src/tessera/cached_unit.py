"""Producer receipts for reusing exact unit bytes, without importing serving.

A unit's wire does not record the source weight or calibration Hessian. Those
inputs belong to this receipt; the wire still owns geometry, recipe and encoder
identity. Acceptance compares both against freshly supplied producer inputs.
This is an intake gate, not evidence that a serving runtime supports the unit.
The capabilities trust Python code in this process that can inspect closures,
replace functions, or change shared enum constants such as scale kinds. The
readers check capability identity in private state.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import errno
import hashlib
import inspect
import json
import math
import os
import stat
import struct
from pathlib import Path
from typing import Protocol, runtime_checkable
from weakref import ReferenceType, ref

from .alphabet import grid_for_name
from .container import (ObservedWire, ParsedArtifact, _copy_checked_artifact, _observed_artifact,
                        _observed_digest, parse)
from .encoder_identity import encoder_fixture_id, resumable
from .encode import (DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD, WINDOW_SOURCE_GAUSSIAN,
                     _resolve_window_source_for_recipe, _validate_window_source,
                     _validate_window_source_kurtosis_threshold, is_auto_window_source,
                     window_source_candidates, window_table)
from .scale_channel import default_channel_sigma
from .activation_source import ActivationSource
from .hessian_capture import (
    HESSIAN_IDENTITY, REFERENCE_OWNER_TYPES, ReferenceHessianCollection,
)
from .linear_encoding import DEFAULT_CODE, DEFAULT_GROUP, DEFAULT_HALF, DEFAULT_SCALE_REFIT
from .wire_recipes import E2M1X2_SERVED_RECIPE, WireRecipe, served_recipe
from .grammar import bresenham_rate_schedule
from .errors import GrammarError
from .manifest import BodyKind, ContainerClass, RotationState, ScalePlaneKind, body_rate_cap, resolve_scale_settings
from .mcw1_plan import MCW1_BODY, MCW1_MAGIC, normalize_mcw1_entry
from .checkpoint_identity import unique_json_pairs
from .structure import EMBEDDING_OWNERS, STRUCTURE_DENSE, STRUCTURES
from . import tensor_digest
from .tensor_digest import digest_host_tensor, host_fingerprint, tensor_identity
from .unit_artifact import _reach_attrs, build_unit_artifact, encoder_profile_id
from .unit_codec import ParsedUnit, _parse_container_artifact

CACHE_SCHEMA = "tessera.cached_units.v1"
ROOTED_CACHE_SCHEMA = "tessera.cached_units.v2"
COMPOSED_CACHE_SCHEMA = "tessera.cached_units.v3"
INPUT_SCHEMA = "tessera.cached_unit_inputs.v1"
ENCODING_INPUT_SCHEMA = "tessera.encoding_inputs.v1"
#: The two authority documents a rooted bundle binds by path and SHA256.  Their
#: schemas are the producer's, so the caller's ``ReuseAuthority`` judges them.
REUSE_AUTHORITY_DOCUMENTS = ("catalog_extension", "candidate_overlay")
#: The refusal a rooted bundle gives when no producer authority was supplied.
MISSING_REUSE_AUTHORITY = ("rooted cached units need a producer reuse authority "
                           "(CachedUnitBundle(authority=...)); none was supplied")


@runtime_checkable
class ReuseAuthority(Protocol):
    """A producer's judgement of the records a rooted bundle's reuse rests on.

    A rooted bundle (``tessera.cached_units.v2``) reuses unit bytes that one
    producer wrote under another producer's encoder.  Tessera owns the bundle:
    its roots, producer packages, exact path and SHA256 bindings, adoption
    coverage, the proof roster, the warning record and the served-activation
    comparison.  The producer owns the documents those bindings point at.  An
    authority is the producer's reader for them, supplied by the caller;
    Tessera names no producer schema.

    Every method raises ``ValueError`` (or lets a malformed document raise
    while it is read) to refuse.  A bundle that needs an authority and has none
    refuses with ``MISSING_REUSE_AUTHORITY``; it is never accepted unjudged.
    """

    def check_document(self, role: str, document) -> None:
        """Refuse a bound authority document the producer does not vouch for.

        ``role`` is one of ``REUSE_AUTHORITY_DOCUMENTS``; ``document`` is the
        parsed JSON whose bytes matched the bundle's binding.
        """

    def adoption_proof(self, unit: str, adoption, identity: dict, original: str):
        """Check one adoption record and return the proof binding it names.

        ``identity`` is the unit's receipt identity and ``original`` is the
        bundle's ``checkpoint_encoder_source_sha256``.  The returned value is
        matched against the bundle's ``encoder_source_proofs`` roster; ``None``
        means the adoption names no proof.
        """

    def proof_authorizes(self, proof, adoption, original: str) -> bool:
        """Whether ``proof`` authorizes ``adoption``.

        ``proof`` is the bound proof document the adoption named, or ``None``
        when the roster holds no such binding.  A ``False`` answer refuses in
        strict mode and becomes a recorded warning in permissive mode.
        """
        ...

    def served_activations(self, policy, adoptions: dict, units: dict) -> dict:
        """The served activations a bound policy requires of these adoptions.

        Returns ``{unit: {"group": key, "input_global_scale": value}}``, which
        the bundle's ``served_activations`` must equal exactly.
        """
        ...


def _json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


@lru_cache(maxsize=1)
def encoder_source_sha256() -> str:
    """Conservatively bind the producer package, including unmeasured branches.

    The behavior fixture owns numerical compatibility; this extra source seal
    refuses reuse across edits outside its finite witnesses as well. It may
    reject a harmless source edit, but never relabels the encoder fixture.
    """
    from .source_profiles import ENCODER_SOURCE_V1

    return _encoder_source_profiles(Path(__file__).resolve().parent)[ENCODER_SOURCE_V1]


def _encoder_source_profiles(root: Path) -> dict[str, str]:
    from .source_profiles import ENCODER_SOURCE_V1, source_profiles

    return source_profiles(
        ((path.relative_to(root).as_posix(), path.read_bytes())
         for path in sorted(p for p in root.rglob("*")
                            if p.suffix in {".py", ".cu", ".cuh", ".cpp", ".h"})),
        legacy_profile=ENCODER_SOURCE_V1)


def encoder_source_profiles() -> dict[str, str]:
    """Add labelled v2 metadata without changing cached wire identities.

    The old scalar API and its cache remain byte-for-byte the legacy recipe.
    A package edited after that cached seal cannot be reported as the same
    encoder: this optional metadata call refuses that mixed snapshot.
    """
    from .source_profiles import ENCODER_SOURCE_V1

    profiles = _encoder_source_profiles(Path(__file__).resolve().parent)
    if profiles[ENCODER_SOURCE_V1] != encoder_source_sha256():
        raise ValueError("encoder source changed after its cached source seal")
    return profiles


def checked_source_identity(weight, source_identity) -> dict:
    """Copy a caller's digest for an unchanged weight without reading its storage."""
    if not isinstance(source_identity, Mapping):
        raise ValueError("source_identity must be a mapping")
    source = dict(source_identity)
    source.setdefault("algorithm", tensor_digest.ALGORITHM)
    shape, digest = source.get("shape"), source.get("sha256")
    if (set(source) != {"algorithm", "dtype", "shape", "sha256"}
            or type(source["algorithm"]) is not str or source["algorithm"] != tensor_digest.ALGORITHM
            or type(source["dtype"]) is not str or source["dtype"] != str(weight.dtype)
            or not isinstance(shape, (tuple, list)) or any(type(n) is not int for n in shape)
            or list(shape) != list(weight.shape)
            or type(digest) is not str or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("source_identity requires the weight dtype, shape and lowercase SHA-256")
    return dict(source, shape=list(shape))


def scale_identity(grid, shape, scale_refit, scale_grid, scale_group_k, *, scale_plane=None) -> dict:
    """Bind MX width alone or both LUT settings. Omit the default refit count."""
    settings = {}
    if scale_refit is not None:
        if type(scale_refit) is not int or scale_refit < 0:
            raise ValueError("scale_refit must be a nonnegative integer")
        if scale_refit != DEFAULT_SCALE_REFIT:
            settings["scale_refit"] = scale_refit
    if scale_grid is None and scale_group_k is None and scale_plane is None:
        return settings
    try:
        plane, group, half, spelling = resolve_scale_settings(
            grid, scale_plane, scale_grid, scale_group_k, DEFAULT_GROUP, DEFAULT_HALF)
    except GrammarError as error:
        raise ValueError(str(error)) from error
    if spelling is not None or plane is ScalePlaneKind.MX:
        k = group if plane is ScalePlaneKind.MX else half
        if len(shape) != 2 or min(shape) <= 0 or shape[0] % grid.arity or shape[1] % k:
            raise ValueError("scale_group_k requires whole column blocks and complete row tuples")
        if spelling is not None:
            settings["scale_grid"] = spelling
        settings["scale_group_k"] = k
    if scale_plane is not None and scale_plane is not served_recipe(
            grid, 256, scale_group_k=settings.get("scale_group_k")).scale_plane:
        raise ValueError(f"scale_plane={scale_plane.name} differs from the served {grid.name} recipe")
    return settings


def window_source_identity(window_source, recipe: WireRecipe, window_source_kurtosis_threshold=None) -> dict:
    """Bind only the source and threshold that can affect this recipe."""
    source = WINDOW_SOURCE_GAUSSIAN if window_source is None else window_source
    try:
        canonical = _validate_window_source(source, allow_auto=True)
        threshold = _validate_window_source_kurtosis_threshold(window_source_kurtosis_threshold, canonical)
        effective = _resolve_window_source_for_recipe(canonical, recipe.body, recipe.scale_plane, recipe.window_sigma)
    except GrammarError as error:
        raise ValueError(str(error)) from error
    if effective == WINDOW_SOURCE_GAUSSIAN:
        return {}
    out = {"window_source": effective}
    if is_auto_window_source(effective) and threshold not in (None, DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD):
        out["window_source_kurtosis_threshold"] = threshold
    return out


def _recipe(grid, q256, structure, settings, window_source=None, window_source_kurtosis_threshold: float | None = None):
    recipe = served_recipe(grid, q256, structure, scale_group_k=settings.get("scale_group_k"))
    if "scale_grid" in settings and recipe != E2M1X2_SERVED_RECIPE:
        raise ValueError("scale_grid requires WINDOW L14 and LUT scales")
    return {"grid": grid.name, "q256": q256, **recipe.to_config(), **settings,
            **window_source_identity(window_source, recipe, window_source_kurtosis_threshold)}


@lru_cache(maxsize=256)
def _window_table_sha256(grid_name, recipe: WireRecipe, group, half, window_source: str) -> bytes:
    """The ALPHABET digest of a WINDOW wire of ``recipe`` whose table is ``window_source``'s.

    The table arguments restate ``encode._encode_unit_steps`` (a CHANNEL table takes
    the channel sigma, an MX table the block), and the plane bytes restate
    ``unit_codec.prepare_unit``: one little-endian ``code_bytes`` code per state.
    """
    grid = grid_for_name(grid_name)
    plane = recipe.scale_plane
    sigma = recipe.window_sigma
    if sigma is None and plane is ScalePlaneKind.CHANNEL:
        sigma = default_channel_sigma(grid) if recipe.channel_sigma is None else recipe.channel_sigma
    return hashlib.sha256(window_table(
        grid, recipe.window_bits, sigma=sigma, seed=recipe.window_seed,
        half=group if plane is ScalePlaneKind.MX else half, window_source=window_source,
    ).numpy().astype(f"<u{grid.code_bytes}").tobytes()).digest()


def encoding_input_identity(weight, unit_name: str, grid, q256: int, *,
                            activation: ActivationSource | None = None,
                            structure: str = STRUCTURE_DENSE,
                            source_identity: dict | None = None,
                            scale_refit: int | None = None, scale_grid: str | None = None,
                            scale_group_k: int | None = None,
                            scale_plane: ScalePlaneKind | None = None,
                            row_slice: "tuple[int, int] | None" = None,
                            parent_rows: "int | None" = None, verify_digests: bool = True,
                            window_source: str | None = None,
                            window_source_kurtosis_threshold: float | None = None) -> dict:
    """Source/H/settings identity shared by dense and projected campaign units.

    This function imposes no source-layout or runtime topology. A caller using
    the projected cache/export boundary adds the producer projection through
    ``unit_input_identity``. No invented expert fields are needed for a dense
    campaign's resume check.

    ``structure`` selects the recipe for the served unit. The receipt uses
    ``export.served_recipe(grid, q256, structure)``, as the exporter does.
    Both E2M1x2 structures use WINDOW L14. The receipt carries no separate
    structure key because the wire fields state the same recipe.
    E4M3 uses CHANNEL unless a block width selects MX.

    ``verify_digests=False`` is an internal export's identity (tessera#3157):
    the weight and a plain-mapping H are named by
    ``tensor_digest.fast_tensor_identity`` -- dtype, shape and size, no
    value read -- under an algorithm a sha256 identity never equals; a
    reference owner's H by its sealed commitment; and no capture is sealed.

    ``window_source`` is the encode's table source (``window_source_identity``).
    """
    if not isinstance(unit_name, str) or not unit_name:
        raise ValueError("encoding input identity requires a unit name")
    if len(weight.shape) != 2 or min(weight.shape) <= 0:
        raise ValueError("encoding input identity requires a nonempty 2-D source weight")
    if type(q256) is not int or q256 <= 0:
        raise ValueError("cached unit rung must be a positive integer")
    name = ActivationSource.unit_name(unit_name)
    if row_slice is not None:
        if (not isinstance(row_slice, tuple) or len(row_slice) != 2
                or type(row_slice[0]) is not int or type(row_slice[1]) is not int
                or row_slice[0] < 0 or row_slice[1] <= 0):
            raise ValueError(f"{name}: invalid row_slice {row_slice!r}")
        if weight.shape[0] != row_slice[1]:
            raise ValueError(f"{name}: weight rows {weight.shape[0]} differ from row_slice {row_slice!r}")
    scales = scale_identity(grid, weight.shape, scale_refit, scale_grid, scale_group_k, scale_plane=scale_plane)
    identify = tensor_digest.tensor_identity if verify_digests else tensor_digest.fast_tensor_identity
    calibration = None
    if activation is not None:
        hessians = activation.hessians
        if name not in hessians:
            raise ValueError(f"{name}: cached unit has no exact Hessian key")
        # A reference owner reads and verifies a unit once across formats; an
        # internal identity takes its sealed commitment and reads no H.
        hessian = ((hessians.verified_identity(name) if verify_digests else hessians.commitment(name))
                   if isinstance(hessians, REFERENCE_OWNER_TYPES) else identify(hessians[name]))
        if hessian["shape"] != [weight.shape[1], weight.shape[1]]:
            raise ValueError(f"{name}: cached unit Hessian shape disagrees with columns")
        settings = activation._unit_config_block(seal=verify_digests)
        # Paths and prose are not calibration identity. Every numerical setting
        # in the owner's config remains, including trailing objectives/sweeps.
        settings["hessian"] = {key: activation.provenance[key] for key in HESSIAN_IDENTITY}
        calibration = _calibration(activation, name, settings, hessian,
                                   row_slice=row_slice, parent_rows=parent_rows)
    recipe = _recipe(grid, q256, structure, scales, window_source, window_source_kurtosis_threshold)
    source = identify(weight) if source_identity is None else checked_source_identity(weight, source_identity)
    return _json_copy({"schema": ENCODING_INPUT_SCHEMA, "unit": name,
                       "source": source, "calibration": calibration,
                       "recipe": recipe,
                       "encoder_source_sha256": encoder_source_sha256(),
                       "encoder_fixture_id": encoder_fixture_id().hex()})


def mcw1_input_identity(weight, unit_name: str, spec, *, source_identity: dict | None = None,
                        verify_digests: bool = True) -> dict:
    """The identity of one MCW1 input embedding unit: its source table and its canonical recipe.

    An MCW1 unit has no calibration. ``source`` and ``encoder_source_sha256``
    follow ``encoding_input_identity``; the recipe is ``normalize_mcw1_entry``.
    What ``source`` proves is the cache's own binding (tessera#3157): with
    ``verify_digests`` (a cache bound by sha256) it is the table's SHA-256, so a
    table of the same shape and dtype whose values changed is refused; without
    it (an internal cache bound by size) it is the dtype, shape and size only,
    and a release (``--verify-digests``) refuses such a cache.
    """
    if len(weight.shape) != 2 or min(weight.shape) <= 0:
        raise ValueError("encoding input identity requires a nonempty 2-D source weight")
    identify = tensor_digest.tensor_identity if verify_digests else tensor_digest.fast_tensor_identity
    source = identify(weight) if source_identity is None else checked_source_identity(weight, source_identity)
    return _json_copy({"schema": ENCODING_INPUT_SCHEMA, "unit": ActivationSource.unit_name(unit_name),
                       "source": source, "calibration": None, "recipe": normalize_mcw1_entry(spec, unit_name),
                       "encoder_source_sha256": encoder_source_sha256()})


def _check_mcw1_wire(blob: bytes, identity: dict) -> None:
    """An MCW1 receipt names an MCW1 unit, and nothing else does; the recipe is canonical and has no calibration.

    The record binds the unit's bytes (``blob_sha256`` and ``blob_bytes``). Its
    layout, carries, shape and bands are the exporter's to prove: adoption parses
    the unit with every carry segment checked and holds it to the plan before it
    frames one byte (``embedding_export.pack_embedding``).
    """
    recipe = identity.get("recipe")
    if not (isinstance(recipe, dict) and recipe.get("body") == MCW1_BODY) or bytes(blob[:4]) != MCW1_MAGIC:
        raise ValueError("cached unit MCW1 recipe and MCW1 wire must come together")
    if (identity.get("schema") != ENCODING_INPUT_SCHEMA or identity.get("calibration") is not None
            or normalize_mcw1_entry(recipe, identity.get("unit")) != recipe):
        raise ValueError("cached unit MCW1 identity needs the encoding schema, no calibration and a canonical recipe")


def _calibration(activation, name, settings, hessian, *, row_slice=None, parent_rows=None):
    # The unit's output Fisher weight (or row slice) binds beside its H, present or absent.
    hout = activation.hout_identity(name, row_slice=row_slice, parent_rows=parent_rows)
    return {"settings": settings, "hessian": hessian, **({} if hout is None else {"hout_diag": hout})}


def dense_cache_key(part):
    return f"{part.tensor}[{part.row_offset}:{part.row_offset + part.source_rows}]"


def dense_role_name(part, total_rows):
    """Return the encoder's wire unit ID for a dense role."""
    if part.row_offset == 0 and part.source_rows == total_rows:
        return part.tensor
    return dense_cache_key(part)


def dense_role_unit_key(part, total_rows):
    return ActivationSource.unit_name(dense_role_name(part, total_rows))


def dense_role_input_identity(identity, part, total_rows, *, input_global_scale):
    """Bind a dense encoding identity to its source rows and served scale.

    Derive identity from the sliced weight and the parent tensor's Hessian.
    Supply the module's served fp32 scale, or None for a scale-free operator.
    """
    key = dense_role_unit_key(part, total_rows)
    if (part.padding_rows or part.row_offset < 0 or part.source_rows <= 0
            or part.row_offset + part.source_rows > total_rows):
        raise ValueError(f"{key}: cached dense role requires an unpadded source row range")
    if (identity["schema"] != ENCODING_INPUT_SCHEMA
            or identity["unit"] != ActivationSource.unit_name(part.tensor)
            or identity["source"]["shape"][0] != part.rows):
        raise ValueError(f"{key}: cached dense role differs from its parent or sliced weight")
    calibration = identity.get("calibration")
    if isinstance(calibration, dict) and "hout_diag" in calibration:
        hout_shape = calibration["hout_diag"].get("shape")
        if hout_shape != [part.source_rows]:
            raise ValueError(
                f"{key}: cached dense role hout_diag shape {hout_shape} differs from slice rows [{part.source_rows}]")
    if key == identity["unit"]:
        return identity
    result = dict(identity, unit=key, dense_slice={
        "tensor": part.tensor, "row_offset": part.row_offset, "source_rows": part.source_rows,
        "rows": part.rows, "padding_rows": part.padding_rows})
    if input_global_scale is not None:
        if not math.isfinite(input_global_scale) or input_global_scale <= 0:
            raise ValueError(f"{key}: input_global_scale must be finite and positive")
        result["input_global_scale"] = input_global_scale
    return result


def unit_input_identity(weight, projection: dict, grid, q256: int, *,
                        activation: ActivationSource | None = None,
                        structure: str = STRUCTURE_DENSE,
                        source_identity: dict | None = None,
                        scale_refit: int | None = None, scale_grid: str | None = None,
                        scale_group_k: int | None = None, scale_plane: ScalePlaneKind | None = None,
                        verify_digests: bool = True, window_source: str | None = None,
                        window_source_kurtosis_threshold: float | None = None) -> dict:
    """Add an explicit producer projection to the common encoding inputs.

    ``projection.tensor`` is the logical producer tensor name WITH ``.weight``;
    cache keys use ``ActivationSource.unit_name(tensor)`` WITHOUT that suffix.
    ``source_tensor`` remains the exact physical checkpoint key, with whatever
    suffix that checkpoint owns. The projection comes from the producer plan,
    not from an intake-side guess about tensor rank or model architecture.
    """
    required = {"tensor", "source_tensor", "source_layout", "source_slice",
                "expert", "projection", "group", "rows", "cols"}
    absent = required - projection.keys()
    if absent:
        raise ValueError(f"cached unit projection missing {sorted(absent)}")
    if not isinstance(projection["tensor"], str) or not projection["tensor"].endswith(".weight"):
        raise ValueError("cached unit projection.tensor must include .weight")
    if list(weight.shape) != [projection["rows"], projection["cols"]]:
        raise ValueError("cached unit source shape disagrees with producer projection")
    identity = encoding_input_identity(weight, projection["tensor"], grid, q256,
                                       activation=activation, structure=structure,
                                       source_identity=source_identity, scale_refit=scale_refit,
                                       scale_grid=scale_grid, scale_group_k=scale_group_k, scale_plane=scale_plane,
                                       verify_digests=verify_digests, window_source=window_source,
                                       window_source_kurtosis_threshold=window_source_kurtosis_threshold)
    return _json_copy({**identity, "schema": INPUT_SCHEMA,
                       "projection": {key: projection[key] for key in sorted(required)}})


HESSIAN_IDENTITY_MODES = ("committed", "digested")


class CachedUnitIdentity:
    """Derive cached-unit input identities, establishing H identity one of two ways.

    ``derive(weight, unit_name, unit, grid, q256, *, activation)`` is the
    producer's own identity factory -- the historical producer's when a
    receipt was written by one, this package's otherwise -- and every field
    of every identity still comes from it.  What this class decides is
    where ``calibration.hessian`` comes from:

    ``digested``
        the producer reads H from ``activation.hessians`` and takes its
        identity, the path every cached export took before this class.
        On a reference document with no historical producer, that is one
        whole canonical ``.pt`` read per unit
        (``ReferenceHessians.verified_identity``), for bytes the cached
        path never otherwise touches.
    ``committed``
        the sealed commitment the reference document holds for the unit,
        served by ``ReferenceHessians.commitment``.  Exact by construction:
        ``ReferenceHessians.__getitem__`` refuses any payload whose identity
        differs from that commitment, so the digested value on an accepting
        run is the committed value.  The first unit is still derived in full
        -- H read, digested -- and the spliced form is required to equal it
        before any other unit is served; that witness also fixes
        ``calibration.settings``, which is unit-independent (it is the
        owner's shared settings, without the per-unit row weights).

    ``metadata``
        an internal identity (``verify_digests=False``, tessera#3157) of a
        plain mapping: H is named by dtype, shape and size, and no byte of it
        is digested.  An internal identity of a reference owner takes the
        sealed commitment and is recorded as ``committed``.

    Only a checked reference owner has commitments; a plain mapping is
    digested whatever was asked unless the identity is internal, and no
    activation means no calibration block at all.  ``record()`` says which happened, so a receipt never
    implies bytes were compared when they were not.  Safe to call from
    several threads once witnessed; the witness itself is serialised.
    """

    def __init__(self, derive, activation, *, mode: str = "committed", verify_digests: bool = True):
        import threading

        if mode not in HESSIAN_IDENTITY_MODES:
            raise ValueError(f"cached unit Hessian identity mode must be one of {HESSIAN_IDENTITY_MODES}")
        self._derive = derive
        self.activation = activation
        self._lock = threading.Lock()
        self._settings = None
        self._witness = None
        self._reference = None
        if activation is None:
            self.established = None
        else:
            reference = isinstance(activation.hessians, REFERENCE_OWNER_TYPES)
            # An internal identity (tessera#3157) takes a reference owner's
            # commitment and a plain mapping's metadata; it digests no H.
            self.established = ((mode if verify_digests else "committed") if reference
                                else "digested" if verify_digests else "metadata")
            if reference:
                owner = activation.hessians
                if isinstance(owner, ReferenceHessianCollection):
                    self._reference = {"path": activation.provenance.get("path"),
                                       "document_sha256": owner.document_sha256,
                                       "binding": owner.binding()}
                else:
                    self._reference = {
                        "path": activation.provenance.get("path"),
                        "document_sha256": owner.document_sha256,
                        **{k: v for k, v in owner.binding().items() if k != "schema"}}

    def _call_derive(self, weight, unit_name, unit, grid, q256, *,
                     activation, row_slice=None, parent_rows=None, **options):
        if row_slice is not None or parent_rows is not None:
            params = inspect.signature(self._derive).parameters
            if "row_slice" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                options.update(row_slice=row_slice, parent_rows=parent_rows)
            elif row_slice is not None and (activation is None or activation.hout_diags is not None):
                raise GrammarError(f"{unit_name}: producer identity factory does not support weighted row slices")
        return self._derive(weight, unit_name, unit, grid, q256, activation=activation, **options)

    def __call__(self, weight, unit_name: str, unit, grid, q256: int, *,
                 row_slice=None, parent_rows=None, source_identity: dict | None = None,
                 scale_refit: int | None = None, scale_grid: str | None = None,
                 scale_group_k: int | None = None, scale_plane: ScalePlaneKind | None = None) -> dict:
        if row_slice is not None and weight.shape[0] != row_slice[1]:
            name = ActivationSource.unit_name(unit_name)
            raise ValueError(f"{name}: weight rows {weight.shape[0]} differ from row_slice {row_slice!r}")
        args = weight, unit_name, unit, grid, q256
        options = scale_identity(grid, weight.shape, scale_refit, scale_grid, scale_group_k, scale_plane=scale_plane)
        options.update(row_slice=row_slice, parent_rows=parent_rows)
        if source_identity is not None:
            options["source_identity"] = source_identity
        if self.established != "committed":
            return self._call_derive(*args, activation=self.activation, **options)
        with self._lock:
            if self._settings is None:
                return self._witness_unit(*args, **options)
        return self._committed(*args, **options)

    def _witness_unit(self, *args, **options):
        full = self._call_derive(*args, activation=self.activation, **options)
        self._settings = _json_copy(full["calibration"]["settings"])
        spliced = self._committed(*args, **options)
        if spliced != full:
            self._settings = None
            raise GrammarError(f"{full['unit']}: committed Hessian identity disagrees with "
                               "the consumed derivation; refusing to serve commitments")
        self._witness = {"unit": full["unit"], "agreed": True}
        return full

    def _committed(self, weight, unit_name, unit, grid, q256, *, row_slice=None, parent_rows=None, **options):
        weighted = self.activation.hout_diags is not None
        identity = self._call_derive(
            weight, unit_name, unit, grid, q256, activation=None,
            row_slice=row_slice if weighted else None,
            parent_rows=parent_rows if weighted else None, **options)
        name = identity["unit"]
        hessians = self.activation.hessians
        if name not in hessians:
            raise ValueError(f"{name}: cached unit has no exact Hessian key")
        commitment = hessians.commitment(name)
        if commitment["shape"] != [weight.shape[1], weight.shape[1]]:
            raise ValueError(f"{name}: cached unit Hessian shape disagrees with columns")
        identity["calibration"] = _calibration(
            self.activation, name, self._settings, commitment,
            row_slice=row_slice, parent_rows=parent_rows)
        return _json_copy(identity)

    def record(self) -> dict:
        """How calibration H identity was established, for the export receipt."""
        served = reference = None
        if self._reference is not None:
            reference = dict(self._reference, capture_sha256=self.activation.capture_sha256())
            if isinstance(self.activation.hessians, ReferenceHessianCollection):
                reference["consumption"] = self.activation.hessians.receipt()
        if self.established == "committed":
            served = len(self.activation.hessians.receipt()["committed_units_served"])
        return _json_copy({"schema": "tessera.cached_unit_hessian_identity.v1",
                           "established": self.established,
                           "reference": reference,
                           "witness": self._witness,
                           "committed_units_served": served})


def _unit_file(name: str, *, absolute: bool = False) -> str:
    """A leaf under the bundle root or, where ``absolute``, a normalized absolute path.

    An absolute path reads a producer's immutable wire where it lies, with no copy
    or link; the record's SHA-256 and length bind the bytes either way.
    """
    if (absolute and isinstance(name, str) and name.startswith("/") and not name.startswith("//")
            and os.path.normpath(name) == name):
        return name
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        spelling = "a local leaf or a normalized absolute path" if absolute else "a local leaf"
        raise ValueError(f"cached unit filename must be {spelling}: {name!r}")
    return name


def _open_following_no_link(path: Path) -> int:
    """Open ``path`` one component at a time from ``/`` with ``O_NOFOLLOW``.

    No symlink at any component is followed, even one swapped in while the
    walk runs; a link refuses by name.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(path.name, flags | os.O_NONBLOCK, dir_fd=directory)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError(f"cached unit filename escapes bundle: {path}") from error
        raise
    finally:
        os.close(directory)


@dataclass(frozen=True)
class AcceptedUnit:
    blob: bytes
    manifest: object
    wire_bytes: int


def _check_wire(blob: bytes, identity: dict, observed_wire: ObservedWire | None) -> ParsedArtifact | None:
    from .planes import PlaneKind

    if bytes(blob[:4]) == MCW1_MAGIC or (identity.get("recipe") or {}).get("body") == MCW1_BODY:
        return _check_mcw1_wire(blob, identity)
    schema = identity.get("schema")
    if schema not in (INPUT_SCHEMA, ENCODING_INPUT_SCHEMA):
        raise ValueError("cached unit input schema is unsupported")
    projected = schema == INPUT_SCHEMA
    if projected != ("projection" in identity):
        raise ValueError("cached unit input schema/projection fields disagree")
    shape = identity["source"]["shape"]
    if not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("cached unit source identity must carry an exact 2-D shape")
    rows, columns = shape
    if projected and [identity["projection"]["rows"], identity["projection"]["cols"]] != shape:
        raise ValueError("cached unit projection geometry disagrees with source identity")
    artifact = parse(blob) if observed_wire is None else _observed_artifact(blob, observed_wire)
    manifest = artifact.manifest
    if projected:
        unit_id = identity["projection"]["tensor"]
    elif "dense_role" in identity:
        unit_id = identity["dense_role"]["wire_unit_id"]
    elif "dense_slice" in identity:
        unit_id = identity["unit"]
    else:
        unit_id = identity["unit"] + ".weight"
    if manifest.branch.unit_id != unit_id:
        raise ValueError(f"cached unit wire unit_id {manifest.branch.unit_id!r} "
                         f"differs from planned unit {unit_id!r}")
    recipe_spec = identity["recipe"]
    grid = grid_for_name(recipe_spec["grid"])
    q256 = recipe_spec["q256"]
    # The recipe block must be a served wire this package states for the
    # unit's (grid, q256) and a structure its schema admits (tessera#662): a
    # dense receipt (no projection) is served dense, so only the dense
    # spelling; a projected expert unit may be served as either. The wire is
    # then held to the recipe the block names. A structure-specific intake
    # still compares the whole block against its own expected identity
    # (``verify_cached_unit``), so this is the bound a producer's record is
    # checked against, not a license at export.
    admissible = STRUCTURES if projected else (STRUCTURE_DENSE,)
    settings = scale_identity(grid, shape, recipe_spec.get("scale_refit"),
                              recipe_spec.get("scale_grid"), recipe_spec.get("scale_group_k"))
    threshold = recipe_spec.get("window_source_kurtosis_threshold")
    # Python equality alone accepts integers, booleans and negative zero as floats.
    if "window_source_kurtosis_threshold" in recipe_spec and (
            type(threshold) is not float or (threshold == 0 and math.copysign(1, threshold) < 0)):
        raise ValueError("cached unit recipe differs from the producer recipe")
    if not any(recipe_spec == _recipe(grid, q256, s, settings, recipe_spec.get("window_source"), threshold)
               for s in admissible):
        raise ValueError("cached unit recipe differs from the producer recipe")
    recipe = WireRecipe.from_config(recipe_spec)
    geometry = manifest.geometry
    if manifest.shard is not None or len(manifest.terminals) != 1:
        raise ValueError("cached unit must be one complete, unsharded terminal")
    order = {kind: index for index, kind in enumerate(manifest.plane_order)}
    if any(artifact.terminal.plane_elements[order[plane.kind]] != plane.element_count
           for plane in manifest.planes):
        raise ValueError("cached unit must carry complete planes, not a terminal prefix")
    if (geometry.rows, geometry.columns, geometry.quantizable_params) != (
            rows, columns, rows * columns):
        raise ValueError("cached unit wire geometry disagrees with source projection")
    superblock = inspect.signature(build_unit_artifact).parameters["superblock"].default
    scale_grid = settings.get("scale_grid")
    k = settings.get("scale_group_k")
    _, group, half, _ = resolve_scale_settings(grid, recipe.scale_plane, scale_grid, k, DEFAULT_GROUP, DEFAULT_HALF)
    body_recipe = None if scale_grid is None else "shaped-l14"
    if (manifest.scale_grid, manifest.body_recipe) != (scale_grid, body_recipe):
        raise ValueError("cached unit wire scale_grid or body_recipe differs from recipe")
    if (geometry.group_weights, geometry.half_weights, geometry.superblock_columns) != (group, half, superblock):
        raise ValueError("cached unit wire scale_group_k or group geometry differs from recipe")
    # The wire names the source that won (tessera#3178); the recipe names the policy it ran.
    source = manifest.window_source or WINDOW_SOURCE_GAUSSIAN
    if source not in window_source_candidates(recipe_spec.get("window_source") or WINDOW_SOURCE_GAUSSIAN):
        raise ValueError("cached unit wire window_source differs from the recipe's window source")
    profile_scales = dict(scale_grid=scale_grid, scale_group_k=k, body_recipe=body_recipe)
    if manifest.branch.root_q256 != q256 * grid.arity:
        raise ValueError("cached unit wire rung differs from the requested rung")
    if manifest.branch.rotation != RotationState.NONE or manifest.branch.container != ContainerClass.GRIDBOOK:
        raise ValueError("cached unit wire rotation/container differs from the encoder defaults")
    cap = body_rate_cap(recipe.body, grid)
    rates = bresenham_rate_schedule(Fraction(q256 * grid.arity, 256), columns, cap=cap)
    code = None if recipe.body is BodyKind.WINDOW else DEFAULT_CODE
    profile = encoder_profile_id(code, rates, grid, recipe.span, recipe.scale_plane,
                                 recipe.body, recipe.window_bits, recipe.window_seed,
                                 recipe.window_sigma, recipe.channel_sigma, window_source=source, **profile_scales)
    calibration = identity.get("calibration")
    calibrated_ldlq = (
        isinstance(calibration, dict)
        and isinstance(calibration.get("settings"), dict)
        and calibration["settings"].get("ldlq_sigma") is not None
    )
    rates_ok = (
        Counter(manifest.rates) == Counter(rates)
        if calibrated_ldlq
        else manifest.rates == rates
    )
    if manifest.encoder_profile_id != profile or not rates_ok:
        raise ValueError("cached unit wire encoder profile/rate schedule differs from recipe")
    wire_profile = encoder_profile_id(
        code, manifest.rates, grid, manifest.span, manifest.scale_plane.kind,
        manifest.body, manifest.window_bits, *_reach_attrs(manifest), window_source=manifest.window_source,
        **profile_scales)
    if manifest.encoder_profile_id != wire_profile:
        raise ValueError("cached unit wire recipe/reach fields disagree with encoder profile")
    if (manifest.body, manifest.span, manifest.scale_plane.kind, manifest.window_bits) != (
            recipe.body, recipe.span, recipe.scale_plane, recipe.window_bits):
        raise ValueError("cached unit wire recipe fields differ from requested recipe")
    # The table, inline or shared (``shared_alphabet``), must be the one source the
    # wire names -- not any candidate of the policy, so a table cannot pass under
    # another source's tag.
    if recipe.body is BodyKind.WINDOW:
        alphabet, = (plane for plane in manifest.planes if plane.kind is PlaneKind.ALPHABET)
        if (manifest.shared_alphabet_sha256 or alphabet.content_digest) != _window_table_sha256(
                grid.name, recipe, group, half, source):
            raise ValueError("cached unit wire ALPHABET table differs from the recipe's window source")
    # The ordinary campaign/export seam spends no completion or release bits.
    for kind in (PlaneKind.RELEASE, PlaneKind.COMPLETION):
        index = manifest.plane_order.index(kind)
        if artifact.terminal.plane_elements[index]:
            raise ValueError(f"cached unit wire carries non-default {kind.name} elements")
    if not resumable(manifest):
        raise ValueError("cached unit wire encoder fixture is not resumable by this encoder")
    return artifact


def _blob_digest(blob, observed_wire):
    return hashlib.sha256(blob).hexdigest() if observed_wire is None else _observed_digest(blob, observed_wire)


def make_unit_record(blob: bytes, identity: dict, *, filename: str,
                     observed_wire: ObservedWire | None = None) -> dict:
    """Check the producer identity even when framing already verified these exact bytes."""
    digest = _blob_digest(blob, observed_wire)
    _check_wire(blob, identity, observed_wire)
    return {"file": _unit_file(filename, absolute=True), "blob_sha256": digest,
            "blob_bytes": len(blob), "identity": _json_copy(identity)}


def _check_blob(blob, record, observed_wire):
    digest = _blob_digest(blob, observed_wire)
    if record["blob_bytes"] != len(blob) or record["blob_sha256"] != digest:
        raise ValueError(f"{record['file']}: cached unit blob size/sha256 mismatch")


def _verify_cached_wire(blob: bytes, record: dict, expected_identity: dict,
                        observed_wire: ObservedWire | None) -> ParsedArtifact:
    if set(record) != {"file", "blob_sha256", "blob_bytes", "identity"}:
        raise ValueError("cached unit record has missing or unknown fields")
    _unit_file(record["file"], absolute=True)
    _check_blob(blob, record, observed_wire)
    observed = record["identity"]
    if not isinstance(observed, dict) or set(observed) != set(expected_identity):
        raise ValueError(f"{expected_identity['unit']}: cached unit input identity fields differ")
    for key, value in expected_identity.items():
        # Python equates JSON true with 1.0; a recipe or calibration value is compared as JSON.
        if observed[key] != value or (key in ("recipe", "calibration") and
                                      json.dumps(observed[key], sort_keys=True) != json.dumps(value, sort_keys=True)):
            raise ValueError(f"{expected_identity['unit']}: cached unit {key} identity mismatch")
    return _check_wire(blob, expected_identity, observed_wire)


def _accepted_wire_readers():
    bindings: dict[int, tuple[ReferenceType[AcceptedUnit], bytes, ParsedArtifact]] = {}

    def verify_cached_unit(blob: bytes, record: dict, expected_identity: dict, *,
                           observed_wire: ObservedWire | None = None) -> AcceptedUnit:
        artifact = _verify_cached_wire(blob, record, expected_identity, observed_wire)
        if artifact is None:  # an MCW1 unit has no container; the exporter parses it on adoption
            return AcceptedUnit(blob, None, len(blob))
        accepted = AcceptedUnit(blob, _copy_checked_artifact(artifact).manifest,
                                artifact.terminal.exact_bytes)
        if type(blob) is bytes:
            key = id(accepted)

            def release(_):
                bindings.pop(key, None)

            bindings[key] = ref(accepted, release), blob, _copy_checked_artifact(artifact)
        return accepted

    def parse_accepted_unit(accepted: AcceptedUnit, device="cpu") -> ParsedUnit:
        """Read the weight planes. A failed decode releases the binding."""
        key = id(accepted)
        binding = bindings.get(key) if type(accepted) is AcceptedUnit else None
        try:
            if (binding is None or binding[0]() is not accepted
                    or binding[1] is not getattr(accepted, "blob", None)):
                raise TypeError("expected an accepted wire from verify_cached_unit")
            artifact = binding[2]
            return _parse_container_artifact(_copy_checked_artifact(artifact, region=bytes(artifact.plane_region)), device)
        except BaseException:
            if binding is not None:
                bindings.pop(key, None)
            raise
        finally:
            del accepted, binding

    return verify_cached_unit, parse_accepted_unit


verify_cached_unit, parse_accepted_unit = _accepted_wire_readers()


def _manifest_sha256(manifest: dict) -> str:
    """The cached-unit manifest seal, one spelling (tessera#708).

    Both bundle constructors (composed and rooted) bind these same bytes;
    the value is pinned by golden tests and must not move.
    """
    return hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _require_unit_coverage(units, expected_units, optional_units):
    if not isinstance(units, dict):
        raise ValueError("cached unit bundle needs a unit roster")
    expected_units = set(expected_units) | (units.keys() & optional_units)
    if units.keys() != expected_units:
        raise ValueError("cached unit bundle coverage differs from the complete producer plan: "
                         f"missing {sorted(expected_units - units.keys())}, "
                         f"extra {sorted(units.keys() - expected_units)}")


class CachedUnitBundle:
    """Closed unit roster; all filenames/source bindings checked before reads."""

    def __init__(self, manifest: dict, directory: Path, expected_units: set[str], source: dict,
                 *, optional_units=frozenset(), encoder_source_proof_mode: str = "strict",
                 authority: ReuseAuthority | None = None):
        if encoder_source_proof_mode not in ("strict", "permissive"):
            raise ValueError("cached unit encoder_source_proof_mode must be strict or permissive")
        if authority is not None and not isinstance(authority, ReuseAuthority):
            raise TypeError("cached unit authority must implement tessera.cached_unit.ReuseAuthority")
        self.encoder_source_proof_mode = encoder_source_proof_mode
        self._authority = authority
        self.warnings = []
        rooted = manifest.get("schema") == ROOTED_CACHE_SCHEMA
        composed = manifest.get("schema") == COMPOSED_CACHE_SCHEMA
        fields = {"schema", "source", "units"}
        if rooted:
            fields |= {"wire_roots", "unit_roots", "producer_packages",
                       "reuse_authority", "encoder_adoptions", "served_activation_policy", "served_activations"}
        if composed:
            fields = {"schema", "source", "children"}
        if set(manifest) != fields or manifest["schema"] not in (
                CACHE_SCHEMA, ROOTED_CACHE_SCHEMA, COMPOSED_CACHE_SCHEMA):
            raise ValueError("cached unit bundle has an unsupported schema or fields")
        from .checkpoint_identity import SOURCE_PART_SCHEMA, prove_source_part
        if isinstance(source, dict) and source.get("schema") == SOURCE_PART_SCHEMA:
            # A serving part hashed only the shards it reads (tessera#495);
            # the bundle's whole-checkpoint identity must vouch for each.
            whole = manifest["source"]
            if (not isinstance(whole, dict)
                    or set(whole) - {"file_digest"} != {"config_sha256", "auxiliary_sha256", "files", "tensors"}
                    or not isinstance(whole["files"], dict) or not isinstance(whole["tensors"], dict)
                    or set(whole["files"]) != set(whole["tensors"].values())):
                raise ValueError("cached unit bundle source is not a whole-checkpoint identity")
            prove_source_part(source, whole, "cached unit bundle")
        elif manifest["source"] != source:
            raise ValueError("cached unit bundle source checkpoint identity mismatch")
        self.directory = Path(directory).resolve()
        self.children = {}
        self.child_manifests = []
        self.producer_packages = {}
        self.reuse_authority = None
        self.encoder_adoptions = {}
        self.served_activation_policy, self.served_activations = None, {}
        if composed:
            self._bind_composed(manifest, expected_units, optional_units)
            self.manifest_sha256 = _manifest_sha256(manifest)
            return
        units = manifest["units"]
        _require_unit_coverage(units, expected_units, optional_units)
        self.roots = {"legacy": self.directory}
        self.unit_roots = dict.fromkeys(units, "legacy")
        if rooted:
            self._bind_rooted(manifest, units)
        files = set()
        for key, record in units.items():
            if type(record.get("blob_bytes")) is not int or record["blob_bytes"] < 0:
                raise ValueError(f"{key}: cached unit blob_bytes must be a nonnegative integer")
            name = _unit_file(record["file"], absolute=not rooted)
            location = self.roots[self.unit_roots[key]] / name
            if location in files:
                raise ValueError(f"duplicate cached unit filename: {name}")
            files.add(location)
            if record["identity"]["unit"] != key:
                raise ValueError(f"cached unit coverage key {key} disagrees with receipt")
        self.units = _json_copy(units)
        self.manifest_sha256 = _manifest_sha256(manifest)

    def read(self, key: str) -> tuple[bytes, dict]:
        return self.read_observed(key)[:2]

    def read_observed(self, key: str) -> tuple[bytes, dict, ObservedWire]:
        """Read and hash once. The wire verifier can reuse the observation."""
        if self.children:
            return self.children[key].read_observed(key)
        record = self.units[key]
        path = self.roots[self.unit_roots[key]] / record["file"]
        descriptor = _open_following_no_link(path)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"cached unit file is not a regular file: {path}")
            if info.st_size != record["blob_bytes"]:
                raise ValueError(f"{path}: cached unit blob size/sha256 mismatch")
            with open(descriptor, "rb", closefd=False) as wire:
                blob = wire.read(info.st_size + 1)
        finally:
            os.close(descriptor)
        observation = ObservedWire(blob)
        _check_blob(blob, record, observation)
        return blob, record, observation

    def _bind_composed(self, manifest, expected_units, optional_units):
        """Join independently completed child manifests without changing receipts."""
        descriptors = manifest["children"]
        if not isinstance(descriptors, list) or not descriptors:
            raise ValueError("cached unit composition needs a nonempty child roster")
        seen_paths = set()
        units, producers, owners, served = {}, {}, {}, {}
        children = []
        for descriptor in descriptors:
            if not isinstance(descriptor, dict) or set(descriptor) != {"manifest", "producer_package"}:
                raise ValueError("cached unit child needs manifest and producer package fields")
            bound = descriptor["manifest"]
            # _bound_document verifies the exact file bytes. Reject path aliases
            # as well, so one document cannot masquerade as two cohorts.
            if not isinstance(bound, dict) or not isinstance(bound.get("path"), str):
                raise ValueError("cached unit child manifest path is invalid")
            path = Path(bound["path"])
            if path.resolve() != path or path in seen_paths:
                raise ValueError("cached unit child manifests alias a path")
            seen_paths.add(path)
            document = _bound_document(bound)
            if not isinstance(document, dict) or document.get("schema") not in (
                    CACHE_SCHEMA, ROOTED_CACHE_SCHEMA):
                raise ValueError("cached unit composition children must be v1 or v2")
            child_units = document.get("units")
            if not isinstance(child_units, dict) or not child_units:
                raise ValueError("cached unit child has no unit roster")
            if set(child_units) & set(units):
                raise ValueError("cached unit child unit rosters overlap")
            child = CachedUnitBundle(document, path.parent, set(child_units), manifest["source"],
                                     encoder_source_proof_mode=self.encoder_source_proof_mode,
                                     authority=self._authority)
            self.warnings.extend(_json_copy(child.warnings))
            package = descriptor["producer_package"]
            if document["schema"] == CACHE_SCHEMA:
                seals = {record["identity"]["encoder_source_sha256"]
                         for record in child.units.values()}
                if len(seals) != 1 or not isinstance(package, dict) or set(package) != {"path", "sha256"}:
                    raise ValueError("v1 cached unit child needs its one original producer package")
                seal = next(iter(seals))
                if not isinstance(package["path"], str):
                    raise ValueError("v1 cached unit producer package path is invalid")
                package_path = Path(package["path"])
                if (not isinstance(seal, str) or len(seal) != 64
                        or any(c not in '0123456789abcdef' for c in seal)
                        or package["sha256"] != seal or not package_path.is_absolute()
                        or package_path.resolve() != package_path):
                    raise ValueError("v1 cached unit producer package differs from original seal")
                child_packages = {seal: package}
            else:
                if package is not None:
                    raise ValueError("v2 cached unit child already binds its producer packages")
                child_packages = child.producer_packages
            for seal, original in child_packages.items():
                if seal in producers and producers[seal] != original:
                    raise ValueError("cached unit child producer package bindings conflict")
                producers[seal] = original
            for name in child.units:
                owners[name] = child
            units.update(child.units)
            if set(served) & set(child.served_activations):
                raise ValueError("cached unit child served activations overlap")
            served.update(child.served_activations)
            children.append({"manifest": bound, "schema": document["schema"],
                             "units": len(child.units), "producer_package": package,
                             "producer_packages": child.producer_packages,
                             "reuse_authority": child.reuse_authority,
                             "encoder_adoptions": len(child.encoder_adoptions),
                             "warnings": child.warnings,
                             "served_activation_policy": child.served_activation_policy,
                             "served_activations": child.served_activations})
        _require_unit_coverage(units, expected_units, optional_units)
        self.units, self.children = units, owners
        # The caller still owns the parsed parent document. Keep its small
        # provenance dictionaries from changing after manifest_sha256 is set.
        self.producer_packages = _json_copy(producers)
        self.served_activations = _json_copy(served)
        self.child_manifests = _json_copy(children)

    def _bind_rooted(self, manifest, units):
        roots, owners = manifest["wire_roots"], manifest["unit_roots"]
        if (not isinstance(roots, dict) or not roots or not isinstance(owners, dict)
                or set(owners) != set(units) or set(owners.values()) != set(roots)):
            raise ValueError("cached unit root coverage differs from selected units")
        resolved = {}
        for name, spelling in roots.items():
            path = Path(spelling)
            if (not isinstance(name, str) or not name or not path.is_absolute()
                    or str(path) != spelling or path.resolve() != path or not path.is_dir()):
                raise ValueError("cached unit root must be a canonical existing directory")
            resolved[name] = path
        if len(set(resolved.values())) != len(resolved):
            raise ValueError("cached unit roots alias the same directory")
        packages = manifest["producer_packages"]
        seals = {record["identity"]["encoder_source_sha256"] for record in units.values()}
        if not isinstance(packages, dict) or set(packages) != seals:
            raise ValueError("cached unit producer coverage differs from selected encoder seals")
        for seal, package in packages.items():
            if (not isinstance(seal, str) or len(seal) != 64
                    or any(c not in '0123456789abcdef' for c in seal)
                    or not isinstance(package, dict) or set(package) != {"path", "sha256"}
                    or package["sha256"] != seal or not Path(package["path"]).is_absolute()):
                raise ValueError("cached unit producer package lacks an exact source binding")
        authority = manifest["reuse_authority"]
        if not isinstance(authority, dict) or set(authority) != {
                "catalog_extension", "candidate_overlay", "encoder_source_proofs",
                "checkpoint_encoder_source_sha256"}:
            raise ValueError("rooted cached units need explicit catalog extension authority")
        judge = self._authority
        if judge is None:
            raise ValueError(MISSING_REUSE_AUTHORITY)
        for name in REUSE_AUTHORITY_DOCUMENTS:
            judge.check_document(name, _bound_document(authority[name]))
        proofs = authority["encoder_source_proofs"]
        if not isinstance(proofs, list):
            raise ValueError("rooted cached unit encoder proofs must be explicit bindings")
        proof_documents = {json.dumps(bound, sort_keys=True): _bound_document(bound) for bound in proofs}
        if len(proof_documents) != len(proofs):
            raise ValueError("rooted cached unit encoder proof is duplicated")
        original = authority["checkpoint_encoder_source_sha256"]
        adoptions = manifest["encoder_adoptions"]
        changed = {name for name, record in units.items()
                   if record["identity"]["encoder_source_sha256"] != original}
        if not isinstance(adoptions, dict) or set(adoptions) != changed:
            raise ValueError("rooted cached unit adoption coverage differs")
        used_proofs = set()
        for name, adoption in adoptions.items():
            binding = judge.adoption_proof(name, adoption, units[name]["identity"], original)
            key = json.dumps(binding, sort_keys=True)
            proof = proof_documents.get(key)
            if not judge.proof_authorizes(proof, adoption, original):
                reason = "cached unit encoder source proof does not authorize this adoption"
                if self.encoder_source_proof_mode == "strict":
                    raise ValueError(reason)
                self.warnings.append({
                    "schema": "tessera.cached_unit_warning.v1",
                    "code": "encoder_source_proof_not_authorized", "unit": name,
                    "reason": reason,
                    "proof_status": ("absent" if binding is None
                                     else "unlisted" if key not in proof_documents
                                     else "not_authorizing"),
                    "encoder_source_proof": _json_copy(binding)})
            if key in proof_documents:
                used_proofs.add(key)
        if used_proofs != set(proof_documents):
            raise ValueError("rooted cached unit proof roster contains unused authority")
        policy_bound, served = manifest["served_activation_policy"], manifest["served_activations"]
        if not isinstance(served, dict) or not set(served) <= set(units):
            raise ValueError("rooted cached unit served activation coverage differs")
        if any(name in EMBEDDING_OWNERS for name in served):
            raise ValueError("weight-only embedding cannot bind a served activation scale")
        if policy_bound is None:
            # Sliced receipts bind the static scale when the plan requires one.
            adopted = (units[name]["identity"] for name in adoptions)
            added_a4 = any(identity.get("recipe", {}).get("grid") == "E2M1x2"
                           and identity["unit"] not in EMBEDDING_OWNERS
                           and ("dense_slice" not in identity or "input_global_scale" in identity)
                           for identity in adopted)
            if served or added_a4:
                raise ValueError("served activation values lack their bound policy")
        else:
            activation_adoptions = {name: value for name, value in adoptions.items()
                                    if name not in EMBEDDING_OWNERS}
            activation_units = {name: value for name, value in units.items()
                                if name not in EMBEDDING_OWNERS}
            expected = judge.served_activations(
                _bound_document(policy_bound), activation_adoptions, activation_units)
            if served != expected:
                raise ValueError("selected served activations differ from bound executed groups")
        self.served_activation_policy, self.served_activations = policy_bound, _json_copy(served)
        self.roots, self.unit_roots = resolved, dict(owners)
        self.producer_packages = _json_copy(packages)
        self.reuse_authority, self.encoder_adoptions = _json_copy(authority), _json_copy(adoptions)

    def require_served_scales(self, scales, *, omitted=(), slice_scales=None):
        """Compare donor scales or the joined scale of each sliced module with its policy."""
        slice_scales = slice_scales or {}
        for name, value in self.served_activations.items():
            identity = self.units[name]["identity"]
            sliced = name in slice_scales
            if sliced:
                part = identity.get("dense_slice")
                if not isinstance(part, dict) or not isinstance(part.get("tensor"), str) or not part["tensor"]:
                    raise ValueError(f"{name}: dense_slice requires a tensor name")
                actual = slice_scales[name]
                if actual is None:
                    continue
            else:
                if "dense_slice" in identity:
                    raise ValueError(f"{name}: whole unit has an unexpected dense_slice")
                key = name + ".input_global_scale"
                if key in omitted:
                    continue
                actual = scales.get(key)
            expected = struct.unpack("f", struct.pack("f", value["input_global_scale"]))[0]
            if actual != expected or (sliced and identity.get("input_global_scale") != expected):
                raise ValueError(f"{name}: exported activation scale differs from the bound served policy")


def _read_regular_file_bytes(path: Path, *, error_message: str) -> bytes:
    """Open ``path`` without following any symlink component and read a regular file."""
    try:
        descriptor = _open_following_no_link(path)
    except ValueError as error:
        raise ValueError(f"{error_message}: {path}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{error_message}: {path}")
        with open(descriptor, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(descriptor)


def _bound_document(bound):
    if not isinstance(bound, dict) or set(bound) != {"path", "sha256"}:
        raise ValueError("cached unit authority needs an exact path/SHA256 binding")
    raw_path = bound["path"]
    if (not isinstance(raw_path, str) or not raw_path.startswith("/")
            or raw_path.startswith("//") or os.path.normpath(raw_path) != raw_path
            or raw_path == "/"):
        raise ValueError("cached unit authority must name an absolute regular file")
    raw = _read_regular_file_bytes(
        Path(raw_path), error_message="cached unit authority must name an absolute regular file")
    if hashlib.sha256(raw).hexdigest() != bound["sha256"]:
        raise ValueError("cached unit authority SHA256 differs")
    return json.loads(raw, object_pairs_hook=unique_json_pairs)


class ProducerCachedUnitIdentities:
    """Keep each historical factory and its H commitment witness separate."""

    def __init__(self, bundle, producers, derive, activation, *, mode="committed", verify_digests=True):
        self.bundle, self.producers = bundle, producers
        if set(producers) != set(bundle.producer_packages):
            raise ValueError("cached unit identity producers differ from the bound bundle")
        self.identities = {
            seal: CachedUnitIdentity(
                lambda *args, _producer=producer, **kwargs: derive(_producer, *args, **kwargs),
                activation, mode=mode, verify_digests=verify_digests)
            for seal, producer in producers.items()}
        self.established = "per_producer"

    def producer_for(self, key):
        seal = self.bundle.units[key]["identity"]["encoder_source_sha256"]
        return self.producers[seal]

    def __call__(self, weight, unit_name, unit, grid, q256, **options):
        derive = self.for_unit(ActivationSource.unit_name(unit_name))
        return derive(weight, unit_name, unit, grid, q256, **options)

    def for_unit(self, key):
        seal = self.bundle.units[key]["identity"]["encoder_source_sha256"]
        return self.identities[seal]

    def record(self):
        return {"schema": "tessera.cached_unit_hessian_identity.by_producer.v1",
                "producers": {seal: identity.record()
                              for seal, identity in sorted(self.identities.items())}}


def read_manifest_snapshot(path: Path, *, expected_sha256: str | None = None) -> tuple[dict, str]:
    """Check the optional caller pin and parse the same regular-file snapshot."""
    raw = _read_regular_file_bytes(
        Path(path).absolute(), error_message="cached unit manifest must be a regular file")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"--cached-units-sha256 mismatch for {path}: expected {expected_sha256}, actual {digest}")
    return json.loads(raw, object_pairs_hook=unique_json_pairs), digest


def read_manifest(path: Path) -> dict:
    return read_manifest_snapshot(path)[0]
