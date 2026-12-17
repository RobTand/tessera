#!/usr/bin/env python
"""Export a dense checkpoint as Tessera wires for Tessera's own vLLM plugin.

SUPPORTED ENTRY POINT (tessera#687): ``python -m tessera.export_serving``.
The historical ``experiments/export_tessera_serving.py`` path is a shim that
imports this module.

THREE FAMILIES, ONE PLUGIN.  ``tessera.serving.scheme`` names each family by
its stock tile. ``TESSERA_NVFP4`` uses E2M1x2 with WINDOW L=14 over the LUT
scale plane (W4A4). ``TESSERA_FP8`` and ``TESSERA_BF16`` use WINDOW over CHANNEL
for E4M3 (W8A8) and BF16 (W16A16). ``--grid`` and ``--q256`` set the default per
Linear and ``--plan-json`` overrides it per tensor, so one checkpoint may
carry all three and a single serve executes each on its own path: that is the
product an allocator targets.  The 16-bit route exists because the E4M3
*alphabet* -- not the trellis -- floors the window body's error from R=6
upward, so above ~6 bpp an 8-bit tile has nothing left to buy
(``docs/measurements/tessera-bf16-route-2026-09-02.md``).

ALL THREE HAVE A PLUGIN ROUTE.  ``TESSERA_BF16`` was the exception until #9:
``serving/bf16_route.py`` decodes its window body to a plain bfloat16 tile in
both residency modes, ``runtime_contract.json`` v5 attests q256 1792 on
sm_121, and ``--grid BF16`` needs no override.  The ``--stock-twin`` of a BF16
arm is still worth writing -- it is the control the route is measured against,
and the served pair is in the receipt above -- but it is no longer the only
thing that arm can serve.

WHAT THIS SCRIPT MAY WRITE IS WHAT THE PLUGIN PUBLISHES A DECODE FOR.
``check_recipe`` gates the default ``(grid, q256)`` and every ``--plan-json``
override against the packaged ``runtime_contract.json`` before the first
encode, so a wire the pinned runtime cannot read is refused at export rather
than at load (#41). ``served_recipe`` selects WINDOW L14 over LUT16 for
dense and routed E2M1x2 units. ``wire_recipe`` keeps its research defaults,
and explicit TCQ remains available for research. The serving contract owns
reader admission and measured route eligibility.
The override is ``--allow-unserveable``, and it is stamped into the manifest.

The selected activation contracts determine the checkpoint quantization method, which
is what selects the plugin: there is no serve flag to enable it, only
``TESSERA_SERVE_MODE`` to declare the residency.

ONE BLOB PER vLLM MODULE.  Every role a vLLM fusion stacks (q/k/v, gate/up)
is encoded as its own Tessera unit and framed into a ``tessera.fused``
container in stacking order; unfused Linears are a one-member container.  A
fused module's roles must share one family -- vLLM builds one method per
module -- and with it the grid, body and scale plane that method's route
decodes (``module_scheme_key``).  They need NOT share a RATE: every decoder in
``tessera.serving`` reads a role from that role's own manifest, so a fused
group whose members took different rungs is written as one container with a
per-role ``q256`` list in its scheme, and the runtime publishes that rule as a
value a producer's group allocator reads (``runtime_contract.json``'s
``fused_module``, contract v6, #37). Each NVFP4 role keeps its own weight
global. The native epilogue applies that global without a shared-LUT remap.

THE STOCK TWIN.  ``--stock-twin DIR`` also writes the materialisation of the
SAME wires (``tessera.stock.materialize_stock``; NVFP4 groups moved onto one
shared global) that vanilla vLLM serves with no plugin, so a served
comparison is between one encode and its two servings rather than between two
encodes.  A BF16 module's twin tensor is a plain ``<module>.weight`` bfloat16
tile and rides no config group; a twin all of whose modules are BF16 carries
**no** ``quantization_config`` at all, because it is then an ordinary BF16
checkpoint and declaring one would only invite a runtime to look for
tensors that are not there.

The manifest states what is on disk and what the plugin holds resident per
mode. Undeclared embeddings and an unselected LM head keep their source precision.
An explicitly selected, untied ParallelLMHead uses its own dense wire. A Linear whose
rows are not a whole number of tuples, or a
fused module not all of whose roles are quantizable, is passed through as
BF16 and named in ``ignore``.  Naming it there is not bookkeeping: the plugin
REFUSES a Linear that is neither declared nor ignored, so one mistyped target
is a refusal rather than a silently BF16 artifact.  The naming follows the
tensors WRITTEN, not the tensors the body pattern matched
(``ignored_modules``), so a Linear outside the decoder body -- a vision tower,
an MTP sidecar -- is named too.

THE ARTIFACT IS TENSOR-PARALLELISM-AGNOSTIC, and this exporter never encodes
per rank.  One whole unit per role is written once; a serve with tp_size > 1
loads the whole unit on every rank and cuts it at load
(``tessera.serving.sharding``), so the same checkpoint serves any TP degree and
re-sharding is a serve flag rather than a re-export.  Encoding per rank would
make the bytes a function of the machine they were built for, and a unit cut
for 4 ranks could not be re-cut for 8.  Pricing is the one place the rank
enters: a routed FP8/BF16 stack's ``resident_bytes_resident_mode`` is what
the sole native class dispatcher retains for the WHOLE stack: packed words,
weight scales, init, selected composed tables, launch descriptors and
inverse. Class aliases are counted once; load-only compact planes
are retired.
``totals.per_rank`` (``--fit-tp-size``) prices
each rank's routed stacks, replicated dense activation scales, and MTP
embed/head duplicate as separate line items.

ROUTED-MoE EXPERTS ARE EXPORTED FROM AN EXPLICIT SOURCE LAYOUT, and the
executed module is the STACK. A ``--plan-json`` entry keyed ``<moe>.experts``
sets its baseline rung and may override individual projections via ``unit_q256``; the
exporter writes ONE ``tessera.fused`` container per expert per PROJECTION under
``<moe>.experts.{e}.{proj}.wire`` and declares one ``config_groups`` entry with
``structure: "routed_moe"``, the two groups ``w13`` (gate then up, the row order
``RoutedExperts._load_w13`` narrows to) and ``w2``, and a per-group
``wire_stride``.  The stride is the MAXIMUM over the group's blobs, derived here
rather than passed in, because the blob length follows the data (the manifest's
exact-ratio ``global_scale`` rides as a varint whose width follows its value)
and ``moe_layout.unpack_moe_wires`` refuses a stride that is not what the
loaded lengths imply.  The consumer is ``tessera.serving.moe_route``, which
decodes those containers into vLLM's stock per-channel FP8 expert parameters
and runs the runtime's own fused-MoE kernel.

Everything about a stack is refused BEFORE the first encode
(``plan_expert_stack``): a family with no expert route
(``scheme.MOE_BUILDERS``), an expert index set that is not ``0..E-1``, a
missing projection, geometry that differs across experts, and rows or columns
the route's mainloop cannot take.  A dense Linear that fails the last of those
is passed through -- safe, because it is one module; a routed stack cannot be
half passed through, because vLLM builds ONE method for the whole stack.  The
construction gate runs on the stack name too: the census receipt's
``offered_non_linear`` row is what says the runtime asks this plugin about
``...mlp.experts`` at all.

Not planning a stack leaves it where it was -- source precision, named in
``ignore`` at the ``FusedMoE`` prefix -- so every checkpoint written before
this is byte-identical under the same command line.

THE PACKED 3-D SOURCE LAYOUT (``mlp.experts.gate_up_proj``,
``...down_proj``) is accepted only when the stack's plan states one of two
closed conventions: ``out_first_chunked`` means ``[E, 2N, K]`` with gate then
up and ``[E, K, N]`` down; ``in_first_interleaved`` means ``[E, K, 2N]`` with
gate/up alternating and ``[E, N, K]`` down.  The exporter checks those exact
shapes against config.json, slices them into canonical per-expert matrices,
and stamps the source convention on the scheme and every manifest role.  It
never infers a convention from dimensions: ``hidden_size == 2 *
moe_intermediate_size`` makes a gate/up source square, while dimensions never
state chunked versus interleaved.  Missing or invented conventions therefore
refuse before encoding.  ``quantizable`` separates both layouts from the 2-D
body, and an unplanned stack of either kind passes through at source precision
named in ``ignore``.  The grouping rule that a fused module's roles must share
one family holds for experts exactly as it does for q/k/v: vLLM builds one
method per module.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack, closing
import copy
import functools
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tessera.stock import (  # noqa: E402
    FP8_INPUTS, FP8_WEIGHTS, NVFP4_INPUTS, NVFP4_WEIGHTS,
    require_stock_linears, stock_quantization_config, stock_targets)
from tessera import producer_authority as producer_authority_option  # noqa: E402
from tessera.cached_unit import (CachedUnitIdentity, HESSIAN_IDENTITY_MODES, dense_cache_key,
                                dense_role_input_identity, dense_role_name, dense_role_unit_key, mcw1_input_identity)
from tessera.alphabet import (  # noqa: E402
    BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid)
from tessera.source_descriptor import (
    CheckpointLayoutDescriptor, MERGED_ALIASES, MTP_DRAFT_ARCHITECTURES, MTP_LAYER, VISION_LINEAR,
    SourceWeightDescriptor, classify_scale_companion, read_source_weight, source_plane_digest,
)
from tessera.wire_recipes import identity_v1_recipe
from tessera.bf16_route import BF16_FAMILY  # noqa: E402
from tessera.container import (  # noqa: E402
    SCALE_GRID_SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR)
from tessera.e2m1_scales import static_global_ratio
from tessera.slicing import tp_agnostic_at_minor  # noqa: E402
from tessera.export import (  # noqa: E402
    DEFAULT_CODE, DEFAULT_GROUP, DEFAULT_HALF, DEFAULT_LDLQ_BLOCK, DEFAULT_LDLQ_SIGMA,
    ActivationSource, ShardDigests, encode_linear_planes, encode_linears_planes, served_recipe)
from tessera.encode import (DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD, MAX_AUTO_WINDOW_SOURCES,
                            WINDOW_SOURCE_GAUSSIAN, _validate_window_source_kurtosis_threshold, validate_window_source)
from tessera.fused import pack_fused, shared_input_global_scale  # noqa: E402
from tessera.serving.backend import validate_platform_token
from tessera.serving.contract import (  # noqa: E402
    PAYLOAD_FAMILY_BY_ROUTE, cell_covers_rung,
    classify_construction, construction_entry, is_lm_head_weight,
    format_entry, load_serving_contract, mapped_head_owner, offered_head_owners, output_partitions,
    require_head_source_names, require_stock_target_names)
from tessera.errors import GrammarError
from tessera.embedding_export import (encode_embedding, is_embedding_weight, pack_embedding, plan_embed_placements,
                                     plan_embedding)
from tessera.metadata import (FP8_T2, MOE_OWNER, MOE_ROUTER, SUPPORTED_QUANT_METHODS, activation_quant_method,
                              attested_wire, fused_module, module_activation_contract, module_activation_selection,
                              passthrough_quant_method, requires_input_global_scale, routed_native_library)
from tessera.serving.dense_ownership import (  # noqa: E402
    partition_members, source_padding_rows)
from tessera.serving.scheme import (  # noqa: E402
    MOE_GROUP_PROJECTIONS, MOE_GROUPS,
    MOE_SHARD_PROJECTIONS as SHARD_PROJECTION, STRUCTURE_DENSE,
    STRUCTURE_ROUTED_MOE, MOE_SOURCE_IN_FIRST_INTERLEAVED,
    MOE_SOURCE_OUT_FIRST_CHUNKED, MOE_SOURCE_UNPACKED,
    attested_cells, checked_activation_map, dense_scale_groups, require_mx_classes,
    refuse_a_family_with_no_expert_route, refuse_unserveable_wire,
    require_head_admission, require_head_source_shape, require_lane_compatibility,
    validate_tessera_moe_scheme, validate_tessera_scheme)
from tessera.stock import (  # noqa: E402
    FLOAT_QUANTIZED, MIXED_PRECISION, NVFP4_PACK_QUANTIZED, materialize_stock,
    _po2, require_untransformed, share_global, stock_bytes, vllm_fp4_predicate)
from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar, stored_unit  # noqa: E402
from tessera.unit_artifact import parse_unit_artifact  # noqa: E402
from tessera.unit_codec import parse_unit_metadata, served_table_sha256  # noqa: E402
from tessera.checkpoint_identity import (  # noqa: E402
    bound_by_size, read_serving_manifest, stamps_sha256, unique_json_pairs)
from tessera.resident_pricing import dense_fused_roles_eligible, mx_scale_bytes, pricing_backend  # noqa: E402
from tessera.manifest import ScalePlaneKind, resolve_scale_settings  # noqa: E402
from tessera.serving_parts import (  # noqa: E402
    _leaf, BODY_LAYER, RDNA_TILE_ROWS, SCHEMA as PART_SCHEMA, dense_resident_bytes_resident_mode, host_bytes_by_rank,
    canonical_required_lanes, export_identity, checkpoint_quant_method, dense_static_scale_bytes, exporter_code_root, git_hash,
    is_rdna_pricing_backend, mtp_draft_duplicates_vocabulary, mtp_draft_embed_head_duplicate_bytes,
    mtp_draft_layers, parse_partition,
    make_artifact_readable,
    partition_owner, per_rank_fit_items, rdna_group_rates, rdna_roles_eligible, rdna_routed_stack_resident_bytes,
    require_json, require_resident_pricing_backend, routed_fused_unit_bytes, routed_role_wire,
    routed_window_part_resident_bytes, routed_window_unit_resident_bytes, sha256_file,
    source_input_scale_key, static_input_scale_bytes, summarize_modules, validate_explicit_plan,
    wire_input_scale_key, write_serving_manifest)
from tessera.e2m1_scale_groups import scale_group_reason
from tessera.structure import MOE_TP_AXES, declared_tp_axis
from tessera.serving_plan import (  # noqa: E402
    SERVING_PLAN_SCHEMA, TP_AXES, dense_rank_shape, dense_tp_axis, family_for, is_mcw1_entry, is_passthrough_entry,
    module_scheme_key, passthrough_placement, split_serving_plan, planned_scale_group_k, validate_serving_plan)

WIRE_MANIFEST_NAME = "tessera_serving_manifest.json"
STOCK_TWIN_MANIFEST_NAME = "tessera_stock_twin_manifest.json"


def save_serving_shard(payload: dict, destination: Path) -> None:
    """Publish complete, host-readable main/twin bytes in one rename (#366)."""
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.",
                                             suffix=".partial", dir=destination.parent)
    os.close(descriptor)
    staging = Path(temporary)
    try:
        save_file({key: value.contiguous() for key, value in payload.items()},
                  str(staging), metadata={"format": "pt"})
        make_artifact_readable(staging)
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)


class AsyncShardWriter:
    """Publish shards with ``save_serving_shard`` on one worker thread (tessera#3157).

    The shard loop hands each finished payload to :meth:`submit` and goes on to
    the next shard's intake and encode while this one serializes and flushes.
    At most ``max_in_flight`` payloads are held: a further submit waits for the
    oldest write, and the worker drops each payload as soon as it is written.
    A failed write raises from the next :meth:`submit` and from :meth:`flush`,
    so nothing that names the shards is written after it; leaving the block on
    an error cancels the writes not yet started, and a failed write found then
    is added as a note to the error that left it. :meth:`after` runs a callback
    on the loop's thread once every write submitted before it is published.
    :attr:`written` maps each destination to ``(bytes, sha256)``, the sha256
    taken once, on the worker, from the file just published, and ``None``
    unless ``sha256`` asks for it.
    """

    def __init__(self, *, max_in_flight=2, sha256=False):
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(1, thread_name_prefix="shard-writer")
        self._pending = deque()
        self._max = max_in_flight
        self._sha256 = sha256
        self.written = {}

    def _write(self, held, destination):
        save_serving_shard(held.pop(), destination)
        return destination.stat().st_size, sha256_file(destination) if self._sha256 else None

    def _collect(self):
        destination, future, callbacks = self._pending.popleft()
        self.written[destination] = future.result()
        for callback in callbacks:
            callback()

    def submit(self, payload: dict, destination: Path) -> None:
        """Write ``payload``, which the caller hands over and no longer touches, to ``destination``."""
        while self._pending and (len(self._pending) >= self._max or self._pending[0][1].done()):
            self._collect()
        self._pending.append((destination, self._pool.submit(self._write, [payload], destination), []))

    def after(self, callback) -> None:
        """Run ``callback`` once every write submitted so far is published; now if none is pending."""
        if self._pending:
            self._pending[-1][2].append(callback)
        else:
            callback()

    def flush(self) -> dict:
        """Wait for every write and return :attr:`written`; raise the first failed write."""
        while self._pending:
            self._collect()
        return self.written

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.flush()
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)
            pending, self._pending = self._pending, deque()
            for destination, future, _callbacks in pending if value is not None else ():
                if not future.cancelled() and future.exception() is not None:
                    value.add_note(f"the shard write to {destination} also failed: {future.exception()!r}")
        return False


#: GLM writes descriptive names; LFM writes shard ids. The shared scheme
#: table normalises both, while the emitted wire retains the source spelling
#: so the model's own FusedMoE mapping can hand it the shard id.
EXPERT_SOURCE_PROJECTIONS = tuple(
    dict.fromkeys((*SHARD_PROJECTION.values(), *SHARD_PROJECTION.keys())))

#: A ROUTED expert leaf in the unpacked (per-expert 2-D) source layout.  The
#: ``\d+`` segment is load-bearing: it is what distinguishes a routed expert
#: from ``mlp.shared_experts.gate_proj``, which is an ordinary dense Linear and
#: is quantized as one. The layout names the owners. The shard table maps
#: each source projection to its runtime role.
ROUTED_EXPERT_2D = re.compile(
    rf"^(?P<moe>.*\.{MOE_OWNER})\.experts\.(?P<expert>\d+)\."
    rf"(?P<proj>{'|'.join(map(re.escape, EXPERT_SOURCE_PROJECTIONS))})\.weight$")

#: A PACKED expert stack: one rank-3 tensor holding every expert of a layer.
#: Rank alone does NOT identify one -- GLM-5.3-Flash's attention carries
#: ``k_conv1d.weight [8192, 1, 4]``, and treating that as an expert stack put
#: ``...self_attn`` (the whole attention block, every Linear in it) into the
#: checkpoint's ``ignore`` list.  A tensor is a packed expert stack because of
#: where it sits, not because it has three axes.
#:
#: THE SUFFIX IS NOT WHAT MAKES A STACK, so callers match this pattern against
#: the name in its ``.weight`` spelling rather than against the name as it sits
#: on disk.  transformers-5 stores a packed stack as an ``nn.Parameter`` on the
#: experts module rather than as a child Linear's ``weight``, so the tensor on
#: disk is ``...mlp.experts.gate_up_proj`` with no suffix at all -- 98 of them
#: on ``/mnt/shared/models/Qwen3.8-Flash-Next``, the one packed-source
#: checkpoint on this box (96 decoder-body stacks plus two MTP-sidecar stacks
#: outside ``BODY_LAYER``).  ``quantizable`` used to require the suffix before
#: it looked at anything, so those tensors were classified as NOTHING and no
#: plan-time refusal could name them; ``ignored_modules`` reads them through
#: the same probe (#86).  ``packed_expert_orientation`` already read both
#: spellings, which is how far the inconsistency reached before it was found.
PACKED_EXPERT_ND = re.compile(
    rf"^(?P<moe>.*\.{MOE_OWNER})\.experts\.(?P<proj>gate_up_proj|down_proj|gate_proj|up_proj)\.weight$")

MTP_TENSOR = re.compile(r"^mtp\.")


def selected_mtp(name: str, selected, architecture: str | None = None, *, config=None) -> bool:
    """Whether the plan selects this MTP draft tensor.

    A dense weight is selected with its fused group (``fused_module``): one
    selected member admits every member, so the group cannot be split between a
    wire and the source. An expert leaf or packed stack is selected by its
    stack key, ``<moe>.experts``, as the plan keys every stack.
    """
    if not MTP_TENSOR.match(name):
        return False
    probe = name if name.endswith(".weight") else name + ".weight"
    stack = PACKED_EXPERT_ND.match(probe) or ROUTED_EXPERT_2D.match(probe)
    if stack is not None:
        return f"{stack.group('moe')}.experts" in selected
    fused = fused_module(probe, architecture, config=config)
    return any(member in selected for member in (fused[1] if fused else (probe,)))

NVFP4 = "TESSERA_NVFP4"
FP8 = "TESSERA_FP8"
BF16 = BF16_FAMILY


# --------------------------------------------------------------------------
# THE SELECTED PRODUCER (TESSERA_PRODUCER_PYTHON / TESSERA_PRODUCER_SOURCE).
#
# A partition producer that claims a genuine lineage names its interpreter and
# its source; this module authenticates both BEFORE any source or output
# operation, and seals the receipt into the partition identity.  The three
# facts the receipt binds are each proved, never asserted: the interpreter by
# exact path (different environments share one resolved binary, so the file
# alone proves nothing), the source by its checkout's own Git object store --
# clean at a HEAD that descends from the genuine ancestor -- and the bytes by
# a projection to exactly the payload a wheel built from that packaging
# config ships, equal to the installed distribution the selected interpreter
# actually imported.  No environment claim (``TESSERA_GIT`` least of all)
# substitutes for any of it.

PRODUCER_PYTHON = "TESSERA_PRODUCER_PYTHON"
PRODUCER_SOURCE = "TESSERA_PRODUCER_SOURCE"
PRODUCER_RECEIPT_SCHEMA = "tessera.producer_python.v1"
GENUINE_PRODUCER_ANCESTOR = "b770727c50eef822132518bdc4fd6efe84359c9e"


def _git_proof(directory: Path, *args: str) -> str:
    """A git answer from the source reference's own object store, or a refusal."""
    done = subprocess.run(["git", "-C", str(directory), *args],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: {directory} is not a usable Git checkout "
            f"(git {' '.join(args[:2])} failed: {done.stderr.strip()[:300] or done.returncode}); "
            "a selected producer's source reference is proved from its checkout's "
            "object store, and no environment claim substitutes for it")
    return done.stdout


def _source_package_dir(named: Path) -> Path:
    """The package directory the source reference names.

    Wrappers provide ``checkout/src/tessera``; a checkout root that holds
    ``src/tessera`` is accepted in the same spelling.  Anything else is
    refused by variable name rather than guessed at.
    """
    if (named / "serving").is_dir():
        return named
    if (named / "src" / "tessera" / "serving").is_dir():
        return named / "src" / "tessera"
    raise SystemExit(
        f"{PRODUCER_SOURCE}: {named} is neither a tessera package directory "
        "(holding serving/) nor a checkout root (holding src/tessera/)")


def _require_clean_head(package_dir: Path) -> None:
    """The package's tracked files are HEAD's, and no untracked file joins them.

    A dirty clone cannot claim its HEAD commit: the expected payload is
    hashed from the worktree precisely because this check proved those bytes
    ARE the committed ones.
    """
    status = subprocess.run(
        ["git", "-C", str(package_dir), "status", "--porcelain=v1",
         "--untracked-files=all", "--", "."],
        capture_output=True, text=True)
    if status.returncode != 0:
        raise SystemExit(f"{PRODUCER_SOURCE}: git status failed in {package_dir}: "
                         f"{status.stderr.strip()[:300]}")
    dirty = [line for line in status.stdout.splitlines() if line.strip()]
    if dirty:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: {package_dir} is dirty at HEAD ({len(dirty)} "
            f"modified or untracked file(s), e.g. {dirty[:3]}). A source "
            "reference must be clean at its HEAD, so its committed content -- "
            "not merely its ancestry -- is what the projection digests.")


def _git_archive_files(checkout_root: Path, paths: "list[str]") -> "dict[str, bytes]":
    """The HEAD-tree bytes of ``paths``, one ``git archive`` pass, or a refusal.

    The expected payload is read from the OBJECT STORE, never the worktree:
    assume-unchanged and skip-worktree can conceal tracked edits from a
    status check, and the committed bytes are what a receipt may bind.
    """
    done = subprocess.run(
        ["git", "-C", str(checkout_root), "archive", "HEAD", "--", *paths],
        capture_output=True)
    if done.returncode != 0:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: reading {paths[:2]} from the HEAD tree of "
            f"{checkout_root} failed: {done.stderr.decode().strip()[:300]}")
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
        return {member.name: tar.extractfile(member).read()
                for member in tar.getmembers() if member.isfile()}


def _expected_payload(checkout_root: Path, package_dir: Path) -> "dict[str, bytes]":
    """The committed package, projected to what a wheel built here ships.

    ``tessera._dev`` is repository tooling and no wheel carries it; the
    packaging owners decide, via the projection owner -- which speaks
    checkout-relative names, so the tracked paths are passed in that
    spelling and the answer normalised back to package-relative.  Every
    byte, the packaging config included, comes from the HEAD tree's objects.
    """
    from tessera.source_profiles import packaged_projection_config, shipped_payload_paths

    packaged = _git_archive_files(checkout_root, ["pyproject.toml"])
    if "pyproject.toml" not in packaged:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: HEAD of {checkout_root} carries no pyproject.toml; "
            "the shipped-payload projection is derived from the committed packaging "
            "owners, and a commit without them projects nothing")
    config = packaged_projection_config(packaged["pyproject.toml"])
    listing = _git_proof(checkout_root, "ls-tree", "-r", "--name-only", "-z", "HEAD")
    tracked = [path for path in listing.split("\0") if path]
    prefix = package_dir.relative_to(checkout_root).as_posix() + "/"
    under_package = [path for path in tracked if path.startswith(prefix)]
    if not under_package:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: HEAD of {checkout_root} carries no package under "
            f"{prefix}; a source reference must name the genuine checkout's package")
    # The owner's answer is where-root-relative ("tessera/x.py"); the payload
    # is package-relative ("x.py").
    shipped = shipped_payload_paths(config, under_package)
    wanted = [f"{prefix}{name.split('/', 1)[1]}" for name in shipped]
    files = _git_archive_files(checkout_root, wanted)
    absent = sorted(set(wanted) - set(files))
    if absent:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: the packaging config projects {absent[:3]} but "
            f"HEAD's tree does not carry them under {prefix}")
    return {name[len(prefix):]: files[name] for name in wanted}


def _installed_payload() -> "tuple[Path, dict[str, bytes]]":
    """The tessera the selected interpreter actually imported, as an install.

    The import must come from the selected interpreter's INSTALLED
    distribution -- ``importlib.metadata`` restricted to the holder of the
    imported package, and ``locate_file`` demonstrating that this is the
    payload that distribution provides.  A sys.path insert (the legacy
    experiments shim, or an inherited PYTHONPATH) has no distribution behind
    it and is refused by variable name whatever its bytes say.
    """
    import tessera

    from importlib.metadata import distributions

    imported_init = Path(tessera.__file__).resolve()
    holder = imported_init.parents[1]
    distribution_name = getattr(tessera, "DISTRIBUTION", "tessera-quant")
    found = None
    for dist in distributions(path=[str(holder)]):
        if (dist.metadata.get("Name") or "").strip().lower() == distribution_name.lower():
            found = dist
            break
    if found is None:
        raise SystemExit(
            f"{PRODUCER_PYTHON}: the running interpreter imported tessera from "
            f"{holder}, which provides no installed {distribution_name} distribution. "
            "That is a sys.path/PYTHONPATH shadow (an experiments shim or an "
            "inherited environment), not the selected interpreter's install: "
            "run the exporter with ``python -m tessera.export_serving`` under the "
            "selected interpreter's installed distribution.")
    installed_init = Path(found.locate_file("tessera/__init__.py")).resolve()
    if installed_init != imported_init:
        raise SystemExit(
            f"{PRODUCER_PYTHON}: this process imported tessera from {imported_init}, "
            f"but the selected interpreter's installed {distribution_name} provides "
            f"{installed_init}. A PYTHONPATH override is not the installed payload, "
            "and the exporter never runs from one.")
    installed_pkg = installed_init.parent
    payload = {path.relative_to(installed_pkg).as_posix(): path.read_bytes()
               for path in sorted(installed_pkg.rglob("*"))
               if path.is_file() and "__pycache__" not in path.parts}
    return installed_pkg, payload


def _require_loaded_origins(installed_pkg: Path, payload: "dict[str, bytes]") -> None:
    """Every loaded tessera module comes from the authenticated payload.

    An installed ``tessera/__init__`` beside a submodule imported from
    elsewhere (an experiments shim inserting ``checkout/src``, an inherited
    PYTHONPATH) is a MIXED ORIGIN: the running code is not the payload the
    digest binds, however equal the bytes.  This exporter's own module is
    bound explicitly -- it is the code executing this check.
    """
    # Bind THIS executing module, including Python's real -m __main__.
    # Importing a canonical copy would authenticate different code.
    exporter = sys.modules.get(__name__)
    if exporter is None or getattr(exporter, "__file__", None) != __file__:
        raise SystemExit(f"{PRODUCER_PYTHON}: the executing exporter states no file origin")
    loaded = [(name, module) for name, module in sys.modules.items()
              if name == "tessera" or name.startswith("tessera.")]
    if __name__ != "tessera.export_serving":
        loaded.append((__name__, exporter))
    for name, module in sorted(loaded):
        # ``__file__`` is a file of the payload and is bound to it by
        # module-relative name; ``__path__`` entries are package DIRECTORIES
        # and are bound by containment alone.
        file = getattr(module, "__file__", None)
        if file is not None:
            origin = Path(file).resolve()
            if installed_pkg not in origin.parents:
                raise SystemExit(
                    f"{PRODUCER_PYTHON}: loaded module {name!r} comes from {origin}, "
                    f"outside the authenticated installed payload {installed_pkg}. A "
                    "mixed origin is a refusal: the running code is not the payload "
                    "the receipt binds.")
            relative = origin.relative_to(installed_pkg).as_posix()
            if relative not in payload:
                raise SystemExit(
                    f"{PRODUCER_PYTHON}: loaded module {name!r} is {relative}, which "
                    f"the authenticated payload of {installed_pkg} does not ship")
            continue
        paths = getattr(module, "__path__", None) or ()
        if not paths:
            raise SystemExit(
                f"{PRODUCER_PYTHON}: loaded module {name!r} states no file origin; "
                "a selected producer's modules must come from the authenticated "
                "installed payload")
        for path in paths:
            path = Path(path).resolve()
            if installed_pkg not in path.parents:
                raise SystemExit(
                    f"{PRODUCER_PYTHON}: loaded package {name!r} resolves at {path}, "
                    f"outside the authenticated installed payload {installed_pkg}")


def authenticate_producer_python(expected_package=None, *,
                                 descends_from: str = GENUINE_PRODUCER_ANCESTOR,
                                 ) -> "dict | None":
    """Authenticate the selected producer interpreter, or return ``None``.

    Reads ``TESSERA_PRODUCER_PYTHON`` in the real exporter, before any
    source or output operation.  With no selection the exporter keeps its
    existing behaviour and this returns ``None``; with one, every refusal
    names its variable, and the exporter never silently runs a different
    interpreter.  The receipt binds requested and actual interpreter, the
    executable's hash, ``sys.prefix``, the observed Python and torch of the
    producer process, the projected expected package digest and the actual
    installed digest (equal, and equal to the exact shipped roster a wheel
    built from the packaging config carries, with ``runtime_contract.json``
    proved byte-equal besides -- the source profiles cover code, not data),
    and the verified source commit with its ancestry.  ``descends_from``
    exists so tests can exercise the ancestry machinery on fixture trees;
    the exporter main passes the genuine reference.

    ``expected_package`` overrides the source reference's package directory
    for the projection; it does not relax any check.
    """
    selected = os.environ.get(PRODUCER_PYTHON)
    if not selected:
        return None
    if not os.path.isabs(selected):
        raise SystemExit(
            f"{PRODUCER_PYTHON}: {selected!r} is not an absolute executable path")
    if os.path.abspath(selected) != os.path.abspath(sys.executable):
        raise SystemExit(
            f"{PRODUCER_PYTHON}: selected {selected}, but this exporter is running "
            f"under {sys.executable}. Different environments share one resolved "
            "binary, so the resolved file alone proves nothing: the exporter never "
            "silently runs an interpreter other than the one selected.")
    source_named = os.environ.get(PRODUCER_SOURCE)
    if not source_named:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: a selected producer ({selected}) requires "
            f"{PRODUCER_SOURCE} naming the genuine checkout (its src/tessera package)")
    source_dir = Path(source_named)
    if not source_dir.is_dir():
        raise SystemExit(f"{PRODUCER_SOURCE}: {source_named} is not a directory")
    package_dir = _source_package_dir(source_dir)
    _require_clean_head(package_dir)
    checkout_root = Path(_git_proof(package_dir, "rev-parse", "--show-toplevel").strip())
    head = _git_proof(package_dir, "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise SystemExit(f"{PRODUCER_SOURCE}: HEAD of {checkout_root} is {head!r}, "
                         "not a 40-hex commit")
    ancestry = subprocess.run(
        ["git", "-C", str(package_dir), "merge-base", "--is-ancestor", descends_from, head],
        capture_output=True, text=True)
    if ancestry.returncode == 1:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: HEAD {head} of {checkout_root} does not descend from "
            f"{descends_from}; a selected producer must be a genuine descendant")
    if ancestry.returncode != 0:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: ancestry check failed in {checkout_root} "
            f"({descends_from} against HEAD {head}): {ancestry.stderr.strip()[:300]}")
    expected = (Path(expected_package) if expected_package is not None else package_dir)
    expected_payload = _expected_payload(checkout_root, expected)
    from tessera.source_profiles import PACKAGE_SOURCE_V2, shipped_payload_profiles

    expected_profiles = shipped_payload_profiles(expected_payload)
    installed_pkg, actual_payload = _installed_payload()
    # Before anything else passes: the code ALREADY LOADED in this process --
    # this exporter module included -- must come from the payload that is
    # about to be digested.  All of this precedes any source or output
    # operation of the exporter.
    _require_loaded_origins(installed_pkg, actual_payload)
    missing = sorted(set(expected_payload) - set(actual_payload))
    extra = sorted(set(actual_payload) - set(expected_payload))
    if missing or extra:
        raise SystemExit(
            f"{PRODUCER_PYTHON}: the installed payload {installed_pkg} is not the "
            f"projected wheel roster (missing {missing[:3]}, extra {extra[:3]}); the "
            "shipped code and declared package-data must match exactly")
    actual_profiles = shipped_payload_profiles(actual_payload)
    if actual_profiles[PACKAGE_SOURCE_V2] != expected_profiles[PACKAGE_SOURCE_V2]:
        raise SystemExit(
            f"{PRODUCER_SOURCE}: the installed payload {installed_pkg} does not match "
            f"the source reference {expected} (package source "
            f"{actual_profiles[PACKAGE_SOURCE_V2]} vs "
            f"{expected_profiles[PACKAGE_SOURCE_V2]}). A transient "
            "install-vs-checkout mismatch is a refusal, not a tolerance.")
    contract = "serving/runtime_contract.json"
    if actual_payload.get(contract) != expected_payload.get(contract):
        raise SystemExit(
            f"{PRODUCER_SOURCE}: {contract} differs between the source reference and "
            "the installed payload; source profiles cover code, not data, so the "
            "runtime contract is compared explicitly")
    return {
        "schema": PRODUCER_RECEIPT_SCHEMA,
        # The interpreter, bound by exact path and by the executable's own bytes.
        "selection": PRODUCER_PYTHON,
        "requested_interpreter": selected,
        "interpreter": sys.executable,
        "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
        "sys_prefix": sys.prefix,
        # The producer process's observed environment, as observed -- never a
        # claim about the reader/runtime image the parts are destined for.
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        # The source reference and its verified Git proof.
        "source": PRODUCER_SOURCE,
        "source_root": str(source_dir),
        "git_head": head,
        "descends_from": descends_from,
        # The bytes: projected expected payload vs actual installed payload.
        "installed_package": str(installed_pkg),
        "expected_package_sha256": expected_profiles[PACKAGE_SOURCE_V2],
        "package_sha256": actual_profiles[PACKAGE_SOURCE_V2],
        "shipped_files": len(actual_payload),
        "runtime_contract_sha256": hashlib.sha256(actual_payload[contract]).hexdigest(),
    }


def read_input_scales(path: "Path | None", *, omitted=()) -> "tuple[dict, str | None]":
    """The ``--input-scales`` scalars, parsed from ONE snapshot of the bytes.

    The identity seals ``input_scales_sha256`` of exactly these bytes, and
    the roles consume exactly these scalars: one read, one object.  The
    previous two-pass shape -- a digest of the file here, a re-open of the
    path there -- let a file rewritten in between seal a digest the run
    never consumed.  Same scalar conversion and refusals as the per-key
    ``safe_open`` read it replaces.
    """
    if path is None:
        return {}, None
    from safetensors.torch import load

    data = path.read_bytes()
    scales = {}
    for key, tensor in load(data).items():
        if not key.endswith(".input_global_scale") or key in omitted:
            continue
        if tensor.numel() != 1:
            raise SystemExit(f"--input-scales {key} must contain one scalar")
        scales[key] = float(tensor.float().reshape(-1)[0])
    return scales, hashlib.sha256(data).hexdigest()


def validate_nvfp4_routed_input_scales(
    stack_plan: dict,
    input_scales: dict,
    input_scales_source,
) -> "dict[str, tuple[str, float]]":
    """Validate every planned NVFP4 routed expert projection's static A-side scale.

    Donor ``--input-scales`` files are keyed by logical expert tensor stem while
    the plugin's NVFP4 expert route reads ``experts.{storage}.{proj}.input_global_scale``
    beside each emitted wire and refuses a stack missing any or carrying a
    non-finite or non-positive value. Runs before output directories are created
    or any expert is encoded, returning ``{unit['wire']: (scale_key, a_scale)}``
    for the write loop.
    """
    resolved: dict[str, tuple[str, float]] = {}
    for stack, record in sorted(stack_plan.items()):
        if not requires_input_global_scale(module_activation_selection(record["family"], record, stack)):
            continue
        for unit in expert_work_units(stack, record):
            wire = unit["wire"]
            donor_key = source_input_scale_key(unit["tensor"])
            if donor_key not in input_scales:
                raise SystemExit(
                    f"--input-scales {input_scales_source or '(unset)'} lacks {donor_key} "
                    f"for {unit['stack']} expert {unit['expert']} {unit['projection']}")
            a_scale = input_scales[donor_key]
            if not (math.isfinite(a_scale) and a_scale > 0.0):
                raise SystemExit(
                    f"{donor_key} = {a_scale!r} in {input_scales_source} is not a finite positive scale; "
                    f"W4A4 cannot serve {unit['stack']} expert {unit['expert']} {unit['projection']}")
            resolved[wire] = (wire_input_scale_key(wire), a_scale)
    return resolved


def validate_nvfp4_dense_input_scales(
    modules: dict,
    plan: dict,
    input_scales: dict,
    input_scales_source,
    *, operators=None,
) -> "dict[str, float]":
    """Validate and join every planned dense NVFP4 module's static A-side scale before encoding.

    Verifies every member key exists in ``input_scales`` and joins them through
    ``tessera.fused.shared_input_global_scale`` (min member scale, refusing
    non-finite/non-positive values or a spread beyond one bf16 ULP), returning
    ``{module: a_scale}`` for the write loop.
    """
    resolved: dict[str, float] = {}
    for module, members in sorted(modules.items()):
        member = members[0]
        operator = (operators[member] if operators is not None else
                    module_activation_contract(family_for(plan[member][0]), {}, module))
        if not requires_input_global_scale(operator):
            continue
        scale_keys = list(dict.fromkeys(f"{module_of(m)}.input_global_scale" for m in members))
        missing = [k for k in scale_keys if k not in input_scales]
        if missing:
            raise SystemExit(f"--input-scales {input_scales_source or '(unset)'} lacks {missing} for {module}")
        resolved[module] = shared_input_global_scale(
            [input_scales[k] for k in scale_keys], scale_keys)
    return resolved


class PricedInputsSnapshot:
    """Allocation input expectations from one digest-bound build snapshot.

    A campaign may republish its capture and scalar files at any time. The
    caller passes the digest produced with its validated build anchor, and
    this gate compares expectations to the objects the encoder will consume,
    never to a second read of those filenames (PrismaQuant #231).
    """

    def __init__(self, path: Path, expected_sha256: str):
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expected_sha256:
            raise SystemExit("--priced-inputs build SHA-256 does not match the preflight snapshot")
        try:
            build = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise SystemExit(f"--priced-inputs is not valid JSON: {exc}") from exc
        block = build.get("priced_inputs") if isinstance(build, dict) else None
        fields = {"schema", "hessian_capture_sha256", "input_global_scales"}
        indexed = isinstance(block, dict) and block.get('schema') == 'tessera.priced_export_inputs.v2'
        if indexed:
            fields.add('hessian_reference_binding')
        if not isinstance(block, dict) or set(block) != fields:
            raise SystemExit("--priced-inputs needs a closed priced_inputs block")
        if block["schema"] not in {"tessera.priced_export_inputs.v1", "tessera.priced_export_inputs.v2"}:
            raise SystemExit("--priced-inputs has an unsupported priced_inputs schema")
        digest = block["hessian_capture_sha256"]
        if digest is not None and (not isinstance(digest, str) or
                                   re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            raise SystemExit("--priced-inputs hessian_capture_sha256 must be a SHA-256 or null")
        scales = block["input_global_scales"]
        if not isinstance(scales, dict) or any(
                not isinstance(key, str) or not key.endswith(".input_global_scale")
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
                for key, value in scales.items()):
            raise SystemExit("--priced-inputs input_global_scales must map scale keys to positive finite scalars")
        self.capture_sha256 = digest
        self.scales = scales
        self.reference_binding = None
        if indexed:
            from tessera.hessian_capture import normalize_reference_binding
            from tessera.errors import GrammarError
            try:
                self.reference_binding = normalize_reference_binding(block['hessian_reference_binding'])
            except GrammarError as error:
                raise SystemExit(f'--priced-inputs: {error}') from error
            if digest is None:
                raise SystemExit('--priced-inputs reference handoff requires a Hessian capture seal')

    def require(self, activation, input_scales, *, omitted=()):
        # capture_sha256 seals this loaded owner; for_unit subsequently checks
        # every H against that same seal, including cached expert intake.
        actual = activation.capture_sha256() if activation is not None else None
        if actual != self.capture_sha256:
            raise SystemExit("--priced-inputs Hessian capture differs from the allocation: "
                             f"loaded={actual}, priced={self.capture_sha256}")
        binding = (activation.reference_binding() if activation is not None and
                   hasattr(activation, 'reference_binding') else None)
        if binding != self.reference_binding:
            raise SystemExit('--priced-inputs canonical Hessian reference differs from the allocation')
        for key, expected in self.scales.items():
            if key not in omitted and input_scales.get(key) != expected:
                raise SystemExit(f"--priced-inputs {key} differs from the allocation: "
                                 f"loaded={input_scales.get(key)!r}, priced={expected!r}")


class PlanSnapshot:
    """The ``--plan-json`` file as ONE logical object, read once and never reread.

    Four separate consumers used to open the path for themselves -- the
    override loop that drives planning, a partition's sealed
    ``export_identity``, the pre-publication gate, and the manifest's
    provenance block -- and an export is long.  A planner that regenerates or
    atomically replaces its output part-way through therefore let the encoded
    artifact and the published plan describe different allocations, and the
    gate could not catch it because it reread the replacement too: a tensor
    written as an E4M3 q1024 wire was published as ``PASSTHROUGH`` and
    accepted (#301).

    The plan that drove the encode is the plan that is published.  This object
    is that snapshot; the file is not consulted again, so a replacement during
    the export is neither adopted nor able to fail the run half-written.  Its
    ``sha256`` is over the exact bytes read and is printed with the plan, so
    the export log says which revision of a mutable file this artifact
    implements.  Every consumer that *stores* the plan takes ``published()``
    -- its own deep copy -- so no reader can mutate what another one writes.
    """

    __slots__ = ("path", "sha256", "entries", "schema")

    def __init__(self, path: Path, raw: bytes):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        try:
            document = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_json_pairs)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"--plan-json {self.path} is not valid JSON: {exc}") from exc
        except ValueError as exc:
            raise SystemExit(f"--plan-json {self.path}: {exc}") from exc
        try:
            self.schema, self.entries = split_serving_plan(document)
        except ValueError as exc:
            raise SystemExit(f"--plan-json {self.path}: {exc}") from exc

    @classmethod
    def read(cls, path: Path) -> "PlanSnapshot":
        return cls(Path(path), Path(path).read_bytes())

    def published(self) -> dict:
        """A private copy, for a consumer that keeps or serialises the plan."""
        return copy.deepcopy(self.entries)


def grid_for(name: str):
    if name == "E4M3":
        return E4M3_GRID
    if name == "BF16":
        return BF16_GRID
    match = re.fullmatch(r"(E2M1)(?:x(\d+))?", name)
    if not match:
        raise SystemExit(
            f"unknown grid {name!r}; one of E2M1, E2M1x2 (NVFP4 route), E4M3 "
            "(FP8 route) or BF16 (the 16-bit route)")
    return tuple_grid(E2M1_GRID, int(match.group(2) or 1))


# ``served_recipe`` is the package's (``tessera.export.served_recipe``,
# tessera#662): the exporter, the cached-unit receipt and the export intake read
# one statement of the served wire per (grid, q256, structure). It is imported
# above and re-exported here for the callers and tests that name it on this
# module.
#
# ``family_for`` and ``module_scheme_key`` moved into the package
# (``tessera.serving_plan``, #687): a producer checks the fused-group rule
# BEFORE writing a plan, without importing this entry module. They are
# imported above and re-exported here unchanged for the same callers.


def _activation_fields(family, selection, target, platform, contract=None):
    """Bind the resident price to one platform and keep every declared operator on disk."""
    try:
        operator = module_activation_contract(family, selection, target, platform=platform)
        bindings = (checked_activation_map(family, selection, target, contract)
                    if "activation_operators" in selection else None)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    fields = {"activation_contract": operator}
    if bindings:
        fields["activation_operators"] = bindings
    return fields


def _activation_bindings(fields, platform=None):
    return fields.get("activation_operators", {platform: fields["activation_contract"]})


def check_recipe(grid, q256: int, where: "str | None" = None, *,
                 allow_unserveable: bool = False, overrides: "list | None" = None,
                 structure: str = STRUCTURE_DENSE, research_selected=None, scale_group_k=None,
                 research_records: "list | None" = None,
                 platforms: "frozenset[str] | None" = None,
                 activation_contract: "str | None" = None, activation_operators=None):
    """The recipe this plugin build publishes a decode for, or a refusal.

    THE SEAM IS HERE, and it is the export-time half of the load-time gate.
    ``refuse_unserveable_wire`` lives in ``tessera.serving.scheme`` -- beside
    ``validate_tessera_scheme``, off the same ``ROUTES`` table and the same
    packaged ``runtime_contract.json``, importable without torch -- so the
    producer and the consumer read one authority rather than two opinions.
    What lives HERE is only the call, and it is placed before the first encode:
    the plan's default grid and every ``--plan-json`` override are checked at
    argument time, which is every path into the encode loop.  A refusal that
    arrives after the encode is not a refusal; it is a bill.

    It refuses at the SERVING boundary and nowhere else.  ``wire_recipe`` and
    ``encode_linear`` keep their full range: sub-cap ``E2M1x2`` is the rate
    frontier's own body of work and every research encode of it still runs.
    This exporter declares the checkpoint method that selects the plugin.

    IT FAILS CLOSED WITH AN EXPLICIT, STAMPED OVERRIDE, which is the shape
    principle 9 gives this carve-out: refuse unless the run carries an explicit
    per-run override, and stamp it on the artifact.  ``--allow-unserveable``
    is that override, and it exists because real workflows need it: ``--grid
    E2M1``, whose route holds the grid while the contract publishes no measured
    range for it, and sub-cap ``E2M1x2``, which the rate frontier encodes
    constantly.  The reason to export either is the ``--stock-twin``, which
    vanilla vLLM serves with no plugin at all.  (``--grid BF16`` was the
    original example and is no longer one: the 16-bit route (#9) decodes it,
    so it passes the gate rather than needing the override.)  Overridden refusals land verbatim in the manifest's
    ``serving_gate`` block, so an artifact that cannot be served says so in its
    own bytes rather than in a shell history.

    ``structure`` is what the wire will be served AS, and it picks the bound
    (#135): a dense module is held to the route's reader range, a
    ``routed_moe`` stack to the rungs the contract's ``routed_moe`` cells
    attest -- the format row's range is the dense reader's, and a stack at
    a rung only the dense route reads used to pass here and reach the
    encode.  The override record carries the structure for the same reason
    the refusal does.
    """
    recipe = served_recipe(grid, q256, structure, scale_group_k=scale_group_k)
    target = where or f"--grid {grid.name} --q256 {q256}"
    bindings = {None: activation_contract}
    if activation_operators is not None:
        selection = {"activation_operators": activation_operators}
        if activation_contract is not None:
            selection["activation_contract"] = activation_contract
        try:
            bindings = checked_activation_map(family_for(grid), selection, target)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if research_selected is not None and structure == STRUCTURE_ROUTED_MOE:
        try:
            family = research_selected.require_wire_recipe(
                grid=grid.name, q256=q256, body=recipe.body.name,
                plane=recipe.scale_plane.name, span=recipe.span, target=target)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if research_records is not None:
            research_records.append({"target": target, "family": family,
                                     "grid": grid.name, "q256": int(q256),
                                     "qualification": "research_decoder_only"})
        return recipe
    try:
        # The family this checkpoint will declare for the wire, so the gate
        # reads THAT route's published range rather than resolving the route
        # from the grid alone -- ambiguous the moment two routes hold one
        # grid, with the winner decided by dict order (#51).
        for token, operator in bindings.items():
            refuse_unserveable_wire(grid.name, q256, recipe.body.name, recipe.scale_plane.name,
                                    family=family_for(grid), span=recipe.span, target=target,
                                    structure=structure, platforms=frozenset([token]) if token else platforms,
                                    activation_contract=operator)
    except ValueError as exc:
        if not allow_unserveable:
            raise SystemExit(
                f"{exc}\n\nThis script writes a Tessera checkpoint, so a wire the plugin "
                "cannot decode is refused HERE rather than "
                "hours later at load. Pass --allow-unserveable to write it anyway as a research "
                "artifact: the refusal is then stamped verbatim into the manifest's "
                "serving_gate block. This does not establish loadability or qualification "
                "under this plugin build.") from exc
        print(f"  --allow-unserveable: writing a research wire that failed the export serving gate. {exc}",
              flush=True)
        if overrides is not None:
            overrides.append({"target": target, "grid": grid.name, "q256": int(q256),
                              "body": recipe.body.name, "plane": recipe.scale_plane.name,
                              "structure": structure, "refusal": str(exc)})
    return recipe


def construction_owner(src_config):
    """``owner(module)``: the construction entry that judges a checkpoint module, or None.

    A Qwen4 MTP draft module is built by the DRAFT class, so the draft's own
    receipt decides it (tessera#2747); none means uncensused, never the body's.
    """
    architectures = list(src_config.get("architectures") or ())
    body = construction_entry(architectures)
    draft = construction_entry([MTP_DRAFT_ARCHITECTURES[a] for a in architectures
                                if a in MTP_DRAFT_ARCHITECTURES])
    return lambda module: draft if MTP_TENSOR.match(module) else body


def unrouted_modules(src_config, modules):
    """Return refused checkpoint modules and the active construction entry.

    Each refused module maps to its verdict and runtime pattern.

    * ``unselected``: The runtime offered this module, but the selected targets omit it.
    * ``never_offered``: The runtime built this module without a quant config call.
    * ``absent``: The census has no matching module, or the module is an MTP
      draft layer at or past the configured draft depth.
    * ``disagreement``: Members of the runtime pattern gave different answers.
    * ``uncensused``: No construction receipt covers this architecture (for a
      Qwen4 MTP draft module, the draft architecture).
    """
    owner_of, depth = construction_owner(src_config), mtp_draft_layers(src_config)
    verdicts = {}
    for module in modules:
        owner, layer = owner_of(module), MTP_LAYER.match(module)
        if layer is not None and int(layer.group(1)) >= depth:
            # The census normalises the index; the runtime builds only layers 0..depth-1.
            verdicts[module] = ("absent", module)
            continue
        if owner is None:
            verdicts[module] = ("uncensused", "-")
            continue
        verdict, pattern = classify_construction(owner, module)
        if verdict != "offered":
            verdicts[module] = (verdict, pattern)
    return verdicts, owner_of("")


def _unrouted_refusal(verdicts, architectures) -> str:
    kinds = {}
    for module, (verdict, pattern) in sorted(verdicts.items()):
        kinds.setdefault(verdict, []).append((module, pattern))
    lines = [f"{len(verdicts)} planned module(s) are not routed through this plugin by the "
             f"pinned runtime, so a wire written there is dead weight and the "
             f"<module>.weight it replaced is gone:"]
    reasons = {
        "unselected": "the selected construction did not build a Tessera method at this exact prefix",
        "never_offered": "built with quant_config=None -- vLLM's own BF16 method, and "
                         "get_quant_method is never called, so this plugin cannot even refuse it",
        "absent": "the runtime builds no module of this name (a fused role named at the wrong "
                  "seam, or a name from another architecture)",
        "disagreement": "the census observed the members of this pattern answering differently "
                        "(see the entry's disagreements rows), so the pattern clears none of "
                        "them -- census this architecture on the full model, or name the "
                        "modules the runtime actually offers",
        "uncensused": f"no construction census covers {architectures} (or, for an mtp.* module, "
                      "its MTP draft architecture); run tools/tessera_construction_census.py "
                      "inside the serving image (--draft-mtp for the draft) and add the receipt "
                      "under docs/measurements/construction/",
    }
    for verdict, rows in sorted(kinds.items()):
        lines.append(f"  {verdict} ({len(rows)}): {reasons[verdict]}")
        for module, pattern in rows[:12]:
            lines.append(f"    {module}   -> {pattern}")
        if len(rows) > 12:
            lines.append(f"    ... and {len(rows) - 12} more")
    return "\n".join(lines)

def check_lanes(lanes, grid, q256: int, where: "str | None" = None,
                structure: str = STRUCTURE_DENSE, scale_group_k=None) -> None:
    if not lanes:
        return
    recipe = served_recipe(grid, q256, structure, scale_group_k=scale_group_k)
    target = where or f"--grid {grid.name} --q256 {q256}"
    for lane in lanes:
        try:
            rates = require_lane_compatibility(
                lane, grid, q256, family=family_for(grid), structure=structure, body=recipe.body,
                plane=recipe.scale_plane, window_bits=recipe.window_bits, target=target)
        except ValueError as exc:
            raise SystemExit(f"--require-lane {lane}: {exc}") from exc
        print(f"  --require-lane {lane}: {target} -> column rates {list(rates)}, readable",
              flush=True)


def module_of(tensor_name: str) -> str:
    return tensor_name[: -len(".weight")]


def planned_schema_minor(window_source, units) -> int:
    """The highest minor that any planned unit can write, from ``(grid, scale_group_k)`` pairs.

    A non-Gaussian source can write minor 11 in any unit (tessera#3178). A LUT
    ``scale_grid`` writes minor 10 (``manifest.resolve_scale_settings``; an E4M3
    width selects MX and stays below 10). All other units fit in minor 9.
    """
    if window_source != WINDOW_SOURCE_GAUSSIAN:
        return WINDOW_SOURCE_SCHEMA_MINOR
    if any(resolve_scale_settings(grid, None, None, k, DEFAULT_GROUP, DEFAULT_HALF)[3] for grid, k in units):
        return SCALE_GRID_SCHEMA_MINOR
    return SHARED_ALPHABET_SCHEMA_MINOR


def serving_quantization_config(config_groups, ignore, *, passthrough_quantization_config=None, embed_placement=None,
                                schema_minor=None):
    """Declare the highest serving wire minor in every part, including stock-only parts.

    ``schema_minor`` defaults to ``SHARED_ALPHABET_SCHEMA_MINOR``, read at call time.
    """
    minor = SHARED_ALPHABET_SCHEMA_MINOR if schema_minor is None else schema_minor
    config = {
        # The field that selects Tessera's own vLLM plugin (entry point
        # ``tessera = tessera.serving:register``).  No serve flag enables it.
        # ``format`` is NOT derived here, unlike the stock twin below.  vLLM's
        # FP4-model predicate (``ModelConfig.is_nvfp4_quantized``) requires
        # ``quantization == "compressed-tensors"``, which this is not, and
        # ``tessera.serving.config`` reads ``config_groups`` and never this
        # field.  Naming a format here would change nothing and assert
        # something; the label stays generic and the record below says what the
        # predicate resolves to and why (#92).
        "quant_method": checkpoint_quant_method(config_groups), "format": MIXED_PRECISION,
        # What these bytes admit at load, not what degree they were built for
        # -- this exporter never learns one.  ``schema_minor`` is the wire
        # these units are written at and ``tp_agnostic`` is derived from it by
        # ``tessera.slicing.tp_agnostic_at_minor``, the one home of the rule;
        # ``tessera.serving.config.TesseraConfig._require_a_cutter`` reads them
        # back and refuses a world size above one against an artifact that
        # declares neither (tessera#328).  What the packaged
        # ``runtime_contract.json`` publishes about tensor parallelism is a
        # separate question with a separate answer (tessera#330: nothing about
        # the replication rule, deliberately); this is the artifact's own
        # statement about its own bytes.
        "schema_minor": minor,
        "tp_agnostic": tp_agnostic_at_minor(minor),
        "config_groups": config_groups, "ignore": ignore,
    }
    if passthrough_quantization_config is not None:
        passthrough_quant_method(passthrough_quantization_config)
        config["passthrough_quantization_config"] = copy.deepcopy(passthrough_quantization_config)
    if embed_placement:
        # Where each passthrough input embedding is served (``TesseraConfig.embed_placement``).
        config["embed_placement"] = dict(embed_placement)
    return config


def ignored_modules(tensor_name: str, shape, architecture: str | None = None, *,
                    config=None, tensor_names=None) -> tuple[str, ...]:
    """The vLLM module names ``ignore`` must carry for a tensor written at source precision.

    Empty when the tensor is not a Linear weight the plugin can be asked
    about.  ``architecture`` is the checkpoint's HF ``architectures[0]``,
    threaded to ``fused_module`` so an architecture whose q/k/v stay
    separate Linears names those, not a ``qkv_proj`` vLLM never builds.  This is a RULE over the tensors the export actually writes, not a
    roster beside them: a roster is a second place to remember, and it goes
    stale in silence -- which is how the vision tower came to be passed
    through and never named.  The plugin refuses a ``LinearBase`` that is
    neither declared nor ignored, so the completeness has to follow the bytes.

    Three cases, and the two expert ones are why this is not simply
    ``module_of``:

    * a FUSED role names its fused parent, because vLLM builds one method per
      fused module.  Ignoring ``q_proj``/``k_proj``/``v_proj`` leaves
      ``qkv_proj`` neither declared nor ignored, which is the refusal again.
      The rule reaches outside the body too: ``Glm5NextVisionMLP`` builds one
      ``MergedColumnParallelLinear`` at ``{prefix}.gate_up_proj``
      (pinned build ``prismaquant/glm53-mia-sm121:487ecf187``,
      ``models/glm5next/nvidia/multimodal.py:102-107``), exactly as the body's
      MLP does.
    * a ROUTED expert leaf names the FusedMoE's OWN prefix, not one of its
      2592 checkpoint leaves.  Attested against the same build, three hops:
      ``models/glm5next/nvidia/model.py:239`` ``FusedMoEFactory(prefix=
      f"{prefix}.experts")``; ``layers/fused_moe/layer.py:221`` ``layer_name =
      prefix``; ``layers/fused_moe/routed_experts.py:122,:201``
      ``quant_config.get_quant_method(self, self.layer_name)``.  So the string
      the plugin tests is ``<layer>.mlp.experts`` and no leaf name is ever
      offered to it.  Naming the parent cannot reach the shared experts beside
      it: ``shared_experts`` is a SIBLING of ``experts``, and both the plugin's
      test and compressed-tensors' are exact/fnmatch, not prefix subsumption.
    * a PACKED expert stack (rank 3 or more) names the same FusedMoE prefix.
      Rank alone does not identify one -- GLM-5.3-Flash's attention carries
      ``k_conv1d.weight [8192, 1, 4]`` and a conv is not a Linear the plugin
      is ever asked about -- so the test is where the tensor sits.

    Over-naming is cheap here and under-naming is a load-time refusal: an
    ignore entry for a module the runtime never builds is never looked up,
    which is why a 2-D weight that is not a Linear at all (an embedding table)
    is named rather than second-guessed.
    """
    # A packed expert stack may carry NO ``.weight`` suffix -- transformers-5
    # stores it as a parameter on the experts module -- so the patterns are
    # matched against the name in its ``.weight`` spelling and the suffix is
    # not what decides whether a rank-3 tensor is a stack.
    probe = tensor_name if tensor_name.endswith(".weight") else tensor_name + ".weight"
    if len(shape) >= 3:
        packed = PACKED_EXPERT_ND.match(probe)
        return (packed.group("moe") + ".experts",) if packed else ()
    if not tensor_name.endswith(".weight") or len(shape) != 2:
        return ()
    routed = ROUTED_EXPERT_2D.match(probe)
    if routed:
        return (routed.group("moe") + ".experts",)
    fused = fused_module(probe, architecture, config=config, tensor_names=tensor_names)
    if fused:
        return (fused[0],)
    names = [module_of(probe)]
    layout = CheckpointLayoutDescriptor.from_config(config, architecture=architecture)
    names.extend(match[1] + alias for pattern, alias in layout.merged_aliases if (match := pattern.match(probe)))
    return tuple(names)


def _selected_head_owners(config, selected, *, passthrough=()):
    """Resolve full checkpoint weight keys to exact censused head owners."""
    if not selected:
        return {}
    architectures = config.get("architectures", [])
    entry = construction_entry(architectures)
    offered = offered_head_owners(entry)
    owners = {}
    for name in sorted(selected):
        try:
            owner = mapped_head_owner(entry, name, offered, required=name not in passthrough)
        except ValueError as exc:
            raise SystemExit(f"{name}: {exc}") from exc
        if owner is not None:
            owners[name] = owner
    return owners


def checkpoint_files(directory: Path, *patterns):
    return (path for pattern in patterns for path in directory.glob(pattern))


def quantizable(src: Path, *, selected=(), config=None, snapshot=None, inspected_shapes=None,
                head_owners=None, source_weights=None):
    """Project the decoder body and explicitly selected head or vision weights.

    Returns ``(shards, shapes, expert_shapes, routed_shapes)``:

    * ``shapes`` -- every 2-D dense-Linear weight, one blob per vLLM module.
      Shared experts live here: ``mlp.shared_experts.gate_proj`` is a plain
      ``Glm5NextMLP`` Linear, not a routed unit.
    * ``expert_shapes`` -- every ``.weight`` of rank 3 or more, a
      transformers-5 PACKED expert stack.
    * ``routed_shapes`` -- 2-D routed-expert leaves, the UNPACKED per-expert
      layout (``...mlp.experts.7.gate_proj.weight``).

    The third split is the one that has to exist.  These are 2-D, so without
    it they land in ``shapes`` and are planned as ordinary dense Linears --
    864 of them per projection on GLM-5.3-Flash -- and the export succeeds,
    hours later, into a checkpoint whose ``config_groups`` name modules that
    vLLM does not build, which the plugin then refuses at LOAD.  A refusal
    that arrives after the encode is not a refusal; it is a bill.
    """
    index = src / "model.safetensors.index.json"
    if index.exists():
        if snapshot is not None:
            snapshot.watch(index)
        weight_map = read_serving_manifest(index)["weight_map"]
        shards: dict[str, list[str]] = {}
        for tensor, shard in weight_map.items():
            shards.setdefault(_leaf(shard), []).append(tensor)
        if snapshot is not None:
            for shard in shards:
                snapshot.watch(src / shard)
    else:
        shards = {}
        for path in sorted(checkpoint_files(src, "*.safetensors")):
            if snapshot is not None:
                snapshot.watch(path)
            with safe_open(str(path), framework="pt") as handle:
                shards[path.name] = list(handle.keys())
    shapes, expert_shapes, routed_shapes = {}, {}, {}
    locations = {name: shard for shard, names in shards.items() for name in names}
    companions = {key: scale for key in locations if (scale := classify_scale_companion(key, locations))}
    planes = dict.fromkeys((*companions, *companions.values()))
    architecture = None
    if selected:
        if config is None:
            config = read_serving_manifest(src / "config.json")
        architecture = (list(config.get("architectures") or ()) or [None])[0]
        if head_owners is None:
            head_owners = _selected_head_owners(config, selected)
    head_files = {}
    if head_owners:
        census = construction_entry(config.get("architectures"))
    for shard, names in shards.items():
        observed = inspected_shapes.setdefault(shard, {}) if inspected_shapes is not None else None
        with safe_open(str(src / shard), framework="pt") as handle:
            if head_owners:
                # The index assigns the source shard. Check the actual headers for duplicates and aliases.
                keys = handle.keys()
                try:
                    require_head_source_names(census, keys, head_owners, config)
                except ValueError as exc:
                    raise SystemExit(str(exc)) from exc
                for key in head_owners.keys() & keys:
                    if key in head_files:
                        raise SystemExit(f"{key}: multiple source shards contain the selected head: "
                                         f"{[head_files[key], shard]}")
                    head_files[key] = shard
                    if key in names:
                        shape = tuple(handle.get_slice(key).get_shape())
                        try:
                            require_head_source_shape(key, shape, config)
                        except ValueError as exc:
                            raise SystemExit(str(exc)) from exc
                        shapes[key] = shape
                        if observed is not None:
                            observed[key] = shape
            for name in names:
                if name in planes:
                    plane = handle.get_slice(name)
                    planes[name] = plane.get_dtype(), tuple(plane.get_shape())
                    if observed is not None:
                        observed[name] = planes[name][1]
                if head_owners and name in head_owners:
                    continue
                if (not BODY_LAYER.match(name) and not (name in selected and VISION_LINEAR.match(name))
                        and not (selected and selected_mtp(name, selected, architecture, config=config))):
                    continue
                # ``.weight`` is not what makes a tensor a body weight, and
                # gating on it here is what dropped a whole layout: a
                # transformers-5 packed expert stack is an ``nn.Parameter`` on
                # the experts module, so the tensor on disk is
                # ``...mlp.experts.gate_up_proj`` with no suffix at all.  It
                # landed in NO bucket -- not dense, not packed, not routed -- so
                # the export succeeded, encoded the dense body for hours, and
                # produced a checkpoint the plugin refuses at load because the
                # FusedMoE module reached neither ``config_groups`` nor the
                # plan-time refusal.  ``probe`` is the same idiom
                # ``ignored_modules`` uses (#86): match the patterns against the
                # name in its ``.weight`` spelling, so one convention decides
                # what a name means and the suffix decides nothing.
                probe = name if name.endswith(".weight") else name + ".weight"
                bare_packed = not name.endswith(".weight") and PACKED_EXPERT_ND.match(probe)
                if not name.endswith(".weight") and not bare_packed:
                    continue
                shape = tuple(handle.get_slice(name).get_shape())
                if observed is not None:
                    observed[name] = shape
                if bare_packed:
                    # RANK IS STILL ASKED, and a bare name that fails it is
                    # REFUSED rather than filed.  "Nothing else in a decoder
                    # layer is called ``experts.<projection>``" would be an
                    # assertion about every checkpoint yet to exist, and that
                    # is the same shape as the ``len(shape) >= 3`` rule §9.2
                    # already retired once.  A packed stack stacks experts, so
                    # it has an expert axis; a two-axis tensor under this name
                    # is something this exporter has not been shown, and the
                    # honest answer is to say so before the encode rather than
                    # to file it in whichever bucket happens to be nearest.
                    if len(shape) < 3:
                        raise SystemExit(
                            f"{name} {list(shape)} is named like a packed expert stack "
                            f"(``<moe>.experts.<projection>``) but has rank {len(shape)}, and a "
                            "packed stack carries an expert axis. Refusing rather than guessing: "
                            "filing it as an expert stack would leave the module BF16 and named "
                            "in ignore, and filing it as a dense Linear would declare a module "
                            "vLLM never builds -- and neither is a fact about this tensor. Teach "
                            "the exporter this architecture's layout explicitly.")
                    expert_shapes[name] = shape
                elif len(shape) >= 3:
                    # Only an expert stack by NAME; anything else of rank 3 is
                    # not a Linear at all (a conv1d), so it is not a Linear the
                    # plugin must be told about and needs no ignore entry.
                    if PACKED_EXPERT_ND.match(name):
                        expert_shapes[name] = shape
                elif len(shape) == 2:
                    (routed_shapes if ROUTED_EXPERT_2D.match(name) else shapes)[name] = shape
    if head_owners and (missing := sorted(head_owners.keys() - shapes.keys())):
        raise SystemExit(f"{missing[0]}: the selected head is missing from the checkpoint or its index shard")
    if companions and config is None:
        config = read_serving_manifest(src / "config.json")
    for name, scale in companions.items():
        try:
            spec = SourceWeightDescriptor.from_headers(config.get("quantization_config"), *planes[name], *planes[scale])
        except ValueError as exc:
            raise ValueError(f"{name} with {scale}: {exc}") from exc
        if source_weights is not None:
            other = locations[scale] if locations[name] != locations[scale] else None
            source_weights[name] = scale, other, spec
        for group in (shapes, routed_shapes):
            if name in group:
                group[name] = spec.logical_shape
    return shards, shapes, expert_shapes, routed_shapes


def body_layer(name: str) -> int | None:
    """Return the decoder layer, or None for an independently plannable weight."""
    match = BODY_LAYER.match(name)
    if match:
        return int(match.group(1))
    if is_lm_head_weight(name) or VISION_LINEAR.fullmatch(name) or MTP_TENSOR.match(name):
        return None
    raise SystemExit(f"{name} is not a body tensor or an independently plannable weight")


def passthrough_layers(names) -> list:
    """The body layers these tensors sit in, in order, then ``"mtp"`` for the MTP draft."""
    layers = {body_layer(name) for name in names}
    return sorted(layers - {None}) + (["mtp"] if None in layers else [])


def attested_partitions(entry, module: str, members) -> "list[int] | None":
    """The runtime's output partitions for ``module`` from the entry that judges it.

    The Qwen4 draft's receipt is the stock view, in which QSA fuses the indexer's
    ``index_qk_proj`` into ``qkv_proj`` as its LAST partition; vLLM fuses only when
    both get one quant method (``qsa.py`` ``fuse_indexer_projection`` at
    ``dae9b505a``). A Tessera draft ``qkv_proj`` of q/k/v beside a source-precision
    indexer is built unfused, so its partitions are the stock list without that
    tail. A selected draft indexer has no module in the fused build and is refused
    as ``absent`` by the construction gate.
    """
    sizes = None if entry is None else output_partitions(entry, module)
    if (sizes is not None and MTP_TENSOR.match(module) and module.endswith(".self_attn.qkv_proj")
            and len(sizes) == len(members) + 1):
        return sizes[:-1]
    return sizes


def _beyond_layers(name: str, layer: int | None, layers: int) -> bool:
    """Whether a ``--layers`` smoke bound stops before this tensor's layer (the MTP draft: always)."""
    return layer >= layers if layer is not None else bool(MTP_TENSOR.match(name))


def packed_expert_orientation(name: str, shape, config: dict):
    """Which axis of a PACKED expert stack is the output, from the config.

    ``[E, A, B]`` is ambiguous on its face and the conventions genuinely
    differ across transformers-5 architectures (``gate_up_proj`` appears both
    as ``[E, hidden, 2*inter]`` and as ``[E, 2*inter, hidden]``).  So the
    answer is read off ``hidden_size``/``moe_intermediate_size`` rather than
    assumed -- and REFUSED when the dims cannot decide it.

    That refusal is not hypothetical.  On GLM-5.3-Flash
    ``hidden_size == 4096`` and ``moe_intermediate_size == 2048``, so a packed
    ``gate_up_proj`` would be ``[E, 4096, 4096]`` and NO dim comparison can
    orient it.  A guess there transposes every expert in silence.
    """
    text = config.get("text_config", config)
    hidden = text.get("hidden_size")
    inter = text.get("moe_intermediate_size", text.get("intermediate_size"))
    if hidden is None or inter is None:
        raise SystemExit(f"cannot orient the packed expert stack {name} {list(shape)}: "
                         "config.json declares no hidden_size/moe_intermediate_size")
    _experts, a, b = shape
    gate_up = name.endswith("gate_up_proj.weight") or name.endswith("gate_up_proj")
    out_dim = 2 * inter if gate_up else hidden
    in_dim = hidden if gate_up else inter
    a_is_out, b_is_out = (a == out_dim and b == in_dim), (b == out_dim and a == in_dim)
    if a_is_out and b_is_out:
        raise SystemExit(
            f"cannot orient the packed expert stack {name} {list(shape)}: both axis orders fit "
            f"(out={out_dim}, in={in_dim}). Re-export this checkpoint unpacked, or teach the "
            "exporter this architecture's convention explicitly -- guessing transposes every "
            "expert silently.")
    if a_is_out:
        return "out_first"
    if b_is_out:
        return "in_first"
    raise SystemExit(
        f"cannot orient the packed expert stack {name} {list(shape)}: neither axis order fits "
        f"hidden_size={hidden} moe_intermediate_size={inter} (expected out={out_dim}, in={in_dim})")


#: The scheme owns canonical roles and their runtime row order, for both
#: the sidecar reader and this writer.
EXPERT_PROJECTIONS = tuple(p for g in MOE_GROUPS for p in MOE_GROUP_PROJECTIONS[g])
#: Which group a projection rides, inverted from the table above.
PROJECTION_GROUP = {p: g for g, ps in MOE_GROUP_PROJECTIONS.items() for p in ps}


def expert_stacks(routed_shapes):
    """``{<moe>.experts: {expert index: {projection: (tensor name, shape)}}}``.

    The stack is the executed module; each expert projection is plannable.
    vLLM builds one method per ``RoutedExperts`` module and the sidecar
    declares one scheme, so family/grid/body/plane remain stack facts.
    Individual selected rungs travel through ``unit_q256`` on that stack
    entry, not as top-level dense Linear declarations.
    """
    stacks: dict[str, dict[int, dict[str, tuple]]] = {}
    for name, shape in routed_shapes.items():
        match = ROUTED_EXPERT_2D.match(name)
        stack = match.group("moe") + ".experts"
        expert = stacks.setdefault(stack, {}).setdefault(int(match.group("expert")), {})
        source_projection = match.group("proj")
        projection = SHARD_PROJECTION.get(source_projection, source_projection)
        if projection in expert:
            other = expert[projection][0]
            raise SystemExit(
                f"the expert stack {stack} supplies canonical projection {projection!r} twice: "
                f"{other} and {name}. They are two source spellings for one runtime shard; "
                "refusing rather than letting checkpoint order choose which bytes are served.")
        expert[projection] = (name, tuple(shape))
    return stacks


def packed_expert_stacks(expert_shapes):
    """Group physical rank-3 expert tensors by the runtime stack they feed.

    A physical projection may be spelled with or without ``.weight``.  The
    suffix cannot decide identity, and two spellings of the same projection
    are refused instead of allowing safetensors order to choose the bytes.
    """
    stacks: dict[str, dict[str, tuple]] = {}
    for name, shape in expert_shapes.items():
        probe = name if name.endswith(".weight") else name + ".weight"
        match = PACKED_EXPERT_ND.match(probe)
        if match is None:  # ``quantizable`` owns this classification.
            raise SystemExit(
                f"{name} {list(shape)} was classified as a packed expert tensor but does "
                "not match PACKED_EXPERT_ND; refusing a source the planner cannot name")
        stack = match.group("moe") + ".experts"
        projection = match.group("proj")
        found = stacks.setdefault(stack, {})
        if projection in found:
            other = found[projection][0]
            raise SystemExit(
                f"the packed expert stack {stack} supplies {projection!r} twice: {other} "
                f"and {name}. They are two physical spellings for one source tensor; "
                "refusing rather than letting checkpoint order choose which bytes are served.")
        found[projection] = (name, tuple(shape))
    return stacks


def plan_expert_stack(stack: str, experts: dict, grid, q256: int, *,
                      source_layout: str = MOE_SOURCE_UNPACKED, config: dict, selection=None,
                      target_platform: str | None = None,
                      allow_unserveable: bool = False,
                      placement_may_vary: bool = False):
    """Everything about a planned expert stack that must be refused BEFORE the encode.

    A routed stack is 864 units on GLM-5.3-Flash and ~75 minutes of GPU per
    layer, so every disagreement between what the checkpoint holds and what the
    plugin's expert route reads is asked here rather than discovered at load.
    Returns the stack's plan record: the family, the two groups' geometry, and
    the per-unit work list in the row order the groups stack.

    The refusals, and why each is a refusal rather than a repair:

    * a family with no expert route -- ``scheme.MOE_BUILDERS`` is the one home
      for that rule, and its absences are measured (the NVFP4 oracle's
      ``swiglu_limit`` clamp, a 16-bit stack being the passthrough already);
    * an expert population that is not exactly the source config's declared
      ``0..E-1`` -- the parameter is ``[E, ...]`` and the loader indexes it by
      ``expert_id``, so a gap is a row of zeros served as an expert, and a
      truncated contiguous prefix (a missing TAIL expert) is the same defect
      that ``range(len(indices))`` could never see (#213).  The declared count
      comes from ``config.json``, the same geometry contract the packed path
      has always proved against;
    * a missing projection -- ``w13`` is the gate/up PAIR, and a stack missing
      one has no second half for the tile;
    * geometry that differs across experts, or that disagrees with the
      config's ``hidden_size``/``moe_intermediate_size`` -- one stack is one
      tile, and its dimensions are the model's;
    * rows or columns the route's mainloop cannot take.  A dense Linear that
      fails this is passed through, which is safe because it is one module; a
      routed stack cannot be half passed through, because vLLM builds ONE
      method for it.
    """
    if target_platform is not None:
        validate_platform_token(target_platform)
    family = family_for(grid)
    try:
        refuse_a_family_with_no_expert_route(family, stack)
    except ValueError as exc:
        raise SystemExit(
            f"the plan gives the expert stack {stack} grid {grid.name} ({family}): {exc}") from exc
    declared, config_hidden, config_inter = _stack_config_geometry(config, stack)
    indices = sorted(experts)
    if indices != list(range(declared)):
        missing = sorted(set(range(declared)) - set(indices))
        extra = sorted(set(indices) - set(range(declared)))
        problems = []
        if missing:
            problems.append(f"is missing expert(s) {missing[:8]}")
        if extra:
            problems.append(f"carries undeclared expert(s) {extra[:8]}")
        raise SystemExit(
            f"the expert stack {stack} {' and '.join(problems)} of the {declared} the source "
            "config declares (n_routed_experts/num_experts/num_local_experts). The wire "
            "parameter is [E, ...] and the loader writes row expert_id, so a gap or a "
            "truncated population is not a smaller stack -- it is a row of zeros decoded as "
            "an expert. Refusing rather than renumbering.")
    geometry: dict[str, tuple] = {}
    for index in indices:
        found = experts[index]
        absent = [p for p in EXPERT_PROJECTIONS if p not in found]
        if absent:
            raise SystemExit(
                f"the expert stack {stack} expert {index} carries {sorted(found)} and is missing "
                f"{absent}. A group is exactly the shards the runtime loads into it "
                f"({dict(MOE_GROUP_PROJECTIONS)}, scheme.MOE_GROUP_SHARDS): w13 is the gate/up "
                "PAIR, so a stack missing one half has no second half for the tile.")
        for projection, (_name, shape) in found.items():
            if geometry.setdefault(projection, shape) != shape:
                raise SystemExit(
                    f"the expert stack {stack} holds {projection} at {list(geometry[projection])} "
                    f"and at {list(shape)} on expert {index}. One stack is one tile, so one "
                    "shape; a stack whose experts disagree cannot be [E, rows, cols].")
    hidden = geometry["gate_proj"][1]
    inter = geometry["gate_proj"][0]
    if (hidden, inter) != (config_hidden, config_inter):
        raise SystemExit(
            f"the expert stack {stack} holds gate_proj [{inter}, {hidden}] but the source "
            f"config declares hidden_size={config_hidden} and intermediate size "
            f"{config_inter}. One stack is one tile and its geometry is the model's; "
            "refusing rather than serving rows the runtime never computes.")
    for projection, shape in geometry.items():
        want = (hidden, inter) if projection == "down_proj" else (inter, hidden)
        if shape != want:
            raise SystemExit(
                f"the expert stack {stack} holds {projection} at {list(shape)}; with gate_proj "
                f"[{inter}, {hidden}] the runtime's tile wants {list(want)}. w13 is [2N, K] and "
                "w2 is [K, N] over the same expert, so the two groups' geometry is one pair of "
                "numbers and this checkpoint's is not.")
    groups = {}
    for group in MOE_GROUPS:
        projections = MOE_GROUP_PROJECTIONS[group]
        rows_each = geometry[projections[0]][0]
        columns = geometry[projections[0]][1]
        if rows_each % (grid.arity * 32) or columns % 16:
            raise SystemExit(
                f"the expert stack {stack} group {group} is {rows_each}x{columns} per "
                f"projection, which the {grid.name} encoder cannot cut: rows must be a whole "
                f"number of tuples (grid.arity * 32 = {grid.arity * 32}) and columns a multiple "
                "of 16. A dense Linear that fails this is passed through; a routed stack cannot "
                "be half passed through, because vLLM builds ONE method per stack.")
        groups[group] = {"rows": rows_each * len(projections), "columns": columns,
                         "roles": [[p, rows_each] for p in projections],
                         "rows_each": rows_each}
    units = []
    for index in indices:
        for group in MOE_GROUPS:
            for projection in MOE_GROUP_PROJECTIONS[group]:
                name, shape = experts[index][projection]
                units.append({"tensor": name, "wire": name[: -len(".weight")] + ".wire",
                              "source_tensor": name, "source_layout": source_layout,
                              "source_slice": {"expert": index, "selector": "whole",
                                               "transpose": False},
                              "expert": index, "projection": projection, "group": group,
                              "rows": shape[0], "cols": shape[1]})
    record = {"stack": stack, "family": family, "grid": grid, "q256": int(q256),
              "experts": len(indices), "hidden_size": hidden, "intermediate_size": inter,
              "source_layout": source_layout, "groups": groups, "units": units}
    selection = {} if selection is None else selection
    record.update(_activation_fields(family, selection, stack, target_platform))
    record["native_library"] = None
    if is_rdna_pricing_backend(target_platform):
        from tessera.metadata import NVFP4_T2

        if record["activation_contract"] == NVFP4_T2:
            raise SystemExit(
                f"{stack}: RDNA W4A4 ({target_platform}) does not support two-term activation contract {NVFP4_T2!r}"
            )
    if family != NVFP4:
        from tessera.metadata import REGDIRECT_LIBRARY
        from tessera.regdirect_launch import REGDIRECT_T2_PLATFORM
        from tessera.routed_fused import library_for, regdirect_library_for

        try:
            if record["activation_contract"] == FP8_T2:
                # Option 2 (architecture-portable checkpoint wires): keep the portable
                # routed_native_library token across SM121 and RDNA while pricing per platform.
                if is_rdna_pricing_backend(target_platform):
                    record["native_library"] = REGDIRECT_LIBRARY
                else:
                    record["native_library"] = regdirect_library_for(target_platform or REGDIRECT_T2_PLATFORM, stack)
            else:
                record["native_library"] = library_for("value" if family == BF16 else "e4m3", token=target_platform)
        except (ValueError, GrammarError) as exc:
            raise SystemExit(f"{stack}: {exc}") from exc
    assign_expert_unit_rungs(record, selection.get("unit_q256", {}), selection=selection)
    check_native_class_geometry(
        record, allow_unserveable=allow_unserveable, target_platform=target_platform,
        placement_may_vary=placement_may_vary)
    return record


def _stack_config_geometry(config: dict, stack: str) -> tuple[int, int, int]:
    """The three dimensions a source expert stack must prove against config.json.

    One contract for both source layouts (#213): the packed path has always
    read it, and the unpacked path reads the same three numbers, because a
    per-expert 2-D source can silently be a truncated population -- a missing
    tail expert leaves a perfectly contiguous ``0..E-2`` -- and only the
    model's own config says what ``E`` is.
    """
    text = config.get("text_config", config)
    hidden = text.get("hidden_size")
    inter = text.get("moe_intermediate_size", text.get("intermediate_size"))
    experts = next((text.get(key) for key in
                    ("n_routed_experts", "num_experts", "num_local_experts")
                    if text.get(key) is not None), None)
    if not all(isinstance(value, int) and value > 0
               for value in (experts, hidden, inter)):
        raise SystemExit(
            f"cannot validate expert stack {stack}: config.json must declare positive "
            "integer expert count (n_routed_experts/num_experts/num_local_experts), "
            f"hidden_size, and moe_intermediate_size/intermediate_size; got experts={experts!r} "
            f"hidden_size={hidden!r} intermediate_size={inter!r}")
    return experts, hidden, inter


def routed_unit_rank_cut(layout: dict, tp_size: int, tp_rank: int) -> dict:
    """One routed unit's rank-local layout, cut as the runtime cuts it.

    ``serving.moe_route._packed_group_shard_plan`` cuts ``w13`` (gate/up) by
    output rows -- ``intermediate_size // tp`` each -- and ``w2`` (down) by
    input columns, so a down unit keeps its rows and this rank's slice of the
    columns AND of the per-column rates.  TP1 is the whole unit.
    """
    tp_size, tp_rank = int(tp_size), int(tp_rank)
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise SystemExit(f"tensor-parallel rank {tp_rank} of {tp_size} is not a rank")
    rows, cols = int(layout["rows"]), int(layout["cols"])
    rates = layout.get("rates")
    if layout["group"] == "w13":
        if rows % tp_size:
            raise SystemExit(
                f"{layout['projection']} rows {rows} do not divide across {tp_size} ranks")
        return {**layout, "rows": rows // tp_size}
    if cols % tp_size:
        raise SystemExit(
            f"{layout['projection']} columns {cols} do not divide across {tp_size} ranks")
    local = cols // tp_size
    cut = {**layout, "cols": local}
    if rates is not None:
        cut["rates"] = tuple(rates[tp_rank * local:(tp_rank + 1) * local])
    return cut


def require_plannable_unit_layout(layout, q256, target, *, manifest=None,
                                  fit_tp_size: int = 2, arity: int = 1,
                                  target_platform: str | None = None,
                                  allow_unserveable: bool = False,
                                  overrides: "list | None" = None):
    """Refuse a routed unit whose TP cuts or rate runs cannot be served from its rung.

    Checks TP1 and the requested ``fit_tp_size`` (sorted ``{1, fit_tp_size}``)
    against the wire grammar's shard granularity, the native lane's adjacent
    run-pair validator (``window_layout.require_window_rates`` and
    ``run_pair_values``), the canonical per-rank word/run counts for
    ``q256 * arity``, and on RDNA targets the actual wire's K=16 group-rate
    uniformity (``rdna_group_rates``). Runs before the shard is written, never
    as a late load surprise (#2939, #2906).
    """
    from tessera.grammar import bresenham_rate_schedule, root_from_q256
    from tessera.window_layout import (
        WINDOW_GEMM_RATE_MAX, require_window_rates, run_pair_values, window_column_runs)

    if type(fit_tp_size) is not int or fit_tp_size < 1:
        raise SystemExit(f"{target}: fit_tp_size must be a positive integer, got {fit_tp_size!r}")
    if type(arity) is not int or arity < 1:
        raise SystemExit(f"{target}: arity must be a positive integer, got {arity!r}")
    canonical = bresenham_rate_schedule(
        root_from_q256(int(q256) * arity), int(layout["cols"]), cap=WINDOW_GEMM_RATE_MAX)
    for size in sorted({1, fit_tp_size}):
        if manifest is not None and size > 1:
            from tessera.slicing import can_shard, shard_granularity
            axis = "row" if layout["group"] == "w13" else "column"
            if not can_shard(manifest, size, axis):
                granularity = shard_granularity(manifest)
                raise SystemExit(
                    f"{target}: TP{size} {axis} cut is refused by the wire grammar "
                    f"(granularity {granularity}); refusing before the shard write")
        for rank in range(size):
            try:
                actual = routed_unit_rank_cut(layout, size, rank)
                expected = routed_unit_rank_cut(dict(layout, rates=canonical), size, rank)
            except SystemExit as exc:
                raise SystemExit(f"{target}: TP{size} rank {rank}: {exc}") from exc
            try:
                require_window_rates(actual["rates"], rate_max=WINDOW_GEMM_RATE_MAX)
            except GrammarError as exc:
                raise SystemExit(f"{target}: TP{size} rank {rank}: {exc}") from exc
            runs, _ = window_column_runs(actual["rates"])
            _, pair_reason = run_pair_values(runs, int(actual["cols"]), rate_max=WINDOW_GEMM_RATE_MAX)
            if pair_reason is not None:
                raise SystemExit(
                    f"{target}: TP{size} rank {rank}: {pair_reason}; refusing before the shard write.")
            got = (sum(actual["rates"]), len(set(actual["rates"])))
            want = (sum(expected["rates"]), len(set(expected["rates"])))
            if got != want:
                raise SystemExit(
                    f"{target}: TP{size} rank {rank} has rate word/run counts {got}, "
                    f"but q256={q256} declares {want}; a non-aligned importance "
                    "placement is not plannable. Refusing before the shard write.")
            if is_rdna_pricing_backend(target_platform):
                try:
                    rdna_group_rates(actual["rates"])
                except ValueError as exc:
                    refusal = f"{target}: TP{size} rank {rank}: {exc}"
                    if not allow_unserveable:
                        raise SystemExit(refusal) from exc
                    if overrides is not None:
                        overrides.append({
                            "target": target, "structure": STRUCTURE_ROUTED_MOE, "refusal": refusal})


def _mx_layout(manifest):
    if manifest.scale_plane.kind is ScalePlaneKind.MX:
        return {"scale_group_k": manifest.geometry.group_weights}
    return {}


def _fragment_scale_delta(layout):
    """The register-direct price includes one FP32 scale per output row."""
    k = layout.get("scale_group_k")
    return 0 if k is None else mx_scale_bytes(layout["rows"], layout["cols"], k) - 4 * layout["rows"]


def _routed_unit_bytes(family, layout, activation_contract=None, *, backend: str = "cuda"):
    if activation_contract == FP8_T2:
        from tessera.fragment_geometry import regdirect_unit_bytes
        return regdirect_unit_bytes(layout, backend=backend) + _fragment_scale_delta(layout)
    from tessera.window_geometry import TILE_ROWS

    return routed_window_unit_resident_bytes(
        family, layout["rows"], layout["cols"], layout["rates"],
        window_bits=layout["window_bits"], tile_rows=TILE_ROWS, backend=backend, half=layout.get("half", 16),
        scale_group_k=layout.get("scale_group_k"))


def _pricing_backend(target_platform: str | None) -> str:
    try:
        return pricing_backend(target_platform)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def dense_library_for(family, roles, target_platform=None, *, axis=None, tp_size=1):
    """The ``(native_library, lane)`` a dense module is priced and bound at.

    A library binds only when the CUDA price includes a fused table. A module cut
    ``tp_size`` ways on ``axis`` binds one only when each rank tile meets the fused
    shape too; else it is priced, and each rank serves, ``LANE_TRITON``.
    """
    if is_rdna_pricing_backend(target_platform) or not dense_fused_roles_eligible(family, roles):
        return None, None
    from tessera.serving.dispatch_spec import fused_dense_shape_reason
    if axis is not None and any(fused_dense_shape_reason(*dense_rank_shape(r["rows"], r["cols"], axis, tp_size))
                                for r in roles):
        return None, "triton"
    from tessera.routed_fused import library_for
    return library_for("value" if family == BF16 else "e4m3", token=target_platform), None


def priced_platforms(target_platform: str | None, contract=None) -> frozenset[str]:
    """The contract platforms an export priced for ``target_platform`` serves on.

    An RDNA target is its own platform; anything else is priced for CUDA, so it
    serves on the CUDA platforms. Gates that read operators or cells read only these.
    """
    backend = _pricing_backend(target_platform)
    platforms = (load_serving_contract() if contract is None else contract)["lane_eligibility"]["platforms"]
    return frozenset(key for key, platform in platforms.items()
                     if (key == backend if is_rdna_pricing_backend(backend) else platform["backend"] == "cuda"))


def _check_target_platform_backing(target_platform: str | None, family: str, target: str, *,
                                   allow_unserveable: bool, overrides: list | None = None) -> None:
    """Refuse exporting a family that --target-platform marks unbacked in runtime_contract.json."""
    if not is_rdna_pricing_backend(target_platform):
        return
    from tessera.serving.backend import platform_backs

    payload = {"TESSERA_BF16": "TESSERA_BF16_K1", "TESSERA_FP8": "TESSERA_E4M3_K1",
               "TESSERA_NVFP4": "TESSERA_E2M1_K2"}.get(family)
    if payload is None or platform_backs(payload, target_platform):
        return
    refusal = (f"{target}: platform {target_platform!r} does not back {payload} in "
               "runtime_contract.json; refusing export (use --allow-unserveable for a screening export)")
    if not allow_unserveable:
        raise SystemExit(refusal)
    if overrides is not None:
        overrides.append({"target": target, "structure": "platform_backing", "refusal": refusal})


def routed_stack_resident_bytes(family: str, experts: int, layouts, *,
                                expert_classes, native_library, activation_contract=None, backend: str = "cuda",
                                tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0,
                                expert_ids=None, expert_map=None) -> tuple[int, int]:
    """Native retained unit and stack bytes at the explicitly selected library.

    Layouts use checkpoint storage slots. Supply expert_ids for class-sorted
    checkpoints and expert_map for noncontiguous placement.

    CUDA FP8/BF16: class views alias the global words, scales, init and
    composed tables. Raw compact planes and run offsets have no retained
    owner after cutover. The one inverse is the only stack-wide tensor. CUDA E2M1 is priced by :func:`_e2m1_stack_resident_bytes`.
    RDNA (``gfx1151``/``gfx1201``): priced directly from ``rdna_routed_stack_resident_bytes``
    over rank-local cuts, with the same table plan as the resident owner,
    without vendor-locking portable ``native_library`` metadata.  On every backend the
    library and the activation contract are the planner's (``metadata.routed_native_library``,
    ``metadata.module_activation_contract``); ``None`` is the legacy omission.
    """
    require_resident_pricing_backend(backend, allow_rdna=True)
    fields = {key: value for key, value in (("native_library", native_library),
                                            ("activation_contract", activation_contract)) if value is not None}
    module_activation_contract(family, fields, "routed stack")
    routed_native_library(family, fields, "routed stack")
    from tessera.expert_classes import normalize_expert_classes

    if family == FP8 and layouts:
        layouts = tuple(layouts)
        if any("scale_group_k" in c for c in expert_classes or ()) or any("scale_group_k" in p for p in layouts):
            classes = normalize_expert_classes(expert_classes, experts)
            widths = [c.get("scale_group_k", {}) for c in classes for _ in range(c["start"], c["end"])]
            for part in layouts:
                group = part["group"]
                i = MOE_GROUP_PROJECTIONS[group].index(part["projection"])
                k = part.get("scale_group_k")
                if type(k) is not int or group not in widths[part["expert"]] or widths[part["expert"]][group][i] != k:
                    raise ValueError("layout scale_group_k differs from expert_classes")
            if is_rdna_pricing_backend(backend):
                gate = next(p for p in layouts if p["group"] == "w13")
                require_mx_classes(classes, gate["cols"], gate["rows"], "routed stack", backend)
    if family == NVFP4 and not is_rdna_pricing_backend(backend):
        return _e2m1_stack_resident_bytes(
            experts, layouts, expert_classes=expert_classes, activation_contract=activation_contract,
            tp_size=tp_size, tp_rank=tp_rank, ep_size=ep_size, ep_rank=ep_rank,
            expert_ids=expert_ids, expert_map=expert_map)
    if ep_size != 1 or ep_rank != 0:
        from tessera.expert_parallel import ep_stack

        cuts, count, classes, inverse = ep_stack(layouts, experts, expert_classes, ep_size, ep_rank,
                                                expert_ids, expert_map)
        units, stack = routed_stack_resident_bytes(
            family, count, cuts, expert_classes=classes, native_library=native_library,
            activation_contract=activation_contract, backend=backend, tp_size=tp_size, tp_rank=tp_rank)
        # RDNA NVFP4 has no EP1 inverse. Every other owner here prices one.
        if units and family == NVFP4:
            stack = 4 * count if inverse is not None else 0
        elif units and inverse is None:
            stack -= 4 * count
        return units, stack
    if is_rdna_pricing_backend(backend):
        from tessera.table_plan import rdna_routed_table_plan, rdna_table_bank_plan

        cuts = [routed_unit_rank_cut(layout, tp_size, tp_rank) for layout in layouts]
        return rdna_routed_stack_resident_bytes(
            family, experts, cuts, backend=backend, activation_contract=activation_contract,
            table_plan=rdna_table_bank_plan if family == NVFP4 else rdna_routed_table_plan,
        )
    if activation_contract == FP8_T2:
        from tessera.fragment_geometry import regdirect_stack_resident_bytes

        units, stack = regdirect_stack_resident_bytes(
            experts, layouts, tp_size=tp_size, tp_rank=tp_rank, backend=backend)
        return units + sum(map(_fragment_scale_delta, layouts)), stack
    classes = normalize_expert_classes(expert_classes, experts)
    if not layouts:
        return 0, 0
    if native_library is None:
        raise ValueError("native WINDOW residency requires its selected library")
    from tessera.resident_pricing import lut_stack_resident_bytes
    from tessera.routed_fused import library_mma8
    from tessera.table_plan import routed_table_bank_plan
    from tessera.window_geometry import TILE_ROWS

    cuts = (routed_unit_rank_cut(layout, tp_size, tp_rank) for layout in layouts)
    return lut_stack_resident_bytes(family, experts, cuts, tile_rows=TILE_ROWS,
                                    table_element_bytes=1 if library_mma8(native_library) else 2,
                                    table_plan=routed_table_bank_plan, backend=backend, expert_classes=classes)


def reprice_routed_tables(manifest: dict, read_wire, *, shared_tables=None) -> dict:
    """A copy of ``manifest`` with each routed stack priced by its held tables.

    A manifest written before tessera#2560 charges one decode table per expert
    and projection, and the runtime now holds equal tables once.  This reads
    each role's written wire (``read_wire(name) -> bytes``), keys it by
    ``served_table_sha256`` and prices the stack as the exporter does now:
    each routed module's ``resident_bytes_resident_mode``, the totals and each
    rank's ``routed_moe_resident_mode_bytes``, and moves each repriced
    module's ``shared_candidate_resident_pricing`` private price by the same
    amount.  Each role must read its own wire (``routed_role_wire``), the
    per-rank rows must price ranks ``0 .. tp_size - 1`` exactly once, and each
    private price must be its module's price less its shared groups
    (``shared_candidate.reprice_private``).  The accountant is the one the manifest's declared
    ``target_platform`` selects, CUDA or RDNA.  It does not write the file: a
    bound manifest's identity is its bytes, so the caller decides.
    """
    from tessera.expert_classes import normalize_expert_classes, validate_gate_up_schedule
    from tessera.resident_pricing import routed_table_keys
    from tessera.serving.scheme import parse_compact_tessera_expert_blob

    backend = _pricing_backend(manifest.get("target_platform"))
    out = copy.deepcopy(manifest)
    prices, moved = [], {}
    for name, record in out["modules"].items():
        if record.get("structure") != STRUCTURE_ROUTED_MOE:
            continue
        if not record["roles"]:
            raise ValueError(f"{name}: a routed module with no roles has no wires to price")
        wire_strides = record.get("wire_stride")
        if (not isinstance(wire_strides, dict) or set(wire_strides) != set(MOE_GROUPS)
                or any(type(wire_strides[g]) is not int or wire_strides[g] <= 0 for g in MOE_GROUPS)):
            raise ValueError(f"{name}: missing or invalid wire_stride {wire_strides!r}")
        grid = grid_for(record["grid"])
        if family_for(grid) != record["family"]:
            raise ValueError(f"{name}: manifest grid {record['grid']!r} belongs to family "
                             f"{family_for(grid)!r}, not {record['family']!r}")
        classes = normalize_expert_classes(record["expert_classes"], record["experts"])
        if record["family"] == FP8 and "scale_group_k" in classes[0]:
            for token in (manifest.get("target_platform"), *record.get("activation_operators", ())):
                require_mx_classes(classes, record["hidden_size"], record["intermediate_size"], name, token)
        if record["family"] in (FP8, BF16):
            w13_cols = (int(record["hidden_size"]) if "hidden_size" in record
                        else next((int(r["cols"]) for r in record["roles"] if r["group"] == "w13"), None))
            if w13_cols is None:
                raise ValueError(f"{name}: missing w13 hidden_size for gate/up schedule validation")
            for cls in classes:
                if served_recipe(grid, int(cls["q256"]["w13"][0]), STRUCTURE_ROUTED_MOE).body.name == "WINDOW":
                    validate_gate_up_schedule(
                        *cls["q256"]["w13"], w13_cols,
                        target=f"{name} class {cls['start']}:{cls['end']}")
        class_of = {e: cls for cls in classes for e in range(cls["start"], cls["end"])}
        layouts = []
        for role in record["roles"]:
            projection, group = role["role"], role["group"]
            expected_group = next((g for g, ps in MOE_GROUP_PROJECTIONS.items() if projection in ps), None)
            if expected_group is None or group != expected_group:
                raise ValueError(f"{name} {role['wire']}: role {projection!r} belongs to group "
                                 f"{expected_group!r}, not {group!r}")
            if role.get("family", record["family"]) != record["family"] or role.get("grid", record["grid"]) != record["grid"]:
                raise ValueError(f"{name} {role['wire']}: role family/grid disagrees with manifest module "
                                 f"({record['family']}, {record['grid']})")
            if "hidden_size" in record and "intermediate_size" in record:
                want_shape = ((int(record["intermediate_size"]), int(record["hidden_size"])) if group == "w13"
                              else (int(record["hidden_size"]), int(record["intermediate_size"])))
                if (int(role["rows"]), int(role["cols"])) != want_shape:
                    raise ValueError(f"{name} {role['wire']}: role shape {(int(role['rows']), int(role['cols']))} "
                                     f"disagrees with manifest {group} geometry {want_shape}")
            storage_expert = role["storage_expert"]
            if type(storage_expert) is not int or not 0 <= storage_expert < record["experts"]:
                raise ValueError(f"{name} {role['wire']}: storage_expert {storage_expert!r} is outside "
                                 f"0..{record['experts'] - 1}")
            own = routed_role_wire(name, role)
            if role["wire"] != own:
                raise ValueError(f"{name} {role['wire']}: a {projection} role of storage expert {storage_expert} "
                                 f"must read its own wire {own!r}")
            descriptor = class_of[storage_expert]
            index = MOE_GROUP_PROJECTIONS[group].index(projection)
            expected_q256 = int(descriptor["q256"][group][index])
            if int(role["q256"]) != expected_q256:
                raise ValueError(f"{name} {role['wire']}: role q256={role['q256']} disagrees with "
                                 f"expert_classes q256={expected_q256}")
            k = descriptor.get("scale_group_k", {}).get(group, [None] * len(MOE_GROUP_PROJECTIONS[group]))[index]
            if role.get("scale_group_k") != k or type(role.get("scale_group_k")) is not type(k):
                raise ValueError(f"{name}: role scale_group_k differs from expert_classes")
            recipe = served_recipe(grid, int(role["q256"]), STRUCTURE_ROUTED_MOE, scale_group_k=k)
            if record.get("plane", recipe.scale_plane.name) != recipe.scale_plane.name:
                raise ValueError(f"{name}: plane differs from expert_classes")
            declared_role = {
                "family": record["family"], "grid": record["grid"],
                "body": recipe.body.name, "plane": recipe.scale_plane.name,
                "columns": int(role["cols"]), "roles": [(projection, int(role["rows"]))],
                "role_q256": [int(role["q256"])], "wire_stride": wire_strides[group],
                "logical_expert": int(role["expert"]), "stack": name,
            }
            if k is not None:
                declared_role["scale_group_k"] = k
            # The serving reader's full check: stride, framing, role name, rows, columns, grid, body, plane, rung, span.
            ((_, wire),) = parse_compact_tessera_expert_blob(
                read_wire(role["wire"]), declared_role, f"{name} {role['wire']}", device="cpu", shared_tables=shared_tables)
            meta = wire.metadata
            if meta.has_diagonals or meta.rotation or meta.release_positions:
                raise ValueError(f"{name} {role['wire']}: routed WINDOW wires cannot carry post-decode transforms")
            layouts.append({"expert": storage_expert, "group": group, "projection": projection,
                            "rows": int(meta.rows), "cols": int(meta.columns),
                            "rates": tuple(int(r) for r in meta.rates),
                            "half": meta.manifest.geometry.half_weights, **_mx_layout(meta.manifest),
                            "window_bits": int(meta.manifest.window_bits), "table_sha256": served_table_sha256(meta)})
        routed_table_keys(layouts, record["experts"])   # every projection and expert, exactly once
        platform = manifest.get("target_platform")
        activation_contract = module_activation_contract(record["family"], record, name, platform=platform)
        native_library = routed_native_library(record["family"], record, name, platform=platform)
        price = functools.partial(
            routed_stack_resident_bytes, record["family"], record["experts"], layouts,
            expert_classes=record["expert_classes"], native_library=native_library,
            activation_contract=activation_contract, backend=backend)
        old = record["resident_bytes_resident_mode"]
        try:
            record["resident_bytes_resident_mode"] = sum(price())
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        moved[name] = old, record["resident_bytes_resident_mode"]
        prices.append(price)
    totals = out["totals"]
    out["totals"] = {**totals, **summarize_modules(out["modules"], totals["passthrough_bytes"],
                                                     totals["checkpoint_bytes"],
                                                     totals.get("shared_alphabet_bytes", 0))}
    fit = totals["per_rank"]
    tp_size, ranks = fit["tp_size"], [row.get("rank") for row in fit["ranks"]]
    if (type(tp_size) is not int or tp_size < 1 or any(type(rank) is not int for rank in ranks)
            or sorted(ranks) != list(range(tp_size))):
        raise ValueError(f"totals.per_rank must price each rank 0..tp_size - 1 exactly once; got tp_size "
                         f"{tp_size!r} and ranks {ranks}")
    for row in fit["ranks"]:
        row["items"]["routed_moe_resident_mode_bytes"] = sum(
            sum(price(tp_size=fit["tp_size"], tp_rank=row["rank"])) for price in prices)
        row["total_bytes"] = sum(row["items"].values())
    pricing = out.get("shared_candidate_resident_pricing")
    if pricing is not None:
        from tessera.shared_candidate import reprice_private, validate_pricing

        validate_pricing(pricing)
        missing = sorted(name for name in moved if name not in pricing["private_resident_bytes"])
        if missing:
            raise ValueError(f"shared_candidate_resident_pricing is missing repriced routed module(s) {missing}")
        for name, (old, new) in moved.items():
            reprice_private(pricing, name, old, new)
        validate_pricing(pricing)
    return out


def _e2m1_stack_resident_bytes(experts: int, layouts, *, expert_classes, tp_size: int = 1,
                               tp_rank: int = 0, activation_contract=None, ep_size: int = 1, ep_rank: int = 0,
                               expert_ids=None, expert_map=None) -> tuple[int, int]:
    """Price rank-local E2M1 unit tensors and stack-level launch tensors.

    Each projection owns its packed words, scale plane and code table.
    Both modes retain run pairs, descriptors and per-part run offsets.
    T1 also retains three FP32 ratios per expert and two static input scales per stack.
    Each storage class reads one schedule per projection; a stack of more
    than one class also retains the int32 storage inverse of its expert IDs.
    """
    from tessera.expert_classes import normalize_expert_classes
    from tessera.resident_pricing import held_table_bytes
    from tessera.table_plan import routed_table_plan

    if ep_size != 1 or ep_rank != 0:
        from tessera.expert_parallel import ep_stack

        layouts, experts, classes, inverse = ep_stack(layouts, experts, expert_classes, ep_size, ep_rank,
                                                     expert_ids, expert_map)
        has_inverse = inverse is not None
    else:
        classes = normalize_expert_classes(expert_classes, experts)
        has_inverse = len(classes) > 1
    class_of = [i for i, c in enumerate(classes) for _ in range(c["start"], c["end"])]
    layouts = list(layouts)
    units_total, parts, fused_total = 0, set(), 0
    schedules = {}
    for layout in layouts:
        cut = routed_unit_rank_cut(layout, tp_size, tp_rank)
        half = cut.get("half", 16)
        if reason := scale_group_reason(cut["cols"], half):
            raise SystemExit(f"{cut['projection']} TP{tp_size} scale_group_k: {reason}")
        # The paired body stores one code for two weight rows.
        units_total += _routed_unit_bytes(NVFP4, cut)
        part = "down" if cut["group"] == "w2" else str(cut["projection"]).removesuffix("_proj")
        parts.add(part)
        counts = tuple((rate, cut["rates"].count(rate)) for rate in sorted(set(cut["rates"])))
        c = class_of[cut["expert"]]
        ks = classes[c].get("scale_group_k")
        if ks and ks[cut["group"]][MOE_GROUP_PROJECTIONS[cut["group"]].index(cut["projection"])] != half:
            raise SystemExit(f"class {c} {part} half={half} disagrees with declared scale_group_k {ks}")
        signature = (cut["rows"], cut["cols"], int(cut["window_bits"]), half, counts)
        if schedules.setdefault((part, c), signature) != signature:
            raise SystemExit(f"class {c} {part}: unequal expert schedules within a class or unequal scale_group_k")
        fused_total += routed_fused_unit_bytes(int(cut["window_bits"]), cut["cols"], family=NVFP4,
                                              activation_contract=activation_contract)
    for c in range(len(classes)):
        gate, up = schedules.get(("gate", c)), schedules.get(("up", c))
        if gate is not None and up is not None:
            if gate[-2] != up[-2]:
                raise SystemExit(f"class {c}: gate and up must share scale_group_k")
            if sum(r * n for r, n in gate[-1]) != sum(r * n for r, n in up[-1]):
                raise SystemExit(f"class {c}: the fused E2M1 stack has unequal gate/up strides")
    if not layouts:
        return units_total, 0
    stack_total = len(parts) * routed_window_part_resident_bytes(experts)
    codes = held_table_bytes(layouts, experts, element_bytes=1, table_plan=routed_table_plan, expert_classes=classes)
    inverse = 4 * experts if has_inverse else 0
    return units_total, (stack_total + codes + fused_total + inverse
                         + 2 * static_input_scale_bytes(NVFP4, activation_contract))


def require_vocab_parallel_axis(name, axis):
    """A vocabulary owner (LM head, embedding) is cut on its vocab rows: a stated ``tp_axis`` is ``column``."""
    if axis is not None:
        try:
            declared_tp_axis({"tp_axis": axis}, name, vocab=True)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc


def require_dense_rank_fit(module, parts, plan, operator, axis, tp_size, *, target_platform=None,
                           required_lanes=(), widths=None):
    """Refuse a dense module that one of ``tp_size`` ranks cannot serve on its ``tp_axis`` (#2406).

    Each role's rank tile is held to the native launch geometry of its operator
    (``dense_rank_shape_reason``, as for the LM head) and to each required lane
    on that tile, and a K-sharded (``row``) module to the loader's
    full-logical-K activation rule. The encoded wire's cut is
    ``require_wire_rank_cut``.
    """
    from tessera.serving.dispatch_spec import dense_rank_shape_reason
    from tessera.serving.scheme import require_full_activation_k

    where = f"{module} (tp_axis {axis!r}, --fit-tp-size {tp_size})"
    try:
        require_full_activation_k(where, operator, axis == "row")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for part in parts:
        grid, q256, _rows, cols = plan[part.tensor]
        try:
            rows, cols = dense_rank_shape(part.rows, cols, axis, tp_size)
        except ValueError as exc:
            raise SystemExit(f"{where} role {part.role}: {exc}") from exc
        tile = f"{where} role {part.role}: rank tile [{rows}, {cols}]"
        reason = dense_rank_shape_reason(family_for(grid), rows, cols, activation_contract=operator,
                                         platform=target_platform)
        if reason is not None:
            raise SystemExit(f"{tile}: {reason}")
        k = (widths or {}).get(part.tensor)
        if grid.name == "E4M3" and k is not None and cols % k:
            raise SystemExit(f"{tile}: scale_group_k={k} must divide {cols} columns")
        recipe = served_recipe(grid, q256, scale_group_k=k)
        for lane in required_lanes:
            try:
                require_lane_compatibility(
                    lane, grid, q256, family=family_for(grid), structure=STRUCTURE_DENSE, body=recipe.body,
                    plane=recipe.scale_plane, window_bits=recipe.window_bits, target=tile,
                    target_platform=target_platform, activation_contract=operator, dense_shape=(rows, cols))
            except ValueError as exc:
                raise SystemExit(f"--require-lane {lane}: {exc}") from exc


def require_wire_rank_cut(target, manifest, axis, tp_size):
    """Refuse a dense wire the loader cannot cut ``tp_size`` ways on ``tp_axis`` (``slicing.can_shard``).

    ``TP_AXES`` and the loader's ``AXES`` list the output axis first, so a
    ``column`` Linear cuts the wire's rows and a ``row`` Linear its columns.
    """
    from tessera.serving.dispatch_spec import AXES
    from tessera.slicing import can_shard, shard_granularity

    cut = AXES[TP_AXES.index(axis)]
    if not can_shard(manifest, tp_size, cut):
        raise SystemExit(f"{target} (tp_axis {axis!r}, --fit-tp-size {tp_size}): the wire grammar refuses a "
                         f"TP{tp_size} {cut} cut (granularity {shard_granularity(manifest)}); "
                         "refusing before the shard write")


def check_native_class_geometry(record, *, fit_tp_size=1, allow_unserveable=False, overrides=None,
                                target_platform: str | None = None,
                                placement_may_vary: bool = False):
    """Refuse encoder-valid shapes the sole native class route cannot serve.

    The routed CUDA or RDNA owner decides geometry and schedule admission,
    including the declared tensor-parallel fit. Research-selected construction
    uses that same owner; only --allow-unserveable is an explicitly stamped screen.
    A routed ``down`` is K-sharded at any TP above one, so the loader's
    full-logical-K refusal is asked here, by the loader's own rule.
    """
    fields = _activation_fields(record["family"], record, record["stack"], target_platform)
    for platform, operator in _activation_bindings(fields, target_platform).items():
        _check_class_geometry(record, fit_tp_size, allow_unserveable, overrides, platform, operator, placement_may_vary)


def _check_class_geometry(record, fit_tp_size, allow_unserveable, overrides, target_platform, operator, placement_may_vary):
    from tessera.serving.scheme import require_full_activation_k

    if type(fit_tp_size) is not int or fit_tp_size < 1:
        raise SystemExit(f"--fit-tp-size {fit_tp_size!r} is not a tensor-parallel size")
    try:
        require_full_activation_k(record["stack"], operator, fit_tp_size > 1)
        if record["family"] == FP8 and "scale_group_k" in record["expert_classes"][0]:
            for tp in sorted({1, fit_tp_size}):
                require_mx_classes(record["expert_classes"], record["hidden_size"],
                                   record["intermediate_size"] // tp, f"{record['stack']} TP{tp}", target_platform)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if record["family"] == NVFP4:
        from tessera.expert_classes import class_scale_group_reason
        from tessera.serving.dispatch_spec import e2m1_rank_shape_reason

        for tp_size in sorted({1, fit_tp_size}):
            reason = class_scale_group_reason(record["expert_classes"], record["hidden_size"],
                                              record["intermediate_size"] // tp_size)
            if reason:
                raise SystemExit(f"{record['stack']}: TP{tp_size} {reason}")
            why = (f"intermediate size {record['intermediate_size']} does not divide across {tp_size} ranks"
                   if int(record["intermediate_size"]) % tp_size else
                   e2m1_rank_shape_reason(record["hidden_size"], record["intermediate_size"], tp_size))
            if why is None:
                continue
            refusal = f"{record['stack']}: unservable_native_class_geometry: TP{tp_size} {why}"
            if not allow_unserveable:
                raise SystemExit(refusal)
            if overrides is not None:
                overrides.append({"target": record["stack"], "structure": STRUCTURE_ROUTED_MOE,
                                  "refusal": refusal})
        if not is_rdna_pricing_backend(target_platform):
            return
    if is_rdna_pricing_backend(target_platform):
        from tessera.grammar import bresenham_rate_schedule, root_from_q256
        from tessera.manifest import body_rate_cap

        grid = grid_for(record["grid"]) if isinstance(record["grid"], str) else record["grid"]
        if record["family"] == NVFP4 and len(record["expert_classes"]) > 1:
            refusal = (f"{record['stack']}: unservable_native_class_geometry: RDNA W4A4 serves one "
                       f"expert class per stack, this one has {len(record['expert_classes'])}")
            if not allow_unserveable:
                raise SystemExit(refusal)
            if overrides is not None:
                overrides.append({"target": record["stack"], "structure": STRUCTURE_ROUTED_MOE, "refusal": refusal})
        for descriptor in record["expert_classes"]:
            gate_q, up_q = descriptor["q256"]["w13"]
            if gate_q != up_q:
                refusal = (f"{record['stack']}: unservable_native_class_geometry: "
                           f"class {descriptor['start']}:{descriptor['end']} w13: "
                           f"RDNA gate_proj and up_proj must share one rate schedule ({gate_q} vs {up_q})")
                if not allow_unserveable:
                    raise SystemExit(refusal)
                if overrides is not None:
                    overrides.append({"target": record["stack"], "structure": STRUCTURE_ROUTED_MOE,
                                      "refusal": refusal})
                continue
            for group, projections in MOE_GROUP_PROJECTIONS.items():
                geometry = record["groups"][group]
                for projection, rung in zip(projections, descriptor["q256"][group]):
                    for tp_size in sorted({1, fit_tp_size}):
                        for rank in range(tp_size):
                            why = None
                            try:
                                k = descriptor["scale_group_k"][group][0] if "scale_group_k" in descriptor else None
                                recipe = served_recipe(grid, rung, STRUCTURE_ROUTED_MOE, scale_group_k=k)
                                code_rung = int(rung) * int(grid.arity)
                                cap = body_rate_cap(recipe.body, grid)
                                rates = bresenham_rate_schedule(
                                    root_from_q256(code_rung), geometry["columns"], cap=cap)
                                layout = {"group": group, "projection": projection, "rows": geometry["rows_each"],
                                          "cols": geometry["columns"], "rates": rates}
                                cut = routed_unit_rank_cut(layout, tp_size, rank)
                                if record["family"] == NVFP4 and cut["rows"] % 2:
                                    why = f"RDNA W4A4 requires even rows, got {cut['rows']}"
                                elif placement_may_vary:
                                    # Importance-placed (STORED) wires may satisfy K=16 group
                                    # uniformity even when Bresenham alternates; check the
                                    # placement-independent K=16 divisibility here and check
                                    # rdna_group_rates on the actual wire rates post-encode.
                                    if cut["cols"] % 16:
                                        why = f"RDNA requires columns divisible by 16 (K=16 Wave32 groups), got {cut['cols']}"
                                    elif (cut["cols"] * (code_rung % 256)) % (256 * 16):
                                        why = (f"RDNA K=16 group uniformity requires a multiple of 16 "
                                               f"high-rate columns in each rank cut; q256={rung} on "
                                               f"{cut['cols']} columns cannot align")
                                else:
                                    rdna_group_rates(cut["rates"])
                            except (SystemExit, ValueError, GrammarError) as exc:
                                why = str(exc)
                            if why is None:
                                continue
                            refusal = (f"{record['stack']}: unservable_native_class_geometry: "
                                       f"class {descriptor['start']}:{descriptor['end']} "
                                       f"TP{tp_size} rank {rank} {projection}: {why}")
                            if not allow_unserveable:
                                raise SystemExit(refusal)
                            if overrides is not None:
                                overrides.append({"target": record["stack"], "structure": STRUCTURE_ROUTED_MOE,
                                                  "refusal": refusal})
        return
    if operator == FP8_T2:
        from tessera.fragment_geometry import require_routed_stack

        require_routed_stack(record["hidden_size"], record["intermediate_size"], record["expert_classes"])
        return
    from tessera.grammar import bresenham_rate_schedule, root_from_q256
    from tessera.routed_fused import WINDOW_BITS, fused_routed_unit_shape_refusal

    for descriptor in record["expert_classes"]:
        for group, projections in MOE_GROUP_PROJECTIONS.items():
            geometry = record["groups"][group]
            for projection, rung in zip(projections, descriptor["q256"][group]):
                rates = bresenham_rate_schedule(root_from_q256(rung), geometry["columns"], cap=None)
                layout = {"group": group, "projection": projection, "rows": geometry["rows_each"],
                          "cols": geometry["columns"], "rates": rates}
                for tp_size in sorted({1, fit_tp_size}):
                    for rank in range(tp_size):
                        try:
                            cut = routed_unit_rank_cut(layout, tp_size, rank)
                        except SystemExit as exc:
                            why = str(exc)
                        else:
                            why = fused_routed_unit_shape_refusal(
                                "value" if record["family"] == BF16 else "e4m3",
                                projection.removesuffix("_proj"), rows=cut["rows"], cols=cut["cols"],
                                rates=cut["rates"], window_bits=WINDOW_BITS)
                        if why is None:
                            continue
                        refusal = (f"{record['stack']}: unservable_native_class_geometry: "
                                   f"class {descriptor['start']}:{descriptor['end']} "
                                   f"TP{tp_size} rank {rank} {projection}: {why}")
                        if not allow_unserveable:
                            raise SystemExit(refusal)
                        if overrides is not None:
                            overrides.append({"target": record["stack"], "structure": STRUCTURE_ROUTED_MOE,
                                              "refusal": refusal})


def plan_packed_expert_stack(stack: str, sources: dict, grid, q256: int, *,
                             source_layout: str, config: dict, selection=None, target_platform: str | None = None,
                             allow_unserveable: bool = False,
                             placement_may_vary: bool = False):
    """Normalise one explicitly-described packed source to canonical units.

    The convention is deliberately not inferred from shape.  Orientation and
    gate/up split are independent facts, and the square ``hidden == 2 * inter``
    case demonstrates that shape cannot establish even the first one.
    """
    packed_layouts = (MOE_SOURCE_OUT_FIRST_CHUNKED,
                      MOE_SOURCE_IN_FIRST_INTERLEAVED)
    if source_layout not in packed_layouts:
        raise SystemExit(
            f"the packed expert stack {stack} requires source_layout to be one of "
            f"{packed_layouts}, got {source_layout!r}; the tensor does not state its "
            "orientation or whether gate/up is chunked or interleaved")
    if set(sources) != {"gate_up_proj", "down_proj"}:
        raise SystemExit(
            f"the packed expert stack {stack} carries physical projections "
            f"{sorted(sources)}, expected exactly ['down_proj', 'gate_up_proj']. The "
            "supported conventions describe one fused gate/up tensor and one down tensor; "
            "a different roster needs its own explicit source layout.")

    experts, hidden, inter = _stack_config_geometry(config, stack)
    expected = {
        MOE_SOURCE_OUT_FIRST_CHUNKED: {
            "gate_up_proj": (experts, 2 * inter, hidden),
            "down_proj": (experts, hidden, inter),
        },
        MOE_SOURCE_IN_FIRST_INTERLEAVED: {
            "gate_up_proj": (experts, hidden, 2 * inter),
            "down_proj": (experts, inter, hidden),
        },
    }[source_layout]
    for projection, want in expected.items():
        name, shape = sources[projection]
        if tuple(shape) != want:
            raise SystemExit(
                f"the packed expert stack {stack} declares source_layout={source_layout!r}, "
                f"under which {projection} must be {list(want)} from config.json; "
                f"{name} is {list(shape)}. Refusing rather than transposing or slicing a "
                "source whose convention disagrees with its plan.")

    synthetic: dict[int, dict[str, tuple]] = {}
    for expert in range(experts):
        synthetic[expert] = {
            "gate_proj": (f"{stack}.{expert}.gate_proj.weight", (inter, hidden)),
            "up_proj": (f"{stack}.{expert}.up_proj.weight", (inter, hidden)),
            "down_proj": (f"{stack}.{expert}.down_proj.weight", (hidden, inter)),
        }
    record = plan_expert_stack(
        stack, synthetic, grid, q256, source_layout=source_layout, config=config, selection=selection,
        target_platform=target_platform, allow_unserveable=allow_unserveable,
        placement_may_vary=placement_may_vary)
    for unit in record["units"]:
        projection = unit["projection"]
        physical_projection = ("gate_up_proj" if projection in
                               ("gate_proj", "up_proj") else "down_proj")
        unit["source_tensor"] = sources[physical_projection][0]
        if source_layout == MOE_SOURCE_OUT_FIRST_CHUNKED:
            selector = {"gate_proj": "first_half", "up_proj": "second_half",
                        "down_proj": "whole"}[projection]
            transpose = False
        else:
            selector = {"gate_proj": "even", "up_proj": "odd",
                        "down_proj": "whole"}[projection]
            transpose = True
        unit["source_slice"] = {
            "expert": unit["expert"], "selector": selector,
            "transpose": transpose,
        }
    record["source_tensors"] = sorted(name for name, _shape in sources.values())
    return record


def packed_expert_weight(source: torch.Tensor, unit: dict) -> torch.Tensor:
    """Slice one canonical ``[rows, columns]`` matrix from a source tensor."""
    if unit.get("source_layout") == MOE_SOURCE_UNPACKED:
        weight = source
    else:
        spec = unit["source_slice"]
        weight = source[int(spec["expert"])]
        selector = spec["selector"]
        if selector == "first_half":
            weight = weight[:unit["rows"]]
        elif selector == "second_half":
            weight = weight[unit["rows"]:]
        elif selector == "even":
            weight = weight[:, 0::2]
        elif selector == "odd":
            weight = weight[:, 1::2]
        elif selector != "whole":
            raise SystemExit(
                f"{unit['tensor']}: unknown packed source selector {selector!r}")
        if spec["transpose"]:
            weight = weight.transpose(0, 1)
    want = (unit["rows"], unit["cols"])
    if tuple(weight.shape) != want:
        raise SystemExit(
            f"{unit['tensor']}: source slice produced {list(weight.shape)}, expected "
            f"canonical expert matrix {list(want)}")
    return weight.contiguous()


def project_expert_plan(source_shapes: dict, source_config: dict,
                        stack_plan: dict, *, target_platform: str | None = None,
                        placement_may_vary: bool = False) -> dict:
    """JSON producer view of source slices and the groups the exporter writes.

    Header shapes and explicit stack choices go through the same planners as
    export. The result is a plan, not a serving qualification or an allocation
    for any unplanned stack.
    """
    from tessera.control import grid_for_name

    if target_platform is not None:
        validate_platform_token(target_platform)
    routed = {name: tuple(shape) for name, shape in source_shapes.items()
              if ROUTED_EXPERT_2D.fullmatch(name)}
    packed = {name: tuple(shape) for name, shape in source_shapes.items()
              if PACKED_EXPERT_ND.fullmatch(
                  name if name.endswith(".weight") else name + ".weight")}
    unpacked_stacks, packed_stacks = expert_stacks(routed), packed_expert_stacks(packed)
    overlap = set(unpacked_stacks) & set(packed_stacks)
    if overlap:
        raise SystemExit(f"source stack appears in both packed and unpacked layouts: {sorted(overlap)}")
    unknown = set(stack_plan) - (set(unpacked_stacks) | set(packed_stacks))
    if unknown:
        raise SystemExit(f"producer plan has unknown expert stacks: {sorted(unknown)}")
    result = {}
    for stack, choice in sorted(stack_plan.items()):
        # The choice SHAPE is the published schema's one implementation
        # (#691 item 3): this planner used to repeat its own check, so a
        # producer annotation the schema accepts was refused here after the
        # argument-time gate had accepted it.  ValueError becomes the
        # SystemExit this producer-facing entry point raises.
        try:
            validate_serving_plan({stack: choice})
        except ValueError as exc:
            raise SystemExit(f"{stack}: {exc}") from exc
        grid = grid_for_name(choice["grid"])
        if stack in packed_stacks:
            planned = plan_packed_expert_stack(
                stack, packed_stacks[stack], grid, choice["q256"],
                source_layout=choice.get("source_layout"), config=source_config, selection=choice,
                target_platform=target_platform, placement_may_vary=placement_may_vary)
        else:
            layout = choice.get("source_layout", MOE_SOURCE_UNPACKED)
            if layout != MOE_SOURCE_UNPACKED:
                raise SystemExit(f"{stack}: unpacked source requires source_layout={MOE_SOURCE_UNPACKED}")
            planned = plan_expert_stack(
                stack, unpacked_stacks[stack], grid, choice["q256"], config=source_config,
                selection=choice, target_platform=target_platform, placement_may_vary=placement_may_vary)
        result[stack] = dict(planned, grid=grid.name)
    return json.loads(json.dumps({"schema": "tessera.expert_projection.v1", "stacks": result}))


def _accept_cached_unit(blob, record, expected_identity, producer, observed_wire):
    from tessera.cached_unit import verify_cached_unit

    if producer is not None:
        producer.verify(blob, record, expected_identity)
    return verify_cached_unit(blob, record, expected_identity, observed_wire=observed_wire)


def pack_cached_expert_unit(blob: bytes, record: dict, expected_identity: dict, *, producer=None, observed_wire=None):
    """Verify the exact campaign unit and frame it without another encode."""
    accepted = _accept_cached_unit(blob, record, expected_identity, producer, observed_wire)
    projection = expected_identity["projection"]
    return accepted, pack_fused([(projection["projection"], projection["rows"], accepted.blob)])


def cached_input_identity(producer, weight, unit_name, unit, grid, q256, *,
                          activation=None, row_slice=None, parent_rows=None, source_plane_sha256=None,
                          source_identity: dict | None = None, scale_refit: int | None = None,
                          scale_grid: str | None = None, scale_group_k: int | None = None,
                          verify_digests: bool = True, window_source: str | None = None,
                          window_source_kurtosis_threshold: float | None = None):
    """Derive original inputs under the exact producer that wrote the receipt.

    The structure is the one this exporter serves the unit AS: a projected
    ``unit`` is one projection of a routed expert stack, and ``unit is None``
    uses the dense recipe, including an untied embedding with no calibration.
    It picks the served wire the expected identity stamps
    (``served_recipe``, tessera#662).  A historical producer whose identity
    functions predate the ``structure`` argument is asked without it, which is
    exact wherever the served wire is the research one; at a rung where it is
    not (a routed E2M1x2 stack below the cap) no such producer ever wrote the
    served wire, so its receipt is refused by name rather than compared
    against a block it could not have stamped.

    ``verify_digests=False`` asks for the internal identity (tessera#3157)
    from a producer that takes it; one that does not stamps sha256, and a
    cache bound by size then refuses it by its source identity.

    A ``window_source`` that binds the unit (``cached_unit.window_source_identity``)
    is asked of a historical producer like a scale setting: one that cannot
    take it, or did not bind it, is refused by name.
    """
    import inspect
    from tessera import cached_unit

    structure = STRUCTURE_DENSE if unit is None else STRUCTURE_ROUTED_MOE
    if producer is None:
        original_grid = grid
        dense_identity = cached_unit.encoding_input_identity
        projected_identity = cached_unit.unit_input_identity
    else:
        original_grid = producer.grid_for_name(grid.name)
        dense_identity = producer.dense_identity
        projected_identity = producer.input_identity
    derive = dense_identity if unit is None else projected_identity
    kwargs = {"activation": activation}
    params = inspect.signature(derive).parameters
    plane = served_recipe(grid, q256, structure, scale_group_k=scale_group_k).scale_plane if (
        grid.name == "E4M3" and scale_group_k is not None) else None
    if producer is None:
        kwargs.update(source_identity=source_identity, scale_refit=scale_refit, scale_plane=plane,
                      scale_grid=scale_grid, scale_group_k=scale_group_k, window_source=window_source,
                      window_source_kurtosis_threshold=window_source_kurtosis_threshold)
    else:
        scales = cached_unit.scale_identity(grid, weight.shape, scale_refit, scale_grid, scale_group_k, scale_plane=plane)
        scales.update(cached_unit.window_source_identity(
            window_source, served_recipe(grid, q256, structure, scale_group_k=scale_group_k),
            window_source_kurtosis_threshold=window_source_kurtosis_threshold))
        variadic = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        for key, value in scales.items():
            if key not in params and not variadic:
                raise ValueError(f"{unit_name}: historical producer does not support {key}")
            kwargs[key] = value
        if source_identity is not None:
            source_identity = cached_unit.checked_source_identity(weight, source_identity)
            if "source_identity" in params or variadic:
                kwargs["source_identity"] = source_identity
    if not verify_digests and (producer is None or "verify_digests" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())):
        kwargs["verify_digests"] = False
    if "structure" in params:
        kwargs["structure"] = structure
    elif served_recipe(grid, q256, structure, scale_group_k=scale_group_k) != served_recipe(grid, q256):
        raise ValueError(
            f"{unit_name}: the historical producer that wrote this receipt stamps no "
            f"structure, and a {structure} unit on {grid.name} at q256={q256} is served "
            "on a wire other than the research one; it cannot have written that wire")
    if unit is None:
        if "row_slice" in params:
            kwargs["row_slice"] = row_slice
            kwargs["parent_rows"] = parent_rows
        elif row_slice is not None and (activation is None or activation.hout_diags is not None):
            raise ValueError(
                f"{unit_name}: the historical producer that wrote this receipt does not support "
                "weighted dense row slices")
    identity = derive(weight, unit_name if unit is None else unit, original_grid, q256, **kwargs)
    if producer is not None:
        if source_identity is not None and identity["source"] != source_identity:
            raise ValueError(f"{unit_name}: source_identity differs from the producer's digest")
        for key, value in scales.items():
            if identity["recipe"].get(key) != value:
                raise ValueError(f"{unit_name}: historical producer did not bind {key}")
    if source_plane_sha256 is not None:
        identity["source"]["plane_sha256"] = source_plane_sha256
    return identity


def _warm_encoder_fixture_id(build) -> None:
    """Fill the encoder identity memo; the caller's own call reports a failure."""
    try:
        build()
    except Exception:
        pass


def default_intake_threads() -> int:
    """One worker per CPU this process may run on: the intake is read + hash bound."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


DEFAULT_INTAKE_WINDOW_BYTES = 8 << 30


def expert_unit_q256(record, unit):
    """The selected rung of this logical source unit, not its executed stack."""
    return int(record.get("unit_q256", {}).get(
        unit["tensor"].removesuffix(".weight"), record["q256"]))


def assign_expert_unit_rungs(record, assignments, *, selection=None):
    """Resolve projected names before reading weights; uniform spelling stays exact."""
    names = {u["tensor"].removesuffix(".weight") for u in record["units"]}
    selection = selection or {}
    unknown = sorted((set(assignments) | set(selection.get("unit_scale_group_k", {}))) - names)
    if unknown:
        raise SystemExit(f"{record['stack']}: unknown projected unit(s) {unknown[:5]}")
    baseline = selection.get("scale_group_k")
    if record["family"] == FP8 and "unit_scale_group_k" in selection and baseline is None:
        raise SystemExit(f"{record['stack']}: unit_scale_group_k requires scale_group_k")
    base = module_scheme_key(record["grid"], record["q256"], STRUCTURE_ROUTED_MOE, scale_group_k=baseline)
    for name, rung in assignments.items():
        if type(rung) is not int or rung <= 0:
            raise SystemExit(f"{name}: unit_q256 must be a positive integer, got {rung!r}")
        if module_scheme_key(record["grid"], rung, STRUCTURE_ROUTED_MOE,
                             scale_group_k=planned_scale_group_k(selection, name)) != base:
            raise SystemExit(f"{name}: selected rung changes the stack grid/body/plane")
    effective = {name: assignments.get(name, record["q256"]) for name in names}

    def matrix(value):
        by_unit = {(u["expert"], u["projection"]): value(u) for u in record["units"]}
        return {g: [[by_unit[e, role] for role in roles] for e in range(record["experts"])]
                for g, roles in MOE_GROUP_PROJECTIONS.items()}

    matrices = matrix(lambda u: effective[u["tensor"].removesuffix(".weight")])
    if record["family"] == NVFP4:
        from tessera.serving.scheme import e2m1_expert_rate_reason
        if reason := e2m1_expert_rate_reason(matrices["w13"]):
            raise SystemExit(f"{record['stack']}: {reason}")
    if len(set(effective.values())) == 1:
        record["q256"] = next(iter(effective.values()))
        record.pop("unit_q256", None)
    else:
        record["unit_q256"] = {name: rung for name, rung in sorted(effective.items())
                               if rung != record["q256"]}
    from tessera.expert_classes import build_expert_metadata, inverse_expert_ids, validate_gate_up_schedule

    scales = None
    for unit in record["units"]:
        if (k := planned_scale_group_k(selection, unit["tensor"])) is not None:
            unit["scale_group_k"] = k
    if any("scale_group_k" in u for u in record["units"]):
        if not all("scale_group_k" in u for u in record["units"]):
            raise SystemExit(f"{record['stack']}: scale_group_k must cover every unit")
        scales = matrix(lambda u: u["scale_group_k"])
    try:
        if record["family"] != NVFP4:
            for expert, row in enumerate(matrices["w13"]):
                validate_gate_up_schedule(*row, record["groups"]["w13"]["columns"],
                                          target=f"{record['stack']} expert {expert}")
        record.update(build_expert_metadata(matrices, scale_group_k=scales, target=record["stack"]))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    inverse = inverse_expert_ids(record["expert_ids"])
    for unit in record["units"]:
        unit["storage_expert"] = inverse[unit["expert"]]
        unit["wire"] = routed_role_wire(record["stack"], unit, unit["projection"])
    return record


def expert_group_q256(record, group):
    """Reuse the role list; only across-expert differences need a rate matrix."""
    roles = MOE_GROUP_PROJECTIONS[group]
    by_slot = {(u["expert"], u["projection"]): expert_unit_q256(record, u)
               for u in record["units"] if u["group"] == group}
    matrix = [[by_slot[e, role] for role in roles] for e in record["expert_ids"]]
    from tessera.serving.scheme import expert_group_q256 as spell_group_q256
    return spell_group_q256(matrix)


def expert_work_units(stack, record):
    """Bind the source slices to their selected unit rung in original plan order."""
    if "unit_q256" not in record:
        return [dict(unit, stack=stack) for unit in record["units"]]
    return [dict(unit, stack=stack, q256=expert_unit_q256(record, unit))
            for unit in record["units"]]


def fresh_expert_units(names, plan, expert_units):
    """One shard's fresh expert units, in the shard loop's commit order.

    The joined encoder consumes names in shard order and units in plan order.
    A name in ``plan`` is a dense body Linear and never an expert unit; the
    exclusion is stated because it is the seam the two callers share.
    """
    return [(name, unit) for name in names
            if name not in plan and name in expert_units
            for unit in expert_units[name]]


def split_by_shared_schedule(prepared, shared=None):
    """Split prepared members into groups whose shared settings agree.

    ``prepared`` is ``[(unit, weight, mapping)]`` in loop order, each mapping
    exactly what ``ActivationSource.for_unit`` returned.  The batched entry's
    grammar (``encode_linears_planes``) owns which mapping keys must be
    shared and refuses a mixed mapping by key; this owner partitions on the
    mapping's own content -- ``--ldlq-block-budget`` derives each unit's LDLQ
    block from its own Hessian, so one join key can legitimately hold
    differing schedules -- so the exporter splits where the run actually
    differs instead of refusing an otherwise valid multi-unit export.  Groups
    keep first-seen order, members their loop order.
    """
    from tessera.export import SHARED_PER_UNIT_SETTINGS

    shared = SHARED_PER_UNIT_SETTINGS if shared is None else shared
    groups: dict = {}
    for index, (_unit, _weight, mapping) in enumerate(prepared):
        schedule = tuple(sorted((key, mapping[key]) for key in shared if key in mapping))
        groups.setdefault(schedule, []).append(index)
    return list(groups.values())


def _frame_expert(unit, exported, shared_tables, observed_wire=None):
    """Price the table and layout from the same verified wire.

    ``observed_wire`` is a cached wire's observation: the strip reuses the
    container check it already holds instead of parsing the blob again.
    """
    metadata = parse_unit_metadata(exported.blob)
    member = stored_unit(exported.blob, metadata.manifest.body, shared_tables, observed_wire=observed_wire)
    blob = pack_fused([(unit["projection"], exported.rows, member)])
    payload = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
    manifest = metadata.manifest
    return (exported, blob, payload, float(manifest.scale_plane.global_scale),
            manifest, served_table_sha256(metadata))


def fresh_joined_encode(members, *, stack_plan, activation, device, no_verify,
                        batch_observed, shared_tables=None, window_source=WINDOW_SOURCE_GAUSSIAN,
                        window_source_kurtosis_threshold: float | None = None) -> list:
    """One join key's fresh routed-expert encodes, the exporter's own finish.

    ``members`` is ``[(unit, source tensor)]`` of ONE join key; the return is
    one ``(exported, blob, payload, own_global, manifest, table_sha256)`` per member, in
    member order.  The same per-unit calls the fresh branch makes --
    ``for_unit``, the encode with ``verify``, the manifest off the bytes, the
    container -- with the encode itself one ``encode_linears_planes`` call
    per SHARED SCHEDULE (``split_by_shared_schedule``: differing per-unit
    block schedules are split, not refused; ``--ldlq-block-budget`` derives
    each unit's block from its own Hessian).  Every unit's blob is that
    unit's one-unit blob (``tests/test_batched_encode_identity.py``), so this
    is a machine schedule; each call's width is appended to
    ``batch_observed``, and the manifest records the histogram.  A probe may
    drive this owner directly on real selected units -- original names,
    shapes and Hessians -- and compare every unit against the per-unit path,
    without publishing a checkpoint.

    ``stack_plan`` is the exporter's plan record for the members' stack;
    ``activation`` is the run's ``ActivationSource`` or ``None``.
    """
    stack_spec = stack_plan[members[0][0]["stack"]]
    unit_grid = stack_spec["grid"]
    unit_q256 = expert_unit_q256(stack_spec, members[0][0])
    if any(expert_unit_q256(stack_plan[u["stack"]], u) != unit_q256 for u, _ in members):
        raise ValueError("a joined encode must share the selected per-unit rung")
    k = members[0][0].get("scale_group_k")
    if any(u.get("scale_group_k") != k for u, _ in members):
        raise ValueError("a joined encode must share scale_group_k")
    unit_recipe = served_recipe(unit_grid, unit_q256, STRUCTURE_ROUTED_MOE, scale_group_k=k)
    prepared = []
    for unit, source in members:
        weight = packed_expert_weight(source, unit).to(device, torch.float32).contiguous()
        mapping = ({} if activation is None else activation.for_unit(
            unit["tensor"], weight.shape[1], device,
            scale_plane=unit_recipe.scale_plane))
        prepared.append((unit, weight, mapping))
    by_unit = {}
    for indices in split_by_shared_schedule(prepared):
        subset = [prepared[i] for i in indices]
        batch_observed.append(len(subset))
        encoded = encode_linears_planes(
            [weight for _unit, weight, _mapping in subset],
            grid=unit_grid, q256=unit_q256, scale_group_k=k,
            names=[unit["tensor"] for unit, _weight, _mapping in subset],
            per_unit=[mapping for _unit, _weight, mapping in subset],
            body=unit_recipe.body, span=unit_recipe.span, scale_plane=unit_recipe.scale_plane,
            window_bits=unit_recipe.window_bits, window_seed=unit_recipe.window_seed,
            window_sigma=unit_recipe.window_sigma, channel_sigma=unit_recipe.channel_sigma,
            verify=not no_verify, window_source=window_source,
            window_source_kurtosis_threshold=window_source_kurtosis_threshold)
        for (unit, _, _), (exported, _, _) in zip(subset, encoded):
            by_unit[unit["tensor"]] = _frame_expert(unit, exported, shared_tables)
    # Commit in the members' own order, whatever the schedule splits did.
    return [by_unit[unit["tensor"]] for unit, _weight, _mapping in prepared]


def plan_joined_encodes(keys: "list", batch: int) -> "list[list[int]]":
    """Group one shard's fresh expert encodes into joined calls of ``batch`` units.

    ``keys[i]`` is the ``i``-th unit's join key in the shard loop's order: the
    units one ``encode_linears_planes`` call may carry together, which is one
    stack (so one grid, rung and recipe) at one ``[rows, cols]``.  Returns the
    batches as lists of positions.  Each key's units are taken in loop order,
    ``batch`` at a time, so a batch's first position is the earliest of its
    members, and the loop reaches that position before any other member: the
    batch is encoded when its first unit comes up and every later member
    finds its bytes waiting.  A batch never reaches back past a unit the loop
    has already written.
    """
    if batch < 1:
        raise ValueError(f"an encode batch is at least one unit, got {batch}")
    groups: dict = {}
    for position, key in enumerate(keys):
        groups.setdefault(key, []).append(position)
    batches = [members[i:i + batch] for members in groups.values()
               for i in range(0, len(members), batch)]
    return sorted(batches, key=lambda members: members[0])


class JoinedExpertEncode:
    """One shard's fresh routed-expert encodes, ``batch`` same-shape units per call.

    The routed census encodes one expert projection at a time under LDLQ, so
    every window-Viterbi call is one ``ldl_block`` (32) of columns.
    ``encode_linears_planes`` joins ``B`` units' calls along the column axis,
    and every unit's blob is byte-identical to the blob
    ``encode_linear_planes`` writes for it alone, so joining is a machine
    schedule and moves no byte.

    Group projections by stack, shape, rung and scale group width.
    ``take`` returns one result from ``fresh_joined_encode``, including its
    table digest. It encodes the whole batch when its first
    member comes up.  Members later in the shard are read from ``handle``
    once and held in ``staged`` until the loop reaches their tensor, which it
    then takes from here instead of reading it again.
    """

    def __init__(self, handle, shard_units, batch, encode, *, read=None):
        self.read = read or handle.get_tensor
        self.encode = encode
        self.staged: dict = {}
        self.done: dict = {}
        keys = [(unit["stack"], int(unit["rows"]), int(unit["cols"]), unit.get("q256"), unit.get("scale_group_k"))
                for _name, unit in shard_units]
        self.batch_of: dict = {}
        for positions in plan_joined_encodes(keys, batch):
            members = [shard_units[i] for i in positions]
            for _name, unit in members:
                self.batch_of[unit["tensor"]] = members

    def source(self, name):
        """The loop's tensor for ``name``: the staged read if a batch took it, else a fresh one."""
        tensor = self.staged.pop(name, None)
        return self.read(name) if tensor is None else tensor

    def take(self, name, unit, tensor):
        key = unit["tensor"]
        if key not in self.done:
            members = []
            for member_name, member in self.batch_of[key]:
                if member_name == name:
                    held = tensor
                else:
                    held = self.staged.get(member_name)
                    if held is None:
                        held = self.staged[member_name] = self.read(member_name)
                members.append((member, held))
            for (member, _held), result in zip(members, self.encode(members)):
                self.done[member["tensor"]] = result
        return self.done.pop(key)


class CachedExpertIntake:
    """Read cached units ahead and return them in export order.

    An expert task borrows a source shard and verifies its projected weight
    on the worker. A task with no shard reads a dense or embedding blob while
    the caller reads the weight. Both use the same unit and byte limits.
    A unit larger than the byte window runs alone.
    """

    def __init__(self, open_shard, tasks: list, work, *, threads: int,
                 window_units: int, window_bytes: int, estimate):
        import collections
        import threading
        from concurrent.futures import ThreadPoolExecutor

        if threads < 1 or window_units < 1 or window_bytes < 1:
            raise SystemExit("cached intake needs at least one thread, one unit and one byte of window")
        self.open_shard = open_shard
        self.tasks = tasks
        self.work = work
        self.estimate = estimate
        self.threads = threads
        self.window_units = window_units
        self.window_bytes = window_bytes
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="cached-intake")
        self._handles: dict[str, object] = {}
        self._unopened: set[str] = set()
        self._handle_lock = threading.Lock()
        self._pending = collections.deque()
        self._in_flight_bytes = 0
        self._next_submit = 0
        self._primed_source = False
        self._next_take = 0
        self._remaining_per_shard = collections.Counter(shard for shard, _name, _unit in tasks)
        self.blob_only_units = self._remaining_per_shard[None]
        self.peak_in_flight_units = 0
        self.peak_in_flight_bytes = 0

    def handle(self, shard: str | None):
        if shard is None:  # This task reads only a cached blob.
            return None
        with self._handle_lock:
            handle = self._handles.get(shard)
            if handle is None:
                handle = self._handles[shard] = self.open_shard(shard)
            return handle

    def prime(self):
        """Start reads before the caller opens the first source shard."""
        self._fill()

    def _fill(self):
        while self._next_submit < len(self.tasks) and len(self._pending) < self.window_units:
            index = self._next_submit
            shard, name, unit = self.tasks[index]
            size = self.estimate(unit)
            if self._pending and self._in_flight_bytes + size > self.window_bytes:
                break
            future = None
            if shard is not None and not self._primed_source:
                # Establish the first expert's Hessian witness before other experts run.
                self._primed_source = True
                future = Future()
                try:
                    future.set_result(self.work(self.handle(shard), shard, name, unit))
                except BaseException as error:
                    future.set_exception(error)
            elif shard not in self._unopened and (shard is not None or size <= self.window_bytes):
                try:
                    future = self._pool.submit(self.work, self.handle(shard), shard, name, unit)
                except Exception:
                    # Not openable yet (a full disk the shard before frees, or a
                    # refusal): its units open it again at their own takes.
                    self._unopened.add(shard)
            self._pending.append((index, future, size))
            self._in_flight_bytes += size
            self._next_submit = index + 1
        self.peak_in_flight_units = max(self.peak_in_flight_units, len(self._pending))
        self.peak_in_flight_bytes = max(self.peak_in_flight_bytes, self._in_flight_bytes)

    def take(self, shard: str | None, name: str, unit: dict | str):
        """The result for exactly the next task, which must be this unit."""
        index = self._next_take
        if index >= len(self.tasks) or self.tasks[index] != (shard, name, unit):
            raise SystemExit(f"cached intake order broke at {name}: "
                             "the shard loop asked for a unit out of task order")
        self._fill()
        taken, future, size = self._pending.popleft()
        assert taken == index
        try:
            if future is None:
                self._unopened.discard(shard)
                result = self.work(self.handle(shard), shard, name, unit)
            else:
                result = future.result()
        except BaseException:
            # The refusal is this unit's and it ends the export; nothing
            # queued behind it is wanted.
            self.close()
            raise
        finally:
            self._in_flight_bytes -= size
            self._next_take = index + 1
            self._remaining_per_shard[shard] -= 1
            if self._remaining_per_shard[shard] == 0:
                self._close_handle(shard)
        self._fill()
        return result

    @property
    def taken(self) -> int:
        return self._next_take

    def _close_handle(self, shard):
        with self._handle_lock:
            handle = self._handles.pop(shard, None)
        if handle is not None:
            handle.__exit__(None, None, None)

    def record(self) -> dict:
        return {"threads": self.threads, "window_units": self.window_units,
                "window_bytes": self.window_bytes, "units": len(self.tasks) - self.blob_only_units,
                **({"blob_only_units": self.blob_only_units} if self.blob_only_units else {}),
                "peak_in_flight_units": self.peak_in_flight_units,
                "peak_in_flight_bytes": self.peak_in_flight_bytes}

    def close(self):
        # Queued units are dropped; a unit already on a worker finishes, so no
        # handle is closed under a worker's borrow of it.
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
        for shard in list(self._handles):
            self._close_handle(shard)


def load_producer_authority(path):
    """Load a producer's authority file for cached-unit and Hessian-reference intake.

    ``tessera.producer_authority.load`` does the work, so this exporter and
    every other driver that takes ``--producer-authority`` read the file with
    one set of refusals (tessera#599).
    """
    from tessera.producer_authority import load
    return load(path)


def dense_role_weight(weight, part):
    start = part.row_offset
    weight = weight[start:start + part.source_rows]
    if part.padding_rows:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, part.padding_rows))
    return weight


def load_hout_diags(path: Path) -> "dict[str, torch.Tensor]":
    """Load a safetensors map of per-unit 1-D ``hout_diag`` row weights onto CPU."""
    path = Path(path)
    if not path.is_file():
        raise GrammarError(f"--hout-diags: {path} does not exist or is not a file")
    try:
        tensors = load_file(str(path), device="cpu")
    except Exception as exc:
        raise GrammarError(f"--hout-diags {path}: failed to read safetensors: {exc}") from exc
    if not tensors:
        raise GrammarError(f"--hout-diags {path}: file carries no tensors")
    return tensors


def _dense_hout_slice(part, total_rows: int, activation) -> "tuple[int, int] | None":
    if activation is None or activation.hout_diags is None:
        return None
    if part.padding_rows:
        raise GrammarError(
            f"{dense_role_name(part, total_rows)}: padded dense row slice "
            f"(padding_rows={part.padding_rows}) cannot take hout_diag")
    if part.row_offset == 0 and part.source_rows == total_rows:
        return None
    return (part.row_offset, part.source_rows)


def _stock_size(parsed, unit, exported, family):
    """Count the stock layout after the wire reader has checked scale words and extents."""
    require_untransformed(unit, "materialize_stock")
    manifest = parsed.manifest
    rows, cols = exported.rows, exported.columns
    if (rows, cols) != (manifest.geometry.rows, manifest.geometry.columns) or family_for(parsed.grid) != family:
        raise GrammarError(f"{exported.name}: stock shape or family differs from the wire")
    if manifest.scale_plane.kind is ScalePlaneKind.MX:
        # The stock compressed-tensors route cannot represent this plane.
        return None
    if manifest.scale_plane.kind != served_recipe(parsed.grid, exported.q256).scale_plane:
        raise GrammarError(f"{exported.name}: stock scale plane differs from the served recipe")
    count = rows * cols
    if family == BF16:
        return 2 * count
    if family == FP8:
        return count + 4 * rows
    half = manifest.geometry.half_weights
    if cols % 2 or cols % half:
        raise GrammarError(f"{cols} columns do not pack to nibble pairs and per-{half} scales")
    _po2(float(manifest.scale_plane.global_scale), "the unit's global scale")
    return count // 2 + count // half + 4


def encode_dense_role(weight, tensor, name, grid, q256, *, activation, device, verify,
                      row_slice=None, parent_rows=None, scale_group_k=None, window_source=WINDOW_SOURCE_GAUSSIAN,
                      window_source_kurtosis_threshold: float | None = None):
    # A row slice must name its explicit ``(row_offset, source_rows)`` span when
    # ``hout_diags`` is active so the parent's vector is sliced and validated
    # against ``parent_rows`` rather than silently misapplied (tessera#2909).
    if activation is not None and activation.hout_diags is not None:
        if name != tensor and row_slice is None:
            raise GrammarError(
                f"{name}: a dense row slice of {tensor} requires row_slice=(row_offset, source_rows) "
                "to slice the parent's hout_diag")
        if row_slice is not None:
            if parent_rows is None:
                raise GrammarError(
                    f"{name}: weighted dense row slice {row_slice!r} of {tensor} requires parent_rows")
            if weight.shape[0] != row_slice[1]:
                raise GrammarError(
                    f"{name}: dense row slice weight has {weight.shape[0]} rows, differing from "
                    f"row_slice {row_slice!r} (padded slices cannot take hout_diag)")
            off, length = row_slice
            expected = f"{tensor}[{off}:{off + length}]"
            full_slice = (off == 0 and length == parent_rows)
            if name != expected and not (full_slice and name == tensor):
                raise GrammarError(
                    f"{name}: dense row slice name disagrees with tensor {tensor!r} and "
                    f"row_slice {row_slice!r} (expected {expected!r})")
    recipe = served_recipe(grid, q256, scale_group_k=scale_group_k)
    weight = weight.to(device, torch.float32).contiguous()
    # Row slices share the source tensor's input Hessian and slice its parent hout_diag.
    extra = ({} if activation is None else
             activation.for_unit(tensor, weight.shape[1], device, scale_plane=recipe.scale_plane,
                                 row_slice=row_slice, parent_rows=parent_rows))
    return encode_linear_planes(
        weight, grid=grid, q256=q256, name=name, scale_group_k=scale_group_k,
        body=recipe.body, span=recipe.span,
        scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
        window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
        channel_sigma=recipe.channel_sigma, verify=verify, window_source=window_source,
        window_source_kurtosis_threshold=window_source_kurtosis_threshold, **extra)


def _encode_mx_vocab(weight, plan, k, *, fit_tp, verify, shared_tables):
    """One tied wire backs both the vocabulary gather and the output projection."""
    from tessera.window_geometry import TILE_ROWS

    rows, cols = weight.shape
    role = "embed_tokens"
    fields = dict(family=FP8, grid=plan.grid.name, q256=plan.q256, activation_contract=plan.operator)
    common = dict(fields, structure=plan.structure, tp_axis="column", rows=rows, plane="MX")
    if plan.activation_operators:
        common["activation_operators"] = plan.activation_operators
    dense_scale_groups(dict(common, scale_group_k=k), cols, 1, platform=plan.platform)
    exported, unit, _ = encode_dense_role(weight, plan.weight_name, plan.weight_name, plan.grid, plan.q256,
                                          activation=None, device=weight.device, verify=verify, scale_group_k=k)
    meta = parse_unit_metadata(exported.blob)
    member = stored_unit(exported.blob, meta.body, shared_tables)
    blob = pack_fused([(role, rows, member)])
    scheme = dict(common, columns=cols, body=meta.body.name, roles=[[role, rows]], wire_bytes=len(blob),
                  scale_group_k=k)
    if plan.native_library is not None:
        scheme["native_library"] = plan.native_library
    validate_tessera_scheme(scheme, plan.owner, platform=plan.platform)
    layout = dict(cols=cols, rates=unit.rates, window_bits=unit.window_bits, **_mx_layout(meta.manifest),
                  tile_rows=TILE_ROWS if plan.backend == "cuda" else RDNA_TILE_ROWS)

    def price(count):
        return dense_resident_bytes_resident_mode(
            FP8, count, cols, native_roles=[dict(layout, rows=count)], backend=plan.backend, tied_vocab=True,
            activation_contract=plan.operator, native_library=plan.native_library if plan.backend == "cuda" else None)

    entry = dict(fields, role=role, tensor=plan.weight_name, rows=rows, cols=cols, **_mx_layout(meta.manifest),
                 blob_bytes=len(member), wire_bytes=exported.exact_bytes, wire_bpp=float(exported.bpp))
    # plan_embedding has checked that the tied ranks are equal and unpadded.
    record = dict(common, cols=cols, roles=[entry], container_bytes=len(blob), checkpoint_tensor_bytes=len(blob),
                  wire_bytes=exported.exact_bytes, resident_bytes_resident_mode=price(rows),
                  resident_bytes_by_rank=[price(rows // fit_tp)] * fit_tp)
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8), scheme, record, None


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replaceable_sidecar(folder, index, shards):
    """A single-shard export owns its index and the sidecar that its manifest binds."""
    manifest = folder / WIRE_MANIFEST_NAME
    sidecar = folder / SIDECAR_NAME
    if not all(path.is_file() and not path.is_symlink() for path in (index, manifest, sidecar)):
        return False
    record = read_serving_manifest(manifest).get("shared_alphabets", {})
    return (record.get("file") == SIDECAR_NAME and record.get("sha256") == sha256_file(sidecar)
            and set(read_serving_manifest(index)["weight_map"].values()) == shards)


def claim_export_outputs(resources, output, twin=None, *, fresh):
    paths = (output,) if twin is None else sorted((output, twin))
    with ExitStack() as directories, ExitStack() as locks:
        for path in paths:
            try:
                path.mkdir(parents=True, exist_ok=not fresh)
            except FileExistsError as exc:
                raise SystemExit(f"cached export requires a fresh output directory: {path}") from exc
            marker = path / ".tessera-export.lock"
            try:
                marker.touch(exist_ok=False)
            except FileExistsError as exc:
                raise SystemExit(f"existing export claim in {path}") from exc
            locks.callback(marker.unlink)
            if fresh:
                # An uncached writer could finish between mkdir and the exclusive claim.
                if os.listdir(path) != [marker.name]:
                    raise SystemExit(f"cached export requires a fresh output directory: {path}")
                directories.callback(path.rmdir)
        resources.callback(locks.pop_all().close)
        directories.pop_all()


def _file_identity(status):
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _payload_sha256(handle, status):
    """A release's stamp: the shard's sha256, read through the descriptor it serves."""
    digest = hashlib.sha256()
    while block := handle.read(8 * 1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def _identity_stamp(handle, status):
    """The file identity the source pass hashed or sized: no payload read (tessera#3157)."""
    return _file_identity(status)


_STAMP_KIND = {_payload_sha256: "digest", _identity_stamp: "identity"}


class VerifiedShards:
    """Bind each source shard to its stamp through the descriptor that safetensors then reads.

    Nothing is copied (tessera#2686). Staging opens the shard once, requires a
    regular file whose ``stamp`` equals ``stamps[shard]`` and checks its
    planned geometry; ``open`` gives safetensors the descriptor's ``/dev/fd``
    path, so a rename over the source path cannot swap the bytes. The stamp is
    a release's sha256, hashed again through that descriptor
    (``_payload_sha256``, the default), or, with no second read (tessera#3157),
    the file identity that the source pass recorded when it hashed or sized
    the shard (``_identity_stamp``). The reference is not immutable: ``discard``, after the
    shard's last read, refuses a source path whose identity (device, inode,
    size, mtime, ctime) moved since staging -- an in-place write is refused,
    not prevented.

    Opening a shard also starts staging the shards after it in ``order`` -- the
    order the export opens them -- on a pool, while their bytes fit in
    ``ahead_bytes``, so their reads run while this shard's units do.
    A failed stage is never kept: opening the shard stages it again, and a
    refusal surfaces when its own shard is opened.
    """

    def __init__(self, source, stamps, inspected_shapes, order=(), ahead_bytes=0, *, companions=None,
                 stamp=_payload_sha256):
        from concurrent.futures import ThreadPoolExecutor

        self.source = source
        self.stamps = stamps
        self.stamp = stamp
        self.inspected_shapes = inspected_shapes
        self.order = list(order)
        self.companions = companions or {}
        last = {name: shard for shard in self.order for name in (shard, *self.companions.get(shard, ()))}
        self.release = {shard: [] for shard in self.order}
        for name, shard in last.items():
            self.release[shard].append(name)
        self.ahead_bytes = ahead_bytes
        self._staged = {}
        self._pool = ThreadPoolExecutor(default_intake_threads(), thread_name_prefix="stage-shard")

    def _stage(self, shard):
        handle = (self.source / shard).open("rb")
        try:
            status = os.fstat(handle.fileno())
            if not stat.S_ISREG(status.st_mode) or self.stamp(handle, status) != self.stamps[shard]:
                raise ValueError(f"source changed during export: source shard "
                                 f"{_STAMP_KIND[self.stamp]} mismatch for {shard}")
            identity = _file_identity(status)
            with safe_open(f"/dev/fd/{handle.fileno()}", framework="pt") as opened:
                for name, shape in self.inspected_shapes[shard].items():
                    if tuple(opened.get_slice(name).get_shape()) != shape:
                        raise ValueError(f"source shard geometry differs from planning: {name}")
        except BaseException:
            handle.close()
            raise
        return handle, identity

    def _submit(self, shard):
        self._staged[shard] = self._pool.submit(self._stage, shard)

    def open(self, shard):
        for name in (shard, *self.companions.get(shard, ())):
            staged = self._staged.get(name)
            if staged is None or staged.exception() is not None:
                self._submit(name)
        room = self.ahead_bytes
        for name in self.order[self.order.index(shard) + 1:] if shard in self.order else ():
            try:
                room -= (self.source / name).stat().st_size
            except OSError:
                break  # its own open refuses it, in order
            if room < 0:
                break
            if name not in self._staged:
                self._submit(name)
        return self.open_staged(shard)

    def open_staged(self, shard):
        """Workers can read a companion without changing the staging queue."""
        handle, _identity = self._staged[shard].result()
        return safe_open(f"/dev/fd/{handle.fileno()}", framework="pt")

    def finish(self, shard):
        for name in self.release.get(shard, (shard,)):
            self.discard(name)

    def discard(self, shard):
        """After the shard's last read: refuse a source path that moved since staging."""
        handle, identity = self._staged.pop(shard).result()
        path = self.source / shard
        try:
            with path.open("rb") as current:  # a fresh open revalidates NFS attributes
                if _file_identity(os.fstat(current.fileno())) != identity:
                    raise ValueError(f"source changed during export: {path}")
        except OSError as exc:
            raise ValueError(f"source changed during export: {path}") from exc
        finally:
            handle.close()

    def close(self):
        """Drop staging not yet started, wait for the rest, and close every descriptor still held."""
        self._pool.shutdown(wait=True, cancel_futures=True)
        for staged in self._staged.values():
            if not staged.cancelled() and staged.exception() is None:
                staged.result()[0].close()


def write_dense_cache(resources, args, shards, roles_by_tensor, plan, source, snapshot, staged,
                      identity_for, activation, *, read=None, companions=None):
    from tessera.cached_unit import CACHE_SCHEMA, make_unit_record

    parents = []
    for parent in args.out.parents:
        parents.append(parent)
        if parent.is_dir():
            break
    claim_export_outputs(resources, args.out, fresh=True)
    for parent in reversed(parents):
        sync_directory(parent)
    records = {}
    selected = {shard: keys for shard, names in sorted(shards.items()) if (keys := roles_by_tensor.keys() & names)}
    with closing(staged(selected, companions=companions)) as verified:
        for shard, keys in selected.items():
            with verified.open(shard) as handle:
                for tensor in sorted(keys):
                    weight = read(handle, tensor, verified.open_staged) if read else handle.get_tensor(tensor)
                    grid, q256, total_rows, _ = plan[tensor]
                    for module, part in roles_by_tensor[tensor]:
                        role_weight = dense_role_weight(weight, part)
                        rslice = _dense_hout_slice(part, total_rows, activation)
                        identity = identity_for(role_weight, module, part, grid, q256)
                        exported = encode_dense_role(
                            role_weight, tensor, identity["dense_role"]["wire_unit_id"], grid, q256,
                            activation=activation, device=args.device, verify=not args.no_verify,
                            row_slice=rslice, parent_rows=total_rows,
                            scale_group_k=identity["recipe"].get("scale_group_k"), window_source=args.window_source,
                            window_source_kurtosis_threshold=args.window_source_kurtosis_threshold)[0]
                        filename = f"unit-{len(records)}.tessera"
                        record = make_unit_record(exported.blob, identity, filename=filename)
                        with (args.out / filename).open("xb") as wire:
                            wire.write(exported.blob)
                            wire.flush()
                            os.fsync(wire.fileno())
                        records[identity["unit"]] = record
            verified.finish(shard)
    if len(records) != sum(map(len, roles_by_tensor.values())):
        raise ValueError("dense cache coverage differs from the complete dense role plan")
    staging = args.out / ".manifest.json.partial"
    with staging.open("x", encoding="utf-8") as manifest:
        json.dump({"schema": CACHE_SCHEMA, "source": source, "units": records}, manifest)
        manifest.flush()
        os.fsync(manifest.fileno())
    sync_directory(args.out)
    snapshot.require_unchanged()
    staging.replace(args.out / "manifest.json")
    sync_directory(args.out)


def main():
    with ExitStack() as resources:
        return _main(resources)


def _main(resources):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target-platform", type=validate_platform_token,
                    help="price routed lookup tables for this platform (for example, sm_86)")
    ap.add_argument("--shared-candidate-pricing", action="store_true",
                    help="refused: no export lane emits the replay groups this pricing needs (#2243)")
    ap.add_argument("--grid", default="E2M1x2",
                    help="default grid per Linear: E2M1, E2M1x2 (NVFP4), E4M3 (FP8) or BF16 (W16A16)")
    ap.add_argument("--q256", type=int, default=896, help="default body bits per 256 weights")
    ap.add_argument("--plan-json", type=Path, default=None,
                    help='{"tensor.weight": {"grid": "E4M3"|"BF16", "q256": 1024} | '
                         '"PASSTHROUGH", "<moe>.experts": {"grid": "E4M3", '
                         '"q256": 1024, "source_layout": "out_first_chunked"|'
                         '"in_first_interleaved"}, ...}')
    ap.add_argument("--input-scales", type=Path, default=None,
                    help="safetensors carrying <module>.input_global_scale per NVFP4 Linear (a stock NVFP4 "
                         "export); required when any module takes the NVFP4 route")
    ap.add_argument("--priced-inputs", type=Path, default=None,
                    help="preflight build JSON with the expected priced_inputs block")
    ap.add_argument("--priced-inputs-sha256", default=None,
                    help="SHA-256 returned with the preflight build; required with --priced-inputs")
    ap.add_argument("--stock-twin", type=Path, default=None,
                    help="also write the compressed-tensors materialisation of the same wires here")
    ap.add_argument("--device", default="cuda")
    cache_options = ap.add_mutually_exclusive_group()
    cache_options.add_argument("--cached-expert-units", type=Path, default=None,
                    help="closed exact-unit cache manifest for every planned expert; "
                         "missing/unmeasured units refuse, with no re-encode fallback")
    cache_options.add_argument("--cached-units", type=Path, default=None,
                    help="closed exact-unit cache manifest for all dense and expert units and an optional "
                         "selected untied input embedding; "
                         "requires whole source tensors for dense roles, with no re-encode fallback")
    cache_options.add_argument("--encode-dense-only", action="store_true",
                    help="write a dense role cache to a fresh output directory, then exit")
    trust = ap.add_mutually_exclusive_group()
    trust.add_argument("--cached-units-sha256", metavar="SHA256",
                       help="verify the exact cache manifest bytes against this trusted SHA-256 "
                            "before loading any producer packages it names")
    trust.add_argument("--allow-manifest-producers", action="store_true",
                       help="temporarily allow an unpinned cache manifest to select Python packages to run")
    ap.add_argument("--dense-cache", type=Path,
                    help="pack a completed dense role cache on CPU, with --cached-expert-units "
                         "for any planned experts")
    ap.add_argument("--cached-encoder-source-proof-mode", choices=("strict", "permissive"),
                    default="strict",
                    help="strict requires each encoder adoption's covering source proof; "
                         "permissive records unproven adoptions in cached intake warnings, "
                         "without relaxing identity, digest or wire checks")
    producer_authority_option.add_argument(ap)
    ap.add_argument("--cached-producer-package", type=Path,
                    help="original producer's immutable src/tessera package for cached intake")
    ap.add_argument("--cached-producer-source-sha256",
                    help="full source SHA256 of that original producer package")
    ap.add_argument("--cached-hessian-identity", choices=list(HESSIAN_IDENTITY_MODES),
                    default="committed",
                    help="how cached intake establishes each unit's calibration Hessian "
                         "identity against a --hessian reference document: 'committed' takes "
                         "the document's sealed commitment (exact: the reader refuses any H "
                         "whose identity differs from it, and the cached path consumes no H "
                         "bytes), after one witness unit is derived both ways and required to "
                         "agree; 'digested' reads and digests every unit's H, the path before "
                         "tessera#497. A legacy .pt capture is always digested. Recorded in "
                         "the manifest's cached_units.hessian_identity block; never an "
                         "identity input, since the accepted bytes are the same either way.")
    ap.add_argument("--cached-intake-threads", type=int, default=None,
                    help="workers for cached blob reads and expert intake (source slice, "
                         "digests, verify, framing); default one per CPU this process may "
                         "run on. The commit order is the shard loop's whatever the count.")
    ap.add_argument("--cached-intake-window-bytes", type=int, default=DEFAULT_INTAKE_WINDOW_BYTES,
                    help="bound on the estimated bytes the cached intake holds ahead of the "
                         "shard loop (source slices plus wires), and on the source shards hashed "
                         "ahead of the one in use, default 8 GiB")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--encode-batch", type=int, default=1, metavar="UNITS",
                    help="fresh routed-expert encodes joined UNITS same-shape units per "
                         "trellis call (encode_linears_planes); every blob is byte-identical "
                         "to the one-unit encode, and the effective value is recorded in the "
                         "manifest and sealed in a part identity's options, so parts batched "
                         "differently refuse to merge. Default 1: one unit per call.")
    ap.add_argument("--layers", type=int, default=None, help="encode only the first N layers (smoke)")
    ap.add_argument("--window-source", default=WINDOW_SOURCE_GAUSSIAN,
                    help="Dense and routed WINDOW tables use gaussian (default), student_t5, student_t:<nu> "
                         "with nu > 2, laplace, auto_student_t5 or auto: followed by "
                         f"2 to {MAX_AUTO_WINDOW_SOURCES} comma-separated sources. "
                         "Embeddings keep the Gaussian table.")
    ap.add_argument("--window-source-kurtosis-threshold", type=float, default=None,
                    help="Auto policies compare candidates above this finite row excess kurtosis "
                         f"(default {DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD}).")
    ap.add_argument("--partition", type=parse_partition, metavar="INDEX/COUNT",
                    help="write only whole layers owned by layer %% COUNT == INDEX; "
                         "non-body tensors belong to index 0. Merge every part before serving.")
    ap.add_argument("--partition-runtime-image",
                    help="exact repository@sha256 image pinned by the part's dispatch command: "
                         "the READER/runtime the parts are destined to serve on. It is never a "
                         "claim about the process that WROTE the part -- a selected host "
                         "producer's own environment is its authenticated receipt "
                         "(TESSERA_PRODUCER_PYTHON), and it does not execute this image.")
    ap.add_argument("--source-digest-cache", type=Path, default=None,
                    help="directory of stat-bound source shard digests for cached or partition export: a shard "
                         "whose inode, size, mtime_ns and ctime_ns match a recorded full read "
                         "is not re-read for the part's source stamp. Reuse is recorded in "
                         "export_partition.source_digest_receipt, never in the identity. A run "
                         "bound by size (no --verify-digests and no sha256 cache) uses no cache.")
    ap.add_argument("--verify-digests", "--release-manifest", dest="verify_digests", action="store_true",
                    help="a release export (tessera#3157): bind every source and output shard by "
                         "sha256. Without it the export binds shards by their size and reads no "
                         "shard payload a second time; cached units bound by sha256 are still "
                         "proved by sha256, and a release refuses caches bound by size. Sealed in "
                         "a part's identity, so parts of two modes do not merge.")
    ap.add_argument("--research-selected-moe-json", type=Path,
                    help="explicit versioned packed research execution input; snapshotted once "
                         "and emitted in the checkpoint, without changing encoded wires")
    ap.add_argument("--hessian", type=Path, default=None,
                    help="capture_h_full.py payload: full input Hessians keyed by the tensor's module "
                         "name.  Enables the activation-aware encoder settings below; an encode that "
                         "uses them is not reproducible from the weights alone, so the file's own "
                         "provenance is copied into the manifest.")
    ap.add_argument("--hout-diags", type=Path, default=None,
                    help="safetensors file of per-unit 1-D output-channel Fisher diagonals (hout_diag), "
                         "keyed by ActivationSource.unit_name(tensor) (parent source name without "
                         "'.weight'). Requires --hessian; binds each unit's row weight into "
                         "ActivationSource and cached-unit identity verification.")
    ap.add_argument("--ldlq-sigma", type=float, default=DEFAULT_LDLQ_SIGMA,
                    help="Hessian regulariser for LDLQ cross-column feedback; a negative value turns LDLQ off")
    ap.add_argument("--routed-ldlq-sigma", type=float, default=None,
                    help="Hessian regulariser for LDLQ cross-column feedback on routed MoE expert projections; "
                         "defaults to --ldlq-sigma when omitted (a negative value turns LDLQ off on routed "
                         "experts). Requires --hessian.")
    ap.add_argument("--ldlq-block", type=int, default=DEFAULT_LDLQ_BLOCK, help="LDLQ input-feature block")
    ap.add_argument("--ldlq-block-budget", type=float, default=None,
                    help="derive each unit's LDLQ block from its own Hessian instead "
                         "of stating one: the largest block whose predicted penalty "
                         "against full feedback (compensate.block_penalty) is within "
                         "this ratio, floored at 1 column. Mutually exclusive with "
                         "--ldlq-block. Prices the same axis the two measured "
                         "populations disagree about by a factor of 70 at b=32.")
    ap.add_argument("--refit-metric", default=None,
                    help="error the scale refit minimises: plain | hessian | h^ALPHA. "
                         "Default: the measured objective for each unit's own scale "
                         "plane (export.DEFAULT_REFIT_OBJECTIVE), which is not one "
                         "value -- the exact quadratic on the CHANNEL plane, the "
                         "diagonal h^1.0 on the LUT plane")
    ap.add_argument("--refit-metric-trailing", default=None,
                    help="error the LAST refit minimises, when it should differ from "
                         "--refit-metric: plain | hessian | h^ALPHA, at the SAME pass "
                         "count (tessera#75's fair pair). Unset is the uniform "
                         "schedule -- the encode that was already there, byte for "
                         "byte. Recorded in the checkpoint's activation_aware block "
                         "and compared by the merge guard (tessera#103), so a part "
                         "encoded under one trailing objective cannot merge with a "
                         "part encoded under another.")
    ap.add_argument("--refit-reach-floor", action="store_true",
                    help="hold every refit row scale high enough that the pass's target stays inside the body's reach")
    ap.add_argument("--passthrough-unrouted", action="store_true",
                    help="pass a Linear the pinned runtime will not route through this plugin "
                         "through at source precision instead of refusing the export. The SAFE "
                         "direction: it never writes a wire nothing executes. See "
                         "unrouted_modules.")
    ap.add_argument("--allow-unrouted", action="store_true",
                    help="write the wire anyway for a Linear the pinned runtime will not route "
                         "(or that no census covers). A RESEARCH escape: the module keeps "
                         "vLLM's BF16 method, the weight it wants is not in the checkpoint, and "
                         "the refusal is stamped verbatim into the manifest's serving_gate "
                         "block.")
    ap.add_argument("--fit-tp-size", type=int, default=1, metavar="TP",
                    help="tensor-parallel size the manifest's totals.per_rank fit block prices "
                         "for routed stacks, dense activation scales, and the MTP embed/head duplicate.")

    ap.add_argument("--require-lane", action="append", default=None, metavar="LANE",
                    help="require a compatible native extension for each planned wire. "
                         "Use module_name_prefix from runtime_contract.json. "
                         "The exporter checks compatibility before encoding and records "
                         "each lane in the manifest for the serving census. Repeatable.")
    ap.add_argument("--allow-unserveable", action="store_true",
                    help="write research checkpoints with an unsupported wire or activation operator. "
                         "The manifest records each refusal in serving_gate.unserveable_overrides.")
    args = ap.parse_args()
    try:
        args.window_source = validate_window_source(args.window_source, allow_auto=True)
        args.window_source_kurtosis_threshold = _validate_window_source_kurtosis_threshold(
            args.window_source_kurtosis_threshold, args.window_source)
    except GrammarError as exc:
        ap.error(str(exc))
    default_threshold = args.window_source_kurtosis_threshold in (None, DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD)
    if args.shared_candidate_pricing:
        # No encoder emits replay groups since the dense trellis producer was removed (a5e48082b),
        # and pricing requires them for every NVFP4 module: refuse before any output exists.
        raise SystemExit("--shared-candidate-pricing is unsupported: no export lane emits replay groups")
    dense_phase = args.encode_dense_only or args.dense_cache is not None
    cache_path = args.cached_units or args.cached_expert_units
    cached_export = dense_phase or cache_path is not None
    if args.cached_units_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.cached_units_sha256):
        ap.error("--cached-units-sha256 requires 64 lowercase hexadecimal digits")
    if cache_path is None and (args.cached_units_sha256 or args.allow_manifest_producers):
        flag = "--cached-units-sha256" if args.cached_units_sha256 else "--allow-manifest-producers"
        ap.error(f"{flag} requires --cached-units or --cached-expert-units")
    if args.stock_twin is not None:
        output, twin = args.out.resolve(), args.stock_twin.resolve()
        if output == twin:
            raise SystemExit("--stock-twin and the main export require distinct output directories")
        if cached_export:
            args.out, args.stock_twin = output, twin
    if dense_phase and (args.partition or args.encode_batch != 1):
        ap.error("dense cache phases require a whole source and --encode-batch 1")
    if args.encode_dense_only and (args.dense_cache is not None or args.stock_twin is not None):
        ap.error("--encode-dense-only writes only the dense cache")
    if args.dense_cache is not None and (args.device != "cpu" or args.cached_units is not None):
        ap.error("--dense-cache requires --device cpu and excludes --cached-units")
    if bool(args.cached_producer_package) != bool(args.cached_producer_source_sha256):
        ap.error("historical cached producer package and source SHA256 must be paired")
    if args.cached_producer_package is not None and cache_path is None:
        ap.error("historical cached producer requires cached unit intake")
    if args.encode_batch < 1:
        ap.error(f"--encode-batch is at least one unit, got {args.encode_batch}")
    if args.encode_batch > 1 and cache_path is not None:
        ap.error("--encode-batch joins fresh expert encodes; cached unit intake encodes nothing")
    # The selected producer is authenticated BEFORE any source or output
    # operation: a refusal must cost nothing, and the receipt below seals
    # into the partition identity.
    producer_receipt = authenticate_producer_python()
    producer_authority = canonical_capture = None
    if args.producer_authority is not None:
        producer_authority, canonical_capture = load_producer_authority(args.producer_authority)
    research_execution = None
    if args.research_selected_moe_json is not None:
        from tessera.moe_execution import ResearchSelectedMoeInput
        try:
            research_execution = ResearchSelectedMoeInput.read(args.research_selected_moe_json)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--research-selected-moe-json: {exc}") from exc
        if args.stock_twin is not None:
            raise SystemExit("research_selected_moe refuses --stock-twin")
        if args.allow_unserveable:
            raise SystemExit("research_selected_moe has its own decoder gate and refuses --allow-unserveable")
    if (args.priced_inputs is None) != (args.priced_inputs_sha256 is None):
        ap.error("--priced-inputs and --priced-inputs-sha256 must be supplied together")
    priced_inputs = (PricedInputsSnapshot(args.priced_inputs, args.priced_inputs_sha256)
                     if args.priced_inputs is not None else None)
    if args.partition:
        if args.stock_twin is not None:
            ap.error("--partition does not support --stock-twin; assemble the wire checkpoint first")
        if args.out.exists():
            ap.error(f"partition output already exists: {args.out}; use a fresh directory")
        if not args.partition_runtime_image:
            ap.error("--partition requires --partition-runtime-image")
    elif args.partition_runtime_image:
        ap.error("--partition-runtime-image requires --partition")

    # Fail fast on an unstampable commit (tessera#714): the manifest and the
    # stock twin both stamp this value at the end, long after the shard
    # writes. Resolving once, here -- before any byte is written -- turns a
    # streamed whole-model export into an up-front refusal with the same
    # message. The git, TESSERA_GIT and install paths resolve identically
    # at start and at end; nothing below re-resolves.  A SELECTED producer
    # stamps its receipt's verified head instead: a wheel built from a local
    # source archive has neither .git above it nor a direct_url commit, and
    # the receipt's exact Git payload proof is the stronger authority --
    # a HEAD or environment assertion alone never substitutes for it.
    tessera_commit = (producer_receipt["git_head"] if producer_receipt is not None
                      else git_hash())

    # The activation-aware settings fire when, and only when, a Hessian is
    # here: the encoder cannot invent one, and a weights-only export must stay
    # the byte-for-byte artifact it was.  Given one, the defaults are the
    # measured recipe (export.DEFAULT_LDLQ_*), overridable per run.  The recipe
    # itself lives in ``ActivationSource``, not here: this script and the
    # library exporters must not carry two copies of it, which is the drift
    # that let the library path encode weights-only while the script did not.
    for flag in ("hout_diags", "routed_ldlq_sigma"):
        if getattr(args, flag) is not None and args.hessian is None:
            ap.error(f"--{flag.replace('_', '-')} requires --hessian")
    activation = None
    if args.hessian:
        block: "int | dict" = args.ldlq_block
        if args.ldlq_block_budget is not None:
            if "--ldlq-block" in sys.argv:
                ap.error("--ldlq-block and --ldlq-block-budget both state the "
                         "block: one names it, the other derives it. Pass one.")
            block = {"max_penalty": args.ldlq_block_budget}
        settings = {"ldlq_sigma": args.ldlq_sigma, "ldlq_block": block,
                    "refit_reach_floor": args.refit_reach_floor}
        if args.refit_metric is not None:      # else: the measured per-plane map
            settings["refit_objective"] = args.refit_metric
        if args.refit_metric_trailing is not None:   # else: the uniform schedule
            settings["refit_objective_trailing"] = args.refit_metric_trailing
        if args.hout_diags is not None:
            try:
                settings["hout_diags"] = load_hout_diags(args.hout_diags)
            except GrammarError as exc:
                raise SystemExit(str(exc)) from exc
        activation = ActivationSource.from_capture(args.hessian, canonical_capture=canonical_capture,
                                                   **settings)
    # Routed MoE expert projections may take their own regulariser; every other unit keeps --ldlq-sigma.
    routed_activation = activation
    if args.routed_ldlq_sigma is not None:
        try:
            routed_activation = activation.with_ldlq_sigma(args.routed_ldlq_sigma)
        except GrammarError as exc:
            ap.error(f"--routed-ldlq-sigma: {exc}")

    default_grid = grid_for(args.grid)
    # THE PLAN IS READ ONCE, HERE, and this snapshot is the only plan the rest
    # of the run knows about: planning, a partition's sealed identity, the
    # pre-publication gate and the manifest all read it rather than the file
    # (#301).  A ``--plan-json`` path is a mutable file and an export is long.
    plan_snapshot = PlanSnapshot.read(args.plan_json) if args.plan_json else None
    if plan_snapshot is not None:
        print(f"plan: {plan_snapshot.path} sha256={plan_snapshot.sha256} "
              f"({len(plan_snapshot.entries)} entries), read once", flush=True)
    # Every path into the encode loop passes through here: a tensor takes the
    # default (grid, q256) or a --plan-json override, and both are gated before
    # a single unit is encoded.
    gate_overrides: list = []
    research_gate_records: list = []
    required_lanes = canonical_required_lanes(args.require_lane)
    contract = load_serving_contract()
    serves_on = priced_platforms(args.target_platform, contract)
    check_recipe(default_grid, args.q256,
                 allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
                 platforms=serves_on)
    if plan_snapshot is None:
        check_lanes(required_lanes, default_grid, args.q256)
    _pricing_backend(args.target_platform)
    _check_target_platform_backing(
        args.target_platform, family_for(default_grid), "default",
        allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
    )
    source_argument = args.src
    source_snapshot = None
    if not args.partition and (cached_export or args.verify_digests):
        from tessera.serving_parts import SourceSnapshot
        from tessera.source_digest_cache import SourceDigestCache
        args.src = args.src.resolve(strict=True)
        source_snapshot = SourceSnapshot(args.src, SourceDigestCache.fingerprint)
        source_snapshot.watch(args.src / "config.json")
    src_config_bytes = (args.src / "config.json").read_bytes()
    src_config = json.loads(src_config_bytes, object_pairs_hook=unique_json_pairs)
    if args.stock_twin is not None:
        require_stock_target_names(src_config.get("architectures"))
    # The HF architecture name keys the dense-owner rule's per-architecture
    # data (``SEPARATE_QKV_ARCHITECTURES``, tessera#706); derived once here
    # and threaded to every ``fused_module``/``ignored_modules`` call below.
    architecture = (list(src_config.get("architectures") or ()) or [None])[0]
    entries = plan_snapshot.entries if plan_snapshot is not None else {}
    selected_names = set(entries)
    if misplaced := sorted(name for name, spec in entries.items() if is_mcw1_entry(spec) and not is_embedding_weight(name)):
        raise SystemExit(f"{misplaced}: MCW1 is an input embedding row gather; an output head, a dense Linear or an "
                         "expert stack cannot take it (WIRE.md D6)")
    source_precision = {name for name, spec in entries.items() if is_passthrough_entry(spec)}
    placements = {name: placement for name, spec in entries.items() if (placement := passthrough_placement(spec))}
    embed_placement = {name.removesuffix(".weight"): placement for name, placement in placements.items()}
    selected_heads = _selected_head_owners(src_config, selected_names, passthrough=source_precision)
    stock_heads = {name for name in source_precision if name in selected_heads or is_lm_head_weight(name)}
    for name in stock_heads:
        selected_heads.pop(name, None)
    source_weights = {}
    inspected_shapes = {} if cached_export or args.verify_digests else None
    shards, shapes, expert_shapes, routed_shapes = quantizable(
        args.src, selected=selected_names - stock_heads, config=src_config, snapshot=source_snapshot,
        inspected_shapes=inspected_shapes, head_owners=selected_heads, source_weights=source_weights)
    if SIDECAR_NAME in shards:
        # An exported shard keeps its source name, and the loader reads this
        # name as the shared-table sidecar
        # (``scheme.checkpoint_shared_tables``).
        raise SystemExit(f"source shard {SIDECAR_NAME}: that file name is reserved for a Tessera "
                         "checkpoint's shared WINDOW tables (tessera#2934), and an exported shard "
                         "keeps its source name; rename the source shard")
    source_tensor_names = {name for names in shards.values() for name in names}
    embedding = embedding_k = None
    selected_embeddings = [name for name in sorted(selected_names) if is_embedding_weight(name)]
    if len(selected_embeddings) > 1:
        raise SystemExit(f"multiple embedding targets selected: {selected_embeddings}")
    embedding_weight = selected_embeddings[0] if selected_embeddings else None
    if embedding_weight is not None:
        choice = plan_snapshot.entries[embedding_weight]
        if not is_passthrough_entry(choice):
            if dense_phase:
                raise SystemExit(f"{embedding_weight}: embedding_gather does not support the dense handoff")
            try:
                embedding = plan_embedding(args.src, shards, src_config, choice, args.fit_tp_size,
                                           platform=args.target_platform, weight_name=embedding_weight)
                if choice.get("grid") == "E4M3" and "scale_group_k" in choice:
                    if embedding.structure != "tied_vocab" or args.stock_twin is not None:
                        raise ValueError("MX requires tied_vocab without --stock-twin")
                    cols = src_config.get("text_config", src_config)["hidden_size"]
                    embedding_k, = dense_scale_groups(choice, cols, 1, platform=args.target_platform)
            except (ValueError, GrammarError) as exc:
                raise SystemExit(f"{embedding_weight}: {exc}") from exc
            if embedding.structure == "tied_vocab" and (args.partition or cached_export or required_lanes):
                raise SystemExit(f"{embedding_weight}: tied_vocab does not support --partition, "
                                 "--cached-units, --cached-expert-units or --require-lane")
            if embedding.structure != "tied_vocab" and required_lanes:
                raise SystemExit(f"{embedding_weight}: embedding_gather does not support --require-lane")
    try:
        host_pinned = plan_embed_placements(args.src, shards, src_config, placements, args.fit_tp_size,
                                            platform=args.target_platform, embedding=embedding)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not (shapes or expert_shapes or routed_shapes or selected_names):
        raise SystemExit(
            f"no body weight tensors found under {args.src}. BODY_LAYER matches "
            f"``[model.<...>.]layers.<N>.``; this checkpoint's names do not, so there is nothing "
            "to export rather than nothing to do.")

    # THE EXECUTED MODULE REMAINS THE ROUTED STACK. Its expert projections
    # are plannable through unit_q256 inside the stack entry; top-level
    # leaf declarations still falsely claim dense Linears the runtime never builds.
    # This split happens before plan application, because a plan entry
    # depends on it: a stack is served as ``routed_moe`` and is held to that
    # structure's attested rungs, not to the dense reader's range (#135).
    stacks = expert_stacks(routed_shapes)
    packed_stacks = packed_expert_stacks(expert_shapes)
    overlap = sorted(set(stacks) & set(packed_stacks))
    if overlap:
        raise SystemExit(
            f"expert stack(s) {overlap} exist in both unpacked per-expert and packed 3-D "
            "source layouts. They are two sources for the same runtime tile; refusing rather "
            "than letting checkpoint or shard order choose which bytes are served.")
    overrides = {}
    source_layout_overrides: dict[str, str] = {}
    if plan_snapshot is not None:
        for name, spec in plan_snapshot.entries.items():
            if name in stock_heads and name in source_tensor_names or name in placements:
                continue
            if embedding_weight is not None and name == embedding_weight and name in source_tensor_names:
                continue
            if spec in ("BF16", "PASSTHROUGH"):
                # The bare string is PASSTHROUGH -- copy the source tensor,
                # quantise nothing.  ``{"grid": "BF16", "q256": N}`` is the
                # opposite: the 16-bit trellis route at rate N, whose tile is
                # bf16 but whose wire is 4-8 bpp.  ``"BF16"`` is kept as a
                # spelling of passthrough because plans were written with it;
                # ``"PASSTHROUGH"`` is the one that cannot be misread.
                overrides[name] = None
            else:
                g = grid_for(spec["grid"])
                structure = (STRUCTURE_ROUTED_MOE if name in stacks or name in packed_stacks
                             else STRUCTURE_DENSE)
                if name not in selected_heads:
                    activation_fields = (_activation_fields(family_for(g), spec, name, args.target_platform, contract)
                                         if structure == STRUCTURE_ROUTED_MOE or "activation_operators" in spec else {})
                    check_recipe(g, int(spec["q256"]), where=name, structure=structure,
                                 scale_group_k=spec.get("scale_group_k"),
                                 allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
                                 platforms=serves_on, **activation_fields,
                                 research_selected=(research_execution.config
                                                    if research_execution is not None else None),
                                 research_records=research_gate_records)
                    check_lanes(required_lanes, g, int(spec["q256"]), where=name, structure=structure,
                                scale_group_k=spec.get("scale_group_k"))
                    _check_target_platform_backing(
                        args.target_platform, family_for(g), name,
                        allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
                    )
                overrides[name] = (g, int(spec["q256"]))
                if "source_layout" in spec:
                    source_layout_overrides[name] = spec["source_layout"]
    all_stacks = {**stacks, **packed_stacks}
    stack_overrides = {name: overrides.pop(name)
                       for name in sorted(set(overrides) & set(all_stacks))}

    # A routed expert LEAF must be refused HERE -- before a single unit is
    # encoded.  These leaves are 2-D, so the only thing standing between them
    # and being planned as dense Linears is this check.
    planned_routed = sorted(set(overrides) & set(routed_shapes))
    if planned_routed:
        first = planned_routed[0]
        raise SystemExit(
            f"the plan names {len(planned_routed)} ROUTED expert tensor(s), e.g. {first} "
            f"{list(routed_shapes[first])}. A routed expert is not a dense Linear: vLLM builds "
            "one FusedMoE module per layer, not one Linear per expert, so a checkpoint declaring "
            f"{module_of(first)} in config_groups names a module vLLM never creates and the "
            "plugin refuses it at load. The expert route is not what is missing -- name the "
            f"STACK instead: a plan entry keyed {module_of(first).rsplit('.experts.', 1)[0]}"
            ".experts sets the common scheme and baseline rung; unit_q256 inside that entry "
            "overrides individual expert projections. Or remove "
            "these entries to pass the stack through as BF16.")
    planned_experts = sorted(set(overrides) & set(expert_shapes))
    if planned_experts:
        first = planned_experts[0]
        raise SystemExit(
            f"the plan names {len(planned_experts)} packed expert tensor(s), e.g. {first} "
            f"{list(expert_shapes[first])}. A packed expert tensor is not a plannable module: "
            "vLLM builds one method for the whole stack. Name <moe>.experts instead and state "
            f"source_layout as one of {(MOE_SOURCE_OUT_FIRST_CHUNKED, MOE_SOURCE_IN_FIRST_INTERLEAVED)}, "
            "or remove the physical entry to pass the stack through at source precision.")
    misplaced_layouts = sorted(set(source_layout_overrides) - set(stack_overrides))
    if misplaced_layouts:
        raise SystemExit(
            f"source_layout is a routed-MoE stack property, but the plan attaches it to "
            f"{misplaced_layouts[:5]}. Put it on <moe>.experts; a dense tensor or physical "
            "expert leaf has no packed-source convention to apply.")
    unknown = sorted(set(overrides) - set(shapes))
    if unknown:
        raise SystemExit(f"plan names tensors that are not plannable checkpoint weights here: {unknown[:5]}; "
                         f"a routed-MoE stack is planned under its own name "
                         f"({sorted(stacks)[0] if stacks else '<moe>.experts'}), not per leaf")

    # THE EXPERT PLAN, gated before the first encode.  Every check the plugin's
    # expert route makes at load has a producer-side twin here, because a
    # refusal that arrives after 864 units is not a refusal; it is a bill.
    stack_plan: dict[str, dict] = {}
    for stack in sorted(stack_overrides):
        spec = stack_overrides[stack]
        if spec is None:                     # PASSTHROUGH, spelled deliberately
            continue
        grid, q256 = spec
        source_layout = source_layout_overrides.get(stack)
        if stack in packed_stacks:
            if source_layout not in (MOE_SOURCE_OUT_FIRST_CHUNKED,
                                     MOE_SOURCE_IN_FIRST_INTERLEAVED):
                raise SystemExit(
                    f"the packed expert stack {stack} requires source_layout to be one of "
                    f"{(MOE_SOURCE_OUT_FIRST_CHUNKED, MOE_SOURCE_IN_FIRST_INTERLEAVED)}, "
                    f"got {source_layout!r}; dimensions do not state orientation or the "
                    "gate/up split")
            source_name = next(iter(packed_stacks[stack].values()))[0]
        else:
            if source_layout not in (None, MOE_SOURCE_UNPACKED):
                raise SystemExit(
                    f"the unpacked expert stack {stack} has one 2-D tensor per expert and "
                    f"requires source_layout={MOE_SOURCE_UNPACKED!r} when the field is "
                    f"present, got {source_layout!r}")
            source_layout = MOE_SOURCE_UNPACKED
            source_name = next(iter(stacks[stack].values()))["gate_proj"][0]
        layer = body_layer(source_name)
        if args.layers is not None and _beyond_layers(source_name, layer, args.layers):
            raise SystemExit(
                f"the plan gives the expert stack {stack} a rung, but --layers {args.layers} "
                f"stops before {'the MTP draft' if layer is None else f'its layer {layer}'}. "
                "One of the two is wrong and guessing which "
                "would either skip a stack the plan asked for or encode past the smoke bound.")
        placement_may_vary = bool(args.hessian or cache_path)
        if stack in packed_stacks:
            record = plan_packed_expert_stack(
                stack, packed_stacks[stack], grid, q256,
                source_layout=source_layout, config=src_config, target_platform=args.target_platform,
                selection=plan_snapshot.entries[stack], allow_unserveable=args.allow_unserveable,
                placement_may_vary=placement_may_vary)
        else:
            record = plan_expert_stack(
                stack, stacks[stack], grid, q256, source_layout=source_layout,
                config=src_config, target_platform=args.target_platform,
                selection=plan_snapshot.entries[stack], allow_unserveable=args.allow_unserveable,
                placement_may_vary=placement_may_vary)
        if record["family"] == NVFP4:
            from tessera.serving.scheme import e2m1_shape_reason
            for unit in record["units"]:
                reason = e2m1_shape_reason(unit["rows"], unit["cols"],
                    structure=STRUCTURE_ROUTED_MOE, projection=unit["projection"])
                if reason is not None:
                    raise SystemExit(f"{unit['tensor']}: {reason}")
        if plan_snapshot.entries[stack].get("unit_q256"):
            for unit in record["units"]:
                rung = expert_unit_q256(record, unit)
                check_recipe(grid, rung, where=unit["tensor"], structure=STRUCTURE_ROUTED_MOE,
                             scale_group_k=unit.get("scale_group_k"),
                             allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
                             platforms=serves_on, activation_contract=record["activation_contract"],
                             activation_operators=record.get("activation_operators"),
                             research_selected=(research_execution.config
                                                if research_execution is not None else None),
                             research_records=research_gate_records)
                check_lanes(required_lanes, grid, rung, where=unit["tensor"],
                            structure=STRUCTURE_ROUTED_MOE, scale_group_k=unit.get("scale_group_k"))
        check_native_class_geometry(
            record, fit_tp_size=args.fit_tp_size,
            allow_unserveable=args.allow_unserveable, overrides=gate_overrides,
            target_platform=args.target_platform, placement_may_vary=placement_may_vary)
        stack_plan[stack] = record
        print(f"  routed_moe {stack}: {record['experts']} experts x "
              f"{len(EXPERT_PROJECTIONS)} projections at {grid.name} q256={q256} "
              f"({len(record['units'])} units, source_layout={source_layout})", flush=True)
    packed_plans = sorted(stack for stack in stack_plan
                          if stack_plan[stack]["source_layout"] != MOE_SOURCE_UNPACKED)
    if research_execution is not None:
        try:
            research_execution.config.require_targets({
                name: {"structure": "routed_moe", "family": record["family"],
                       "grid": record["grid"].name}
                for name, record in stack_plan.items()}, "resident")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    # Complete cached intake verifies each logical source slice and its exact H
    # against the original wire receipt below; it never calls the encoder.
    # Keep the packed-H encode path closed, including expert-only cache mode.
    if activation is not None and packed_plans and args.cached_units is None and not dense_phase:
        raise SystemExit(
            f"--hessian was given with packed expert stack(s) {packed_plans}. Only complete "
            "cache intake accepts logical per-expert Hessians with authenticated "
            "source slices and original-wire receipts. Packed-H encoding is not attested; "
            "refusing rather than silently encoding those experts weights-only.")
    if stack_plan and args.stock_twin is not None:
        raise SystemExit(
            f"--stock-twin was given and {len(stack_plan)} routed-MoE stack(s) are planned. The "
            "twin is the materialised compressed-tensors comparator, and this exporter writes no "
            "per-channel FP8 expert twin: the stacks' source tensors are consumed by the encode, "
            "so the twin would silently be a checkpoint with no experts in it. Export the stacks "
            "without a twin, or leave them out of the plan.")

    packed_passthrough = {name: shape for name, shape in expert_shapes.items()
                          if next(m for m in ignored_modules(name, shape, architecture, config=src_config)) not in stack_plan}
    if packed_passthrough:
        print(f"  {len(packed_passthrough)} unplanned packed expert tensors stay at source "
              f"precision and are named in ignore; e.g. {sorted(packed_passthrough)[0]}",
              flush=True)
    routed_passthrough = {n: shape for n, shape in routed_shapes.items()
                          if ROUTED_EXPERT_2D.match(n).group("moe") + ".experts" not in stack_plan}
    if routed_passthrough:
        print(f"  {len(routed_passthrough)} routed expert tensors across layers "
              f"{passthrough_layers(routed_passthrough)} stay "
              f"at source precision and are named in ignore (no plan entry names their stack), "
              f"e.g. {sorted(routed_passthrough)[0]}", flush=True)
    # An EXPLICIT quantized plan entry is an obligation (#211): the merge path
    # holds a partitioned export to it through validate_explicit_plan, and the
    # direct export is held to the same rule -- a target the plan names may be
    # refused here, before the first encode, but never silently demoted to
    # BF16 passthrough.  Implicit --grid/--q256 defaults keep their deliberate
    # passthrough fallbacks; explicit "PASSTHROUGH"/"BF16" stays a passthrough.
    explicit = {name for name, spec in overrides.items() if spec is not None}
    dense_activations = {}
    dense_widths = {}
    plan: dict[str, tuple] = {}          # tensor -> (grid, q256, rows, cols)
    passthrough: list[str] = []
    for name, (rows, cols) in shapes.items():
        layer = None if name in selected_heads else body_layer(name)
        if name not in selected_heads and args.layers is not None and (
                args.layers == 0 or _beyond_layers(name, layer, args.layers)):
            if name in explicit:
                raise SystemExit(
                    f"the plan gives {name} a rung, but --layers {args.layers} stops before "
                    f"{'the MTP draft' if layer is None else f'its layer {layer}'}. "
                    "One of the two is wrong and guessing which would "
                    "either pass through a tensor the plan asked for or encode past the "
                    "smoke bound. Name it PASSTHROUGH, or raise --layers.")
            passthrough.append(name); continue
        if name in overrides and overrides[name] is None:
            passthrough.append(name); continue
        if MOE_ROUTER.match(name) and name not in explicit:
            passthrough.append(name); continue
        grid, q256 = overrides.get(name, (default_grid, args.q256))
        family = family_for(grid)
        if name not in selected_heads and family == NVFP4:
            from tessera.serving.scheme import e2m1_shape_reason
            reason = e2m1_shape_reason(rows, cols)
            if reason is not None:
                raise SystemExit(f"{name}: {reason}")
        elif name not in selected_heads and (rows % (grid.arity * 32) or cols % 16):
            if name in explicit:
                raise SystemExit(
                    f"the plan names {name} at {grid.name} q256={q256}, but its shape "
                    f"[{rows}, {cols}] cannot be cut on that grid: rows must be a whole "
                    f"number of tuples (grid.arity * 32 = {grid.arity * 32}) and columns a "
                    "multiple of 16. An explicit rung is an obligation, so this is refused "
                    "rather than silently demoted to BF16 passthrough; name the tensor "
                    "PASSTHROUGH to keep it at source precision deliberately.")
            passthrough.append(name); continue
        selection = plan_snapshot.entries[name] if name in explicit else {}
        if "scale_group_k" in selection:
            dense_widths[name] = selection["scale_group_k"]
            if family == FP8:
                if args.stock_twin is not None:
                    raise SystemExit(f"{name}: --stock-twin cannot represent E4M3 MX")
                try:
                    dense_scale_groups(selection, cols, 1, platform=args.target_platform)
                except ValueError as exc:
                    raise SystemExit(f"{name}: {exc}") from exc
            elif reason := scale_group_reason(cols, dense_widths[name]):
                raise SystemExit(f"{name}: scale_group_k: {reason}")
        dense_activations[name] = _activation_fields(family, selection, name, args.target_platform, contract)
        plan[name] = (grid, q256, rows, cols)
    # Group by vLLM module: every role quantizable, and every role on the same
    # ``module_scheme_key`` -- one family, grid, body, plane, and activation. The rate may differ
    # per role (#37); see ``module_scheme_key``.
    modules: dict[str, list[str]] = {}
    for name in list(plan):
        fused = (None if name in selected_heads else
                 fused_module(name, architecture, config=src_config, tensor_names=source_tensor_names))
        if fused is None:
            owner = selected_heads.get(name, module_of(name))
            modules[owner] = [name]
            continue
        key, members = fused
        if key in modules:
            continue
        recipes = {(module_scheme_key(*plan[m][:2], scale_group_k=dense_widths.get(m),
                                      activation_contract=dense_activations[m]["activation_contract"]),
                    tuple(dense_activations[m].get("activation_operators", {}).items()))
                   for m in members if m in plan}
        if all(m in plan for m in members) and len(recipes) == 1:
            modules[key] = list(members)
        else:
            why = "not every role is quantizable" if not all(m in plan for m in members) else f"roles disagree {sorted(recipes)}"
            named = sorted(m for m in members if m in explicit)
            if named:
                # The exporter's resolution for a disagreeing group is a whole-
                # group BF16 passthrough, and for implicitly planned members
                # that is the deliberate default.  For a member the plan NAMES
                # quantized it is a silent demotion of an explicit rung (#211).
                raise SystemExit(
                    f"fused module {key}: {why}, and the plan explicitly quantizes {named}. "
                    "vLLM builds one method per fused module, so the exporter would pass the "
                    "whole group through as BF16 -- a checkpoint that does not implement its "
                    "plan. Plan every member of the group onto one scheme (family, grid, "
                    "body, scale plane, activation_contract), or name them all PASSTHROUGH.")
            print(f"  passthrough {key}: {why}; vLLM builds one method per fused module", flush=True)
            for m in members:
                if m in plan:
                    del plan[m]
                    passthrough.append(m)
    owned = {m for members in modules.values() for m in members}
    assert owned == set(plan)
    if not plan and not stack_plan and embedding is None and args.layers != 0:
        # An export that quantized NOTHING used to report success and write a
        # checkpoint with an empty ``config_groups``, which the plugin refuses
        # at load ("a Tessera checkpoint declares its wires in
        # config_groups").  Same shape of fault as #86: silent here, expensive
        # there.  ``--layers 0`` is how a passthrough copy is asked for on
        # purpose, so it stays legal -- and ONLY it.  ``--layers N`` for N > 0
        # is a smoke bound, not a request for a passthrough copy: the caller
        # asked for a partial encode, and an encode that produced nothing is
        # the same fault under a smaller roster (#391).
        raise SystemExit(
            f"nothing was planned: all {len(shapes)} dense body weights were passed through. A "
            "Linear is planned only when its rows are a whole number of tuples (grid.arity * 32) "
            "and its columns a multiple of 16; a plan naming PASSTHROUGH, or a menu whose grid "
            "no tensor here fits, leaves nothing to encode. The checkpoint would carry an empty "
            "config_groups and the plugin refuses that at load. Pass --layers 0 to write a "
            "passthrough copy deliberately.")

    # THE CONSTRUCTION GATE, and it is placed here for the same reason
    # ``check_recipe`` is placed at argument time: before the first encode.  A
    # refusal that arrives after the encode is not a refusal; it is a bill.
    # It runs on the MODULE names, not the tensor names, because the module is
    # what the runtime builds and what ``config_groups`` will declare.
    # The head route uses the offered ParallelLMHead row checked at selection.
    # The selected construction roster gates the decoder's Linear and MoE modules.
    head_modules = set(selected_heads.values())
    unrouted, census = unrouted_modules(src_config, [m for m in modules if m not in head_modules] + list(stack_plan))
    strict_unrouted = [module for module in unrouted
                       if module in modules and any(member in explicit for member in modules[module])
                       and (module.endswith((".indexer.wk_weights_proj", ".kv_b_proj"))
                            or any(MOE_ROUTER.match(member) for member in modules[module]))]
    if strict_unrouted:
        raise SystemExit("selected router or direct consumer has no declared runtime route: "
                         + str(strict_unrouted))
    unrouted_records = [
        {"module": module, "vllm_module_pattern": pattern, "verdict": verdict}
        for module, (verdict, pattern) in sorted(unrouted.items())]
    if unrouted:
        message = _unrouted_refusal(unrouted, list(src_config.get("architectures") or ()))
        if args.passthrough_unrouted:
            # The flag resolves modules the DEFAULT planned; a module the plan
            # explicitly quantizes is an obligation (#211), and shedding it
            # here would publish a checkpoint validate_explicit_plan refuses
            # at merge and nothing used to refuse in the direct path.
            named = sorted(
                module for module in unrouted
                if module in stack_plan
                or any(m in explicit for m in modules.get(module, ())))
            if named:
                raise SystemExit(
                    f"--passthrough-unrouted would pass through {named}, but the plan "
                    "explicitly gives them a rung. An explicit rung is an obligation "
                    "(serving_parts.validate_explicit_plan); passing these modules through "
                    "would publish a checkpoint that does not implement its plan. Remove "
                    "them from the plan (or name them PASSTHROUGH) to export the rest.")
            print(f"  --passthrough-unrouted: {message}", flush=True)
            for module in unrouted:
                if module in stack_plan:
                    # A stack is one module with no members in ``plan``: drop
                    # the whole stack and its experts pass through as BF16,
                    # named in ignore by the same rule as any other.
                    del stack_plan[module]
                    continue
                for member in modules.pop(module):
                    del plan[member]
                    passthrough.append(member)
            print(f"  {len(unrouted)} module(s) pass through at source precision; "
                  f"{len(modules)} module(s) remain in the plan", flush=True)
            if not plan and not stack_plan and embedding is None and args.layers != 0:
                # The same refusal as above, re-asked, because the check above
                # ran BEFORE this loop and this loop is another way ``plan``
                # empties.  Without it, --passthrough-unrouted on a model whose
                # every module is unrouted writes the empty ``config_groups``
                # the earlier guard exists to prevent -- and it is the likelier
                # path of the two, since a wholly unrouted architecture is
                # exactly when someone reaches for the flag.  ``--layers 0``
                # is exempt; a smoke bound is not (#391).
                raise SystemExit(
                    f"nothing is left to encode: --passthrough-unrouted passed "
                    f"through all {len(unrouted)} unrouted module(s) and no "
                    "module remains in the plan. The checkpoint would carry an "
                    "empty config_groups and the plugin refuses that at load. "
                    "This architecture has no module the pinned runtime routes "
                    "to a Tessera method: census it first, or pass --layers 0 "
                    "to write a passthrough copy deliberately.")
        elif args.allow_unrouted:
            print(f"  --allow-unrouted: {message}", flush=True)
        else:
            raise SystemExit(
                f"{message}\n\n"
                "This is a fact about the pinned runtime, read from "
                "runtime_contract.json's construction block (contract v"
                f"{load_serving_contract()['contract_version']}), which is generated from the "
                "census receipts under docs/measurements/construction/. Pass "
                "--passthrough-unrouted to export these at source precision (the safe fix), or "
                "--allow-unrouted to write the dead wire anyway as a research artifact -- the "
                "refusal is then stamped into the manifest's serving_gate block.")
    owned = {m for members in modules.values() for m in members}
    assert owned == set(plan)

    # THE GEOMETRY GATE (tessera#377), after the construction gate because it
    # reads the same census entry.  A module's roles are the runtime's output
    # partitions in the runtime's order -- ``sharding.plan_shard`` pairs the
    # two lists by position and refuses a length mismatch -- so the roles are
    # DERIVED from the attested ``output_sizes`` rather than from the tensor
    # names: LFM2's ``short_conv.in_proj`` is ONE checkpoint tensor that the
    # runtime builds as ``MergedColumnParallelLinear(output_sizes=[dim]*3)``,
    # and the one-role container the name rule produced was refused at load.
    # A census that predates the field attests nothing; the roles are then the
    # tensors, as before, and the manifest says the geometry was not checked.
    partitions: dict[str, tuple] = {}
    direct_consumer_costs = {}
    geometry_unattested: list[str] = []
    geometry_passthrough: list[str] = []
    module_axes = {}
    cut_axes: dict[str, str] = {}
    owner_of = construction_owner(src_config)
    for module, members in list(modules.items()):
        axes = {plan_snapshot.entries[m].get("tp_axis") if m in explicit else None for m in members}
        if len(axes) > 1:
            raise SystemExit(f"{module}: members {members} state tp_axis {sorted(map(str, axes))}; one "
                             "vLLM Linear cuts one axis, so every member states the same tp_axis or none does")
        axis, = axes
        module_axes[module] = "column" if module in head_modules else dense_tp_axis(module, axis)
        sizes = attested_partitions(owner_of(module), module, members)
        if sizes is None:
            geometry_unattested.append(module)
        try:
            parts = partition_members(module, members, {m: plan[m][2] for m in members}, sizes,
                                      padding_rows=source_padding_rows(module, members, src_config))
        except ValueError as exc:
            raise SystemExit(
                f"{exc}. The partition list is the pinned runtime's, read from the construction "
                "census (contract.output_partitions); a checkpoint declaring different roles "
                "is refused at load by sharding.plan_shard, so it is refused here instead.")
        if module in head_modules:
            name, = members
            if len(parts) != 1:
                raise SystemExit(f"{name}: the LM head requires one whole-weight role")
            part, = parts
            require_vocab_parallel_axis(name, axis)
            grid, q256, rows, cols = plan[name]
            recipe = served_recipe(grid, q256, scale_group_k=dense_widths.get(name))
            scheme = {"family": family_for(grid), "q256": q256, "rows": part.rows, "columns": cols,
                      "padding_rows": part.padding_rows, "source_rows": part.source_rows}
            try:
                for token, operator in _activation_bindings(dense_activations[name], args.target_platform).items():
                    require_head_admission(
                        dict(scheme, activation_contract=operator), module, grid, (rows, cols), body=recipe.body,
                        plane=recipe.scale_plane, span=recipe.span, window_bits=recipe.window_bits,
                        fit_tp_size=args.fit_tp_size, target_platform=token, runtime_image=args.partition_runtime_image,
                        required_lanes=required_lanes, wire_facts=None)
            except ValueError as exc:
                raise SystemExit(f"{name}: {exc}") from exc
            partitions[module] = parts
            continue
        for part in parts:
            part_grid, _part_q, _part_rows, part_cols = plan[part.tensor]
            if family_for(part_grid) == NVFP4:
                from tessera.serving.scheme import e2m1_shape_reason
                reason = e2m1_shape_reason(part.rows, part_cols)
                if reason is not None:
                    raise SystemExit(f"{module} role {part.role}: {reason}")
        if plan[members[0]][0].name == "E4M3" and members[0] in dense_widths:
            axis = module_axes[module]
        if axis is not None and args.fit_tp_size > 1:
            bindings = _activation_bindings(dense_activations[members[0]], args.target_platform)
            for token, operator in bindings.items():
                require_dense_rank_fit(module, parts, plan, operator, axis, args.fit_tp_size,
                                       target_platform=token, required_lanes=required_lanes, widths=dense_widths)
            if axis != "none":
                cut_axes[module] = axis
        unfit = [part for part in parts
                 if family_for(plan[part.tensor][0]) != NVFP4
                 and part.rows % (plan[part.tensor][0].arity * 32)]
        if unfit:
            # The same shape rule the per-tensor plan applied, re-asked on the
            # row slice the runtime actually builds; the same resolution too.
            named = sorted({part.tensor for part in unfit} & set(explicit))
            if named:
                raise SystemExit(
                    f"{module}: the plan names {named} at a grid whose tuples (grid.arity * 32) "
                    f"do not divide the runtime's output partitions {sizes}; an explicit rung is "
                    "an obligation, so this is refused rather than silently passed through.")
            print(f"  passthrough {module}: output partitions {sizes} are not whole tuples on "
                  "the planned grid", flush=True)
            geometry_passthrough.append(module)
            for m in modules.pop(module):
                del plan[m]
                passthrough.append(m)
            continue
        partitions[module] = parts
        if module.endswith((".indexer.wk_weights_proj", ".kv_b_proj")):
            try:
                from tessera.metadata import direct_consumer_resident_bytes
            except ImportError as exc:
                raise SystemExit(f"{module}: the direct weight consumer needs its runtime adapter") from exc
            direct_consumer_costs[module] = direct_consumer_resident_bytes(
                module, family_for(plan[members[0]][0]), sum(part.rows for part in parts),
                plan[members[0]][3], [(part.role, part.rows) for part in parts])
    if required_lanes and plan_snapshot is not None and plan.keys() - overrides.keys():
        check_lanes(required_lanes, default_grid, args.q256)
    if args.stock_twin is not None:
        for name in plan:
            for operator in _activation_bindings(dense_activations[name]).values():
                if activation_quant_method(operator) != SUPPORTED_QUANT_METHODS[0]:
                    raise SystemExit(f"{name}: --stock-twin cannot execute activation_contract {operator!r}")
        for family in (NVFP4, FP8):
            paths = (selected_heads.get(member, module_of(member)) for members in modules.values()
                     if family_for(plan[members[0]][0]) == family for member in members)
            require_stock_linears(src_config["architectures"], paths, config=src_config,
                                  tensor_names=source_tensor_names, head_modules=head_modules)
    if not plan and not stack_plan and embedding is None and args.layers != 0:
        # The THIRD way ``plan`` empties, and the same refusal as the two
        # above.  The geometry gate runs after both of them, so a module that
        # passed the construction gate can still be demoted here -- for a row
        # slice the runtime builds, not for anything the per-tensor plan could
        # see -- and when it was the last one the export returned normally and
        # wrote the empty ``config_groups`` the plugin refuses at load
        # (``TesseraConfig.from_config``: "a Tessera checkpoint declares its
        # wires in config_groups").  The implicit default is where this bites:
        # a module the plan names explicitly is refused a few lines up,
        # because an explicit rung is an obligation.  ``--layers 0`` stays
        # legal, as it is in both siblings: it is how a passthrough copy is
        # asked for on purpose.  ``--layers N`` for N > 0 does NOT: it is a
        # smoke bound, and #391 reproduced this exact fault through it on the
        # branch that closed #387 -- the exemption was wider than its reason.
        raise SystemExit(
            "nothing is left to encode: the geometry gate passed through "
            f"{len(geometry_passthrough)} module(s) that were still planned, because the "
            "runtime's output partitions are not whole tuples (grid.arity * 32) on the "
            "planned grid, and no module remains in the plan. The "
            "partition list is the pinned runtime's, read from the construction census "
            "(contract.output_partitions), so this is a fact about how the runtime builds these "
            "Linears and not about the checkpoint. The checkpoint would carry an empty "
            "config_groups and the plugin refuses that at load. Plan a grid whose tuples divide "
            "these partitions, or pass --layers 0 to write a passthrough copy deliberately.")
    sliced_modules = sorted(module for module, parts in partitions.items()
                            if any(p.row_offset or p.source_rows != plan[p.tensor][2] for p in parts))
    if sliced_modules and args.stock_twin is not None:
        raise SystemExit(
            f"--stock-twin was given and {len(sliced_modules)} module(s) are merged Linears with "
            f"row-sliced source tensors ({sliced_modules[:4]}...): the twin writes one tensor per role "
            "and this exporter does not reassemble row slices. Export without a twin.")
    if geometry_unattested:
        print(f"  geometry unattested for {len(geometry_unattested)} module(s): the construction "
              "census predates output_sizes (tessera#377); roles declared per source tensor",
              flush=True)
    if sliced_modules:
        print(f"  {len(sliced_modules)} merged module(s) use row-sliced roles for the attested output partitions", flush=True)

    backend = _pricing_backend(args.target_platform)
    admitted = {(family, operator)
                for key in serves_on
                for family, operators_for_family in
                contract["lane_eligibility"]["platforms"][key]["activation_contracts"].items()
                for operator in operators_for_family}
    selections = {module: (family_for(plan[first][0]), dense_activations[first]["activation_contract"])
                  for module, (first, *_) in modules.items() if module not in head_modules}
    selections.update((stack, (record["family"], record["activation_contract"]))
                      for stack, record in stack_plan.items())
    for target, (route, operator) in selections.items():
        family = PAYLOAD_FAMILY_BY_ROUTE[route]
        if (family, operator) in admitted:
            continue
        refusal = (f"{target}: no {backend if is_rdna_pricing_backend(backend) else 'CUDA'} platform "
                   f"in runtime_contract.json admits activation_contract {operator!r} for {family}")
        if not args.allow_unserveable:
            raise SystemExit(f"{refusal}. Pass --allow-unserveable to record this override.")
        gate_overrides.append({"target": target, "activation_contract": operator, "refusal": refusal})

    cache_unit_names = {ActivationSource.unit_name(unit["tensor"])
                        for record in stack_plan.values() for unit in record["units"]}
    if args.dense_cache is not None and cache_unit_names and args.cached_expert_units is None:
        raise SystemExit("--dense-cache requires --cached-expert-units for the planned experts")
    if args.cached_expert_units is not None and not cache_unit_names:
        raise SystemExit("--cached-expert-units requires a nonempty explicit expert stack plan")
    optional_units = set()
    if args.cached_units is not None:
        padded = sorted(module for module, parts in partitions.items() if any(p.padding_rows for p in parts))
        if padded:
            raise SystemExit(f"--cached-units cannot adopt unpadded NoPE source wires: {padded}")
        cache_unit_names.update(dense_role_unit_key(part, plan[part.tensor][2])
                                for parts in partitions.values() for part in parts)
        if embedding is not None:
            # Dense/expert bundles that predate embedding intake encode it fresh.
            if cache_unit_names:
                optional_units.add(embedding.owner)
            else:
                cache_unit_names.add(embedding.owner)
    cache_scope = "cached_units" if args.cached_units is not None else "cached_expert_units"
    if cache_path is not None and not cache_unit_names:
        raise SystemExit("cached export requires a nonempty planned unit roster")
    if cached_export and args.out.exists():
        raise SystemExit("cached export requires a fresh output directory")
    scale_selections = {name: _activation_bindings(fields) for name, fields in dense_activations.items()}
    scale_free = {module_of(member) for members in modules.values() for member in members
                  if not requires_input_global_scale(scale_selections[member])}
    scale_free.update(module_of(unit["tensor"]) for spec in stack_plan.values()
                      if not requires_input_global_scale(_activation_bindings(spec)) for unit in spec["units"])
    omitted_scales = {name + ".input_global_scale" for name in scale_free}
    input_scales, input_scales_sha256 = read_input_scales(args.input_scales, omitted=omitted_scales)
    embedding_scale = None
    if embedding and embedding.structure == "tied_vocab" and requires_input_global_scale(embedding.operator):
        key = embedding.owner + ".input_global_scale"
        if key not in input_scales:
            raise SystemExit(f"--input-scales lacks {key}")
        embedding_scale = shared_input_global_scale([input_scales[key]], [key])
    # Read the whole plan before a partition narrows it, so that every part declares one minor.
    declared_minor = planned_schema_minor(args.window_source, [
        *((plan[name][0], dense_widths.get(name)) for name in plan),
        *((record["grid"], unit.get("scale_group_k")) for record in stack_plan.values() for unit in record["units"])])
    scale_modules = modules
    if args.partition:
        index, count = args.partition
        owns = lambda name: partition_owner(name, count) == index
        # Donor checks cover all planned slices. Each worker writes only its own modules.
        scale_modules = {m: members for m, members in modules.items()
                         if owns(m) or (args.cached_units and m in sliced_modules)}
    dense_input_scales = validate_nvfp4_dense_input_scales(
        scale_modules, plan, input_scales, args.input_scales, operators=scale_selections)
    slice_scales = {}
    if args.cached_units:
        slice_scales = {dense_role_unit_key(p, plan[p.tensor][2]): dense_input_scales.get(m)
                        for m in sliced_modules for p in partitions[m]
                        if dense_role_name(p, plan[p.tensor][2]) != p.tensor}
    partition_record = None
    source_digest_cache = None
    if args.source_digest_cache is not None:
        if not args.partition and cache_path is None and not dense_phase:
            raise SystemExit("--source-digest-cache requires cached units or a partition source stamp")
        from tessera.source_digest_cache import SourceDigestCache
        try:
            source_digest_cache = SourceDigestCache(args.source_digest_cache, source=args.src)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    cached_manifest = cached_manifest_sha256 = dense_document = None
    if cache_path is not None:
        from tessera.cached_unit import read_manifest_snapshot
        cached_manifest, cached_manifest_sha256 = read_manifest_snapshot(
            cache_path, expected_sha256=args.cached_units_sha256)
        manifest_trust = ("pinned" if args.cached_units_sha256 else
                          "allow_manifest_producers" if args.allow_manifest_producers else "unpinned")
    if args.dense_cache is not None:
        from tessera.cached_unit import CACHE_SCHEMA, read_manifest
        if args.dense_cache.name != "manifest.json" or args.dense_cache.is_symlink():
            raise ValueError("--dense-cache requires the published manifest.json")
        dense_document = read_manifest(args.dense_cache)
        if not isinstance(dense_document, dict) or dense_document.get("schema") != CACHE_SCHEMA:
            raise ValueError("--dense-cache requires a local dense role cache")
    def binds_sha256(document):
        """Whether a cache binds its source by sha256; its bundle refuses a malformed one."""
        source = document.get("source") if isinstance(document, dict) else None
        return not isinstance(source, dict) or stamps_sha256(source)

    # Each cache is proved in the mode it records, and a release proves nothing by
    # size (tessera#3157). The run stamps its own source by sha256 when a release
    # or any cache needs that; the mode is sealed in a part's options.
    caches = [document for document in (cached_manifest, dense_document) if document is not None]
    release = args.verify_digests
    if release and not all(map(binds_sha256, caches)):
        raise SystemExit("--verify-digests: a release export needs caches bound by sha256, and a "
                         "cache given here binds its source by size")
    args.verify_digests = release or any(map(binds_sha256, caches))
    if not args.verify_digests:
        source_digest_cache = None  # it serves sha256 digests, and a size stamp takes none
    # The pass that stamps the source binds each shard it read; the export reads it there.
    fresh_shards = ShardDigests(source_digest_cache) if args.partition or cached_export or release else None

    def bind_sizes(files):
        """A size stamp reads no payload: record each shard's file identity once anyway, so a
        source replaced after it was stamped is refused when it is read (tessera#3157)."""
        for shard, size in files.items():
            path = args.src / shard
            if path in fresh_shards.stamps:
                continue
            with path.open("rb") as handle:
                status = os.fstat(handle.fileno())
            if not stat.S_ISREG(status.st_mode) or status.st_size != size:
                raise ValueError(f"source changed during export: {path}")
            fresh_shards.stamps[path] = _file_identity(status)
    if args.partition:
        options = {key: value for key, value in vars(args).items()
                   if key not in {"src", "out", "partition", "partition_runtime_image",
                                  "device", "stock_twin", "plan_json", "hessian", "hout_diags", "input_scales",
                                  "cached_expert_units", "cached_units", "priced_inputs", "priced_inputs_sha256",
                                  "cached_units_sha256", "allow_manifest_producers",
                                  "encode_dense_only", "dense_cache",
                                  "research_selected_moe_json", "cached_producer_package",
                                  # How fast the intake ran and where H identity came
                                  # from change no accepted byte; they are receipt
                                  # fields (hessian_identity below), not identity.
                                  "cached_hessian_identity", "cached_intake_threads",
                                  "cached_intake_window_bytes",
                                  # Where shard digests may be reused from changes no
                                  # stamped digest; the receipt records how each was taken.
                                  "source_digest_cache",
                                  # A location, which differs per checkout; its
                                  # content digest is recorded below instead.
                                  "producer_authority",
                                  # The effective value is sealed below, only where it differs.
                                  "routed_ldlq_sigma"}}
        if routed_activation is not activation:
            options["routed_ldlq_sigma"] = routed_activation.ldlq_sigma
        if research_execution is not None:
            options["research_selected_moe"] = research_execution.record()
        if priced_inputs is not None:
            options["priced_inputs_sha256"] = priced_inputs.sha256
        options["native_libraries"] = {stack: spec["native_library"] for stack, spec in stack_plan.items()}
        options["plan"] = plan_snapshot.published() if plan_snapshot is not None else None
        options["plan_schema"] = plan_snapshot.schema if plan_snapshot is not None else None
        options["plan_sha256"] = plan_snapshot.sha256 if plan_snapshot is not None else None
        # The authority file's digest also binds the canonical capture it
        # defines: the file is self-contained and ``producer_authority.load``
        # executes those bytes, keyed by this same digest.  The input-scales
        # and cached-manifest digests are the snapshots' instead: the same
        # bytes the roles and bundle consume, not a second read of a mutable
        # path.
        for key in ("hessian", "producer_authority"):
            path = getattr(args, key)
            options[key + "_sha256"] = sha256_file(path) if path else None
        if args.hout_diags is not None:
            options["hout_diag_sha256"] = activation.config_block(seal=args.verify_digests)["hout_diag_sha256"]
        options["input_scales_sha256"] = input_scales_sha256
        if cache_path is not None:
            options[cache_scope + "_sha256"] = cached_manifest_sha256
            options[cache_scope + "_trust"] = manifest_trust
        if args.window_source == WINDOW_SOURCE_GAUSSIAN:
            del options["window_source"]
        if default_threshold:
            del options["window_source_kurtosis_threshold"]
        # The manifest write at the end of the run serializes these; check
        # them now, before the source shards hash or one unit encodes.
        try:
            require_json(options, "export_partition.identity.options")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        selected = sorted(name for names in shards.values() for name in names if owns(name))
        if not selected:
            raise SystemExit(f"partition {index}/{count} owns no source tensors")
        # Stamp only the shards this part reads tensors from (tessera#495): the
        # merge proves each stamp against its one pass over the whole source.
        read_shards = sorted(shard for shard, names in shards.items() if any(map(owns, names)))
        from tessera.encoder_identity import encoder_fixture_id
        # Build the per-process encoder identity memo on a helper thread while
        # the shards hash (tessera#499). The call below takes the memo, or
        # waits on the build's lock; if the helper failed, the memo is empty
        # and that call rebuilds and raises the refusal itself.
        import threading
        threading.Thread(target=_warm_encoder_fixture_id, args=(encoder_fixture_id,),
                         name="encoder-fixture-id", daemon=True).start()
        # The identity hashes the CODE the exporter runs from -- the checkout
        # (its src/ and experiments/ trees, tessera#499) or the installed
        # holder (the package, #691 item 4). Living in src/tessera/, two
        # parents up is the checkout root only from a checkout; from an
        # installed wheel it is lib/python3.x, so the root is derived, not
        # counted.
        identity = export_identity(args.src, options, args.partition_runtime_image,
                                   exporter_code_root(), shards=read_shards,
                                   digest_cache=fresh_shards or source_digest_cache,
                                   verify_digests=args.verify_digests)
        if producer_receipt is not None:
            # The receipt rides INSIDE the identity: the merge's exact
            # comparison then refuses joins across producers, and joins
            # across a part written before receipts existed.  No schema
            # bypass, no compatibility shim, no waiver.
            identity["producer"] = producer_receipt
        if not args.verify_digests:
            bind_sizes(identity["source"]["files"])
        identity["encoder_fixture_id"] = encoder_fixture_id().hex()
        partition_record = {"schema": PART_SCHEMA, "index": index, "count": count,
                            "identity": identity, "source_tensors": selected}
        try:
            require_json(partition_record, "export_partition")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        shards = {shard: [name for name in names if owns(name)] for shard, names in shards.items()}
        shards = {shard: names for shard, names in shards.items() if names}
        # Planning and the construction gate above see the same complete plan
        # on every worker. Only execution is partitioned, at whole-layer ownership.
        plan = {name: value for name, value in plan.items() if owns(name)}
        modules = {name: members for name, members in modules.items() if owns(name)}
        stack_plan = {name: value for name, value in stack_plan.items() if owns(name)}
        shapes = {name: shape for name, shape in shapes.items() if owns(name)}
        expert_shapes = {name: shape for name, shape in expert_shapes.items() if owns(name)}
        routed_shapes = {name: shape for name, shape in routed_shapes.items() if owns(name)}
        passthrough = [name for name in passthrough if owns(name)]
        if embedding is not None and not owns(embedding.weight_name):
            embedding = None
        print(f"partition {index}/{count}: {len(selected)} source tensors, "
              f"{len(stack_plan)} routed stacks, {len(modules)} dense modules", flush=True)

    cached_units = None
    historical_producer = None
    cached_identity = None
    dense_cache = None
    if cached_export or release:
        from tessera.cached_unit import CACHE_SCHEMA, CachedUnitBundle, read_manifest
        from tessera.serving_parts import source_identity
        if source_snapshot is not None:
            source_snapshot.require_unchanged()
            source = source_identity(args.src, digest_cache=fresh_shards or source_digest_cache,
                                     snapshot=source_snapshot, verify_digests=args.verify_digests)
            source_snapshot.require_unchanged()
        else:
            source = partition_record["identity"]["source"]
        if not args.verify_digests:
            bind_sizes(source["files"])
        if hashlib.sha256(src_config_bytes).hexdigest() != source["config_sha256"]:
            raise ValueError("source changed during export: config.json")
        inventory = {tensor: shard for shard, names in shards.items() for tensor in names}
        expected_inventory = source["tensors"]
        if args.partition:
            expected_inventory = {name: shard for name, shard in expected_inventory.items()
                                  if partition_owner(name, count) == index}
        if inventory != expected_inventory or len(inventory) != sum(map(len, shards.values())):
            raise ValueError("planned source inventory differs from the sealed tensor-to-shard map")

    # The export owns these sidecars even when a source shard carries an older value.
    source_scales = {wire_input_scale_key(module + ".wire_bytes") for module in modules}
    source_scales.update(source_input_scale_key(unit["tensor"]) for spec in stack_plan.values()
                         for unit in spec["units"])
    encoded = set(plan) | {unit["source_tensor"] for spec in stack_plan.values() for unit in spec["units"]}
    if embedding is not None:
        encoded.add(embedding.weight_name)
    companions = {}
    for name in encoded & source_weights.keys():
        key, other, _ = source_weights[name]
        source_scales.add(key)
        if (cached_export or release) and other and (not args.encode_dense_only or name in plan):
            companions.setdefault(inventory[name], set()).add(other)
    plane_digests = {}

    def read_weight(handle, name, open_source):
        weight = handle.get_tensor(name)
        if name not in encoded:
            return weight
        if name not in source_weights:
            if weight.dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn):
                raise ValueError(f"{name}: missing source scale")
            return read_source_weight(weight)
        key, other, spec = source_weights[name]
        if other is None:
            scale = handle.get_tensor(key)
        else:
            with open_source(other) as scale_handle:
                scale = scale_handle.get_tensor(key)
        if cached_export and args.verify_digests:
            plane_digests[name] = source_plane_digest(weight, scale, spec)
        return read_source_weight(weight, scale, spec)

    def input_identity(producer, weight, name, unit, grid, q256, *, verify_digests, **kwargs):
        key = unit["source_tensor"] if unit is not None else name
        # An internal identity binds no source plane digest either (tessera#3157).
        digest = plane_digests[key] if key in source_weights and verify_digests else None
        # The embedding keeps the Gaussian table: embedding_export takes no source.
        is_embed = embedding is not None and name == embedding.weight_name
        source = None if is_embed else args.window_source
        threshold = None if is_embed else args.window_source_kurtosis_threshold
        return cached_input_identity(producer, weight, name, unit, grid, q256, source_plane_sha256=digest,
                                     verify_digests=verify_digests, window_source=source,
                                     window_source_kurtosis_threshold=threshold, **kwargs)

    def cache_source(document):
        """The run's source identity in the mode ``document`` records (tessera#3157)."""
        return source if binds_sha256(document) or not stamps_sha256(source) else bound_by_size(source, args.src)

    sharded_source = len(shards) > 1
    shards = {shard: kept for shard, names in shards.items()
              if (kept := [name for name in names if name not in source_scales])}
    if dense_phase:
        roles_by_tensor = {}
        dense_keys = set()
        for module, parts in partitions.items():
            for part in parts:
                key = dense_cache_key(part)
                if key in dense_keys:
                    raise ValueError(f"duplicate dense cache role: {key}")
                dense_keys.add(key)
                roles_by_tensor.setdefault(part.tensor, []).append((module, part))
        if not dense_keys:
            raise SystemExit("dense cache requires a nonempty dense role plan")
        binding = {"plan_sha256": plan_snapshot.sha256 if plan_snapshot is not None else None,
                   "input_scales_sha256": input_scales_sha256, "layers": args.layers,
                   "default_grid": default_grid.name, "default_q256": args.q256}
        dense_digests = binds_sha256(dense_document) if dense_document is not None else args.verify_digests
        dense_identity = CachedUnitIdentity(
            functools.partial(input_identity, None, verify_digests=dense_digests),
            activation, mode=args.cached_hessian_identity, verify_digests=dense_digests)

        def identity_for(weight, module, part, grid, q256):
            total_rows = plan[part.tensor][2]
            name = dense_role_name(part, total_rows)
            rslice = _dense_hout_slice(part, total_rows, activation)
            identity = dense_identity(weight, part.tensor, None, grid, q256,
                                      row_slice=rslice, parent_rows=total_rows,
                                      scale_group_k=dense_widths.get(part.tensor),
                                      scale_plane=ScalePlaneKind.MX if grid.name == "E4M3" and part.tensor in dense_widths else None)
            return dict(identity, unit=dense_cache_key(part), export_inputs=binding,
                        dense_role={"module": module, "role": part.role, "tensor": part.tensor,
                                    "wire_unit_id": name, "row_offset": part.row_offset,
                                    "source_rows": part.source_rows, "padding_rows": part.padding_rows})

        if dense_document is not None:
            dense_cache = CachedUnitBundle(dense_document, args.dense_cache.parent, dense_keys,
                                           cache_source(dense_document))
    if cache_path is not None:
        cached_units = CachedUnitBundle(cached_manifest,
                                        cache_path.parent, cache_unit_names, cache_source(cached_manifest),
                                        optional_units=optional_units,
                                        encoder_source_proof_mode=args.cached_encoder_source_proof_mode,
                                        authority=producer_authority)
        if cached_units.producer_packages:
            if not (args.cached_units_sha256 or args.allow_manifest_producers):
                raise SystemExit("To run producers from the cache manifest, supply --cached-units-sha256 "
                                 "or explicitly trust the manifest with --allow-manifest-producers")
            if args.cached_producer_package is not None:
                raise SystemExit("rooted cached units bind their exact producers; omit global cached-producer flags")
            from tessera.cached_unit import ProducerCachedUnitIdentities
            from tessera.historical_producer import load_historical_producer
            # Keep dynamic package reads out of cached_unit and the conftest import graph.
            producers = {seal: load_historical_producer(Path(bound["path"]), bound["sha256"])
                         for seal, bound in cached_units.producer_packages.items()}
            identities = functools.partial(
                ProducerCachedUnitIdentities, cached_units, producers,
                functools.partial(input_identity, verify_digests=binds_sha256(cached_manifest)))
        else:
            if args.cached_producer_package is not None:
                from tessera.historical_producer import load_historical_producer
                historical_producer = load_historical_producer(
                    args.cached_producer_package, args.cached_producer_source_sha256)
            identities = functools.partial(CachedUnitIdentity, functools.partial(
                input_identity, historical_producer, verify_digests=binds_sha256(cached_manifest)))
        identities = functools.partial(identities, mode=args.cached_hessian_identity,
                                       verify_digests=binds_sha256(cached_manifest))
        # A committed identity keeps the settings of the first unit it witnesses, so
        # dense and routed units at two sigmas each need their own (tessera#3184).
        # --cached-expert-units verifies routed experts only.
        cached_identity = identities(activation if args.cached_units else routed_activation)
        routed_cached_identity = (identities(routed_activation)
                                  if args.cached_units and routed_activation is not activation
                                  else cached_identity)

    # Check the donor values from the same snapshot as the partition digest.
    if cached_units is not None:
        cached_units.require_served_scales(input_scales, omitted=omitted_scales, slice_scales=slice_scales)
    if priced_inputs is not None:
        priced_inputs.require(activation, input_scales, omitted=omitted_scales)
    routed_input_scales = validate_nvfp4_routed_input_scales(
        stack_plan, input_scales, args.input_scales)

    def staged(order, **kwargs):
        """The source shards, each staged against its stamp (tessera#3157)."""
        if release:
            # A release reads each shard again, through the descriptor it serves.
            return VerifiedShards(args.src, source["files"], inspected_shapes, order, stamp=_payload_sha256, **kwargs)
        stamps = {shard: fresh_shards.stamps[args.src / shard] for shard in source["files"]}
        return VerifiedShards(args.src, stamps, inspected_shapes, order, stamp=_identity_stamp, **kwargs)

    if args.encode_dense_only:
        write_dense_cache(resources, args, shards, roles_by_tensor, plan, source, source_snapshot,
                          staged, identity_for, activation, read=read_weight, companions=companions)
        return

    twin = args.stock_twin
    claim_export_outputs(resources, args.out, twin, fresh=cached_export)
    if not cached_export:
        for folder in (args.out,) if twin is None else (args.out, twin):
            opposite = folder / (STOCK_TWIN_MANIFEST_NAME if folder == args.out else WIRE_MANIFEST_NAME)
            if opposite.exists() or opposite.is_symlink():
                raise SystemExit(f"{opposite} belongs to the opposite export role; use a fresh output directory")
            # A single shard can replace its own file by atomic rename.
            replaceable = set(shards) if not sharded_source and not args.partition else set()
            index = folder / "model.safetensors.index.json"
            if (folder == args.out and replaceable and (modules or stack_plan or embedding)
                    and _replaceable_sidecar(folder, index, replaceable)):
                replaceable.add(SIDECAR_NAME)
            if (folder.samefile(args.src) or index.is_symlink()
                    or (index.exists() and SIDECAR_NAME not in replaceable)
                    or any(path.name not in replaceable for path in checkpoint_files(folder, "*.safetensors"))):
                raise SystemExit(f"existing checkpoint in {folder}; use a fresh output directory")
    # A cached export and every release read each source shard through its stamp (tessera#3157).
    verified = (staged(sorted(shards), ahead_bytes=args.cached_intake_window_bytes, companions=companions)
                if cached_export or release else None)
    if verified is not None:
        resources.callback(verified.close)

    def open_shard(shard):
        if verified is not None:
            return verified.open(shard)
        if fresh_shards is not None:
            return fresh_shards.open(args.src / shard)
        return safe_open(str(args.src / shard), framework="pt")

    open_scale = verified.open_staged if verified is not None else open_shard

    started = time.time()
    new_weight_map: dict[str, str] = {}
    twin_weight_map: dict[str, str] = {}
    config_groups: dict[str, dict] = {}
    units: dict[str, dict] = {}
    module_records: dict[str, dict] = {}
    twin_modules: dict[str, list[str]] = {NVFP4: [], FP8: [], BF16: []}
    twin_records: dict[str, dict] = {}
    # No seed: every ignored module is named from the tensor that was passed
    # through (the loop below), under whatever layout the checkpoint has; a
    # hard-coded ``model.embed_tokens`` named a module a nested checkpoint does
    # not have and said nothing about the one it does (#139).
    ignore: list[str] = []
    passthrough_bytes = 0
    host_pinned_modules: dict[str, dict] = {}
    vocab_tensors: dict[str, tuple[int, int, int]] = {}
    weights_cache: dict[str, torch.Tensor] = {}
    done = 0
    total = sum(len(partitions[m]) for m in modules)      # roles, not tensors; this worker's share

    # THE EXPERT WORK LIST, keyed by the SOURCE tensor so the encode happens
    # where the tensor is read: one layer's experts span four shards on
    # GLM-5.3-Flash, and holding a stack's 864 source tensors until the last
    # one arrives is 13.8 GB of BF16 for no reason.  The wire tensor is written
    # into the same shard its source came from; the two GROUP strides are the
    # maxima over every blob and are therefore known only at the end, which is
    # exactly when ``config.json`` is written.
    expert_units: dict[str, list[dict]] = {}
    for stack, record in stack_plan.items():
        for unit in expert_work_units(stack, record):
            expert_units.setdefault(unit["source_tensor"], []).append(unit)
    # An unbacked operator has empty attested_by only under --allow-unserveable.
    # Reader-only admission and mixed rungs can also lack a serving cell.
    moe_records = {stack: {"family": record["family"], "activation_contract": record["activation_contract"],
                           **({"activation_operators": record["activation_operators"]} if "activation_operators" in record else {}),
                           "grid": record["grid"].name,
                           "q256": record["q256"], "experts": record["experts"],
                           "expert_ids": record["expert_ids"],
                           "expert_classes": record["expert_classes"],
                           "attested_by": [
                               cell["id"] for cell in attested_cells(
                                   PAYLOAD_FAMILY_BY_ROUTE[record["family"]],
                                   STRUCTURE_ROUTED_MOE, platforms=serves_on,
                                   activation_contract=record["activation_contract"])
                               if cell_covers_rung(
                                   cell, int(record["q256"]),
                                   format_entry(PAYLOAD_FAMILY_BY_ROUTE[record["family"]]))],
                           "source_layout": record["source_layout"], "native_library": record["native_library"],
                           "hidden_size": record["hidden_size"],
                           "intermediate_size": record["intermediate_size"],
                           "roles": [], "container_bytes": 0, "wire_bytes": 0,
                           "resident_bytes_resident_mode": 0,
                           "group_blob_bytes": {g: [] for g in MOE_GROUPS},
                           # Each unit's verified wire layout (rates, window
                           # bits), kept for the per-rank fit block and popped
                           # before the record is written: it is not manifest
                           # content, and the rates alone would dwarf it.
                           "unit_layouts": [],
                           "rows": sum(g["rows"] for g in record["groups"].values()),
                           "cols": record["hidden_size"]}
                   for stack, record in stack_plan.items()}
    for stack, record in stack_plan.items():
        if "unit_q256" in record:
            moe_records[stack]["attested_by"] = []
    moe_total = sum(len(units) for units in expert_units.values())
    moe_done = 0

    # A fused dense module is ready after its last source shard. Use the same
    # order for blob read-ahead and for publication, including cross-shard fusions.
    tensor_shards = {name: shard for shard, names in shards.items() for name in names}
    ready_modules = {}
    for module, members in modules.items():
        last = max(tensor_shards[name] for name in members)
        ready_modules.setdefault(last, []).append(module)

    intake = None
    cached_embedding = embedding is not None and cached_units is not None and embedding.owner in cached_units.units
    if cached_units is not None and (expert_units or (args.cached_units and modules) or cached_embedding):
        from tessera.export import ExportedUnit

        def producer_for(key):
            return cached_identity.producer_for(key) if cached_units.producer_packages else historical_producer

        def intake_unit(handle, shard, name, unit):
            if shard is None:
                return cached_units.read_observed(unit)
            stack_spec = stack_plan[unit["stack"]]
            unit_grid, unit_q256 = stack_spec["grid"], expert_unit_q256(stack_spec, unit)
            source_weight = packed_expert_weight(read_weight(handle, name, open_scale), unit)
            k = unit.get("scale_group_k")
            recipe = served_recipe(unit_grid, unit_q256, STRUCTURE_ROUTED_MOE, scale_group_k=k)
            expected = routed_cached_identity(source_weight, unit["tensor"], unit, unit_grid, unit_q256,
                                              scale_group_k=k, scale_plane=recipe.scale_plane if k is not None else None)
            cached_blob, cache_record, observed = cached_units.read_observed(expected["unit"])
            accepted = _accept_cached_unit(cached_blob, cache_record, expected, producer_for(expected["unit"]), observed)
            exported = ExportedUnit(unit["tensor"], accepted.blob, unit["rows"], unit["cols"],
                                    unit_q256, accepted.wire_bytes)
            tables = {}
            return _frame_expert(unit, exported, tables, observed), cache_record, tables

        def intake_estimate(unit):
            if isinstance(unit, str):
                return cached_units.units[unit]["blob_bytes"]
            record = cached_units.units[ActivationSource.unit_name(unit["tensor"])]
            item_size = 4 if unit["source_tensor"] in source_weights else 2
            return 3 * int(record["blob_bytes"]) + item_size * int(unit["rows"]) * int(unit["cols"])

        threads = (default_intake_threads() if args.cached_intake_threads is None
                   else args.cached_intake_threads)
        tasks = []
        for shard, names in sorted(shards.items()):
            for name in names:
                if cached_embedding and name == embedding.weight_name:
                    tasks.append((None, name, embedding.owner))
                elif name not in plan:
                    tasks.extend((shard, name, unit) for unit in expert_units.get(name, ()))
            if args.cached_units:
                for module in ready_modules.get(shard, ()):
                    for part in partitions[module]:
                        key = dense_role_unit_key(part, plan[part.tensor][2])
                        tasks.append((None, part.tensor, key))
        intake = CachedExpertIntake(open_shard, tasks, intake_unit, threads=threads,
                                    window_units=4 * threads, window_bytes=args.cached_intake_window_bytes,
                                    estimate=intake_estimate)
        print(f"cached unit intake: {len(intake.tasks)} units on {threads} thread(s), "
              f"window {intake.window_units} units / {intake.window_bytes >> 20} MiB, "
              f"Hessian identity {cached_identity.established}", flush=True)
        resources.callback(intake.close)
        intake.prime()

    def encode_joined(members):
        """One join key's encodes through the lifted owner; main supplies the
        run's plan, activation, device and verify flag, and collects the
        effective widths the manifest records."""
        return fresh_joined_encode(
            members, stack_plan=stack_plan, activation=routed_activation,
            device=args.device, no_verify=args.no_verify,
            batch_observed=encode_batch_observed, shared_tables=shared_tables, window_source=args.window_source,
            window_source_kurtosis_threshold=args.window_source_kurtosis_threshold)

    if args.encode_batch > 1:
        print(f"joined expert encode: {args.encode_batch} units per trellis call", flush=True)
    # THE EFFECTIVE WIDTHS, as evidence: the planner groups by join key
    # across source names within each shard, so the observed width of a call
    # is min(batch, that key's units in the shard).  The manifest records
    # what actually ran; a width-16 throughput claim cites these, never the
    # requested knob alone.
    encode_batch_observed: list[int] = []
    # sha256 hex -> table, one entry per distinct table the stripped wires name.
    shared_tables = {}
    # Shards publish behind the loop, and a release part's output digests are
    # taken there, once each (tessera#3157).
    shard_writer = resources.enter_context(AsyncShardWriter(
        sha256=release or partition_record is not None and args.verify_digests))
    for shard, names in sorted(shards.items()):
        shard_payload: dict[str, torch.Tensor] = {}
        twin_payload: dict[str, torch.Tensor] = {}
        with open_shard(shard) as handle:
            joined = None
            if args.encode_batch > 1 and intake is None and cached_units is None:
                joined = JoinedExpertEncode(
                    handle, fresh_expert_units(names, plan, expert_units),
                    args.encode_batch, encode_joined, read=lambda name: read_weight(handle, name, open_scale))
            for name in names:
                # The intake reads its own source slices through its shared
                # handle; the loop does not stage a tensor it never touches.
                if intake is not None and name in expert_units:
                    tensor = None
                elif joined is not None:
                    tensor = joined.source(name)
                else:
                    tensor = read_weight(handle, name, open_scale)
                # The legacy MTP draft allocates both source-sized tables even
                # when the target head uses a wire.
                vocab_table = (name in selected_heads or is_lm_head_weight(name)
                               or is_embedding_weight(name) or name.endswith("embed_tokens.weight"))
                if vocab_table and tensor.dim() == 2:
                    vocab_tensors[name] = (*tensor.shape, tensor.element_size())
                if embedding is not None and name == embedding.weight_name:
                    module = module_of(name)
                    try:
                        if embedding_k is not None:
                            blob, scheme, record, reference = _encode_mx_vocab(
                                tensor.to(args.device), embedding, embedding_k, fit_tp=args.fit_tp_size,
                                verify=not args.no_verify, shared_tables=shared_tables)
                        elif cached_embedding:
                            producer = producer_for(embedding.owner)
                            mcw1 = getattr(embedding, "body", None) == "MCW1"
                            if mcw1:
                                derive = mcw1_input_identity if producer is None else producer.mcw1_identity
                                if derive is None:
                                    raise SystemExit(f"{name}: the producer that wrote this cached unit has no "
                                                     "MCW1 identity, so it cannot have written an MCW1 unit")
                                expected = derive(tensor, name, embedding.recipe,
                                                  verify_digests=binds_sha256(cached_manifest))
                            else:
                                expected = input_identity(producer, tensor, name, None, embedding.grid, embedding.q256,
                                                          verify_digests=binds_sha256(cached_manifest))
                            raw, receipt, observed = intake.take(None, name, embedding.owner)
                            accepted = _accept_cached_unit(raw, receipt, expected, producer, observed)
                            exported = raw if mcw1 else ExportedUnit(
                                name, raw, *tensor.shape, embedding.q256, accepted.wire_bytes)
                            blob, scheme, record, reference = pack_embedding(
                                exported, embedding, verify_decode=not args.no_verify,
                                fit_tp=args.fit_tp_size, stock_twin=twin is not None, shared_tables=shared_tables)
                            record["roles"][0]["cached_blob_sha256"] = receipt["blob_sha256"]
                            del accepted, raw, exported, observed
                        else:
                            blob, scheme, record, reference = encode_embedding(
                                tensor.to(args.device), embedding, verify=not args.no_verify,
                                fit_tp=args.fit_tp_size, stock_twin=twin is not None, input_global_scale=embedding_scale,
                                shared_tables=shared_tables)
                    except GrammarError as exc:
                        raise SystemExit(f"{embedding.weight_name}: {exc}") from exc
                    shard_payload[module + ".wire_bytes"] = blob
                    if embedding_scale is not None:
                        shard_payload[module + ".trellis_input_global_scale"] = torch.tensor(embedding_scale, dtype=torch.float32)
                        record["input_global_scale"] = embedding_scale
                    module_records[module] = record
                    units[name], = record["roles"]
                    config_groups[f"tessera_{module.replace('.', '_')}"] = {
                        "format": "TESSERA", "targets": [module], "scheme": scheme}
                    if twin is not None:
                        twin_payload[name] = reference
                        twin_modules[BF16].append(module)
                        twin_records[module] = {"family": BF16, "members": [module],
                                                "resident_bytes": reference.nbytes}
                elif name in plan:
                    weights_cache[name] = tensor
                elif name in expert_units:
                    for unit in expert_units[name]:
                        stack_spec = stack_plan[unit["stack"]]
                        unit_grid, unit_q256 = stack_spec["grid"], expert_unit_q256(stack_spec, unit)
                        unit_recipe = served_recipe(unit_grid, unit_q256, STRUCTURE_ROUTED_MOE,
                                                    scale_group_k=unit.get("scale_group_k"))
                        source_weight = None
                        if intake is not None:
                            framed, cache_record, tables = intake.take(shard, name, unit)
                            shared_tables.update(tables)
                            exported, blob, payload, own_global, unit_manifest, table_sha256 = framed
                        elif joined is not None:
                            (exported, blob, payload, own_global,
                             unit_manifest, table_sha256) = joined.take(name, unit, tensor)
                        elif cached_units is None:
                            source_weight = packed_expert_weight(tensor, unit)
                            weight = source_weight.to(args.device, torch.float32).contiguous()
                            # Same call as the dense path: a missing Hessian key
                            # must refuse rather than fall through to RTN.
                            extra = ({} if routed_activation is None else routed_activation.for_unit(
                                unit["tensor"], weight.shape[1], args.device,
                                scale_plane=unit_recipe.scale_plane))
                            exported, unit_artifact_, _forests = encode_linear_planes(
                                weight, grid=unit_grid, q256=unit_q256, scale_group_k=unit.get("scale_group_k"),
                                body=unit_recipe.body, span=unit_recipe.span,
                                scale_plane=unit_recipe.scale_plane, window_bits=unit_recipe.window_bits,
                                window_seed=unit_recipe.window_seed, window_sigma=unit_recipe.window_sigma,
                                channel_sigma=unit_recipe.channel_sigma, window_source=args.window_source,
                                window_source_kurtosis_threshold=args.window_source_kurtosis_threshold,
                                name=unit["tensor"], verify=not args.no_verify, **extra)
                            extra.clear()
                            (exported, blob, payload, own_global,
                             unit_manifest, table_sha256) = _frame_expert(unit, exported, shared_tables)
                            del weight, unit_artifact_, _forests
                        # ONE container per expert PROJECTION -- the granularity of
                        # the runtime's shard ids and of
                        # ``scheme.expert_role_declarations``.  A packed physical
                        # tensor may supply several such logical projections.
                        shard_payload[unit["wire"]] = payload
                        stack_record = moe_records[unit["stack"]]
                        stack_record["group_blob_bytes"][unit["group"]].append(len(blob))
                        stack_record["container_bytes"] += len(blob)
                        stack_record["wire_bytes"] += exported.exact_bytes
                        expert_scale = {}
                        if unit["wire"] in routed_input_scales:
                            # THE A-SIDE SCALE, PER EXPERT PROJECTION (tessera#492).
                            # Validated before encoding by ``validate_nvfp4_routed_input_scales``;
                            # the loop consumes that exact resolved ``(scale_key, a_scale)``.
                            scale_key, a_scale = routed_input_scales[unit["wire"]]
                            shard_payload[scale_key] = torch.tensor([a_scale], dtype=torch.float32)
                            expert_scale = {"input_global_scale": a_scale}
                        if unit_manifest.body_recipe and unit_manifest.body_recipe == identity_v1_recipe()["body_recipe"]:
                            expert_scale["attested_wire"] = [attested_wire(
                                unit_manifest.body_recipe, unit_q256, identity_v1_recipe)]
                        layout = {
                            "expert": unit["storage_expert"], "group": unit["group"], "projection": unit["projection"],
                            "rows": int(unit_manifest.geometry.rows),
                            "cols": int(unit_manifest.geometry.columns),
                            "rates": tuple(int(r) for r in unit_manifest.rates),
                            "window_bits": int(unit_manifest.window_bits), "half": unit_manifest.geometry.half_weights,
                            "table_sha256": table_sha256, **_mx_layout(unit_manifest)}
                        if stack_spec["family"] != NVFP4:
                            if (layout["rows"], layout["cols"]) != (exported.rows, exported.columns):
                                raise SystemExit(
                                    f"{unit['tensor']}: the wire's manifest says "
                                    f"{layout['rows']}x{layout['cols']} for a unit exported as "
                                    f"{exported.rows}x{exported.columns}")
                        for platform in stack_spec.get("activation_operators", (args.target_platform,)):
                            require_plannable_unit_layout(
                                layout, unit_q256, unit["tensor"],
                                manifest=unit_manifest, fit_tp_size=args.fit_tp_size,
                                arity=unit_grid.arity, target_platform=platform,
                                allow_unserveable=args.allow_unserveable, overrides=gate_overrides)
                        if not is_rdna_pricing_backend(_pricing_backend(args.target_platform)):
                            try:
                                stack_record["resident_bytes_resident_mode"] += _routed_unit_bytes(
                                    stack_spec["family"], layout, stack_spec["activation_contract"])
                            except ValueError as exc:
                                raise SystemExit(f"{unit['tensor']}: cannot price native retained planes "
                                                 f"from its wire ({exc})") from exc
                        stack_record["unit_layouts"].append(layout)
                        stack_record["roles"].append({
                            **expert_scale,
                            **({"scale_group_k": layout.get("scale_group_k", layout["half"])} if "scale_group_k" in unit else {}),
                            "tensor": unit["tensor"],
                            "source_tensor": unit["source_tensor"],
                            "source_layout": unit["source_layout"],
                            "source_slice": unit["source_slice"],
                            "role": unit["projection"], "expert": unit["expert"],
                            "storage_expert": unit["storage_expert"], "wire": unit["wire"],
                            "group": unit["group"], "rows": exported.rows,
                            "cols": exported.columns, "grid": unit_grid.name,
                            "q256": unit_q256, "family": stack_spec["family"],
                            "wire_bytes": exported.exact_bytes,
                            "blob_bytes": len(blob), "wire_bpp": float(exported.bpp),
                            "own_global": own_global,
                            **({"cached_blob_sha256": cache_record["blob_sha256"]}
                               if cached_units is not None else {})})
                        del source_weight, payload
                        moe_done += 1
                        if moe_done % 50 == 0 or moe_done == moe_total:
                            print(f"  [moe {moe_done}/{moe_total}] {unit['tensor']}  "
                                  f"{time.time() - started:.0f}s", flush=True)
                else:
                    shard_payload[name] = tensor
                    twin_payload[name] = tensor
                    if name not in host_pinned:
                        passthrough_bytes += tensor.numel() * tensor.element_size()
                    elif ((record := host_pinned[name])["dtype"], [record["rows"], record["cols"]]) != (
                            str(tensor.dtype).removeprefix("torch."), list(tensor.shape)):
                        raise SystemExit(f"{name}: wrote {tensor.dtype} {list(tensor.shape)}, not the priced table")
                    else:
                        host_pinned_modules[module_of(name)] = record
                    # EVERY tensor written at source precision is named here,
                    # body or not.  ``ignore`` used to be assembled from three
                    # BODY_LAYER-gated sources, so a Linear outside the decoder
                    # body -- a vision tower, an MTP sidecar -- was passed
                    # through and never named, and the plugin refuses exactly
                    # that (#86).  Deriving the name from the tensor just
                    # written is what keeps the two facts one fact.
                    ignore.extend(ignored_modules(name, tensor.shape, architecture,
                                                  config=src_config, tensor_names=source_tensor_names))
        for module in ready_modules.get(shard, ()):
            members = modules[module]
            grid, _q0, _r, _c = plan[members[0]]
            family = family_for(grid)
            operator = dense_activations[members[0]]["activation_contract"]
            # The module-level facts, which the grouping key already proved every
            # member shares.  The RATE is read per member below.
            recipe = served_recipe(grid, plan[members[0]][1], scale_group_k=dense_widths.get(members[0]))
            rungs = [int(plan[p.tensor][1]) for p in partitions[module]]
            roles = []
            role_records = []
            native_a4_roles = []
            raw_roles = []
            stock_tensors: dict[str, dict] = {}
            for part in partitions[module]:
                member = part.tensor
                member_grid, q256, source_rows, _mc = plan[member]
                unit_name = dense_role_name(part, source_rows)
                weight = dense_role_weight(weights_cache[member], part)
                rslice = _dense_hout_slice(part, source_rows, activation)
                cache_record = None
                if args.cached_units is None and dense_cache is None:
                    exported, unit, forests = encode_dense_role(
                        weight, member, unit_name, member_grid, q256, activation=activation,
                        device=args.device, verify=not args.no_verify,
                        row_slice=rslice, parent_rows=source_rows, scale_group_k=dense_widths.get(member),
                        window_source=args.window_source,
                        window_source_kurtosis_threshold=args.window_source_kurtosis_threshold)
                    parsed = (parse_unit_metadata(exported.blob) if twin is None else
                              parse_unit_artifact(exported.blob, device=args.device))
                    stock_code = DEFAULT_CODE
                else:
                    from tessera.cached_unit import parse_accepted_unit
                    from tessera.export import ExportedUnit
                    if dense_cache is not None:
                        expected = identity_for(weight, module, part, member_grid, q256)
                        cached_blob, cache_record, observed = dense_cache.read_observed(expected["unit"])
                        producer = None
                    else:
                        key = dense_role_unit_key(part, source_rows)
                        derive = cached_identity.for_unit(key) if cached_units.producer_packages else cached_identity
                        expected = dense_role_input_identity(
                            derive(weight, member, None, member_grid, q256,
                                   row_slice=rslice, parent_rows=source_rows,
                                   scale_group_k=dense_widths.get(member),
                                   scale_plane=recipe.scale_plane if member in dense_widths else None),
                            part, source_rows,
                            input_global_scale=dense_input_scales.get(module))
                        cached_blob, cache_record, observed = intake.take(None, member, key)
                        producer = producer_for(key)
                    accepted = _accept_cached_unit(cached_blob, cache_record, expected, producer, observed)
                    try:
                        parsed = parse_accepted_unit(accepted, device=args.device)
                        exported = ExportedUnit(unit_name, accepted.blob, part.rows, weight.shape[1],
                                                q256, accepted.wire_bytes)
                    finally:
                        del accepted, observed
                    unit, forests, stock_code = parsed.unit, parsed.forests, parsed.code
                role = part.role
                if module in cut_axes:
                    require_wire_rank_cut(f"{module} role {role}", parsed.manifest, cut_axes[module], args.fit_tp_size)
                if module in head_modules and module in dense_input_scales:
                    try:
                        static_global_ratio(parsed.manifest.scale_plane.global_scale,
                                            dense_input_scales[module], f"{module} role {role!r}")
                    except GrammarError as exc:
                        raise SystemExit(str(exc)) from exc
                stored = stored_unit(exported.blob, parsed.body, shared_tables)
                roles.append((role, exported.rows, stored))
                if family == NVFP4:
                    native_a4_roles.append({"rows": exported.rows, "cols": exported.columns,
                                            "rates": unit.rates, "arity": parsed.grid.arity,
                                            "half": unit.half, "window_bits": unit.window_bits,
                                            "tile_rows": RDNA_TILE_ROWS if is_rdna_pricing_backend(_pricing_backend(args.target_platform)) else 512})
                else:
                    raw_roles.append({"rows": exported.rows, "cols": exported.columns,
                                      "rates": unit.rates, "window_bits": unit.window_bits, **_mx_layout(parsed.manifest)})
                if twin is None:
                    stock_size = _stock_size(parsed, unit, exported, family)
                else:
                    stock_tensors[unit_name] = materialize_stock(unit, forests, stock_code)
                    stock_size = stock_bytes(stock_tensors[unit_name])
                role_records.append({
                    "tensor": member, "role": role, "rows": exported.rows, "cols": exported.columns,
                    # Each role indexes rows within its own source tensor.
                    "row_offset": part.row_offset, "source_rows": source_rows,
                    "padding_rows": part.padding_rows,
                    "grid": member_grid.name, "q256": q256, "family": family,
                    **({"scale_group_k": _mx_layout(parsed.manifest).get("scale_group_k", unit.half)} if member in dense_widths else {}),
                    "wire_bytes": exported.exact_bytes, "blob_bytes": len(stored),
                    "wire_bpp": float(exported.bpp), "own_global": float(unit.scale_global),
                    **({"resident_bytes_stock": stock_size} if stock_size is not None else {}),
                    **({"cached_blob_sha256": cache_record["blob_sha256"]}
                       if cache_record is not None else {}),
                })
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"  [{done}/{total}] {unit_name}  {time.time() - started:.0f}s", flush=True)
            for member in members:
                del weights_cache[member]
            blob = pack_fused(roles)
            rows_total = sum(r[1] for r in roles)
            cols = role_records[0]["cols"]
            # The module's rung is a scalar when its roles agree and the list of
            # theirs when they do not, the same spelling the scheme uses (#37).
            module_q256 = rungs[0] if len(set(rungs)) == 1 else list(rungs)
            record = {
                "family": family, **dense_activations[members[0]], "grid": grid.name, "q256": module_q256, "roles": role_records,
                "container_bytes": len(blob), "rows": rows_total, "cols": cols,
                "wire_bytes": sum(r["wire_bytes"] for r in role_records),
                # Whether the roles above are the runtime's attested output
                # partitions (tessera#377) or, on a census that predates the
                # field, the source tensors as declared before it.
                "geometry_attested": module not in geometry_unattested,
            }
            shard_payload[f"{module}.wire_bytes"] = torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()
            pricing_backend = _pricing_backend(args.target_platform)
            if family == NVFP4:
                native_roles = native_a4_roles
                if module in dense_input_scales:
                    a_scale = dense_input_scales[module]
                    shard_payload[wire_input_scale_key(module + ".wire_bytes")] = torch.tensor([a_scale], dtype=torch.float32)
                    record["input_global_scale"] = a_scale
            else:
                from tessera.window_geometry import TILE_ROWS
                use_rdna_tile = (is_rdna_pricing_backend(pricing_backend)
                                 and (operator == FP8_T2 or rdna_roles_eligible(raw_roles)))
                role_tile = RDNA_TILE_ROWS if use_rdna_tile else TILE_ROWS
                native_roles = [{**role, "tile_rows": role_tile} for role in raw_roles]
            try:
                dense_library, dense_lane = dense_library_for(family, native_roles, args.target_platform,
                                                              axis=cut_axes.get(module), tp_size=args.fit_tp_size)
                record["resident_bytes_resident_mode"] = dense_resident_bytes_resident_mode(
                    family, rows_total, cols, native_roles=native_roles, backend=pricing_backend,
                    activation_contract=operator, native_library=dense_library, lane=dense_lane)
            except (ValueError, GrammarError) as exc:
                raise SystemExit(f"{module}: cannot price native retained planes from its wire ({exc})") from exc
            if family == NVFP4:
                if twin is not None:
                    moved, divisor = share_global({module_of(m): stock_tensors[m] for m in members})
                    for m in members:
                        for key, value in moved[module_of(m)].items():
                            twin_payload[f"{module_of(m)}.{key}"] = value.cpu()
                        # The joined value on EVERY member, not each member's
                        # own: vLLM reduces whatever the members carry into
                        # one scale per fused module (warning, not refusing,
                        # when they differ), and the twin exists to execute
                        # the same A side this export serves.
                        twin_payload[f"{module_of(m)}.input_global_scale"] = torch.tensor(
                            [a_scale], dtype=torch.float32)
                    record["twin_shared_divisor"] = divisor
            elif family == BF16:
                if twin is not None:
                    for m in members:
                        # One tensor, under the ORIGINAL name: the twin is an
                        # ordinary BF16 checkpoint, not a compressed one.
                        twin_payload[m] = stock_tensors[m]["weight"][:plan[m][2]].cpu().contiguous()
            else:
                if twin is not None:
                    for m in members:
                        for key, value in stock_tensors[m].items():
                            twin_payload[f"{module_of(m)}.{key}"] = value.cpu()
            if twin is not None:
                twin_modules[family].extend(module_of(m) for m in members)
                twin_records[module] = {"family": family, "members": [module_of(m) for m in members],
                                        "resident_bytes": sum(stock_bytes(stock_tensors[m]) for m in members)}
            if module in direct_consumer_costs:
                extra = direct_consumer_costs[module]
                record["direct_consumer_resident_bytes"] = extra
                record["resident_bytes_resident_mode"] += extra["resident_bytes_resident_mode"]
                if recipe.scale_plane is not ScalePlaneKind.MX:
                    record["resident_bytes_stock"] = (sum(r["resident_bytes_stock"] for r in role_records)
                                                      + extra["resident_bytes_stock"])
            scheme = {
                # ``structure`` names what kind of vLLM layer this is.  This
                # loop writes ``dense`` -- one blob per LinearBase.  The other
                # value the plugin serves, ``routed_moe``, is declared after
                # the shard loop, where the expert stacks' strides are known.
                "family": family, "structure": STRUCTURE_DENSE, **dense_activations[members[0]],
                "grid": grid.name, "body": recipe.body.name, "plane": recipe.scale_plane.name,
                # An int when every role took the same rung -- what every
                # checkpoint before #37 carries -- and one rung per role, in
                # ``roles`` order, when they did not.  ``validate_tessera_scheme``
                # reads both; a plugin older than contract v6 refuses the list.
                "q256": module_q256, "rows": rows_total, "columns": cols, "wire_bytes": len(blob),
                "roles": [[r, rows] for r, rows, *_ in roles],
            }
            if recipe.scale_plane is ScalePlaneKind.MX:
                widths = [r["scale_group_k"] for r in role_records]
                scheme["scale_group_k"] = widths[0] if len(set(widths)) == 1 else widths
                record["plane"] = "MX"
            record["tp_axis"] = scheme["tp_axis"] = module_axes[module]
            if dense_library is not None:
                record["native_library"] = scheme["native_library"] = dense_library
            config_groups[f"tessera_{module.replace('.', '_')}"] = {"format": "TESSERA", "targets": [module], "scheme": scheme}
            module_records[module] = record
            for r in role_records:
                source_count = r["rows"] - r.get("padding_rows", 0)
                whole = r["row_offset"] == 0 and source_count == r["source_rows"]
                key = r["tensor"] if whole else f"{r['tensor']}[{r['row_offset']}:{r['row_offset'] + source_count}]"
                units[key] = r
        for folder, payload, weight_map in ((args.out, shard_payload, new_weight_map),
                                            (twin, twin_payload, twin_weight_map)):
            if folder is not None and not payload and (folder / shard).exists():
                raise SystemExit(f"existing checkpoint shard {folder / shard} has no output tensors")
            if folder is not None and payload:
                weight_map.update(dict.fromkeys(payload, shard))
                prefix = "twin " if folder == twin else ""
                print(f"writing {prefix}{shard}: {len(payload)} tensors", flush=True)
                shard_writer.submit(payload, folder / shard)
        # The writer holds the payloads alone, so each is freed once written.
        del shard_payload, twin_payload, payload
        if verified is not None:
            # A source shard's last check waits until every output holding its tensors is published.
            shard_writer.after(functools.partial(verified.finish, shard))
    written = shard_writer.flush()
    if intake is not None:
        if intake.taken != len(intake.tasks):
            raise SystemExit(f"cached intake took {intake.taken} of {len(intake.tasks)} planned cached units")

    # THE EXPERT STACKS' SCHEMES, written once every blob's length is known.
    # ``wire_stride`` is the MAXIMUM over the group's blobs and is derived here
    # rather than declared: the blob length follows the data (the manifest's
    # exact-ratio ``global_scale`` rides as a varint whose width follows its
    # value), so there is no number a caller could pass that the bytes would
    # not contradict -- and ``moe_layout.unpack_moe_wires`` refuses a stride
    # that is not what the loaded lengths imply, which is the same check from
    # the other side.
    routed_layouts: dict[str, list] = {}
    for stack, spec in stack_plan.items():
        stack_record = moe_records[stack]
        recipe = served_recipe(spec["grid"], spec["q256"], STRUCTURE_ROUTED_MOE,
                               scale_group_k=spec["units"][0].get("scale_group_k"))
        if recipe.scale_plane is ScalePlaneKind.MX:
            stack_record.update(plane="MX", attested_by=[])
        groups = {}
        for group in MOE_GROUPS:
            lengths = stack_record["group_blob_bytes"][group]
            want = spec["experts"] * len(MOE_GROUP_PROJECTIONS[group])
            if len(lengths) != want:
                raise SystemExit(
                    f"{stack} group {group}: {len(lengths)} container(s) written for {want} "
                    "(experts x projections). A group whose rows are not all there would be "
                    "served with zero rows for the rest.")
            groups[group] = {
                "tp_axis": MOE_TP_AXES[group],
                "q256": expert_group_q256(spec, group), "rows": spec["groups"][group]["rows"],
                "columns": spec["groups"][group]["columns"],
                "roles": spec["groups"][group]["roles"], "wire_stride": max(lengths)}
        scheme = {
            "family": spec["family"], "structure": STRUCTURE_ROUTED_MOE, "activation_contract": spec["activation_contract"],
            **({"activation_operators": spec["activation_operators"]} if "activation_operators" in spec else {}),
            "source_layout": spec["source_layout"], "native_library": spec["native_library"],
            "expert_ids": spec["expert_ids"], "expert_classes": spec["expert_classes"],
            "grid": spec["grid"].name, "body": recipe.body.name,
            "plane": recipe.scale_plane.name, "experts": spec["experts"], "groups": groups,
        }
        # The reader is the gate, so the writer is held to it here rather than
        # at load: this is the exact function ``TesseraConfig`` calls, on the
        # exact dict about to be written.
        for platform in spec.get("activation_operators", (args.target_platform,)):
            validate_tessera_moe_scheme(scheme, stack, platform=platform)
        config_groups[f"tessera_{stack.replace('.', '_')}"] = {
            "format": "TESSERA", "targets": [stack], "scheme": scheme}
        stack_record["structure"] = STRUCTURE_ROUTED_MOE
        stack_record["groups"] = {g: {"tp_axis": groups[g]["tp_axis"]} for g in MOE_GROUPS}
        stack_record["wire_stride"] = {g: groups[g]["wire_stride"] for g in MOE_GROUPS}
        stack_record.pop("group_blob_bytes")
        routed_layouts[stack] = stack_record.pop("unit_layouts")
        # FP8/BF16: selected composed tables and launch descriptors are
        # aliases across class views, charged once per unit; the inverse is
        # the only stack-wide persistent tensor. E2M1 adds
        # per-part offsets and its native launch tables once per stack.
        pricing_backend = _pricing_backend(args.target_platform)
        try:
            routed_units_bytes, routed_stack_bytes = routed_stack_resident_bytes(
                spec["family"], spec["experts"], routed_layouts[stack],
                expert_classes=spec["expert_classes"], native_library=spec["native_library"],
                activation_contract=spec["activation_contract"], backend=pricing_backend)
        except ValueError as exc:
            raise SystemExit(f"{stack}: cannot price native retained planes from its wire ({exc})") from exc
        if is_rdna_pricing_backend(pricing_backend):
            stack_record["resident_bytes_resident_mode"] = routed_units_bytes + routed_stack_bytes
        else:
            stack_record["resident_bytes_resident_mode"] += routed_stack_bytes
        stack_record["roles"].sort(key=lambda r: (r["expert"], r["group"], r["role"]))
        module_records[stack] = stack_record
        for role in stack_record["roles"]:
            units[role["tensor"]] = role

    # The expert stacks and the routed leaves were named by the same rule as
    # they were written (``ignored_modules``), which is the point: one mechanism
    # decides what is passed through and what is declared BF16.  What is worth
    # asserting is that the two agree -- a plan-time passthrough the write loop
    # somehow did not name would be a load-time refusal, so it is a refusal
    # here instead.
    unnamed = sorted(n for n in passthrough
                     if not set(ignored_modules(n, shapes[n], architecture, config=src_config,
                                                tensor_names=source_tensor_names)) <= set(ignore))
    if unnamed:
        raise SystemExit(
            f"{len(unnamed)} tensor(s) were planned as passthrough but never named in ignore, "
            f"e.g. {unnamed[:3]}. The plugin refuses a Linear it is neither told to decode nor "
            "told to leave alone, so this checkpoint would fail at load.")
    ignore = sorted(set(ignore))
    # THE PLAN IS VALIDATED BEFORE PUBLICATION (#211), by the same gate the
    # whole-layer merge runs: every explicit quantized entry must be emitted
    # and declared at its planned grid and rung.  The refusals above make each
    # known demotion path explicit before the encode; this holds whatever is
    # actually about to be published to the plan, so no path -- present or
    # future -- can publish a config.json that does not implement it.  A
    # partitioned export carries the full plan and emits only its owned layers.
    # Part validation checks the owned entries, and merge checks the full plan.
    if not args.partition:
        try:
            validate_explicit_plan(
                plan_snapshot.entries if plan_snapshot is not None else None,
                module_records, config_groups,
                source_tensors={name for names in shards.values() for name in names},
                embed_placement=embed_placement, host_pinned_modules=host_pinned_modules, ignore=ignore)
        except ValueError as exc:
            raise SystemExit(
                f"explicit plan verification failed before publication: {exc}. The emitted "
                "roles do not implement the plan this export was given; refusing to write "
                "config.json.") from exc
    moe_passthrough_modules = {m for source in (expert_shapes, routed_shapes)
                               for name, shape in source.items()
                               for m in ignored_modules(name, shape, architecture, config=src_config,
                                                        tensor_names=source_tensor_names)
                               if m not in stack_plan}
    config = src_config.copy()
    if placements and not (args.partition or config_groups):
        raise SystemExit(f"{sorted(placements)}: embed_placement needs a Tessera config group, and this export "
                         "wrote none: TesseraConfig, which serves the placement, reads only config_groups checkpoints")
    if args.partition or config_groups:
        source_quantization_config = config.get("quantization_config")
        config["quantization_config"] = serving_quantization_config(
            config_groups, ignore, passthrough_quantization_config=(
                source_quantization_config if source_quantization_config != {} else None),
            embed_placement=embed_placement, schema_minor=declared_minor)
        if research_execution is not None:
            config["quantization_config"]["research_selected_moe"] = research_execution.config.as_checkpoint()
    elif config.get("quantization_config") is None:
        config.pop("quantization_config", None)
    written_quantization = config.get("quantization_config") or {}
    tessera_fp4_predicate = vllm_fp4_predicate(
        written_quantization.get("quant_method"), written_quantization.get("format", ""))
    config_name = "tessera_part_config.json" if args.partition else "config.json"
    output_shards = sorted(set(new_weight_map.values()))
    size = sum((args.out / s).stat().st_size for s in output_shards)
    # A sidecar needs the index: without one, vLLM loads every *.safetensors
    # file in the folder as weights (``filter_duplicate_safetensors_files``).
    if sharded_source or args.partition or shared_tables:
        (args.out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": size}, "weight_map": new_weight_map}, indent=2))
    aux_patterns = () if args.partition else ("*.json", "*.txt", "*.jinja", "*.model")
    auxiliary = ((args.src / name for name in source["auxiliary_sha256"])
                 if source_snapshot is not None else
                 checkpoint_files(args.src, *aux_patterns))
    for aux in auxiliary:
        if aux.name in ("config.json", "model.safetensors.index.json", WIRE_MANIFEST_NAME, STOCK_TWIN_MANIFEST_NAME):
            continue
        copied = args.out / aux.name
        shutil.copy2(aux, copied)
        if source_snapshot is not None and sha256_file(copied) != source["auxiliary_sha256"][aux.name]:
            raise ValueError(f"source changed during export: {aux}")
        if twin is not None:
            shutil.copy2(copied if source_snapshot is not None else aux, twin / aux.name)
    if source_snapshot is not None:
        source_snapshot.require_unchanged()
    if fresh_shards is not None:
        fresh_shards.require_unchanged()
    sidecar, shared_record = checkpoint_sidecar(shared_tables)
    if sidecar:
        (args.out / SIDECAR_NAME).write_bytes(sidecar)
    (args.out / config_name).write_text(json.dumps(config, indent=2))

    # The sidecar is a checkpoint file the weight index does not name: its
    # bytes are charged to checkpoint_bytes and once to on_disk_bytes, and
    # the index's total_size stays the weight shards it names.
    host_by_rank = host_bytes_by_rank(host_pinned_modules, args.fit_tp_size)
    totals = summarize_modules(module_records, passthrough_bytes, size + len(sidecar), len(sidecar),
                               host_resident_bytes=sum(host_by_rank))
    # THE PER-RANK FIT BLOCK (tessera#624, #645): what one rank retains of
    # the routed stacks at ``--fit-tp-size`` -- each unit's rank-local cut,
    # so the per-expert tables and bookkeeping a cut does not shrink are
    # counted per rank, not divided -- beside the MTP draft's own embed/head
    # copy as its own named line.  ``resident_bytes_resident_mode`` above
    # stays the whole-stack TP1 figure the manifest has always carried.
    fit_tp = int(args.fit_tp_size)
    if fit_tp < 1:
        raise SystemExit(f"--fit-tp-size {fit_tp} is not a tensor-parallel size")
    pricing_backend = _pricing_backend(args.target_platform)
    routed_by_rank = [
        sum(sum(routed_stack_resident_bytes(
            stack_plan[stack]["family"], stack_plan[stack]["experts"], layouts,
            expert_classes=stack_plan[stack]["expert_classes"],
            native_library=stack_plan[stack]["native_library"], activation_contract=stack_plan[stack]["activation_contract"],
            backend=pricing_backend, tp_size=fit_tp, tp_rank=rank)) for stack, layouts in routed_layouts.items())
        for rank in range(fit_tp)]
    mtp_layers = mtp_draft_layers(src_config)
    totals["per_rank"] = per_rank_fit_items(
        tp_size=fit_tp, routed_bytes_by_rank=routed_by_rank,
        mtp_duplicate_bytes=(mtp_draft_embed_head_duplicate_bytes(vocab_tensors.values(), fit_tp)
                             if mtp_draft_duplicates_vocabulary(src_config) else 0),
        mtp_layers=mtp_layers,
        dense_static_scale_bytes=dense_static_scale_bytes(module_records, backend=pricing_backend),
        embedding_structure=embedding.structure if embedding else "embedding_gather",
        embedding_bytes_by_rank=(module_records[embedding.owner]["resident_bytes_by_rank"]
                                 if embedding is not None else ()),
        host_resident_bytes_by_rank=host_by_rank)
    params = totals["quantized_params"]
    families = sorted({m["family"] for m in module_records.values()})
    manifest = {
        "source": str(source_argument), "git": tessera_commit, "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **({"research_selected_moe": research_execution.record()}
           if research_execution is not None else {}),
        **({cache_scope: {"manifest_sha256": cached_units.manifest_sha256,
                                    "manifest_encoding": "canonical_json.sorted_compact.v1",
                                    "manifest_raw_sha256": cached_manifest_sha256,
                                    "manifest_trust": manifest_trust,
                                    "planned_units": len(cached_units.units),
                                    "encoder_source_proof_mode": cached_units.encoder_source_proof_mode,
                                    "warnings": cached_units.warnings,
                                    **({"historical_producer": {
                                        "package": str(args.cached_producer_package.resolve()),
                                        "source_sha256": historical_producer.source_sha256,
                                        "namespace": historical_producer.namespace}}
                                       if historical_producer is not None else {}),
                                    # How each unit's calibration H identity was
                                    # established -- from the reference document's
                                    # sealed commitment or by reading and digesting
                                    # H -- and how the intake ran.  Neither changes
                                    # an accepted byte; both are stated, never implied.
                                    "hessian_identity": cached_identity.record(),
                                    **({"routed_hessian_identity": routed_cached_identity.record()}
                                       if routed_cached_identity is not cached_identity else {}),
                                    **({"source_digest_receipt": source_digest_cache.receipt()}
                                       if source_digest_cache is not None else {}),
                                    **({"producer_packages": cached_units.producer_packages,
                                        **({"cohorts": cached_units.child_manifests}
                                           if cached_units.child_manifests else {}),
                                        **({"reuse_authority": cached_units.reuse_authority,
                                            "served_activation_policy": cached_units.served_activation_policy}
                                           if not cached_units.child_manifests else {}),
                                        "served_activations": cached_units.served_activations}
                                       if cached_units.producer_packages else {}),
                                    "intake": None if intake is None else intake.record()}}
           if cached_units is not None else {}),
        **({"dense_cache": {"manifest_sha256": dense_cache.manifest_sha256,
                            "planned_units": len(dense_keys),
                            "hessian_identity": dense_identity.record(),
                            **({"source_digest_receipt": source_digest_cache.receipt()}
                               if source_digest_cache is not None else {})}}
           if dense_cache is not None else {}),
        "arm": f"tessera {default_grid.name} q256={args.q256}" + (f" + plan {args.plan_json}" if args.plan_json else "")
               + f" -> tessera.serving {'+'.join(families)}",
        "default": {"grid": default_grid.name, "q256": args.q256}, "plan_json": str(args.plan_json) if args.plan_json else None,
        # What the plan DECLARED, not what it was validated against (#691
        # item 5): the reserved schema key is optional, so an older plan
        # records nothing here and the manifest stays honest about that.
        "plan_schema": plan_snapshot.schema if plan_snapshot is not None else None,
        # The plan CONTENT, not only its pathname: the merged path seals
        # options.plan into export_identity, and a direct export used to
        # record a path that may not outlive the run, so a later sidecar
        # check without --plan-json could not recover the obligation (#211).
        # It is the SNAPSHOT that drove the encode, not whatever the path
        # holds now -- the file is not reread here (#301).
        "plan": plan_snapshot.published() if plan_snapshot is not None else None,
        "plan_sha256": plan_snapshot.sha256 if plan_snapshot is not None else None,
        "input_scales_from": str(args.input_scales) if args.input_scales else None,
        # A cached run bound by size states the capture's provenance and seals no
        # H (tessera#3157); an encode reads and seals every H it uses anyway.
        "activation_aware": None if activation is None else {
            **activation.config_block(seal=args.verify_digests or not cached_export),
            **({"routed_ldlq_sigma": routed_activation.ldlq_sigma}
               if routed_activation is not activation else {})},
        # What the SERVING gate decided, in the artifact rather than in a shell
        # history: which contract version bounded it, whether the run carried
        # the override, and the verbatim refusal for every wire written anyway.
        # A production cell is not implied by empty `unserveable_overrides`:
        # research-selected routed targets are recorded separately as
        # decoder-only, with device qualification still absent.
        "serving_gate": {
            "contract": "tessera/serving/runtime_contract.json",
            "contract_version": contract["contract_version"],
            "allow_unserveable": bool(args.allow_unserveable),
            "unserveable_overrides": gate_overrides,
            "research_selected_decoder_only": research_gate_records,
            # What the pinned runtime does with each planned module, from the
            # contract's construction block -- and which way this run resolved
            # a module it will not route.  ``unrouted`` non-empty together with
            # ``allow_unrouted`` true is an artifact whose declared wires the
            # runtime never executes.
            "construction_census": None if census is None else {
                "architecture": census["architecture"], "runtime": census["runtime"],
                "model": census["model"], "receipt": census.get("receipt")},
            "allow_unrouted": bool(args.allow_unrouted),
            "passthrough_unrouted": bool(args.passthrough_unrouted),
            "unrouted": unrouted_records,
            # The runtime's output partitions per dense module, from the same
            # census (tessera#377): which modules were declared against an
            # attested partition list, and which of those are one source
            # tensor cut into several roles.  A module in ``unattested`` has
            # its roles declared per source tensor, unchecked.
            "geometry": {
                "attested_modules": len(partitions) - len(geometry_unattested),
                "unattested_modules": sorted(geometry_unattested),
                "row_sliced_modules": sliced_modules,
            },
        },
        # WHAT THE ROUTED-MoE LAYERS GOT, as a value rather than stdout.
        # Unplanned stacks stay at source precision; planned stacks carry wires.
        # ``modules`` is exactly the set of ``ignore``
        # entries this block accounts for -- read off ``ignored_modules``, the
        # same rule that put them there, so this cannot drift from the list it
        # claims to summarise (#86).  Both counts are zero on a dense model,
        # which is the same statement in the other direction.
        "routed_moe": {
            # ``disposition``, NOT ``structure``.  ``structure`` is the scheme's
            # gate-read field, whose only legal values are ``scheme.STRUCTURES``
            # and whose reserved name for this case is the block's own key,
            # ``routed_moe``.  A producer-written free string under that field
            # name is the confusion principle 14 exists to prevent, even though
            # nothing in ``tessera.serving`` reads this file.  It is now a
            # THREE-valued fact, because a stack can be encoded: ``quantized``
            # when every routed stack got a wire, ``passed_through_bf16`` when
            # none did, ``mixed`` when the plan named some of them.
            "disposition": ("quantized" if stack_plan and not moe_passthrough_modules
                            else "mixed" if stack_plan else "passed_through_bf16"),
            "reason": ("stacks named in the plan carry routed_moe wires; the rest stay at "
                       "source precision and are named in ignore"),
            "packed_source_tensors": len(expert_shapes),
            "unpacked_source_tensors": len(routed_shapes),
            "quantized_stacks": sorted(stack_plan),
            "quantized_source_tensors": len(expert_units),
            "quantized_logical_units": sum(
                len(record["units"]) for record in stack_plan.values()),
            # The ignore entries this block accounts for -- read off
            # ``ignored_modules``, the same rule that put them there, so it
            # cannot drift from the list it summarises (#86).  A stack that was
            # ENCODED is not here: it is in ``config_groups``, and the plugin
            # refuses a target that is both declared and ignored.
            "modules": sorted(moe_passthrough_modules),
        },
        # WHICH LANE THIS ARTIFACT WAS BUILT TO EXERCISE, in the bytes.  The
        # census reads it and REFUSES a phase where the lane took zero modules,
        # so "this checkpoint is for the window GEMV" is a claim the artifact
        # carries and a gate can check rather than a sentence in a handover
        # (issue #104).  Empty means no lane was requested, which is the honest
        # state of every checkpoint written before this flag existed.
        "requires_lanes": required_lanes,
        "stock_twin": str(twin) if twin is not None else None,
        "vllm_fp4_predicate": tessera_fp4_predicate,
        "totals": totals, "modules": module_records,
        **({"shared_alphabets": shared_record} if shared_record is not None else {}),
        # Passthrough tables served from mapped pinned host memory: 0 B of VRAM, priced on the host.
        **({"host_pinned_modules": host_pinned_modules} if host_pinned_modules else {}),
    }
    if args.target_platform is not None:
        manifest["target_platform"] = args.target_platform
    if partition_record is not None:
        # A release part binds each shard it wrote by sha256, an internal one by size.
        if args.verify_digests:
            partition_record["output_sha256"] = {shard: written[args.out / shard][1] for shard in output_shards}
        else:
            partition_record["output_sizes"] = {shard: written[args.out / shard][0] for shard in output_shards}
        if cached_units is not None:
            # Beside ``identity``, not inside it: the merge compares identity,
            # and parts whose H identity was established two ways carry the
            # same accepted bytes.  The merged checkpoint keeps every part's
            # statement of how.
            partition_record["hessian_identity"] = cached_identity.record()
            if routed_cached_identity is not cached_identity:
                partition_record["routed_hessian_identity"] = routed_cached_identity.record()
        if source_digest_cache is not None:
            # Beside ``identity`` for the same reason: which source digests were
            # reused from a recorded read changes no stamped digest.
            partition_record["source_digest_receipt"] = source_digest_cache.receipt()
        manifest["export_partition"] = partition_record
    elif release:
        # A whole release states the source it proved and the sha256 of each shard it wrote.
        manifest["release"] = {"source": source,
                               "output_sha256": {shard: written[args.out / shard][1] for shard in output_shards}}
    if producer_receipt is not None:
        # Beside the partition stamp: a whole artifact written by a selected
        # producer states the same receipt its parts seal.
        manifest["producer"] = producer_receipt
    # The verified execution knob and its effective value, recorded whether
    # or not a producer was selected; the part identity's options carry it
    # too, so parts batched differently refuse to merge.  With a batch above
    # one, the OBSERVED widths are the evidence: a throughput claim cites
    # these, never the requested knob alone.
    manifest["encode_batch"] = args.encode_batch
    if args.window_source != WINDOW_SOURCE_GAUSSIAN:
        manifest["window_source"] = args.window_source
    if not default_threshold:
        manifest["window_source_kurtosis_threshold"] = args.window_source_kurtosis_threshold
    if args.encode_batch > 1:
        widths: dict = {}
        for width in encode_batch_observed:
            widths[width] = widths.get(width, 0) + 1
        manifest["encode_batch_observed"] = dict(sorted(widths.items()))
    write_serving_manifest(args.out / WIRE_MANIFEST_NAME, manifest)

    if twin is not None:
        twin_groups = {}
        if twin_modules[NVFP4]:
            twin_groups[f"group_{len(twin_groups)}"] = {
                "format": NVFP4_PACK_QUANTIZED, "weights": dict(NVFP4_WEIGHTS),
                "input_activations": dict(NVFP4_INPUTS), "targets": stock_targets(
                    twin_modules[NVFP4], architecture, config=src_config, tensor_names=source_tensor_names)}
        if twin_modules[FP8]:
            twin_groups[f"group_{len(twin_groups)}"] = {
                "format": FLOAT_QUANTIZED, "weights": dict(FP8_WEIGHTS),
                "input_activations": dict(FP8_INPUTS), "targets": stock_targets(
                    twin_modules[FP8], architecture, config=src_config, tensor_names=source_tensor_names)}
        twin_config = src_config.copy()
        # A BF16 module is in no group: its twin tensor is the ordinary
        # ``<module>.weight``, so it is ignored by the quantization config
        # like an unselected LM head.  And when every module decoded to a plain
        # bf16 tile there are no groups at all -- this IS a BF16 checkpoint, and
        # the helper returns nothing to declare rather than an empty config that
        # would tell a runtime to look for compressed tensors that do not exist.
        #
        # This is the comparator arm, so it is the artifact #92 was about: it
        # goes through the same derivation as ``export_stock_compressed``, and
        # the predicate it resolves to is recorded on the twin's own manifest.
        twin_quant_config, twin_fp4_predicate = stock_quantization_config(
            twin_groups, sorted(set(ignore) | set(twin_modules[BF16])))
        if twin_quant_config is not None:
            twin_config["quantization_config"] = twin_quant_config
        else:
            twin_config.pop("quantization_config", None)
        (twin / "config.json").write_text(json.dumps(twin_config, indent=2))
        twin_size = sum((twin / s).stat().st_size for s in set(twin_weight_map.values()))
        if sharded_source:
            (twin / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": twin_size}, "weight_map": twin_weight_map}, indent=2))
        twin_resident = sum(r["resident_bytes"] for r in twin_records.values())
        write_serving_manifest(twin / STOCK_TWIN_MANIFEST_NAME, {
            "source": str(source_argument), "git": tessera_commit, "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **({"release": {"source": source, "output_sha256": {
                shard: written[twin / shard][1] for shard in sorted(set(twin_weight_map.values()))}}}
               if release else {}),
            "wire_checkpoint": str(args.out), "arm": manifest["arm"] + " (stock twin of the same wires)",
            "vllm_fp4_predicate": twin_fp4_predicate,
            # THE TWIN IS THE ARTIFACT THAT GETS SERVED, so it carries what
            # shaped its bytes rather than a path to something that does.  The
            # wire manifest has these three; the twin used to have only a
            # ``wire_checkpoint`` string pointing at it, which is provenance
            # only for as long as that directory outlives this one on this box
            # -- and a served KL is read off the twin, quoted long afterwards,
            # and compared against another twin.  Two arms of an A/B whose one
            # difference is an ``activation_aware`` field could not be told
            # apart from the artifacts that produced the numbers: ``arm``
            # reads "tessera E2M1x2 q256=896 -> ..." for both (tessera#60).
            # Nothing here changes a byte of the checkpoint.
            "default": manifest["default"],
            "input_scales_from": manifest["input_scales_from"],
            "activation_aware": manifest["activation_aware"],
            "totals": {"quantized_params": params, "modules": len(twin_records),
                       "resident_bytes": twin_resident,
                       "resident_bpp": float(Fraction(twin_resident * 8, params)) if params else None,
                       "checkpoint_bytes": twin_size},
            "modules": twin_records,
        })
    print(json.dumps(totals, indent=2))
    print(f"elapsed {time.time() - started:.0f}s -> {args.out}" + (f" (twin -> {twin})" if twin is not None else ""))


if __name__ == "__main__":
    main()
