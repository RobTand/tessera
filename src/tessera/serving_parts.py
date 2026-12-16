"""Whole-layer export ownership and checked assembly of serving checkpoints.

A part has no config.json, so it cannot masquerade as a loadable checkpoint.
Assembly copies the encoded containers unchanged. The compact CPU reader
checks selected output heads without expanding their weight planes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import stat
import subprocess
from pathlib import Path

if __package__:
    from .serving.contract import require_part_runtime_names
    from .vocab_geometry import vocab_parallel_rows
    from . import DISTRIBUTION
    from .checkpoint_identity import (  # noqa: F401 -- this module's public names before #1588
        OUTPUT_PART_SCHEMA, SOURCE_PART_SCHEMA, SOURCE_ROSTER_FIELDS, SourceSnapshot, _HashAhead, _leaf,
        file_size, output_part_identity, output_part_stamp, prove_source_part, read_serving_manifest,
        safetensors_names,
        require_json, sha256_file, sha256_files, source_identity, source_inventory,
        source_part_identity, source_roster_identity, stamps_sha256, tensor_names, unique_json_pairs,
        write_serving_manifest)
    from .resident_pricing import (
        DENSE_BF16_RATE_MAX, DENSE_FUSED_LIBRARIES, DENSE_NATIVE_LANES, DenseLaneError, DenseLibraryError,
        E2M1_TAIL_TUPLES, FUSED_DENSE_MIN_COLS, require_mx_scale_group_for_tier,
        FUSED_DENSE_ROW_QUANTUM, FUSED_RATE_MAX, NATIVE_TILE_ROWS, NATIVE_WINDOW_BITS,
        RDNA_PRICING_PLATFORMS, RDNA_TILE_ROWS, ROUTED_FUSED_BDESC_INTS, ROUTED_FUSED_BLOCK_COLS,
        ROUTED_FUSED_RUN_PAIR_INTS, _require_native_window_bits, dense_fused_role_refusal,
        dense_fused_role_resident_bytes, dense_fused_roles_eligible, dense_triton_role_resident_bytes,
        embed_host_resident_bytes, fused_table_element_bytes, is_rdna_pricing_backend,
        lut_launch_bytes, mcw1_rank_resident_bytes, rdna_dense_resident_bytes, rdna_group_rates,
        rdna_regdirect_stack_bytes,
        rdna_roles_eligible, rdna_routed_stack_resident_bytes, require_resident_pricing_backend,
        routed_fused_table_bytes, routed_window_unit_resident_bytes)
    from .metadata import (
        FP8_T2, SUPPORTED_QUANT_METHODS, activation_quant_method, dense_native_library, fp4_predicate_record,
        manifest_role_source, module_activation_contract, require_manifest_roles,
        requires_input_global_scale, routed_native_library)
else:
    # A producer can import this file by path without installing Tessera.
    import ast
    import sys
    from importlib import import_module
    from importlib.util import module_from_spec, spec_from_file_location
    from types import ModuleType

    _directory = Path(__file__).parent
    _init = _directory / "__init__.py"
    _constants = {
        target.id: ast.literal_eval(node.value)
        for node in ast.parse(_init.read_bytes(), filename=str(_init)).body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
        and target.id in {"DISTRIBUTION", "SUPPORTED_QUANT_METHODS"}
    }
    DISTRIBUTION = _constants.get("DISTRIBUTION")
    if not isinstance(DISTRIBUTION, str) or not DISTRIBUTION:
        raise ImportError(f"{_init} must declare DISTRIBUTION as a nonempty string literal")
    _resolved = _directory.resolve()
    _namespace = f"{__name__}_siblings_{hashlib.sha256(bytes(_resolved)).hexdigest()}"

    def _sibling_attribute(name):
        # The serving package reads __version__ on import. Resolve it on that first
        # read, so a caller that never imports the serving package needs no version (#2512).
        if name != "__version__":
            raise AttributeError(f"module {_namespace!r} has no attribute {name!r}")
        # A private module, not run_path: run_path changes sys.argv[0] and sys.modules while it runs.
        spec = spec_from_file_location(_namespace, _init)
        initializer = module_from_spec(spec)
        spec.loader.exec_module(initializer)
        _siblings.__version__ = initializer.__version__
        return _siblings.__version__

    # A repeat load of this directory under this name, through any symlink, keeps the
    # package its cached children are bound to.
    _siblings = sys.modules.get(_namespace)
    if [Path(entry).resolve() for entry in getattr(_siblings, "__path__", ())] != [_resolved]:
        _siblings = sys.modules[_namespace] = ModuleType(_namespace)
        _siblings.SUPPORTED_QUANT_METHODS = _constants["SUPPORTED_QUANT_METHODS"]
        _siblings.__path__ = [str(_directory)]
        _siblings.__getattr__ = _sibling_attribute
    __spec__ = spec_from_file_location(f"{_namespace}.serving_parts", __file__)
    __package__ = _namespace
    _identity = import_module(".checkpoint_identity", _namespace)
    globals().update((name, value) for name, value in vars(_identity).items() if not name.startswith("__"))
    _pricing = import_module(".resident_pricing", _namespace)
    globals().update((name, value) for name, value in vars(_pricing).items() if not name.startswith("__"))
    _metadata = import_module(".metadata", _namespace)
    FP8_T2 = _metadata.FP8_T2
    SUPPORTED_QUANT_METHODS = _metadata.SUPPORTED_QUANT_METHODS
    activation_quant_method = _metadata.activation_quant_method
    dense_native_library = _metadata.dense_native_library
    fp4_predicate_record = _metadata.fp4_predicate_record
    manifest_role_source = _metadata.manifest_role_source
    module_activation_contract = _metadata.module_activation_contract
    require_manifest_roles = _metadata.require_manifest_roles
    requires_input_global_scale = _metadata.requires_input_global_scale
    routed_native_library = _metadata.routed_native_library
    vocab_parallel_rows = import_module(".vocab_geometry", _namespace).vocab_parallel_rows

    def require_part_runtime_names(config, output_keys, **kwargs):
        contract = import_module(".serving.contract", _namespace)
        return contract.require_part_runtime_names(config, output_keys, **kwargs)

from .source_descriptor import BODY_LAYER, LAYOUTS, classify_scale_companion
from .checkpoint_files import tensor_header, wire_input_scale_key
from .window_layout import DENSE_WINDOW_RATE_MAX as NATIVE_DENSE_WINDOW_RATE_MAX
from .e2m1_scale_groups import scale_group_reason

SCHEMA = "tessera.serving-part.v1"


def parse_partition(value: str) -> tuple[int, int]:
    try:
        index, count = map(int, value.split("/"))
        if count < 1 or not 0 <= index < count:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("partition must be INDEX/COUNT with 0 <= INDEX < COUNT") from None
    return index, count


def partition_owner(name: str, count: int) -> int:
    """A fused dense module and every expert of a stack share one owner."""
    match = BODY_LAYER.match(name)
    return int(match.group(1)) % count if match else 0



def _output_payloads(loaded) -> list:
    """Each part's output shards, in the order the merge checks them.

    A part whose index cannot name them contributes nothing here; the merge
    refuses it at its own check.
    """
    from .shared_alphabet import SIDECAR_NAME

    payloads = []
    for _rank, path, _part, _manifest, _config, index in loaded:
        try:
            payloads.extend([path / _leaf(name) for name in sorted(set(index["weight_map"].values()) - {SIDECAR_NAME})])
        except Exception:
            continue
    return payloads


def make_artifact_readable(path: Path) -> None:
    """Give one newly produced shard the serving handoff's read permissions.

    Add no write or execute bits. Call only on the output being published,
    never on a source checkpoint or a copy-mode source part.
    """
    path.chmod(stat.S_IMODE(path.stat().st_mode)
               | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)



def exporter_code_root() -> Path:
    """The tree :func:`export_identity` digests for this running exporter.

    A checkout's root (holding ``src/`` and ``experiments/``) when the
    module resolves from a checkout; the directory holding the ``tessera``
    package (a checkout's ``src/``, or ``site-packages``) when it resolves
    from an install -- the same derivation as
    ``tessera.serving.source_identity._default_root`` (#691 item 4).
    Anything else is refused with its location, not hashed as whatever
    two parents up happens to be.
    """
    holder = Path(__file__).resolve().parents[1]
    checkout = holder.parent
    if holder.name == "src" and (checkout / "experiments").is_dir():
        return checkout
    if (holder / "tessera" / "serving").is_dir():
        return holder
    raise SystemExit(
        f"cannot locate the Tessera code root from {__file__}: {holder} "
        "is neither a checkout src/ with an experiments/ sibling nor a "
        "directory holding an installed tessera package.")


def _installed_commit_id() -> "str | None":
    """Read the Git commit of the local Tessera distribution."""
    holder = Path(__file__).resolve().parents[1]
    try:
        from importlib.metadata import distributions
    except ImportError:
        return None
    for dist in distributions(name=DISTRIBUTION, path=[str(holder)]):
        try:
            text = dist.read_text("direct_url.json")
        except Exception:
            continue
        if not text:
            continue
        try:
            info = json.loads(text, object_pairs_hook=unique_json_pairs)
        except ValueError:
            continue
        vcs = info.get("vcs_info") or {}
        commit = vcs.get("commit_id")
        if vcs.get("vcs") == "git" and commit:
            return commit
    return None


def git_hash() -> str:
    """The commit this build came from -- git, the environment, or the install.

    A build that runs on a synced copy of the tree has no ``.git`` and used to
    stamp ``unknown``, which is a provenance hole in an artifact whose whole
    claim is that the surrogate, the KL and the bytes are one rendering.
    ``TESSERA_GIT`` is how the caller supplies it when git cannot; a
    non-editable install from git stamps its ``direct_url.json`` commit
    (#691 item 4).  When none of the three answers, this refuses instead of
    stamping ``unknown``.
    """
    import os

    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        pass
    caller = os.environ.get("TESSERA_GIT")
    if caller:
        return caller
    commit = _installed_commit_id()
    if commit:
        return commit
    raise SystemExit(
        "cannot stamp the Tessera commit: no git checkout above the running "
        "module, no TESSERA_GIT in the environment, and the installed Tessera "
        "records no commit in its direct_url.json (not a pip install from "
        "git). Set TESSERA_GIT to the commit this code came from.")


def export_identity(source: Path, options: dict, runtime_image: str, root: Path,
                    shards=None, *, digest_cache=None, verify_digests=True) -> dict:
    """What every serving part of one export must agree on, plus its own input.

    ``source`` is :func:`source_part_identity` over ``shards`` -- the shards
    this part reads encoded tensors from, every shard when ``None`` -- so a
    part costs one pass over its own input rather than over the whole
    checkpoint (tessera#495). :func:`merge_serving_parts` takes the whole
    source once and proves every part's stamp against that pass.
    ``verify_digests=False`` stamps those shards by size (tessera#3157).
    """
    if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", runtime_image or ""):
        raise ValueError("partition runtime image must be an exact repository@sha256 digest")
    # ``root`` is a checkout root (holding ``src/`` and ``experiments/``)
    # or an installed holder (holding the ``tessera`` package, #691 item
    # 4): the digest covers the code the exporter runs from either way, and
    # anything else is refused with its location.
    if (root / "experiments").is_dir() and (root / "src").is_dir():
        paths = sorted([*(p for p in root.joinpath("src").rglob("*")
                           if p.suffix in {".py", ".cu", ".cuh", ".cpp", ".h"}),
                        *root.joinpath("experiments").glob("*.py"),
                        root / "src/tessera/serving/runtime_contract.json"])
    elif (root / "tessera" / "serving").is_dir():
        package = root / "tessera"
        paths = sorted([*(p for p in package.rglob("*")
                           if p.suffix in {".py", ".cu", ".cuh", ".cpp", ".h"}
                           and p.is_file() and "__pycache__" not in p.parts),
                        package / "serving" / "runtime_contract.json"])
    else:
        raise FileNotFoundError(
            f"{root} is neither a Tessera checkout (src/ + experiments/) "
            "nor a directory holding an installed tessera package")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {"source": source_part_identity(source, shards, digest_cache=digest_cache,
                                           verify_digests=verify_digests),
            "code_sha256": digest.hexdigest(),
            # The dispatch command pins this image as the READER/runtime the
            # parts are destined to serve on. It is never a claim about the
            # process that WROTE the part: a selected host producer's own
            # environment is its authenticated receipt
            # (tessera.export_serving.authenticate_producer_python, sealed in
            # identity["producer"]), and that producer does not execute this
            # image. The image's observed runtime identity belongs to the
            # PrismaBuild receipt, not a self-attestation here.
            "runtime_image": runtime_image, "options": options}


def static_input_scale_bytes(family, activation_contract, structure=None):
    fields = {} if activation_contract is None else {"activation_contract": activation_contract}
    if structure is not None:
        fields["structure"] = structure
    operator = module_activation_contract(family, fields, "resident pricing")
    return 4 if requires_input_global_scale(operator) else 0


def dense_resident_bytes_resident_mode(family: str, rows: int, cols: int,
                                     *, trellis_table_bytes: int = 0,
                                     native_roles=None, decoder: str = "native",
                                     backend: str = "cuda", activation_contract: str | None = None,
                                     tied_vocab: bool = False, native_library: str | None = None,
                                     lane: str | None = None) -> int:
    """Persistent tensors of the selected dense decoder, including row scales.

    A tied vocabulary (``tied_vocab``) keeps one fused role per shard and no route row scale:
    on CUDA its unit planes and launch tables, the E4M3 table at ``native_library``'s width, and
    on E2M1 the wire's weight global for its gather.

    Native window roles carry their verified wire rates/window width and the
    runtime tile geometry. Count each role separately: on CUDA ``LANE_FUSED``
    (admitted BF16/FP8 modules, or explicitly ``lane="fused"``), each role retains
    only ``FusedDenseWindowRole``'s packed words, row scale, permuted init state,
    ``fused_has_init``, ``fused_runs``, ``fused_bdesc``, and ``fused_table16`` at
    ``native_library``'s width (1 B/entry for ``e4m3mma``, 2 B/entry for ``e4m3``
    or ``value``; missing or invalid ``native_library`` fails closed) while
    retiring Triton-only ``table``/``codes``/``native``/``runs``/``perm``.  Roles
    refused by ``LANE_FUSED`` (or with ``lane="triton"`` or RDNA Triton fallback)
    price ``PreparedWindowGemm`` on ``LANE_TRITON``.  The route retains a second
    concatenated FP32 row-scale buffer only for CHANNEL. MX has one byte per block.

    The old expanded tensor formula is available only for an explicitly named
    reference decoder; missing native layout must never silently price it.
    """
    require_resident_pricing_backend(backend, allow_rdna=True)
    if family not in ("TESSERA_BF16", "TESSERA_FP8", "TESSERA_NVFP4"):
        raise ValueError(f"no resident-mode accounting for family {family!r}")
    if lane is not None and (type(lane) is not str or lane not in DENSE_NATIVE_LANES):
        raise DenseLaneError(f"unknown dense native lane {lane!r}; expected one of {DENSE_NATIVE_LANES}")
    scale_bytes = static_input_scale_bytes(family, activation_contract, "tied_vocab" if tied_vocab else None)
    on_rdna = is_rdna_pricing_backend(backend)
    mx = native_roles and any(r.get("scale_group_k") is not None for r in native_roles)
    if mx:
        from .metadata import mx_tier

        if family != "TESSERA_FP8" or decoder != "native":
            raise ValueError("MX scale_group_k requires native TESSERA_FP8")
        for role in native_roles:
            require_mx_scale_group_for_tier(role.get("scale_group_k"), mx_tier(backend if on_rdna else None))
    if on_rdna:
        if decoder != "native":
            raise ValueError(f"RDNA dense resident accounting supports decoder='native', got {decoder!r}")
        if trellis_table_bytes:
            raise ValueError("RDNA register-direct roles retain no TCQ trellis tables")
        if lane == "fused":
            raise ValueError(f"RDNA backend {backend!r} does not serve CUDA LANE_FUSED")
        if native_library is not None:
            raise ValueError(
                f"RDNA backend {backend!r} prices no CUDA native_library, got {native_library!r}"
            )
        # Matches serving.native_window.prepare_dense_native_module: one-term
        # BF16/FP8 dense modules whose wire fails RDNA K=16 group-rate eligibility
        # fall back to LANE_TRITON (PreparedDenseNativeModule, TILE_ROWS=512),
        # whereas two-term FP8 and W4A4 fail closed on RDNA.
        if not (family in ("TESSERA_BF16", "TESSERA_FP8") and activation_contract != FP8_T2
                and native_roles and not rdna_roles_eligible(native_roles)):
            if lane == "triton":
                raise ValueError(
                    f"RDNA backend {backend!r} serves eligible roles via register-direct, not lane='triton'"
                )
            return rdna_dense_resident_bytes(
                family, rows, cols, native_roles, backend=backend, activation_contract=activation_contract,
                tied_vocab=tied_vocab,
            )
        for role in native_roles:
            tile = role.get("tile_rows")
            if tile is None or isinstance(tile, bool) or int(tile) != 512:
                raise ValueError(
                    f"RDNA LANE_TRITON dense fallback requires tile_rows=512 "
                    f"(PreparedDenseNativeModule), got {tile!r}"
                )
    if family == "TESSERA_NVFP4":
        if lane is not None:
            raise ValueError("dense lane selection applies only to TESSERA_BF16 and TESSERA_FP8")
        if decoder == "torch_window":
            return rows * cols // 2 + rows * cols // 16 + scale_bytes + trellis_table_bytes
        if decoder != "native" or not native_roles:
            raise ValueError("native A4 resident accounting requires per-role layout")
        if trellis_table_bytes:
            raise ValueError("native E2M1 WINDOW roles retain no TCQ trellis tables")
        from .serving.scheme import e2m1_shape_reason

        total, role_rows = scale_bytes + (4 if tied_vocab else 0), 0
        for role in native_roles:
            count, width = int(role["rows"]), int(role["cols"])
            rates = tuple(int(rate) for rate in role["rates"])
            arity, half = int(role["arity"]), role["half"]
            bits = _require_native_window_bits(role["window_bits"], "invalid native E2M1 WINDOW role layout")
            tile = int(role["tile_rows"])
            reason = e2m1_shape_reason(count, width) or scale_group_reason(width, half)
            if (reason is not None or arity != 2 or width != cols
                    or len(rates) != width or tile != 512
                    or any(rate < 1 or rate > FUSED_RATE_MAX for rate in rates)
                    or max(rates) - min(rates) > 1):
                raise ValueError(f"invalid native E2M1 WINDOW role layout: {reason}")
            # A dense role cuts its last tile to whole items (``routed_fused_e2m1.e2m1_tail``);
            # a tied vocabulary keeps it whole, as its gather reads whole tiles.
            item = tile if tied_vocab else E2M1_TAIL_TUPLES
            padded_steps = -(-(count // arity) // item) * item
            words = padded_steps * sum(rates) // 8
            table = 1 << bits
            scale_plane = count * width // (half * 2)
            # DenseE2M1Role retains only these inputs. The original column
            # permutation and run table are not retained after preparation.
            initial_state = width * 4
            descriptors = (width // 64) * 4 * 4
            total += words + table + scale_plane + 16 + initial_state + descriptors + 4 + 4 + 32
            role_rows += count
        if role_rows != rows:
            raise ValueError("native E2M1 WINDOW role rows do not cover the fused module")
        return total
    if tied_vocab:
        if lane == "triton":
            raise ValueError("a CUDA tied vocabulary serves only LANE_FUSED, not 'triton'")
        libraries = DENSE_FUSED_LIBRARIES[family]
        if decoder != "native" or not native_roles or type(native_library) is not str or native_library not in libraries:
            raise ValueError(f"a CUDA tied vocabulary needs native roles and native_library in {libraries}, "
                             f"got {native_library!r}")
        element = fused_table_element_bytes(family, native_library)
        return sum(routed_window_unit_resident_bytes(family, r["rows"], r["cols"], r["rates"], backend=backend,
                                                     window_bits=r["window_bits"], tile_rows=r["tile_rows"],
                                                     scale_group_k=r.get("scale_group_k"))
                   + lut_launch_bytes(r["window_bits"], r["cols"], element, backend) for r in native_roles)
    if decoder == "torch_window":
        if lane is not None:
            raise ValueError("dense lane selection applies only to decoder='native'")
        return rows * cols * (2 if family == "TESSERA_BF16" else 1) + rows * 4
    if decoder != "native":
        raise ValueError(f"unknown dense resident decoder {decoder!r}")
    if not native_roles:
        raise ValueError("native dense resident accounting requires per-role layout")
    parsed_roles, role_rows = [], 0
    for role in native_roles:
        count, width = int(role["rows"]), int(role["cols"])
        rates = tuple(int(rate) for rate in role["rates"])
        tile = int(role["tile_rows"])
        if count <= 0 or width != cols or len(rates) != width or tile <= 0 or tile % 8:
            raise ValueError("invalid native dense role geometry")
        bits = _require_native_window_bits(role["window_bits"], "invalid native dense window layout")
        if any(rate < 1 or rate > NATIVE_DENSE_WINDOW_RATE_MAX for rate in rates):
            raise ValueError("invalid native dense window layout")
        parsed_roles.append((count, width, rates, bits, tile))
        role_rows += count
    if role_rows != rows:
        raise ValueError("native dense role rows do not cover the fused module")
    if native_library is not None:
        fused_table_element_bytes(family, native_library)
    fused = False
    if not on_rdna:
        refusal = next((reason for count, width, rates, bits, tile in parsed_roles
                        if (reason := dense_fused_role_refusal(
                            family, count, width, rates, window_bits=bits, tile_rows=tile)) is not None), None)
        if lane == "fused" and refusal is not None:
            raise DenseLaneError(f"LANE_FUSED dense {family} refuses role: {refusal}")
        fused = lane != "triton" and refusal is None
        if activation_contract == FP8_T2 and not fused:
            reason = ", not 'triton'" if lane == "triton" else f": {refusal}"
            raise DenseLaneError(f"{FP8_T2} requires LANE_FUSED{reason}")
    if fused:
        price, options = dense_fused_role_resident_bytes, dict(native_library=native_library, backend=backend)
    else:
        price, options = dense_triton_role_resident_bytes, {}
    return (0 if mx else rows * 4) + sum(
        price(family, count, width, rates, window_bits=bits, tile_rows=tile,
              scale_group_k=role.get("scale_group_k"), **options)
        for (count, width, rates, bits, tile), role in zip(parsed_roles, native_roles))


def routed_window_part_resident_bytes(experts: int, *, backend: str = "cuda") -> int:
    """The per-part ``run_off`` the E2M1 lane retains: ``[E + 1]`` int64,
    since ``torch.cumsum`` promotes the int32 run counts it sums
    (``WindowUnitAxis.finish``).  The FP8/BF16 class dispatcher retires it."""
    require_resident_pricing_backend(backend)
    if int(experts) <= 0:
        raise ValueError("a routed stack needs at least one expert")
    return 8 * (int(experts) + 1)


def routed_fused_unit_bytes(window_bits: int, cols: int, *, family: str = "TESSERA_FP8",
                            table_element_bytes: "int | None" = None, backend: str = "cuda",
                            activation_contract: str | None = None) -> int:
    """Price native launch tables beside one projection bundle.

    FP8 and BF16: one composed table (:func:`routed_fused_table_bytes` at
    ``table_element_bytes``), the run pair and the block descriptors
    (``routed_fused.projection_tables``).  The table makes it an upper bound:
    the runtime holds equal tables once, and the exporter prices them by
    ``resident_pricing.held_table_bytes`` (tessera#2560).  ``residency_plan``,
    which has no wire digests, reads this bound.
    ``cols`` is the rank-local column count, which sets the descriptor count.
    E2M1 uses the bundle code table directly. It adds a run pair, one
    descriptor per 64 columns and, for static activation, one FP32 ratio.
    """
    require_resident_pricing_backend(backend)
    cols = int(cols)
    if family == "TESSERA_NVFP4":
        _require_native_window_bits(window_bits, "invalid fused E2M1 window geometry")
        if cols < 256 or cols % 64:
            raise ValueError("invalid fused E2M1 window geometry")
        return 32 + 16 * (cols // 64) + static_input_scale_bytes(family, activation_contract)
    return lut_launch_bytes(window_bits, cols, table_element_bytes, backend)


#: The config fields a checkpoint names its MTP draft depth by: Qwen4's own, then GLM's.
MTP_DRAFT_LAYER_FIELDS = ("mtp_num_hidden_layers", "num_nextn_predict_layers")


def mtp_draft_layers(config) -> int:
    """The MTP draft's layer count a checkpoint config declares, or 0.

    Qwen4 names it ``mtp_num_hidden_layers``; reading only GLM's
    ``num_nextn_predict_layers`` priced no Qwen4 draft at all (tessera#2747).
    """
    text = config.get("text_config", config)
    return next((int(text[field]) for field in MTP_DRAFT_LAYER_FIELDS if text.get(field) is not None), 0)


def merged_mtp_draft_layers(config, recorded) -> int:
    """The draft depth a merge publishes: the one value every part recorded.

    An exporter before tessera#2747 read only ``num_nextn_predict_layers``, so its
    Qwen4 part records 0 draft layers (and priced no duplicate). That writer's
    value is accepted beside today's; parts that disagree, or a value neither
    writer derives from this config, are refused.
    """
    legacy = int(config.get("text_config", config).get("num_nextn_predict_layers") or 0)
    values = set(recorded)
    if len(values) != 1 or not values <= {mtp_draft_layers(config), legacy}:
        raise ValueError(f"partition per_rank pricing records MTP draft depths {sorted(values)}; "
                         f"this source declares {mtp_draft_layers(config)}")
    return values.pop()


#: Architectures whose stock MTP draft load binds the target's own ``embed_tokens`` and
#: ``lm_head`` modules, so the served draft holds no vocabulary duplicate (tessera#2747).
#: vLLM dae9b505a ``load_eagle_model`` shares both at PP=1 (``maybe_share_target_embed``,
#: ``share_target_lm_head``); live Flux f7CNtJoXZ1H and f7CTSMa4avK on image 8bcb1465 read
#: both as the target's objects, with 1.600 GiB drafter-only bytes. The 0 holds for the
#: default speculative config only: ``draft_lm_head_quantization`` (fp8 or nvfp4) installs a
#: separate quantized copy of the head (``quantized_lm_head_copy``), which is not priced here.
MTP_DRAFT_SHARES_TARGET_VOCABULARY = frozenset(
    name for name, layout in LAYOUTS.items() if layout.draft and layout.draft.shared_vocabulary)


def mtp_draft_duplicates_vocabulary(config) -> bool:
    """Whether the fit prices the draft embed/head duplicate (#645) for this checkpoint.

    It does for a declared draft, except where the architecture's stock draft
    shares the target's vocabulary modules (``MTP_DRAFT_SHARES_TARGET_VOCABULARY``).
    """
    return (mtp_draft_layers(config) > 0 and not MTP_DRAFT_SHARES_TARGET_VOCABULARY.intersection(
        config.get("architectures") or ()))


def mtp_draft_embed_head_duplicate_bytes(vocab_tensors, tp_size: int) -> int:
    """Conservative legacy MTP ``embed_tokens`` + ``lm_head`` allowance (#645).

    The legacy stock draft allocates a vocab-parallel embedding and head before
    the loader points them at the target's. The source-guarded Tessera draft
    lifetime hook avoids these allocations; this fit allowance stays unchanged
    until full-model/image qualification, not inferred from CPU stand-ins.  ``vocab_tensors`` is
    ``[(rows, cols, element_bytes), ...]`` for the target's passthrough
    embedding and head tensors; the duplicate is their rank-local cut.
    """
    total = 0
    for rows, cols, element_bytes in vocab_tensors:
        total += vocab_parallel_rows(rows, tp_size) * int(cols) * int(element_bytes)
    return total


def per_rank_fit_items(*, tp_size: int, routed_bytes_by_rank, mtp_duplicate_bytes: int,
                       mtp_layers: int, dense_static_scale_bytes: int = 0,
                       embedding_bytes_by_rank=(), embedding_structure="embedding_gather",
                       host_resident_bytes_by_rank=()) -> dict:
    """The per-rank fit block: named line items and their sum, one row per rank.

    Every item is one named line whose sum is ``total_bytes``; a reader adding
    a budget adds an item rather than folding it into another.  Only the
    native routed stacks, dense static input scales, explicit embedding gathers
    and the MTP draft duplicate are priced here; other dense tensors and
    passthrough tensors are not, and the note says so. ``total_bytes`` is
    device memory only: a rank's host-pinned tables are its
    ``host_resident_bytes``, written beside it when nonzero.
    """
    tp_size = int(tp_size)
    ranks = []
    for rank, routed in enumerate(routed_bytes_by_rank):
        items = {"routed_moe_resident_mode_bytes": int(routed),
                 "dense_static_input_scale_bytes": int(dense_static_scale_bytes),
                 "mtp_draft_embed_head_duplicate_bytes": int(mtp_duplicate_bytes)}
        if embedding_bytes_by_rank:
            items[embedding_structure + "_bytes"] = embedding_bytes_by_rank[rank]
        ranks.append({"rank": rank, "items": items, "total_bytes": sum(items.values())})
        if host_resident_bytes_by_rank and host_resident_bytes_by_rank[rank]:
            ranks[-1]["host_resident_bytes"] = host_resident_bytes_by_rank[rank]
    if len(ranks) != tp_size:
        raise ValueError(f"{len(ranks)} routed rank figures for tp_size {tp_size}")
    return {
        "tp_size": tp_size,
        "ranks": ranks,
        "mtp_draft_layers": int(mtp_layers),
        "note": ("routed_moe_resident_mode_bytes is each rank's cut of every routed stack "
                 "(native packed words, scales, init, selected composed tables, launch "
                 "descriptors and the expert inverse); "
                 "mtp_draft_embed_head_duplicate_bytes is the MTP draft's own rank-local "
                 "embed_tokens + lm_head (0 when the config declares no draft layers, or when "
                 "its architecture's stock draft shares the target's vocabulary modules; that 0 "
                 "assumes the default speculative config, and a draft_lm_head_quantization serve "
                 "holds an unpriced quantized head copy). "
                 "dense_static_input_scale_bytes counts one replicated 4-byte input scale per static NVFP4 module "
                 "on CUDA (0 on RDNA, where nvfp4_route deletes the static input scale tensor). "
                 "Each dense module already includes its scale in resident_bytes_resident_mode. "
                 "This per-rank sum excludes other dense tensors and passthrough tensors."),
    }


def dense_static_scale_bytes(modules, *, backend: str = "cuda"):
    """FP32 input scales replicated on each rank, including fused dense modules."""
    require_resident_pricing_backend(backend, allow_rdna=True)
    if is_rdna_pricing_backend(backend):
        return 0
    return sum(static_input_scale_bytes(m["family"], m.get("activation_contract"))
               for m in modules.values() if m.get("structure") not in ("routed_moe", "embedding_gather", "tied_vocab"))


def shared_candidate_pricing(modules: dict, module_groups: dict) -> dict:
    """Opt-in additive resident composition; preserve every legacy unit price.

    ``module_groups`` comes from the parsed wire's exact replay table specs,
    not from module geometry or an assumed default trellis.
    """
    from .shared_candidate import build_pricing
    return build_pricing(modules, module_groups)


def summarize_modules(modules: dict, passthrough_bytes: int, checkpoint_bytes: int,
                      sidecar_bytes: int = 0, *, host_resident_bytes: int = 0) -> dict:
    """The checkpoint's totals.  ``checkpoint_bytes`` is every safetensors file it holds,
    and ``sidecar_bytes`` the shared-table sidecar among them (tessera#2934), which
    ``on_disk_bytes`` charges once beside the containers that no longer hold its tables.
    ``passthrough_bytes`` counts device-resident passthrough tensors only; a host-pinned
    table is ``host_resident_bytes`` instead, written when nonzero."""
    roles = [role for module in modules.values() for role in module["roles"]]
    params = sum(r["rows"] * r["cols"] for r in roles)
    wire = sum(m["wire_bytes"] for m in modules.values())
    containers = sidecar_bytes + sum(m.get("checkpoint_tensor_bytes", m["container_bytes"])
                                     for m in modules.values())
    resident = sum(m["resident_bytes_resident_mode"] for m in modules.values())
    families = {}
    for family in sorted({m["family"] for m in modules.values()}):
        members = [m for m in modules.values() if m["family"] == family]
        family_roles = [r for m in members for r in m["roles"]]
        p = sum(r["rows"] * r["cols"] for r in family_roles)
        w = sum(m["wire_bytes"] for m in members)
        r = sum(m["resident_bytes_resident_mode"] for m in members)
        families[family] = {"modules": len(members), "units": len(family_roles),
                            "quantized_params": p, "wire_bytes": w,
                            "wire_bpp": w * 8 / p, "resident_mode_bytes": r,
                            "resident_mode_bpp": r * 8 / p}
    return {"quantized_params": params, "modules": len(modules), "units": len(roles),
            "wire_bytes": wire, "wire_bpp": wire * 8 / params if params else None,
            "on_disk_bytes": containers, "on_disk_bpp": containers * 8 / params if params else None,
            "resident_mode_bytes": resident,
            "resident_mode_bpp": resident * 8 / params if params else None,
            "streamed_mode_note": "dense streamed working storage is reader-specific; routed native WINDOW classes require resident mode and do not materialize expert tiles",
            "by_family": families, "passthrough_bytes": passthrough_bytes,
            "checkpoint_bytes": checkpoint_bytes,
            **({"shared_alphabet_bytes": sidecar_bytes} if sidecar_bytes else {}),
            **({"host_resident_bytes": host_resident_bytes} if host_resident_bytes else {})}


#: Safetensors dtype code -> (manifest dtype name, element bytes) of a host-pinned table.
#: BF16 only: the runtime stages ``params_dtype`` and refuses any other, so the price is the bytes served.
HOST_PINNED_DTYPES = {"BF16": ("bfloat16", 2)}


def host_pinned_record(tensor: str, header: dict, tp_size: int) -> dict:
    """The manifest record of a host-pinned table from its safetensors header: 0 B of VRAM
    on each rank, and each rank's ``VocabParallelEmbedding`` cut in mapped pinned host memory."""
    if header.get("dtype") not in HOST_PINNED_DTYPES or len(header.get("shape", ())) != 2:
        raise ValueError(f"{tensor}: a host_pinned table is a 2-D {'/'.join(HOST_PINNED_DTYPES)} table, "
                         f"got {header.get('dtype')} {header.get('shape')}")
    dtype, element_bytes = HOST_PINNED_DTYPES[header["dtype"]]
    rows, cols = header["shape"]
    by_rank = embed_host_resident_bytes(rows, cols, tp_size, elem_bytes=element_bytes)
    return {"tensor": tensor, "placement": "host_pinned", "dtype": dtype, "rows": rows, "cols": cols,
            "resident_bytes": 0, "resident_bytes_by_rank": [0] * tp_size,
            "host_resident_bytes": sum(by_rank), "host_resident_bytes_by_rank": by_rank}


def host_bytes_by_rank(pinned: dict, tp_size) -> list[int]:
    """Each rank's host-pinned bytes, summed over ``host_pinned_modules`` records."""
    return [sum(record["host_resident_bytes_by_rank"][rank] for record in pinned.values())
            for rank in range(tp_size or 0)]


def _selection(record, target, family=None):
    from .metadata import module_activation_selection

    return module_activation_selection(family or record["family"], record, target)


def checkpoint_quant_method(config_groups):
    from .activation_operators import activation_quant_method_for_operators

    def operators():
        for name, group in config_groups.items():
            selection = _selection(group["scheme"], name)
            yield from (selection,) if isinstance(selection, str) else selection.values()

    return activation_quant_method_for_operators(operators())


def _part_axes(record, target):
    from .structure import MOE_GROUPS, declared_tp_axis

    if record.get("structure") != "routed_moe":
        return declared_tp_axis(record, target)
    groups = record.get("groups", {})
    if not isinstance(groups, dict) or any(not isinstance(groups.get(g, {}), dict) for g in MOE_GROUPS):
        raise ValueError(f"{target}: expected routed groups with tp_axis metadata")
    return tuple(declared_tp_axis(groups.get(g, {}), target, group=g) for g in MOE_GROUPS)


def _validate_part_schemes(qconfig, modules, rank, options):
    groups = qconfig["config_groups"]
    method = checkpoint_quant_method(groups)
    if qconfig.get("quant_method") != method:
        raise ValueError(f"partition {rank}: activation_contract selections require quant_method {method!r}")
    declared = {}
    for group in groups.values():
        scheme = group["scheme"]
        for target in group["targets"]:
            if target in declared:
                raise ValueError(f"partition {rank}: duplicate config target {target}")
            declared[target] = scheme
    if declared.keys() != modules.keys():
        raise ValueError(f"partition {rank}: config targets disagree with manifest modules")
    for target, scheme in declared.items():
        module = modules[target]
        selection = _selection(scheme, target)
        if selection != _selection(module, target):
            raise ValueError(f"partition {rank}: {target} activation_contract disagrees with manifest")
        platform = options.get("target_platform")
        if isinstance(selection, dict):
            priced = module_activation_contract(module["family"], module, target, platform=platform)
            if any(record.get("activation_contract") != priced for record in (scheme, module)):
                raise ValueError(f"partition {rank}: {target} activation_contract disagrees with {platform}")
        structure = module.get("structure", "dense")
        if _part_axes(scheme, target) != _part_axes(module, target):
            raise ValueError(f"partition {rank}: {target} tp_axis disagrees with manifest")
        if structure not in ("dense", "routed_moe"):
            continue
        resolve = routed_native_library if structure == "routed_moe" else dense_native_library
        kwargs = {"platform": platform} if structure == "routed_moe" else {}
        library = resolve(module["family"], module, target, **kwargs)
        if resolve(scheme["family"], scheme, target, **kwargs) != library:
            raise ValueError(f"partition {rank}: {target} native_library disagrees with manifest")
        if structure == "routed_moe" and "native_libraries" in options:
            sealed = options["native_libraries"]
            if (not isinstance(sealed, dict) or target not in sealed
                    or not (library == sealed[target] == module.get("native_library") == scheme.get("native_library"))):
                raise ValueError(f"partition {rank}: {target} native_library disagrees with sealed export identity")
    return declared


def source_input_scale_key(tensor: str) -> str:
    """Return the donor key under the original expert ID."""
    return tensor.removesuffix(".weight") + ".input_global_scale"


def _module_wires(name: str, module: dict) -> list:
    """``[(wire, record)]``: each wire tensor a module writes, and the record its input scale
    binds to -- one per role of a routed stack, one ``.wire_bytes`` for any other module."""
    if module.get("structure") == "routed_moe":
        return [(role["tensor"].removesuffix(".weight") + ".wire", role) for role in module["roles"]]
    return [(name + ".wire_bytes", module)]


def _source_planes(consumed, inventory):
    return consumed | {key for name in consumed if (key := classify_scale_companion(name, inventory))}


def _expected_outputs(owned: set[str], modules: dict) -> set[str]:
    consumed, outputs = _module_io(owned, modules)
    return (owned - _source_planes(consumed, owned)) | outputs


def _module_io(owned: set[str], modules: dict) -> tuple[set[str], set[str]]:
    """The source tensors the modules consume, and the tensors they write."""
    from .vocab_geometry import EMBEDDING_OWNERS

    consumed, outputs = set(), set()
    for name, module in modules.items():
        roles = require_manifest_roles(module, name)
        structure = module.get("structure")
        operator = _selection(module, name)
        static = name not in EMBEDDING_OWNERS and requires_input_global_scale(operator)
        consumed.update(manifest_role_source(structure, role) for role in roles)
        for wire, record in _module_wires(name, module):
            scale = wire_input_scale_key(wire)
            if static != ("input_global_scale" in record):
                raise ValueError(f"{wire}: input_global_scale disagrees with activation_contract")
            outputs.add(wire)
            if scale in owned:
                consumed.add(scale)
            if static:
                outputs.add(scale)
    if not consumed <= owned:
        raise ValueError(f"module consumes source tensors outside its partition: {sorted(consumed - owned)[:3]}")
    return consumed, outputs


def routed_role_wire(stack: str, role, declared: str | None = None) -> str:
    """The wire a routed role reads: its storage expert's slot of the projection its tensor
    names.  The writer names each wire by it; the plan check and the repricer hold each role
    to it, so no role reads another expert's or another projection's wire."""
    from .serving.dispatch_spec import MOE_SHARD_PROJECTIONS

    prefix = f"{stack}.{role['expert']}."
    tensor = role.get("tensor", "")
    if not tensor.startswith(prefix) or not tensor.endswith(".weight"):
        raise ValueError(f"{stack}: tensor {tensor!r} must retain its original expert id {role['expert']}")
    source_name = tensor.removeprefix(prefix).removesuffix(".weight")
    want = role.get("role") if declared is None else declared
    canonical = MOE_SHARD_PROJECTIONS.get(source_name, source_name)
    if want not in MOE_SHARD_PROJECTIONS.values() or canonical != want:
        raise ValueError(
            f"{stack}: tensor {tensor!r} names projection {source_name!r} "
            f"(canonical {canonical!r}), not declared role {want!r}")
    return f"{stack}.{role['storage_expert']}.{source_name}.wire"


def validate_explicit_plan(plan, modules: dict, config_groups: dict, *, source_tensors=None,
                           partition: tuple[int, int] | None = None, embed_placement=None,
                           host_pinned_modules=None, ignore=()) -> None:
    """An explicit rung is an obligation, including a whole expert population.

    Implicit/default dense planning has no complete plan roster to compare.
    Unplanned expert stacks, in contrast, always pass through in the exporter,
    so the explicit stack set must equal both emitted and declared stack sets.

    An explicit ``"PASSTHROUGH"``/``"BF16"`` entry is an obligation too -- a
    NEGATIVE one, and it used to be the single plan statement nothing checked:
    the loop below skipped those entries, so a quantized wire emitted for a
    tensor the published plan says was passed through was accepted by this
    gate (#301).  A plan is complete in both directions or it is prose.

    A placement entry is a passthrough that is also written three times: every
    placement in ``embed_placement`` (the config's map, plan-wide in every
    part), each owned owner in ``ignore``, and each owned ``host_pinned`` one
    in ``host_pinned_modules`` with 0 B of VRAM. Omitted inputs are empty, so
    a plan placement is refused.
    """
    if plan is not None and not isinstance(plan, dict):
        raise ValueError("explicit export plan must be an object")
    # The entry SHAPE is the published schema's one implementation (#691
    # item 3): this gate used to repeat a weaker check ("grid" and "q256"
    # present), so a sidecar field the schema accepts was refused downstream
    # of the argument-time gate that had accepted it.  Imported lazily: this
    # module sits under the validator in some import orders. Relative, so a
    # sealed historical copy of this file stays importable: an absolute
    # ``tessera.*`` import reads as an escape into the current producer
    # (historical_producer._SealedLoader) and refuses the whole package.
    from .serving_plan import (SCHEMA_KEY, is_mcw1_entry, is_passthrough_entry, normalize_mcw1_entry,
                               passthrough_placement, planned_scale_group_k, validate_serving_plan)
    try:
        validate_serving_plan(plan or {})
    except ValueError as exc:
        raise ValueError(f"explicit export plan {exc}") from exc

    def owned(name):
        return partition is None or partition_owner(name, partition[1]) == partition[0]

    placed = {name: placement for name, spec in (plan or {}).items() if (placement := passthrough_placement(spec))}
    if not _same_json(embed_placement or {}, {name.removesuffix(".weight"): p for name, p in placed.items()}):
        raise ValueError(f"explicit plan placements {placed} differ from embed_placement {embed_placement!r}")
    pinned = {name.removesuffix(".weight"): name for name, p in placed.items() if p == "host_pinned" and owned(name)}
    if unignored := sorted(name.removesuffix(".weight") for name in placed
                           if owned(name) and name.removesuffix(".weight") not in set(ignore)):
        raise ValueError(f"explicit plan placements {unignored} are not in quantization_config.ignore")
    host_pinned_modules = host_pinned_modules or {}
    if host_pinned_modules.keys() != pinned.keys():
        raise ValueError(f"explicit plan host_pinned owners {sorted(pinned)} differ from "
                         f"host_pinned_modules {sorted(host_pinned_modules)}")
    codes = {name: code for code, (name, _size) in HOST_PINNED_DTYPES.items()}
    for owner, record in host_pinned_modules.items():
        header = {"dtype": codes.get(record.get("dtype")), "shape": [record.get("rows"), record.get("cols")]}
        tp = len(record.get("resident_bytes_by_rank", ()))
        if not _same_json(record, host_pinned_record(pinned[owner], header, tp)):
            raise ValueError(f"explicit plan host_pinned {owner}: record {record!r} is not 0 B of VRAM and "
                             "its own per-rank host cut")
    if plan is None:
        return
    requested, passthrough = {}, set()
    for name, spec in plan.items():
        if name == SCHEMA_KEY or not owned(name):
            continue
        if is_passthrough_entry(spec):
            passthrough.add(name)
            continue
        requested[name] = spec
    planned_stacks = {name for name in requested if name.endswith(".experts")}
    emitted_stacks = {name for name, module in modules.items()
                      if module.get("structure") == "routed_moe"}
    all_roles = [role for module in modules.values() for role in module.get("roles", ())]
    # THE NEGATIVE OBLIGATIONS, before the positive ones: a contradiction here
    # names the tensor and the entry that was contradicted, which the stack
    # coverage difference below cannot.
    for name in sorted(passthrough):
        spelling = plan[name]
        if name in emitted_stacks:
            raise ValueError(
                f"explicit plan stack {name}: planned {spelling} but a routed_moe "
                "module was emitted for it")
        emitted = [role for role in all_roles
                   if name in (role.get("tensor"), role.get("source_tensor"))]
        if emitted:
            raise ValueError(
                f"explicit plan tensor {name}: planned {spelling} but {len(emitted)} "
                f"quantized role(s) were emitted for it, e.g. {emitted[0].get('grid')} "
                f"q256={emitted[0].get('q256')}")
    schemes = {}
    for group in config_groups.values():
        for target in group.get("targets", ()):
            if target in schemes:
                raise ValueError(f"explicit plan target {target}: declared twice")
            schemes[target] = group["scheme"]
    stack_schemes = {name: scheme for name, scheme in schemes.items()
                     if scheme.get("structure") == "routed_moe"}
    tensor_owners = {role["tensor"]: name for name, module in modules.items()
                     for role in module.get("roles", ()) if "tensor" in role}
    if planned_stacks != emitted_stacks or planned_stacks != set(stack_schemes):
        raise ValueError(
            "explicit plan stack coverage differs: "
            f"missing emitted={sorted(planned_stacks - emitted_stacks)}, "
            f"extra emitted={sorted(emitted_stacks - planned_stacks)}, "
            f"missing declared={sorted(planned_stacks - set(stack_schemes))}, "
            f"extra declared={sorted(set(stack_schemes) - planned_stacks)}")
    from .serving.scheme import MOE_GROUP_PROJECTIONS, validate_tessera_moe_scheme
    from .serving.scheme import dense_scale_groups, expert_role_declarations

    for name, spec in requested.items():
        if is_mcw1_entry(spec):
            _require_mcw1_plan(name, normalize_mcw1_entry(spec, name), modules, schemes, all_roles, tensor_owners)
            continue
        wanted_grid, wanted_rung = spec["grid"], spec["q256"]
        if wanted_grid == "E2M1x1":  # tuple_grid's arity-one spelling
            wanted_grid = "E2M1"
        if name in planned_stacks:
            record, scheme = modules[name], stack_schemes[name]
            roles = record.get("roles", ())
            selection = _selection(scheme, name)
            for platform in selection if isinstance(selection, dict) else (None,):
                declared = validate_tessera_moe_scheme(scheme, f"explicit plan {name}", platform=platform)
            experts = declared["experts"]
            from .expert_classes import inverse_expert_ids

            inverse = inverse_expert_ids(declared["expert_ids"])
            if any(not _same_json(record.get(field), declared[field])
                   for field in ("expert_ids", "expert_classes")):
                raise ValueError(f"explicit plan stack {name}: manifest expert metadata differs from config")
            expected_roles = {(expert, projection) for expert in range(experts)
                              for projections in MOE_GROUP_PROJECTIONS.values()
                              for projection in projections}
            got_roles = [(r.get("expert"), r.get("role")) for r in roles]
            if len(got_roles) != len(expected_roles) or set(got_roles) != expected_roles:
                raise ValueError(f"explicit plan stack {name}: emitted expert/projection coverage differs")
            if not _same_json(record.get("experts"), experts):
                raise ValueError(f"explicit plan stack {name}: manifest expert count differs from config")
            if source_tensors is not None:
                expected_sources = {n for n in source_tensors if n.startswith(name + ".")}
                consumed = {r.get("source_tensor", r["tensor"]) for r in roles}
                source_scales = {source_input_scale_key(r["tensor"])
                                 for r in roles if "tensor" in r}
                if _source_planes(consumed, expected_sources) != expected_sources - source_scales:
                    raise ValueError(f"explicit plan stack {name}: source projection coverage differs")
            if record.get("grid") != wanted_grid or scheme.get("grid") != wanted_grid:
                raise ValueError(f"explicit plan stack {name}: manifest/declared grid differs from plan")
            by_unit = spec.get("unit_q256", {})
            overrides = set(by_unit) | set(spec.get("unit_scale_group_k", {}))
            if overrides and any(not isinstance(r.get("tensor"), str) for r in roles):
                raise ValueError(f"explicit plan stack {name}: unit_q256 or unit_scale_group_k requires emitted unit tensor names")
            names = {r["tensor"].removesuffix(".weight") for r in roles} if overrides else set()
            unknown = sorted(overrides - names)
            if unknown:
                raise ValueError(f"explicit plan stack {name}: unknown projected units {unknown[:5]}")
            declarations = {
                (declared["expert_ids"][expert], role["roles"][0][0]): role
                for desc in declared["expert_classes"] for expert in range(desc["start"], desc["end"])
                for group, geometry in declared["groups"].items()
                for role in expert_role_declarations(geometry, expert=expert,
                                                     scale_group_k=desc.get("scale_group_k", {}).get(group))}
            selected_rungs = {by_unit.get(r["tensor"].removesuffix(".weight"), wanted_rung)
                              if by_unit else wanted_rung for r in roles}
            manifest_baseline = next(iter(selected_rungs)) if len(selected_rungs) == 1 else wanted_rung
            if not _same_json(record.get("q256"), manifest_baseline):
                raise ValueError(f"explicit plan stack {name}: manifest baseline rung differs from plan")
            for role in roles:
                original = role["expert"]
                storage = role.get("storage_expert")
                if type(storage) is not int or storage != inverse[original]:
                    raise ValueError(f"explicit plan {name}: storage_expert disagrees with expert_ids")
                if role.get("wire") != routed_role_wire(name, role):
                    raise ValueError(f"explicit plan {name}: wire must name its storage expert id")
                if not _same_json(role.get("source_slice", {}).get("expert", original), original):
                    raise ValueError(f"explicit plan {name}: source_slice must retain its original expert id")
                want = (by_unit.get(role["tensor"].removesuffix(".weight"), wanted_rung)
                        if by_unit else wanted_rung)
                if not _same_json(role.get("q256"), want):
                    raise ValueError(f"explicit plan {name}: manifest unit rung differs from plan")
                declaration = declarations[original, role["role"]]
                if declaration["q256"] != want:
                    raise ValueError(f"explicit plan {name}: declared unit rung differs from plan")
                k = planned_scale_group_k(spec, role.get("tensor", ""))
                if not _same_json(declaration.get("scale_group_k"), k):
                    raise ValueError(f"explicit plan {name}: class scale_group_k differs from plan")
        else:
            roles = [r for r in all_roles if r.get("tensor") == name]
            if not roles:
                raise ValueError(f"explicit plan tensor {name}: expected one emitted role, got 0")
            if len(roles) != 1:
                # tessera#377: a MergedColumnParallelLinear built from ONE source
                # tensor is emitted as one role per attested output partition,
                # each a row window of that tensor.  Several roles for one
                # tensor are accepted only when the windows tile it exactly.
                windows = sorted((int(r.get("row_offset", 0)), int(r.get("rows", 0))) for r in roles)
                totals = {int(r.get("source_rows", 0)) for r in roles}
                covered, tiled = 0, len(totals) == 1
                for offset, rows in windows:
                    tiled = tiled and offset == covered and rows > 0
                    covered += rows
                if not tiled or covered != next(iter(totals)):
                    raise ValueError(
                        f"explicit plan tensor {name}: {len(roles)} emitted roles do not tile "
                        f"the tensor by row (windows {windows}, source rows {sorted(totals)})")
        target = name if name in planned_stacks else tensor_owners[name]
        record = modules[target]
        if target not in schemes:
            raise ValueError(f"explicit plan {name}: missing config scheme for {target}")
        scheme = schemes[target]
        if wanted_grid == "E4M3":
            plane = "MX" if "scale_group_k" in spec else "CHANNEL"
            if scheme.get("plane", "CHANNEL") != plane or record.get("plane", "CHANNEL") != plane:
                raise ValueError(f"explicit plan {name}: expected plane {plane}")
            if name not in planned_stacks:
                if plane == "MX":
                    widths = dense_scale_groups(scheme, scheme["columns"], len(record["roles"]))
                    if any(not _same_json(r.get("scale_group_k"), k) for r, k in zip(record["roles"], widths)):
                        raise ValueError(f"explicit plan {name}: scheme scale_group_k differs from emitted roles")
                elif "scale_group_k" in scheme:
                    raise ValueError(f"explicit plan {name}: CHANNEL cannot declare scale_group_k")
        spec_for_operator = (
            dict(spec, structure=record["structure"])
            if "structure" in record and "structure" not in spec
            else spec
        )
        operator = _selection(spec_for_operator, name, record["family"])
        if (_selection(record, target) != operator or _selection(scheme, target) != operator
                or isinstance(operator, dict) and record.get("activation_contract") != scheme.get("activation_contract")):
            raise ValueError(f"explicit plan {name}: manifest or scheme differs from activation_contract {operator!r}")
        for role in roles:
            k = planned_scale_group_k(spec, role.get("tensor", ""))
            if not _same_json(role.get("scale_group_k"), k):
                raise ValueError(f"explicit plan {name}: emitted role scale_group_k differs from plan")
            overrides = spec.get("unit_q256", {})
            want = (overrides.get(role["tensor"].removesuffix(".weight"), wanted_rung)
                    if overrides else wanted_rung)
            if role.get("grid") != wanted_grid or not _same_json(role.get("q256"), want):
                raise ValueError(f"explicit plan {name}: emitted role grid/rung differs from plan")

def _require_mcw1_plan(name, recipe, modules, schemes, all_roles, tensor_owners):
    """An MCW1 plan entry is one embed_tokens role whose record, scheme and role carry its recipe."""
    roles = [role for role in all_roles if role.get("tensor") == name]
    target = tensor_owners.get(name)
    if len(roles) != 1 or target not in schemes:
        raise ValueError(f"explicit plan {name}: an MCW1 entry needs one emitted role and its config scheme, "
                         f"got {len(roles)} role(s) and scheme {target in schemes}")
    want = {"family": "TESSERA_MCW1", "body": "MCW1", **{key: value for key, value in recipe.items() if key != "body"}}
    for scope, record, fields in (("manifest", modules[target], want), ("role", roles[0], want),
                                  ("scheme", schemes[target], [f for f in want if f not in ("target_bpw", "alpha")])):
        for field in fields:
            if not _same_json(record.get(field), want[field]):
                raise ValueError(f"explicit plan {name}: {scope} {field}={record.get(field)!r} differs from the "
                                 f"MCW1 plan ({want[field]!r})")


def canonical_required_lanes(lanes):
    if lanes is None:
        return []
    if not isinstance(lanes, list) or any(not isinstance(lane, str) for lane in lanes):
        raise ValueError("require_lane: expected a list of lane names")
    return list(dict.fromkeys(lanes))


def _same_json(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_json(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    if type(left) is float and left == right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


def _require_part_carriers(part, manifest):
    rank, count = part.get("index"), part.get("count")
    if type(rank) is not int or type(count) is not int or count < 1 or not 0 <= rank < count:
        raise ValueError("partition index/count must be integer carriers with 0 <= INDEX < COUNT")
    identity = part["identity"]
    if "producer" in manifest or "producer" in identity:
        if not isinstance(identity.get("producer"), dict) or not _same_json(manifest.get("producer"), identity["producer"]):
            raise ValueError(f"partition {rank}: producer disagrees with sealed export identity")
    options = identity["options"]
    if manifest.get("requires_lanes") != canonical_required_lanes(options.get("require_lane")):
        raise ValueError(f"partition {rank}: requires_lanes disagrees with sealed export identity")
    if manifest.get("target_platform") != options.get("target_platform"):
        raise ValueError(f"partition {rank}: target_platform disagrees with sealed export identity")
    if "encode_batch" in manifest or "encode_batch" in options:
        batch = manifest.get("encode_batch")
        sealed = options.get("encode_batch")
        if type(batch) is not int or type(sealed) is not int or batch < 1 or batch != sealed:
            raise ValueError(f"partition {rank}: encode_batch disagrees with integer sealed export identity")


def _part_digests(rank, part, release) -> bool:
    """Whether a part binds its shards by sha256 (``True``) or by size (tessera#3157).

    The part's sealed ``verify_digests`` option decides -- a part written
    before the option binds by sha256 -- and its source stamp and its output
    field must say the same. A ``release`` (``verify_digests=True`` on the
    merge) refuses a part bound by size.
    """
    sealed = part["identity"]["options"].get("verify_digests", True)
    if type(sealed) is not bool:
        raise ValueError(f"partition {rank}: verify_digests must be a boolean")
    field = "output_sha256" if sealed else "output_sizes"
    carried = sorted({"output_sha256", "output_sizes"} & part.keys())
    if carried != [field]:
        raise ValueError(f"partition {rank}: a part sealed with verify_digests={sealed} carries "
                         f"{carried}; it needs exactly {field}")
    stamp = part["identity"].get("source")
    # A stamp that is no source-part block is refused by prove_source_part, by name.
    if isinstance(stamp, dict) and stamps_sha256(stamp) != sealed:
        raise ValueError(f"partition {rank}: its source stamp does not bind shards the way "
                         f"its seal (verify_digests={sealed}) does")
    if release and not sealed:
        raise ValueError(f"partition {rank}: binds its shards by size; a release needs sha256 "
                         "parts, re-export with --verify-digests")
    return sealed


def validate_serving_part(path, source, *, partition=None, producer=None, encode_batch=None,
                          source_digest_cache=None, verify_digests=False):
    """Prove one completed part with the same contents owner as assembly.

    Source inventory/config/auxiliary coverage is whole; only the owned input
    shards need body hashes, or sizes for a part bound by size. A reused
    digest is exposed in source_proof. ``verify_digests`` refuses a part bound
    by size (:func:`_part_digests`).
    """
    path, source = Path(path), Path(source)
    manifest = read_serving_manifest(path / "tessera_serving_manifest.json")
    part = manifest.get("export_partition") or {}
    if part.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported serving partition schema")
    _require_part_carriers(part, manifest)
    rank, count = part["index"], part["count"]
    if partition is not None and (rank, count) != partition:
        raise ValueError("manifest membership differs from requested partition")
    if producer is not None and not _same_json(manifest.get("producer"), producer):
        raise ValueError("manifest producer receipt differs from fresh authentication")
    if encode_batch is not None and manifest.get("encode_batch") != encode_batch:
        raise ValueError("manifest encode_batch differs from requested batch")
    digests = _part_digests(rank, part, verify_digests)
    stamped_files = part["identity"]["source"]["files"]
    whole = source_part_identity(source, stamped_files, digest_cache=source_digest_cache,
                                 verify_digests=digests)
    prove_source_part(part["identity"]["source"], whole, f"partition {rank}")
    index = read_serving_manifest(path / "model.safetensors.index.json")
    config = read_serving_manifest(path / "tessera_part_config.json")
    source_config = read_serving_manifest(source / "config.json")
    source_config.pop("quantization_config", None)
    _prove_part_contents(rank, count, path, part, manifest, index, whole, source, source_config,
                         sha256_file if digests else None, config=config)
    return {"manifest_sha256": sha256_file(path / "tessera_serving_manifest.json"),
            "source_proof": source_digest_cache.receipt() if source_digest_cache is not None and digests else None}


def consumed_input_content(path, plan, hessian, authority, scales=None):
    """Current input snapshots must equal the identities consumed by this part."""
    from .serving_plan import split_serving_plan

    manifest = read_serving_manifest(Path(path) / "tessera_serving_manifest.json")
    options = manifest["export_partition"]["identity"]["options"]
    plan_bytes = Path(plan).read_bytes()
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    if manifest.get("plan_sha256") != plan_sha256 or options.get("plan_sha256") != plan_sha256:
        raise ValueError("consumed.plan_sha256: current bytes differ from the manifest's consumed plan snapshot")
    schema, entries = split_serving_plan(json.loads(plan_bytes.decode("utf-8"), object_pairs_hook=unique_json_pairs))
    if not _same_json(schema, manifest.get("plan_schema")):
        raise ValueError("consumed.plan_schema: current declaration differs from the manifest's plan_schema")
    if not _same_json(entries, options.get("plan")):
        raise ValueError("consumed.plan: current allocation differs from the manifest's consumed plan")
    current = {"plan_sha256": plan_sha256,
               "hessian_sha256": sha256_file(Path(hessian)),
               "authority_sha256": sha256_file(Path(authority)),
               "input_scales_sha256": sha256_file(Path(scales)) if scales else None}
    for field, sealed in (("hessian_sha256", "hessian_sha256"),
                          ("authority_sha256", "producer_authority_sha256"),
                          ("input_scales_sha256", "input_scales_sha256")):
        if sealed not in options or current[field] != options[sealed]:
            raise ValueError(f"consumed.{field}: current bytes differ from the manifest's consumed identity")
    return current


def _prove_head_input_scale(shard, key, declared):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(shard), framework="np") as handle:
            tensor = handle.get_slice(key)
            if tensor.get_dtype() != "F32" or tensor.get_shape() != [1]:
                raise ValueError(f"{key}: expected dtype F32 and shape [1]")
            stored = handle.get_tensor(key).item()
    except SafetensorError as exc:
        raise ValueError(f"{key}: {exc}") from exc
    if not (math.isfinite(stored) and stored > 0.0):
        raise ValueError(f"{key}: expected a finite positive scalar, got {stored!r}")
    if type(declared) not in (int, float) or declared != stored:
        raise ValueError(f"{key}: manifest input_global_scale={declared!r} must equal stored F32 scale {stored!r}")
    return stored


def _require_dense_head_layout(meta, local_rows, family, operator, platform, lanes):
    from .errors import GrammarError
    from .kernel_roster import require_gemv_window_bits
    from .rdna_regdirect_launch import (
        RDNA_REGDIRECT_PLATFORMS, is_rdna_regdirect_decoder, rdna_window_layout_reason,
    )
    from .serving.dispatch_spec import (
        FUSED_WINDOW_DENSE_SYMBOL, TESSERA_BF16, TESSERA_NVFP4, fused_dense_shape_reason, route_launches,
    )
    from .window_layout import (
        DENSE_RATE_MAX, WINDOW_GEMM_RATE_MAX, require_window_rates, run_pair_values, window_column_runs,
    )

    fp4 = family == TESSERA_NVFP4
    window_bits = meta.manifest.window_bits
    require_window_rates(meta.rates, rate_max=WINDOW_GEMM_RATE_MAX if fp4 else NATIVE_DENSE_WINDOW_RATE_MAX)
    if not fp4:
        require_gemv_window_bits(window_bits)
    required = route_launches(family, platform=platform, activation_contract=operator,
                              lanes=lanes, include_experimental=True) if lanes else ()
    native_only = fp4 or operator == FP8_T2
    if (native_only and platform in RDNA_REGDIRECT_PLATFORMS
            or any(is_rdna_regdirect_decoder(launch["decoder"]) for launch in required)):
        reason = rdna_window_layout_reason(local_rows, meta.columns, window_bits, meta.rates, paired=fp4)
    elif native_only or any(launch["symbol"] == FUSED_WINDOW_DENSE_SYMBOL for launch in required):
        # The scheme and head admission already check E2M1 geometry.
        reason = None if fp4 else fused_dense_shape_reason(local_rows, meta.columns)
        if reason is None:
            runs, _ = window_column_runs(meta.rates)
            native_family = "value" if family == TESSERA_BF16 else "e4m3"
            _, reason = run_pair_values(runs, meta.columns,
                                        rate_max=WINDOW_GEMM_RATE_MAX if fp4 else DENSE_RATE_MAX[native_family])
    else:
        return  # The Triton loader reads every run the compact repack builds.
    if reason is not None:
        raise GrammarError(reason)


def _prove_head_container(shard, scheme, module, target, source_shard, source_name, source_config, identity,
                          *, input_global, shared_tables):
    from safetensors import SafetensorError, safe_open

    from .e2m1_scales import static_global_ratio
    from .errors import TesseraError
    from .serving.scheme import (TESSERA_NVFP4, parse_compact_blob_for_scheme, require_head_admission,
                                 require_head_source_shape)
    from .shard_geometry import require_compact_cut, require_no_post_decode_transforms
    key = f"{target}.wire_bytes"
    options = identity["options"]
    platform, lanes = options.get("target_platform"), options.get("require_lane")
    try:
        with safe_open(str(shard), framework="pt") as handle:
            tensor = handle.get_slice(key)
            if tensor.get_dtype() != "U8" or len(tensor.get_shape()) != 1:
                raise ValueError(f"{key}: expected a one-dimensional uint8 tensor")
            blob = handle.get_tensor(key).numpy().tobytes()
        wires = parse_compact_blob_for_scheme(blob, scheme, target, device="cpu", lm_head=True,
                                              shared_tables=shared_tables, platform=platform)
    except (SafetensorError, TesseraError) as exc:
        raise ValueError(f"{key}: {exc}") from exc
    roles = module["roles"]
    if len(wires) != 1 or len(roles) != 1:
        raise ValueError(f"{target}: expected one LM head role in the container and manifest")
    (name, wire), = wires
    meta = wire.metadata
    shared = {"family": scheme["family"], "grid": meta.grid.name, "q256": scheme["q256"],
              "rows": meta.rows, "cols": meta.columns, "wire_bytes": meta.logical_wire_bytes}
    for scope, record, expected in (
        ("module", {"structure": "dense", **module},
         {**shared, "structure": scheme.get("structure", "dense"), "container_bytes": len(blob)}),
        ("role", roles[0], {**shared, "role": name, "blob_bytes": wire.blob_len,
                            "padding_rows": 0, "row_offset": 0, "source_rows": meta.rows}),
    ):
        for field, value in expected.items():
            actual = record.get(field)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"{target}: manifest {scope} {field}={actual!r} disagrees with the head wire ({value!r})")
    try:
        with safe_open(str(source_shard), framework="np") as handle:
            source_shape = tuple(handle.get_slice(source_name).get_shape())
    except SafetensorError as exc:
        raise ValueError(f"{source_name}: {exc}") from exc
    require_head_source_shape(source_name, source_shape, source_config)
    plane = meta.manifest.scale_plane.kind
    window_bits = meta.manifest.window_bits
    facts = {"rates": meta.rates, "grid_arity": meta.grid.arity, "window_bits": window_bits,
             "body": meta.body.name, "plane": plane.name, "rotation": meta.rotation.name,
             "release_overrides": meta.release_positions, "diagonals": meta.has_diagonals,
             "start_state": meta.shard_state is not None}
    selection = _selection(scheme, target)
    bindings = selection if isinstance(selection, dict) else {platform: selection}
    try:
        for token, operator in bindings.items():
            local_rows = require_head_admission(
                dict(scheme, rows=meta.rows, columns=meta.columns, source_rows=roles[0]["source_rows"],
                     padding_rows=roles[0]["padding_rows"], activation_contract=operator),
                target, meta.grid, source_shape, body=meta.body, plane=plane, span=meta.span, window_bits=window_bits,
                fit_tp_size=options.get("fit_tp_size"), target_platform=token, runtime_image=identity.get("runtime_image"),
                required_lanes=lanes, wire_facts=facts)
            _require_dense_head_layout(meta, local_rows, scheme["family"], operator, token, lanes)
        if input_global is not None:
            static_global_ratio(meta.manifest.scale_plane.global_scale, input_global, f"role {name!r}")
        memo = {}
        for start in range(0, meta.rows, local_rows):
            require_compact_cut(wire, rows=(start, start + local_rows), memo=memo)
        if scheme["family"] == TESSERA_NVFP4:
            require_no_post_decode_transforms(release_positions=meta.release_positions,
                                             diagonals=meta.has_diagonals, rotation=meta.rotation)
    except TesseraError as exc:
        raise ValueError(f"{key}: {exc}") from exc


def _prove_part_contents(rank, count, path, part, manifest, index, whole, source, source_config, hash_file, *, config):
    """The single-part ownership and written-payload proof used by assembly.

    ``hash_file`` proves each output shard against ``output_sha256``; ``None``
    proves a part bound by size against ``output_sizes`` instead, with no
    payload read: a regular file of the exact size, whose header names the
    tensors the index names (tessera#3157).
    """
    from .serving_plan import SERVING_PLAN_SCHEMA

    _require_part_carriers(part, manifest)
    owned = set(part["source_tensors"])
    expected = {n for n in whole["tensors"] if partition_owner(n, count) == rank}
    if owned != expected or len(owned) != len(part["source_tensors"]):
        raise ValueError(f"partition {rank}: source tensor coverage disagrees with ownership")
    read = {whole["tensors"][name] for name in owned}
    if read != set(part["identity"]["source"]["files"]):
        raise ValueError(f"partition {rank}: source stamp coverage disagrees with the shards "
                         f"its source tensors live in: stamped "
                         f"{sorted(part['identity']['source']['files'])[:5]}, read {sorted(read)[:5]}")
    local_map = index["weight_map"]
    modules = manifest["modules"]
    options = part["identity"]["options"]
    plan = options.get("plan")
    digest = manifest.get("plan_sha256")
    if not _same_json(digest, options.get("plan_sha256")):
        raise ValueError(f"partition {rank}: plan_sha256 disagrees with sealed export identity")
    if plan is None:
        if digest is not None:
            raise ValueError(f"partition {rank}: plan_sha256 requires an explicit plan")
    elif ("plan_sha256" in manifest or "plan_sha256" in options) and (
        not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise ValueError(f"partition {rank}: plan_sha256 must contain 64 lowercase hex digits")
    schema = manifest.get("plan_schema")
    if schema is not None and (plan is None or not _same_json(schema, SERVING_PLAN_SCHEMA)):
        raise ValueError(f"partition {rank}: unsupported plan_schema {schema!r}")
    if not _same_json(schema, options.get("plan_schema", schema)):
        raise ValueError(f"partition {rank}: plan_schema disagrees with sealed export identity")
    qconfig = config["quantization_config"]
    if not _same_json({k: v for k, v in config.items() if k != "quantization_config"}, source_config):
        raise ValueError(f"partition {rank}: model config disagrees with source identity")
    format_name = qconfig.get("format")
    if type(format_name) is not str or not format_name.strip():
        raise ValueError(f"partition {rank}: quantization_config.format must be a non-empty string")
    if "tp_agnostic" in qconfig and type(qconfig["tp_agnostic"]) is not bool:
        raise ValueError(f"partition {rank}: quantization_config.tp_agnostic must be a boolean")
    if "schema_minor" in qconfig:
        from .container import SCHEMA_MINORS_READ

        minor = qconfig["schema_minor"]
        if type(minor) is not int or minor not in SCHEMA_MINORS_READ:
            raise ValueError(f"partition {rank}: quantization_config.schema_minor {minor!r} is not "
                             f"in container.SCHEMA_MINORS_READ {SCHEMA_MINORS_READ}")
    ignore = qconfig.get("ignore")
    if not isinstance(ignore, list) or any(not isinstance(target, str) for target in ignore):
        raise ValueError(f"partition {rank}: quantization_config.ignore must be a list of strings")
    if overlap := modules.keys() & ignore:
        raise ValueError(f"partition {rank}: quantization_config.ignore contains declared targets {sorted(overlap)}")
    schemes = _validate_part_schemes(qconfig, modules, rank, options)
    heads = require_part_runtime_names(source_config, local_map, source_keys=whole["tensors"],
                                       modules=modules, plan=plan, schemes=schemes,
                                       owned_source_keys=owned)
    if "plan" in manifest and ("plan" not in options or not _same_json(manifest["plan"], plan)):
        raise ValueError(f"partition {rank}: plan disagrees with sealed export identity")
    if set(local_map) != _expected_outputs(owned, modules):
        raise ValueError(f"partition {rank}: written tensor coverage disagrees with source and encoded modules")
    from .shared_alphabet import SIDECAR_NAME

    files = set(local_map.values())
    if SIDECAR_NAME in files:
        raise ValueError(f"partition {rank}: the index names {SIDECAR_NAME} as a weight shard; "
                         "that file name is reserved for the part's shared WINDOW tables")
    mode, stamped = ("sha256", part["output_sha256"]) if hash_file else ("size", part["output_sizes"])
    if files != set(stamped):
        raise ValueError(f"partition {rank}: output {mode} coverage disagrees with index")

    actual, payloads = {}, []
    for filename in sorted(files):
        filename = _leaf(filename)
        payload = path / filename
        if (hash_file or file_size)(payload) != stamped[filename]:
            raise ValueError(f"partition {rank}: output {mode} mismatch: {filename}")
        try:
            names = safetensors_names(payload)
        except ValueError as exc:
            raise ValueError(f"partition {rank}: {exc}") from exc
        for name in names:
            if name in actual:
                raise ValueError(f"tensor appears in two files: {name}")
            actual[name] = filename
        payloads.append((payload, filename))
    if files != {p.name for p in path.glob("*.safetensors")} - {SIDECAR_NAME} or (owned and not files):
        raise ValueError(f"partition {rank}: output shard coverage disagrees with directory")
    if actual != local_map:
        raise ValueError(f"partition {rank}: index disagrees with actual tensor headers")
    pinned = manifest.get("host_pinned_modules", {})
    validate_explicit_plan(plan, modules, qconfig["config_groups"], partition=(rank, count),
                           embed_placement=qconfig.get("embed_placement"), host_pinned_modules=pinned, ignore=ignore)
    _prove_part_residency(rank, path, manifest, local_map, pinned, options.get("fit_tp_size"),
                          set(local_map) - _module_io(owned, modules)[1])
    tables = _part_tables(rank, path, manifest, qconfig, local_map)
    for target, source_name in heads.items():
        wire = f"{target}.wire_bytes"
        module = modules[target]
        input_global = None
        if "input_global_scale" in module:
            key = wire_input_scale_key(wire)
            input_global = _prove_head_input_scale(path / local_map[key], key, module["input_global_scale"])
        _prove_head_container(path / local_map[wire], schemes[target], module, target,
                              source / whole["tensors"][source_name], source_name, source_config, part["identity"],
                              input_global=input_global, shared_tables=tables)
    _prove_part_embedding(rank, path, manifest, local_map, schemes, options.get("fit_tp_size"), tables)

    field = "research_selected_moe"
    execution = None
    if field in options or field in qconfig or field in manifest:
        from .moe_execution import ResearchSelectedMoeInput

        execution = ResearchSelectedMoeInput.from_record(options[field]) if field in options else None
        if (execution is None or not _same_json(qconfig.get(field), execution.config.as_checkpoint())
                or not _same_json(manifest.get(field), execution.record())):
            raise ValueError(f"partition {rank}: {field} disagrees with sealed export identity")
    return owned, local_map, payloads, execution, tables



def _prove_part_residency(rank, path, manifest, local_map, pinned, tp, passthrough):
    """The part's passthrough and host-pinned prices are the bytes of the tables it wrote.

    ``passthrough`` names every source-precision tensor the part wrote. A host_pinned
    record is priced from its table's header; every other one is device-resident and
    sums to ``totals.passthrough_bytes``, so a table is never charged to both pools.
    """
    headers = {}
    for filename in sorted({local_map[name] for name in passthrough}):
        headers.update(tensor_header(path / _leaf(filename))[1])
    for record in pinned.values():
        tensor = record["tensor"]
        if not _same_json(record, host_pinned_record(tensor, headers.get(tensor, {}), tp)):
            raise ValueError(f"partition {rank}: host_pinned {tensor} disagrees with the table it wrote")
    device = sum(end - begin for name in passthrough - {r["tensor"] for r in pinned.values()}
                 for begin, end in (headers[name]["data_offsets"],))
    totals = manifest["totals"]
    if totals.get("passthrough_bytes") != device:
        raise ValueError(f"partition {rank}: totals.passthrough_bytes {totals.get('passthrough_bytes')!r} is not "
                         f"the {device} B of device-resident passthrough tensors it wrote")
    by_rank = host_bytes_by_rank(pinned, tp)
    claims = [row.get("host_resident_bytes", 0) for row in (totals.get("per_rank") or {}).get("ranks", ())]
    if totals.get("host_resident_bytes", 0) != sum(by_rank) or (pinned or any(claims)) and claims != by_rank:
        raise ValueError(f"partition {rank}: host_resident_bytes {totals.get('host_resident_bytes')} and per_rank "
                         f"{claims} disagree with its host_pinned tables {by_rank}")


def _prove_part_embedding(rank, path, manifest, local_map, schemes, tp, shared_tables):
    """A part's embedding module, priced from its written wire, and every per-rank embedding claim.

    An embedding weight is served in a part only as ``embedding_gather`` (a
    ``tied_vocab`` export refuses ``--partition``), and an ``embedding_gather``
    module reads only an embedding weight. Its record, scheme and role are held
    to the parsed container or MCW1 unit; its prices are the export's own
    (``EmbeddingLayout``, or each rank's ``O(1)`` MCW1 slice, over
    ``embedding_partition``); and ``totals.per_rank`` claims exactly those
    bytes on this part and 0 for every other embedding key (tessera#2766).
    """
    from .vocab_geometry import embedding_partition, is_embedding_weight

    embedded = []
    for name, module in manifest["modules"].items():
        structure = module.get("structure")
        if structure == "tied_vocab" or schemes[name].get("structure") == "tied_vocab":
            raise ValueError(f"partition {rank}: {name}: tied_vocab does not support --partition")
        reads = any(is_embedding_weight(role.get("tensor", "")) for role in module["roles"])
        if not reads == (structure == "embedding_gather") == (schemes[name].get("structure") == "embedding_gather"):
            raise ValueError(f"partition {rank}: {name}: an embedding weight is served only, and always, "
                             "as structure embedding_gather")
        if reads:
            embedded.append(name)
    if len(embedded) > 1:
        raise ValueError(f"partition {rank}: multiple embedding modules: {embedded}")
    claimed = {}
    if embedded:
        from safetensors import SafetensorError, safe_open

        from .embedding_layout import EmbeddingLayout
        from .errors import TesseraError
        from .fused_frame import parse_fused
        from .mcw1_wire import MCW1_MAGIC, mcw1_carry_payload_bytes, mcw1_slice_resident_bytes, parse_mcw1
        from .unit_codec import parse_unit_metadata

        name, = embedded
        module, scheme, wire = manifest["modules"][name], schemes[name], f"{name}.wire_bytes"
        if type(tp) is not int or tp < 1 or len(module["roles"]) != 1:
            raise ValueError(f"partition {rank}: {name}: embedding_gather needs one role and a fit_tp_size")
        try:
            with safe_open(str(path / local_map[wire]), framework="np") as handle:
                tensor = handle.get_slice(wire)
                if tensor.get_dtype() != "U8" or len(tensor.get_shape()) != 1:
                    raise ValueError(f"{wire}: expected a one-dimensional uint8 tensor")
                blob = handle.get_tensor(wire).tobytes()
            members = parse_fused(blob)
            if len(members) != 1:
                raise ValueError(f"{wire}: expected one embed_tokens member, got {len(members)}")
            member, = members
            mcw1 = bytes(member.blob[:len(MCW1_MAGIC)]) == MCW1_MAGIC
            meta = (parse_mcw1(member.blob, validate_carries=True) if mcw1
                    else parse_unit_metadata(member.blob, shared_tables=shared_tables))
        except (SafetensorError, TesseraError) as exc:
            raise ValueError(f"{wire}: {exc}") from exc
        if "checkpoint_tensor_bytes" in module:
            raise ValueError(f"partition {rank}: {name}: an embedding_gather module is priced on disk by its "
                             "container_bytes; checkpoint_tensor_bytes belongs to tied_vocab only")
        if mcw1:
            from .serving.scheme import validate_tessera_scheme

            validate_tessera_scheme(scheme, name)  # the scheme the runtime admits, and no other field
            header = meta.header
            ranks = [embedding_partition(header.N, tp, r)[1:] for r in range(tp)]
            carry = [mcw1_carry_payload_bytes(meta, start, stop) for start, stop in ranks]
            priced = [mcw1_slice_resident_bytes(meta, start, stop) for start, stop in ranks]
            fields = {"family": "TESSERA_MCW1", "body": "MCW1", "kind": header.kind, "k_hot": header.k_hot,
                      "k_cold": header.k_cold, "split_row": header.split_row}
            if priced != mcw1_rank_resident_bytes(header.N, header.D, tp, **{f: fields[f] for f in list(fields)[2:]},
                                                  carry_blob_bytes_by_rank=carry if header.kind else None):
                raise ValueError(f"partition {rank}: {name}: the MCW1 slices hold {priced} B, not their price")
            checks = (
                ("member", {"role": member.name, "rows": member.rows}, {"role": "embed_tokens", "rows": header.N}),
                ("module", module, {**fields, "rows": header.N, "cols": header.D, "wire_bytes": len(member.blob),
                                    "container_bytes": len(blob), "resident_bytes_by_rank": priced,
                                    "resident_bytes_resident_mode": mcw1_slice_resident_bytes(meta, 0, header.N),
                                    "carry_blob_bytes_by_rank": carry if header.kind else None}),
                ("scheme", scheme, {**fields, "rows": header.N, "columns": header.D, "wire_bytes": len(blob),
                                    "roles": [["embed_tokens", header.N]]}),
                ("role", module["roles"][0], {**fields, "role": "embed_tokens", "rows": header.N, "cols": header.D,
                                              "wire_bytes": len(member.blob), "blob_bytes": len(member.blob)}),
            )
        else:
            priced = [EmbeddingLayout(meta, *embedding_partition(meta.rows, tp, r)[1:]).resident_bytes()
                      for r in range(tp)]
            checks = (
                ("member", {"role": member.name, "rows": member.rows}, {"role": "embed_tokens", "rows": meta.rows}),
                ("module", module, {"rows": meta.rows, "cols": meta.columns, "grid": meta.grid.name,
                                    "wire_bytes": meta.logical_wire_bytes, "container_bytes": len(blob),
                                    "resident_bytes_resident_mode": EmbeddingLayout(meta, 0, meta.rows).resident_bytes(),
                                    "resident_bytes_by_rank": priced}),
                ("scheme", scheme, {"rows": meta.rows, "columns": meta.columns, "grid": meta.grid.name,
                                    "body": meta.body.name, "plane": meta.manifest.scale_plane.kind.name,
                                    "wire_bytes": len(blob), "roles": [["embed_tokens", meta.rows]]}),
                ("role", module["roles"][0], {"role": "embed_tokens", "rows": meta.rows, "cols": meta.columns,
                                              "grid": meta.grid.name, "wire_bytes": meta.logical_wire_bytes,
                                              "blob_bytes": len(member.blob)}),
            )
        for scope, record, want in checks:
            for field, value in want.items():
                if not _same_json(record.get(field), value):
                    raise ValueError(f"partition {rank}: {name}: manifest {scope} {field}={record.get(field)!r} "
                                     f"disagrees with the wire ({value!r})")
        claimed["embedding_gather_bytes"] = priced
    block = manifest["totals"].get("per_rank")
    if block is None:
        if embedded:
            raise ValueError(f"partition {rank}: an embedding_gather part must carry totals.per_rank")
        return
    ranks = block.get("ranks") if isinstance(block, dict) else None
    if not isinstance(ranks, list) or any(not isinstance(row, dict) or not isinstance(row.get("items"), dict)
                                          for row in ranks):
        raise ValueError(f"partition {rank}: totals.per_rank.ranks must be a list of item records")
    for key in ("embedding_gather_bytes", "tied_vocab_bytes"):
        claims = [row["items"].get(key, 0) for row in ranks]
        if not _same_json(claims, claimed.get(key, [0] * len(ranks))):
            raise ValueError(f"partition {rank}: per_rank {key} {claims!r} disagrees with the "
                             f"embedding module this part wrote ({claimed.get(key, 'none')!r})")
    for row in ranks:
        if not _same_json(row.get("total_bytes"), sum(row["items"].values())):
            raise ValueError(f"partition {rank}: per_rank rank {row.get('rank')!r} total_bytes "
                             f"{row.get('total_bytes')!r} is not the sum of its items")


def _merged_batch_widths(loaded) -> dict | None:
    """The whole run's joined-encode width histogram, or None when any part lacks one."""
    if not all("encode_batch_observed" in row[3] for row in loaded):
        return None
    widths = {}
    for row in loaded:
        histogram = row[3]["encode_batch_observed"]
        if type(histogram) is not dict:
            raise ValueError(
                f"partition {row[0]}: encode_batch_observed must be an object of width "
                f"counts, got {type(histogram).__name__}")
        limit = row[3].get("encode_batch")
        for width, calls in histogram.items():
            # A width is a canonical decimal from 1 up to the part's own encode_batch:
            # "08" would read as 8 and become a second entry for it, and no joined call
            # is wider than the knob that bounds it.
            if (type(width) is not str or not re.fullmatch(r"[1-9][0-9]*", width)
                    or type(limit) is not int or int(width) > limit):
                raise ValueError(
                    f"partition {row[0]}: encode_batch_observed[{width!r}] is not a width "
                    f"from 1 up to the part's encode_batch ({limit!r})")
            # Exactly an integer: a boolean would sum as 0 or 1 and a fraction would
            # stay one, claiming a count the part's own input does not establish.
            if type(calls) is not int or calls < 0:
                raise ValueError(
                    f"partition {row[0]}: encode_batch_observed[{width!r}] must be a "
                    f"non-negative integer count, got {calls!r}")
            widths[width] = widths.get(width, 0) + calls
    return dict(sorted(widths.items(), key=lambda item: int(item[0])))


def _wire_member_heads(handle, start: int, length: int, *, mcw1_member: str | None = None) -> list:
    """The manifest of each member of the fused wire at ``[start, start + length)`` of ``handle``.

    Reads the fused member table and each member's container header and
    manifest, and never a plane region (tessera#3157): kilobytes per wire,
    where the whole wire is the size of its encoded weights.  The framing is
    refused by ``fused_frame``'s own rules, and each head by ``parse_head``.
    """
    from .container import HEADER_BYTES, _HEADER as ARTIFACT_HEADER, parse_head
    from .errors import GrammarError
    from .fused_frame import FUSED_MAGIC, _HEADER, _MEMBER, _VERSION, _check_member, _check_unique_names

    def read(offset, size, what):
        if offset + size > length:
            raise GrammarError(f"truncated fused {what}")
        handle.seek(start + offset)
        data = handle.read(size)
        if len(data) != size:
            raise GrammarError(f"truncated fused {what}")
        return data

    magic, version, count = _HEADER.unpack(read(0, _HEADER.size, "container header"))
    if magic != FUSED_MAGIC or version != _VERSION:
        raise GrammarError("not a Tessera fused container (v1)")
    if count == 0:
        raise GrammarError("a fused container with no members")
    cursor, rows = _HEADER.size, []
    for _ in range(count):
        name_len, member_rows, blob_len = _MEMBER.unpack(read(cursor, _MEMBER.size, "member table"))
        raw = read(cursor + _MEMBER.size, name_len, "member name")
        cursor += _MEMBER.size + name_len
        try:
            name = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GrammarError(f"fused member name is not UTF-8: {raw!r}") from exc
        _check_member(name, name_len, member_rows, blob_len)
        rows.append((name, blob_len))
    _check_unique_names([name for name, _ in rows])
    from .mcw1_wire import MCW1_MAGIC

    heads = []
    for name, blob_len in rows:
        if cursor + blob_len > length:
            raise GrammarError(f"fused member {name!r}: truncated blob")
        if name == mcw1_member and read(cursor, min(blob_len, len(MCW1_MAGIC)), "member") == MCW1_MAGIC:
            cursor += blob_len  # the declared MCW1 unit: no container head and no shared table
            continue
        fixed = min(blob_len, HEADER_BYTES)
        manifest_bytes = ARTIFACT_HEADER.unpack(read(cursor, fixed, "member"))[4] if fixed == HEADER_BYTES else 0
        heads.append(parse_head(read(cursor, min(blob_len, HEADER_BYTES + manifest_bytes), "member")).manifest)
        cursor += blob_len
    if cursor != length:
        raise GrammarError(f"{length - cursor} trailing bytes after the last fused member")
    return heads


def _module_wire_tables(label, path: Path, local_map, modules, referenced=None, *, part_minor=None) -> dict:
    """``{sha256 hex: bytes}`` of each shared table the part's wires name (tessera#2934).

    Every wire is read in file order, and must be a 1-D uint8 fused
    container of Tessera artifacts.  Only each member's header and manifest
    are read and parsed (``_wire_member_heads``), so a part without a shared
    member resolves no grid.  A shared member's table length is its own
    grid's ``2^L`` codes (``unit_codec.window_table_bytes``).
    """
    from .container import SCALE_GRID_SCHEMA_MINOR, SHARED_ALPHABET_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR
    from .manifest import BodyKind
    from .errors import TesseraError

    by_file, mcw1 = {}, set()
    for name, module in modules.items():
        for wire, _record in _module_wires(name, module):
            by_file.setdefault(local_map[wire], []).append(wire)
        # Only a declared MCW1 embedding_gather frames an MCW1 member; any other member is a container.
        if (module.get("structure"), module.get("family"), module.get("body")) == (
                "embedding_gather", "TESSERA_MCW1", "MCW1"):
            mcw1.add(name + ".wire_bytes")
    referenced = {} if referenced is None else referenced.copy()
    for filename, wires in sorted(by_file.items()):
        start, header = tensor_header(path / filename)
        with (path / filename).open("rb") as handle:
            for wire in sorted(wires, key=lambda name: header[name]["data_offsets"][0]):
                lo, hi = header[wire]["data_offsets"]
                if header[wire].get("dtype") != "U8" or header[wire].get("shape") != [hi - lo]:
                    raise ValueError(f"{label}: {wire}: a wire is a one-dimensional "
                                     "uint8 tensor")
                try:
                    heads = _wire_member_heads(handle, start + lo, hi - lo,
                                               mcw1_member="embed_tokens" if wire in mcw1 else None)
                    for head in heads:
                        # A part declares the highest minor its units need (tessera#3178).
                        if (head.schema_minor in (SCALE_GRID_SCHEMA_MINOR, WINDOW_SOURCE_SCHEMA_MINOR)
                                and part_minor is not None and part_minor < head.schema_minor):
                            raise ValueError(f"{label}: {wire}: schema_minor {part_minor} cannot carry a "
                                             f"minor-{head.schema_minor} unit")
                        if (part_minor == SHARED_ALPHABET_SCHEMA_MINOR and head.body is BodyKind.WINDOW
                                and head.shared_alphabet_sha256 is None):
                            raise ValueError(f"{label}: {wire}: a minor-9 part requires WINDOW "
                                             "members to declare shared_alphabet_sha256")
                        if head.shared_alphabet_sha256 is not None:
                            from .unit_codec import window_table_bytes

                            key, nbytes = head.shared_alphabet_sha256.hex(), window_table_bytes(head)
                            if referenced.setdefault(key, nbytes) != nbytes:
                                raise ValueError(f"{label}: {wire}: shared table {key} is "
                                                 f"{nbytes} bytes here and {referenced[key]} elsewhere")
                except TesseraError as exc:
                    raise ValueError(f"{label}: {wire}: {exc}") from exc
    return referenced


def _part_tables(rank, path: Path, manifest, qconfig, local_map) -> dict:
    """Check each part against its declared wire minor before the merge."""
    from .container import SHARED_ALPHABET_SCHEMA_MINORS

    label = f"partition {rank}"
    minor = qconfig.get("schema_minor")
    referenced = _module_wire_tables(label, path, local_map, manifest["modules"], part_minor=minor or 0)
    if referenced and minor not in SHARED_ALPHABET_SCHEMA_MINORS:
        raise ValueError(f"{label}: schema_minor {minor!r} cannot reference shared tables")
    return checkpoint_shared_tables(label, path, manifest, referenced)[1]


def checkpoint_shared_tables(label, path: Path, manifest, referenced) -> tuple:
    """``(sidecar bytes, tables)`` of the checkpoint or part in ``path``: its sidecar proved
    against its manifest's ``shared_alphabets`` record, and holding exactly the tables its
    wires name (``referenced``, from ``_module_wire_tables``; tessera#2934).

    The sidecar is read once, as a regular file and never through a symlink
    (``shared_alphabet.sidecar_bytes``), and its digest and tables are taken
    from those same bytes.
    """
    from .errors import TesseraError
    from .shared_alphabet import SIDECAR_NAME, parse_shared_tables, sidecar_bytes

    record = manifest.get("shared_alphabets")
    try:
        data = sidecar_bytes(path / SIDECAR_NAME)
    except TesseraError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    if record is None:
        if data is not None:
            raise ValueError(f"{label}: {SIDECAR_NAME} is present and its "
                             "manifest declares no shared_alphabets")
        tables = {}
    elif (record.get("file") != SIDECAR_NAME or data is None
            or hashlib.sha256(data).hexdigest() != record.get("sha256")):
        raise ValueError(f"{label}: {SIDECAR_NAME} is not the file its manifest's "
                         "shared_alphabets record names")
    else:
        try:
            tables = parse_shared_tables(data, path / SIDECAR_NAME)
        except TesseraError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        if {key: len(table) for key, table in tables.items()} != record.get("tables"):
            raise ValueError(f"{label}: {SIDECAR_NAME} holds other tables than its "
                             "manifest's shared_alphabets record lists")
    held = {key: len(table) for key, table in tables.items()}
    if data is not None and not held:
        raise ValueError(f"{label}: {SIDECAR_NAME} is empty")
    if held != referenced:
        other = sorted((key, held[key], referenced[key]) for key in held.keys() & referenced.keys()
                       if held[key] != referenced[key])
        raise ValueError(
            f"{label}: {SIDECAR_NAME} must hold exactly the shared tables its wires "
            f"name: missing {sorted(referenced.keys() - held.keys())}, unnamed "
            f"{sorted(held.keys() - referenced.keys())}, of another length (held, named) {other}")
    return data or b"", tables


def merge_serving_parts(paths, out: Path, source: Path, *, move=False,
                        source_digest_cache=None, verify_digests=False) -> dict:
    """Prove identities, ownership and written tensor coverage before publishing.

    ``source_digest_cache`` (a :class:`tessera.source_digest_cache.SourceDigestCache`)
    lets the whole-source pass reuse stat-bound shard digests instead of
    re-reading every shard; the merged manifest then records ``source_proof``
    with the receipt, whose ``mode`` is ``stat-bound`` when any digest was
    reused. Without it the pass hashes every shard and no ``source_proof`` is
    written. A part bound by sha256 has every output shard hashed; parts
    bound by size (tessera#3157) are proved by size, source and output alike,
    with no payload read, and ``verify_digests`` -- a release -- refuses them.
    """
    from .container import SHARED_ALPHABET_SCHEMA_MINORS
    from .shared_alphabet import SIDECAR_NAME, checkpoint_sidecar

    out, source = Path(out), Path(source)
    if out.exists():
        raise ValueError(f"merge output already exists: {out}")
    loaded = []
    for path in map(Path, paths):
        manifest = read_serving_manifest(path / "tessera_serving_manifest.json")
        part = manifest.get("export_partition", {})
        if part.get("schema") != SCHEMA:
            raise ValueError(f"{path}: unsupported serving partition schema")
        config = read_serving_manifest(path / "tessera_part_config.json")
        index = read_serving_manifest(path / "model.safetensors.index.json")
        loaded.append((part["index"], path, part, manifest, config, index))
    if not loaded:
        raise ValueError("no serving partitions supplied")
    loaded.sort(key=lambda row: row[0])
    count = loaded[0][2]["count"]
    if (type(count) is not int or count < 1 or
            [r[0] for r in loaded] != list(range(count)) or
            any(r[2]["count"] != count for r in loaded)):
        raise ValueError("partition coverage must contain each INDEX in 0..COUNT-1 exactly once")
    # Each part stamps only the shards it read, so ``source`` differs between
    # honest parts; it is proved against --source below, and everything else
    # in the identity must be equal.
    shared = lambda ident: {k: v for k, v in ident.items() if k != "source"}
    identity = loaded[0][2]["identity"]
    shared_identity = shared(identity)
    if any(not _same_json(shared(row[2]["identity"]), shared_identity) for row in loaded[1:]):
        raise ValueError("serving partition identity mismatch (plan, encoder or runtime)")
    # Equal identities seal one digest mode; each part's fields must carry it.
    digests = [_part_digests(rank, part, verify_digests) for rank, _path, part, *_ in loaded][0]
    # The one pass over the whole source; every part's stamp is held to it.
    whole = source_part_identity(source, digest_cache=source_digest_cache, verify_digests=digests)
    for rank, path, part, *_ in loaded:
        prove_source_part(part["identity"].get("source"), whole, f"partition {rank}")
    expected_source = set(whole["tensors"])
    source_config = read_serving_manifest(source / "config.json")
    source_config.pop("quantization_config", None)
    # What the merged artifact says about slicing is what every part said, and
    # a part that says nothing is not overridden into saying something: the
    # keys travel only when the first part carries them, every part must agree,
    # and a merge of parts written before the declaration existed produces an
    # artifact that declares nothing -- which the loader gate then refuses
    # above one rank rather than reading as permission (tessera#328).
    base_format = base_slicing = research_execution = None
    passthrough_key = "passthrough_quantization_config"
    first = loaded[0][4]["quantization_config"]
    passthrough = {passthrough_key: first[passthrough_key]} if passthrough_key in first else {}
    # A placement map is plan-wide: every part carries all of it, and the parts agree.
    placement = {"embed_placement": first["embed_placement"]} if "embed_placement" in first else {}
    plan_schema = loaded[0][3].get("plan_schema")
    modules, groups, weight_map, copies, tables, pinned = {}, {}, {}, [], {}, {}
    ignore, covered = set(), set()
    passthrough_bytes = 0
    # Every part's output shards hash ahead on a bounded pool (tessera#499);
    # each digest is still taken, and each refusal raised, where the serial
    # loop hashed that file, so a refusal names the file it named before.
    with _HashAhead(_output_payloads(loaded) if digests else ()) as hashed:
        for rank, path, part, manifest, config, index in loaded:
            owned, local_map, payloads, research_execution, part_tables = _prove_part_contents(
                rank, count, path, part, manifest, index, whole, source, source_config,
                hashed.sha256 if digests else None, config=config)
            # A digest key names its bytes, so two parts that share a table agree on it.
            tables.update(part_tables)
            if not _same_json(manifest.get("plan_schema"), plan_schema):
                raise ValueError(f"partition {rank}: the parts disagree on plan_schema")
            if covered & owned:
                raise ValueError(f"partition {rank}: source tensor coverage disagrees with ownership")
            covered.update(owned)
            qconfig = config["quantization_config"]
            for key, agreed in ((passthrough_key, passthrough), ("embed_placement", placement)):
                if not _same_json({k: qconfig[k] for k in (key,) if k in qconfig}, agreed):
                    raise ValueError(f"partition {rank}: the parts disagree on {key}")
            slicing = {k: qconfig[k] for k in ("schema_minor", "tp_agnostic") if k in qconfig}
            if rank == 0:
                base_format, base_slicing = qconfig["format"], slicing
            if qconfig["format"] != base_format:
                raise ValueError("partition quantization config disagrees")
            if not _same_json(slicing, base_slicing):
                raise ValueError(
                    f"partition {rank}: the parts disagree about what their bytes admit at load "
                    "(schema_minor / tp_agnostic) -- they were written by different exporters, "
                    "and a merged artifact may not declare more than every part of it does")
            part_pinned = manifest.get("host_pinned_modules", {})
            if (modules.keys() & manifest["modules"].keys() or groups.keys() & qconfig["config_groups"].keys()
                    or pinned.keys() & part_pinned.keys()):
                raise ValueError("module, config group or host_pinned table is claimed by two partitions")
            modules.update(manifest["modules"])
            pinned.update(part_pinned)
            groups.update(qconfig["config_groups"])
            ignore.update(qconfig["ignore"])
            for payload, filename in payloads:
                copies.append((payload, f"part-{rank:05d}-{filename}"))
            if weight_map.keys() & local_map.keys():
                raise ValueError("tensor appears in two partitions")
            weight_map.update({n: f"part-{rank:05d}-{s}" for n, s in local_map.items()})
            passthrough_bytes += manifest["totals"]["passthrough_bytes"]
    if covered != expected_source:
        raise ValueError("source tensor coverage is incomplete")
    require_part_runtime_names(source_config, weight_map)
    if ignore & modules.keys():
        raise ValueError("a merged target is also declared ignored")
    validate_explicit_plan(identity["options"].get("plan"), modules, groups, source_tensors=expected_source,
                           embed_placement=placement.get("embed_placement"), host_pinned_modules=pinned,
                           ignore=ignore)
    if placement and not groups:
        raise ValueError("embed_placement needs a Tessera config group, and no part wrote one: "
                         "TesseraConfig, which serves the placement, reads only config_groups checkpoints")
    config = copy.deepcopy(source_config)
    if research_execution is not None:
        research_execution.config.require_targets(
            {target: group["scheme"] for group in groups.values() for target in group["targets"]},
            "resident")
    execution_config = ({"research_selected_moe": research_execution.config.as_checkpoint()}
                        if research_execution is not None else {})
    if groups or base_slicing.get("schema_minor") not in SHARED_ALPHABET_SCHEMA_MINORS:
        config["quantization_config"] = {
            "quant_method": checkpoint_quant_method(groups), "format": base_format,
            **base_slicing, **execution_config, **passthrough, **placement, "config_groups": groups,
            "ignore": sorted(ignore)}
    elif passthrough:
        config["quantization_config"] = passthrough[passthrough_key]
    manifest = copy.deepcopy(loaded[0][3])
    manifest.pop("export_partition")
    manifest["requires_lanes"] = canonical_required_lanes(identity["options"].get("require_lane"))
    if "vllm_fp4_predicate" in manifest:
        quant = config.get("quantization_config") or {}
        manifest["vllm_fp4_predicate"] = fp4_predicate_record(
            quant.get("quant_method"), quant.get("format", ""), manifest["vllm_fp4_predicate"]["attested"])
    observed = _merged_batch_widths(loaded)
    if observed is not None:
        manifest["encode_batch_observed"] = observed
    else:
        # A partial observation is not a histogram of the whole merged run.
        manifest.pop("encode_batch_observed", None)
    manifest["modules"] = modules
    field = "output_sha256" if digests else "output_sizes"
    manifest["merged_from"] = [{"index": r[0], "path": str(r[1]), field: r[2][field]} for r in loaded]
    # The published artifact records the whole source this merge proved, not
    # part 0's subset.
    manifest["export_identity"] = {**identity, "source": whole}
    if source_digest_cache is not None and digests:  # a size pass takes no digest from it
        manifest["source_proof"] = source_digest_cache.receipt()
    moe = manifest["routed_moe"]
    for field in ("modules", "quantized_stacks"):
        moe[field] = sorted({name for row in loaded for name in row[3]["routed_moe"][field]})
    for field in ("packed_source_tensors", "unpacked_source_tensors", "quantized_source_tensors", "quantized_logical_units"):
        moe[field] = sum(row[3]["routed_moe"][field] for row in loaded)
    moe["disposition"] = ("quantized" if moe["quantized_stacks"] and not moe["modules"]
                          else "mixed" if moe["quantized_stacks"] else "passed_through_bf16")
    size = sum(payload.stat().st_size for payload, _ in copies)
    # The merged sidecar is priced from the bytes written below, before anything is published.
    sidecar, shared_record = checkpoint_sidecar(tables)
    host_by_rank = host_bytes_by_rank(pinned, identity["options"].get("fit_tp_size"))
    manifest["totals"] = summarize_modules(modules, passthrough_bytes, size + len(sidecar), len(sidecar),
                                           host_resident_bytes=sum(host_by_rank))
    manifest.pop("shared_alphabets", None)
    manifest.pop("host_pinned_modules", None)
    if pinned:
        manifest["host_pinned_modules"] = pinned
    # Each part proved its own embedding module and claims; the merge holds them to one module.
    embedded = [name for name, module in modules.items() if module.get("structure") == "embedding_gather"]
    if len(embedded) > 1:
        raise ValueError(f"multiple embedding modules across partitions: {embedded}")
    fit = [row[3]["totals"].get("per_rank") for row in loaded]
    if any(block is not None for block in fit):
        tp = identity["options"]["fit_tp_size"]
        draft = merged_mtp_draft_layers(source_config, [b["mtp_draft_layers"] for b in fit if b is not None])
        routed = [0] * tp
        duplicate = 0
        for block in fit:
            if (block is None or block["tp_size"] != tp
                    or [row["rank"] for row in block["ranks"]] != list(range(tp))):
                raise ValueError("partition per_rank pricing differs from the export geometry")
            for rank, row in enumerate(block["ranks"]):
                routed[rank] += row["items"]["routed_moe_resident_mode_bytes"]
            duplicate += block["ranks"][0]["items"]["mtp_draft_embed_head_duplicate_bytes"]
        target = identity["options"].get("target_platform")
        merge_backend = target if is_rdna_pricing_backend(target) else "cuda"
        manifest["totals"]["per_rank"] = per_rank_fit_items(
            tp_size=tp, routed_bytes_by_rank=routed, mtp_duplicate_bytes=duplicate,
            mtp_layers=draft, dense_static_scale_bytes=dense_static_scale_bytes(modules, backend=merge_backend),
            embedding_structure="embedding_gather",
            embedding_bytes_by_rank=modules[embedded[0]]["resident_bytes_by_rank"] if embedded else (),
            host_resident_bytes_by_rank=host_by_rank)
    # No output directory or loadable config exists until every proof above passes.
    out.mkdir(parents=True)
    transfer = shutil.move if move else shutil.copy2
    for payload, name in copies:
        destination = out / name
        transfer(str(payload), str(destination))
        # A completed artifact must be readable by the serving identity,
        # including root-squashed containers on NFS. Copy-mode source parts
        # keep their private modes; only the destination gains read bits.
        make_artifact_readable(destination)
    if tables:
        (out / SIDECAR_NAME).write_bytes(sidecar)
        make_artifact_readable(out / SIDECAR_NAME)
        manifest["shared_alphabets"] = shared_record
    for pattern in ("*.json", "*.txt", "*.jinja", "*.model"):
        for aux in source.glob(pattern):
            if aux.name not in ("config.json", "model.safetensors.index.json", "tessera_serving_manifest.json", "tessera_part_config.json"):
                shutil.copy2(aux, out / aux.name)
    (out / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": size}, "weight_map": weight_map}, indent=2))
    write_serving_manifest(out / "tessera_serving_manifest.json", manifest)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return manifest
