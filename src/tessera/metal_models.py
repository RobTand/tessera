"""Which checkpoint tensors an Apple Silicon model reads, and what it must cover (tessera#2567).

A Tessera checkpoint holds the wire of each quantized module beside the BF16 tensors that stay
as they were.  ``plan_load`` reads the serving manifest and the checkpoint's weight map and says
which wire replaces which ``mlx`` module, which tensors go through the model's own ``sanitize``
untouched, which are the n-gram table's shards, and which are dropped.  ``check_coverage`` then
holds the swapped model against that plan before ``load_weights(strict=True)``, so a defect is
named here and does not surface as a bare ``mlx`` shape error.

Nothing here imports ``mlx``, ``torch`` or a checkpoint file.  The two name rules the model owns
are passed in: ``translate(raw tensor) -> mlx key | None`` (``None``: ``sanitize`` drops it) and
``ple(raw tensor) -> n-gram shard index | None``.  The plan never reads the family name: a wire
is a wire whatever grid it carries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .checkpoint_files import _leaf, wire_input_scale_key
from .errors import GrammarError

# Same values as dispatch_spec.MOE_SHARD_PROJECTIONS; kept local so metal_models stays stdlib-only.
_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_WIRE_SUFFIXES = (".wire", ".wire_bytes")


@dataclass(frozen=True)
class DenseSwap:
    """One ``nn.Linear`` replaced by planes of one source tensor, as ``(container key, role, row offset)``."""
    mlx_path: str
    members: "tuple[tuple[str, str, int], ...]"


@dataclass(frozen=True)
class RoutedSwap:
    """One ``SwitchGLU`` replaced by experts ``0..E-1``, each ``{gate_proj|up_proj|down_proj: wire key}``."""
    mlx_path: str
    experts: "tuple[Mapping[str, str], ...]"


@dataclass(frozen=True)
class VocabSwap:
    """The tied vocabulary: one wire serving both the embedding and the head."""
    mlx_path: str
    key: str


@dataclass(frozen=True)
class LoadPlan:
    dense: "tuple[DenseSwap, ...]"
    routed: "tuple[RoutedSwap, ...]"
    vocab: "VocabSwap | None"
    passthrough: Mapping[str, str]            # raw tensor -> shard file, fed to ``sanitize``
    ple_shards: "tuple[tuple[str, str], ...]"  # (raw tensor, shard file) in n-gram shard order
    ignored_scales: "tuple[str, ...]"          # activation scales this lane names and does not read
    dropped: "tuple[str, ...]"                 # raw tensors ``sanitize`` drops (vision, MTP)
    files: "tuple[str, ...]"                   # the shard files a load opens


def _field(record: Mapping, key: str, owner: str):
    if not isinstance(record, Mapping) or key not in record:
        raise GrammarError(f"{owner}: manifest entry has no {key!r}")
    return record[key]


def _module_path(translate: Callable[[str], "str | None"], tensor: str, suffix: str, owner: str) -> str:
    path = translate(tensor)
    if path is None or not path.endswith(suffix):
        raise GrammarError(f"{owner}: {tensor!r} translates to {path!r}, not a key ending in {suffix!r}")
    return path.removesuffix(suffix)


def plan_load(manifest: Mapping, weight_map: Mapping[str, str], translate: Callable[[str], "str | None"],
              ple: Callable[[str], "int | None"]) -> LoadPlan:
    """The plan for ``manifest`` over ``weight_map`` (``tensor -> shard file``), refusing by name what it cannot place."""
    modules = _field(manifest, "modules", "manifest")
    if not isinstance(modules, Mapping):
        raise GrammarError("manifest: 'modules' must be a mapping")
    wires: "dict[str, str]" = {}

    def claim(key: str, owner: str) -> str:
        if not key.endswith(_WIRE_SUFFIXES):
            raise GrammarError(f"{owner}: {key!r} is not a wire key (.wire or .wire_bytes)")
        if key not in weight_map:
            raise GrammarError(f"{owner}: wire key {key!r} is not in the weight map")
        if key in wires:
            raise GrammarError(f"{owner}: wire key {key!r} is also claimed by {wires[key]}")
        wires[key] = owner
        return key

    sources: "dict[str, list[tuple[int, int, str, str]]]" = {}
    routed, vocab = [], None
    for name, module in modules.items():
        roles = _field(module, "roles", name)
        if not isinstance(roles, list) or not roles:
            raise GrammarError(f"{name}: a module declares at least one role")
        structure = module.get("structure")
        if structure in (None, "dense"):
            container = claim(name + ".wire_bytes", name)
            for role in roles:
                offset = _field(role, "row_offset", name)
                rows = _field(role, "rows", name)
                role_name = _field(role, "role", name)
                padding = role.get("padding_rows", 0)
                if type(offset) is not int or offset < 0:
                    raise GrammarError(f"{name}: role {role_name!r} has invalid row_offset {offset!r}")
                if type(rows) is not int or rows <= 0:
                    raise GrammarError(f"{name}: role {role_name!r} has invalid rows {rows!r}")
                if type(padding) is not int or padding != 0:
                    raise GrammarError(f"{name}: role {role_name!r} has unsupported padding_rows {padding!r}")
                sources.setdefault(_field(role, "tensor", name), []).append((offset, rows, container, role_name))
        elif structure == "routed_moe":
            routed.append(_routed(name, module, roles, weight_map, translate, claim))
        elif structure == "tied_vocab":
            if vocab is not None or len(roles) != 1:
                raise GrammarError(f"{name}: expected one tied vocabulary of one role")
            vocab = VocabSwap(_module_path(translate, _field(roles[0], "tensor", name), ".weight", name),
                              claim(name + ".wire_bytes", name))
        else:
            raise GrammarError(f"{name}: unknown structure {structure!r}")

    dense = []
    for tensor, members in sources.items():
        members.sort()
        offsets = [offset for offset, _, _, _ in members]
        if len(set(offsets)) != len(offsets):
            raise GrammarError(f"{tensor}: two roles start at the same row offset {offsets}")
        expected_offset = 0
        for offset, rows, _, _ in members:
            if offset != expected_offset:
                raise GrammarError(f"{tensor}: roles do not tile contiguously from 0 "
                                   f"(expected row_offset {expected_offset}, got {offset})")
            expected_offset += rows
        dense.append(DenseSwap(_module_path(translate, tensor, ".weight", tensor),
                               tuple((container, role, offset) for offset, _, container, role in members)))
    swapped = [swap.mlx_path for swap in (*dense, *routed, *([vocab] if vocab else []))]
    if len(set(swapped)) != len(swapped):
        raise GrammarError(f"two swaps replace one module: {sorted(p for p in set(swapped) if swapped.count(p) > 1)}")

    ignored = sorted(scale for scale in map(wire_input_scale_key, wires) if scale in weight_map)
    claimed = wires.keys() | set(ignored)
    ple_shards: "dict[int, tuple[str, str]]" = {}
    passthrough: "dict[str, str]" = {}
    dropped = []
    for key in sorted(weight_map):
        if key in claimed:
            continue
        shard = ple(key)
        if shard is not None:
            if type(shard) is not int or shard < 0:
                raise GrammarError(f"{key}: n-gram shard index {shard!r} is not a non-negative integer")
            if shard in ple_shards:
                raise GrammarError(f"{key}: n-gram shard index {shard} is already held by {ple_shards[shard][0]}")
            ple_shards[shard] = (key, _leaf(weight_map[key]))
        elif key.endswith(_WIRE_SUFFIXES):
            raise GrammarError(f"{key}: a wire tensor the manifest does not declare")
        elif translate(key) is None:
            dropped.append(key)
        else:
            passthrough[key] = _leaf(weight_map[key])
    if sorted(ple_shards) != list(range(len(ple_shards))):
        raise GrammarError(f"n-gram shards {sorted(ple_shards)} are not 0..{len(ple_shards) - 1}")

    ordered = tuple(ple_shards[i] for i in range(len(ple_shards)))
    files = {_leaf(weight_map[key]) for key in wires} | set(passthrough.values()) | {shard for _, shard in ordered}
    return LoadPlan(tuple(sorted(dense, key=lambda s: s.mlx_path)), tuple(sorted(routed, key=lambda s: s.mlx_path)),
                    vocab, passthrough, ordered, tuple(ignored), tuple(dropped), tuple(sorted(files)))


def _routed(name: str, module: Mapping, roles: list, weight_map: Mapping[str, str], translate, claim) -> RoutedSwap:
    if not name.endswith(".experts"):
        raise GrammarError(f"{name}: a routed module is named <parent>.experts")
    by_expert: "dict[int, dict[str, str]]" = {}
    for role in roles:
        expert, projection = _field(role, "expert", name), _field(role, "role", name)
        if type(expert) is not int or projection not in _EXPERT_PROJECTIONS:
            raise GrammarError(f"{name}: expert {expert!r}, role {projection!r}: expected an integer expert and a role in {_EXPERT_PROJECTIONS}")
        held = by_expert.setdefault(expert, {})
        if projection in held:
            raise GrammarError(f"{name}: expert {expert} declares {projection} twice")
        held[projection] = claim(_field(role, "wire", name), name)
    if sorted(by_expert) != list(range(len(by_expert))) or module.get("experts", len(by_expert)) != len(by_expert):
        raise GrammarError(f"{name}: experts {sorted(by_expert)} are not 0..{module.get('experts', len(by_expert)) - 1}")
    for expert, held in by_expert.items():
        if set(held) != set(_EXPERT_PROJECTIONS):
            raise GrammarError(f"{name}: expert {expert} holds {sorted(held)}, not {sorted(_EXPERT_PROJECTIONS)}")
    router_key = name.removesuffix(".experts") + ".gate.weight"
    if router_key not in weight_map:
        raise GrammarError(f"{name}: router key {router_key!r} is not in the weight map")
    router = _module_path(translate, router_key, ".gate.weight", name)
    return RoutedSwap(router + ".switch_mlp", tuple(by_expert[e] for e in range(len(by_expert))))


def _named(keys) -> str:
    keys = sorted(keys)
    return f"{len(keys)} ({', '.join(keys[:8])}{', ...' if len(keys) > 8 else ''})"


def check_coverage(plan: LoadPlan, model_params: Mapping[str, "tuple[int, ...]"],
                   sanitized: Mapping[str, "tuple[int, ...]"], rows_of: Callable[[DenseSwap], int],
                   linear_out_features: Mapping[str, int]) -> None:
    """Refuse, naming each key, a swapped model that ``sanitized`` does not exactly cover.

    ``model_params`` is the swapped model's parameter shapes; ``sanitized`` is the shapes the
    model's ``sanitize`` makes of ``plan.passthrough``.  Each dense swap's planes must also
    have the out_features of the ``nn.Linear`` they replace (``linear_out_features``, by path).
    """
    problems = []
    if missing := model_params.keys() - sanitized.keys():
        problems.append(f"the checkpoint does not supply {_named(missing)} parameters")
    if extra := sanitized.keys() - model_params.keys():
        problems.append(f"the model has no parameter for {_named(extra)} checkpoint tensors")
    if wrong := [k for k in model_params.keys() & sanitized.keys() if tuple(model_params[k]) != tuple(sanitized[k])]:
        problems.append("shape mismatch " + ", ".join(f"{k}: model {tuple(model_params[k])} != checkpoint {tuple(sanitized[k])}"
                                                      for k in sorted(wrong)[:8]))
    for swap in plan.dense:
        want = linear_out_features.get(swap.mlx_path)
        if want is None:
            problems.append(f"{swap.mlx_path}: the model has no linear to swap")
        elif rows_of(swap) != want:
            problems.append(f"{swap.mlx_path}: planes have {rows_of(swap)} rows, the linear has {want}")
    if problems:
        raise GrammarError("; ".join(problems))
