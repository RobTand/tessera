"""The "graph equals eager" receipt: what a CUDA-graph serve is attested to compute (tessera#702).

A ship card's ``native_export.graph`` slot (PrismaQuant ``shipcard.py``) needs
more than "loads and generates with graphs on": the graph serve must compute
what the eager serve computes, because every cell, census and KL receipt was
measured eager.  This module is the one home of the receipt that says so: its
schema, the rule that makes it ``equal``, and :func:`verify`, the check a
consumer runs against the serve it is about to publish.  A consumer calls
:func:`verify`; it does not re-derive the rule.

THE MEASUREMENT.  One eager pool and one or more graph arms, each a serve of
the same model, image, Tessera tree and serve settings except the execution
mode, run the tessera#508 equality set
(``experiments/glm53_508_graph_qual/equal-508.py``): greedy completions with
top-20 logprobs, batch 1 at prompt lengths 1..2000 and batches 2..8 admitted
paused, 48 choices per pass, two passes per serve.  A graph choice is a
MEMBER when its token ids and every top-20 list are bit-identical to the same
choice of some eager run of the same batch. Every arm, eager or graph, carries
the same :data:`SHARED_ARM_SCOPE` and the header's image and Tessera source
digest (:data:`ARM_HEADER_FIELDS`): only the compilation config separates them,
or the pool judges another serve (tessera#1226). An arm is ``equal`` when every
choice is a member and every captured FULL graph descriptor has a successful
host replay in the same rank, process, owner and capture bound, and no owner
recorded a replay failure.

THE SCOPE.  An arm attests exactly the serve it ran: image, model (by config
digest), Tessera source digest, ``compilation_config`` as given, speculative
token count, ``max_model_len``, ``max_num_seqs`` and tensor-parallel size.
:func:`verify` matches every one of them exactly; nothing is extrapolated
from a stub to an artifact, from TP 1 to TP 2, or from one ``max_model_len``
to another.

THE SCREEN.  The equality set stops at 2048 tokens by construction: above
the sparse-attention threshold (:data:`SPARSE_THRESHOLD_KEYS`: GLM-5.3's
``index_topk``, Qwen4's ``indexer_budget``, both 2048) the stock top-k writes
its selection in arrival order and eager does not reproduce itself.  The
long-context class is therefore recorded as a ``screens`` entry (membership
against the eager pool's outcomes), never as part of the verdict.

THE ARCHITECTURE.  Nothing in the rule is GLM-shaped.  Replay coverage reads
the owner evidence the tessera#702 observer
(``experiments/glm53_508_graph_qual/digest/usercustomize.py``) writes for
every ``CudaGraphManager`` of vLLM's V2 runner, whatever the model: a serve
with no ``max_seq_len`` class split (every Qwen4 serve) records
``max_seq_len: null`` on each descriptor, which :func:`replayed_everything`
accepts.  The model names its threshold under its own config key, and
``runtime.interface`` names the vLLM interface the arms were inspected on.

THE FABRIC (v2, CEO decision dec-1005-003356-6ba2).  A tensor-parallel serve
reduces across the two Sparks over sockets or over RoCE, and the two are two
all-reduces: an eager pool measured on one does not judge a graph arm, or a
card, on the other.  The fabric is therefore scope, read from what NCCL
reported on every rank: ``socket`` or ``roce`` at tensor parallel 2 or more,
``none`` for a one-rank serve, which reduces across nothing.  A v1 receipt
(no fabric) stays readable -- :func:`finish` still re-derives it -- but
:func:`verify` refuses it for a card, whose fabric it cannot attest.

Schema ``tessera.graph_equals_eager.v2`` (JSON object):

- ``schema``, ``verdict`` (``equal`` | ``not_equal``), ``issue``;
- ``runtime``: ``image`` (by digest), ``fabric`` (``socket`` | ``roce`` |
  ``none``), ``vllm``, ``interface`` (the inspected vLLM interface name);
- ``tessera``: ``commit``, ``src_sha256``;
- ``model``: ``path``, ``config_sha256``, and its sparse threshold under the
  config's own key (:func:`sparse_threshold`);
- ``equality_set``: ``name``, ``script_sha256``, ``choices_per_pass``;
- ``eager_pool``: list of arm records;
- ``arms``: list of graph arm records (``arm_schema`` ``tessera.graph_arm.v2`` names the job in
  ``flux_job_id``; an arm with no ``arm_schema`` predates it and names it ``pb_action``), each ``{name, arm_schema, flux_job_id, host,
  compilation_config, speculative_tokens, max_model_len, max_num_seqs,
  tensor_parallel_size, resolved: {custom_ops, ir_op_priority},
  execution, dispatch_attempt, graph: {processes: [{rank, emitter_rank, pid, final, attempt, owner_evidence}]},
  passes: [{name, members, choices}], replayed_everything, equal}``;
- ``attests``: one entry per ``equal`` arm, the scope :func:`verify` matches;
- ``screens``, ``not_measured``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from tessera.graph_equality import CHOICES_PER_PASS

SCHEMA = "tessera.graph_equals_eager.v2"
#: The schema before the fabric was scope: readable, never a card's attestation.
SCHEMA_V1 = "tessera.graph_equals_eager.v1"

#: The serve fields an attestation is scoped to; :func:`verify` matches each exactly.
SCOPE_FIELDS = ("image", "model_config_sha256", "tessera_src_sha256", "compilation_config",
                "speculative_tokens", "max_model_len", "max_num_seqs", "tensor_parallel_size",
                "fabric")

#: The scope fields each arm record carries itself (:func:`attestation` reads them off the arm).
ARM_SCOPE_FIELDS = ("compilation_config", "speculative_tokens", "max_model_len", "max_num_seqs",
                    "tensor_parallel_size")
#: The arm-local scope every eager and graph arm of one receipt shares: all of it but the
#: compilation config, which is what separates a graph arm from its eager pool (tessera#1226).
SHARED_ARM_SCOPE = tuple(f for f in ARM_SCOPE_FIELDS if f != "compilation_config")
assert set(ARM_SCOPE_FIELDS) <= set(SCOPE_FIELDS)
#: Each arm's own record of a header fact, ``(arm field, header block, header field)``: an arm
#: measured on another image or Tessera tree is another serve (tessera#1226).
ARM_HEADER_FIELDS = (("image", "runtime", "image"), ("src_sha256", "tessera", "src_sha256"))

#: The text-config keys that name a model's sparse-attention selection threshold: GLM-5.3's
#: indexer ``index_topk`` and Qwen4's QSA ``indexer_budget``.
SPARSE_THRESHOLD_KEYS = ("index_topk", "indexer_budget")

#: The fabrics a tensor-parallel serve reduces over; ``none`` is the one-rank serve's.
FABRICS = ("socket", "roce")
NO_FABRIC = "none"


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def fabric_refusal(fabric: Any, tensor_parallel_size: Any) -> str | None:
    """Why ``fabric`` cannot be this serve's, or None: socket/roce above one rank, none at one."""
    if not _positive_int(tensor_parallel_size):
        return f"invalid tensor_parallel_size ({type(tensor_parallel_size).__name__})"
    if not isinstance(fabric, str):
        return f"invalid fabric ({type(fabric).__name__})"
    if tensor_parallel_size == 1:
        return None if fabric == NO_FABRIC else (
            f"fabric {fabric!r} at tensor_parallel_size 1, which reduces across nothing ({NO_FABRIC!r})")
    if fabric not in FABRICS:
        return (f"fabric {fabric!r} at tensor_parallel_size > 1: "
                f"a tensor-parallel serve names one of {list(FABRICS)}")
    return None


def sparse_threshold(text_config: Mapping) -> dict[str, int]:
    """``{key: value}`` of the one sparse threshold a model's text config names, or raise.

    The equality set's 2048-token bound and the long-context screen are stated
    against this value, so a receipt that cannot name it is refused here.
    """
    found = {k: text_config[k] for k in SPARSE_THRESHOLD_KEYS if text_config.get(k) is not None}
    if len(found) != 1 or not all(_positive_int(v) for v in found.values()):
        raise ValueError(f"the model config must name exactly one positive sparse threshold "
                         f"of {list(SPARSE_THRESHOLD_KEYS)}, got {found}")
    return found


def canonical(value: Any) -> str:
    """One spelling per JSON value, so two equal configs compare equal."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def names_refusal(eager: list[str], graph: list[str]) -> str | None:
    """Roles and their two expanded pass identities must be independent."""
    if not eager or not graph:
        return "eager and graph populations must both be present"
    names = eager + graph
    if any(not isinstance(n, str) or not n for n in names):
        return "arm names must be nonempty strings"
    expanded = [p for n in names for p in (n, f"{n}-r2")]
    if len(set(expanded)) != len(expanded):
        return "duplicate or overlapping arm roles or expanded pass names"
    return None


def complete_passes(arm: dict) -> bool:
    """Exactly the two required passes, with integral complete population counters.

    Eager membership may vary: completeness is not eager repeat-exactness.
    """
    passes = arm.get("passes") or []
    name = arm.get("name")
    return (len(passes) == 2
            and {p.get("name") for p in passes} == {name, f"{name}-r2"}
            and all(type(p.get("choices")) is int
                    and p["choices"] == CHOICES_PER_PASS
                    and type(p.get("members")) is int
                    and 0 <= p["members"] <= CHOICES_PER_PASS for p in passes))


def population_refusal(receipt: dict) -> str | None:
    """The shared population gate, independent of declared verdicts and totals."""
    eager, graph = receipt.get("eager_pool") or [], receipt.get("arms") or []
    why = names_refusal([a["name"] for a in eager], [a["name"] for a in graph])
    if why:
        return why
    total = receipt.get("equality_set", {}).get("choices_per_pass")
    if type(total) is not int or total != CHOICES_PER_PASS:
        return "equality_set choices_per_pass contradicts the authoritative protocol"
    first = (eager + graph)[0]
    header = {f: (receipt.get(block) or {}).get(key) for f, block, key in ARM_HEADER_FIELDS}
    if not all(isinstance(v, str) and v for v in header.values()):
        return f"malformed receipt header: it names no image or Tessera source digest ({header})"
    for arm in eager + graph:
        missing = [f for f in (*SHARED_ARM_SCOPE, *header) if f not in arm]
        differ = [f for f in SHARED_ARM_SCOPE if f not in missing
                  and canonical(arm[f]) != canonical(first.get(f))]
        differ += [f for f in header if f not in missing and arm[f] != header[f]]
        if missing or differ:
            return (f"arm {arm['name']} is not one measurement with arm {first['name']} and the "
                    f"header: shared scope missing {missing}, differing {differ}")
    for records, role in ((eager, "eager"), (graph, "graph")):
        for arm in records:
            observed = arm.get("enforce_eager")
            if arm.get("execution") != role or (observed is not None and observed is not (role == "eager")):
                return f"arm {arm['name']} conflicts with its declared {role} role"
            if not complete_passes(arm):
                return f"malformed population for arm {arm['name']}: incomplete or invalid required equality passes"
    return None


def arm_equal(arm: dict) -> bool:
    """Every authoritative choice in both required passes is a member, with replay."""
    return (complete_passes(arm)
            and all(p["members"] == CHOICES_PER_PASS for p in arm["passes"])
            and bool(arm.get("replayed_everything")))


_DESCRIPTOR_FIELDS = ("mode", "tokens", "num_reqs", "max_seq_len", "uniform_token_count",
                      "max_query_len", "num_active_loras", "num_ubatches")


def _descriptor(record: Any, *outcome_fields: str) -> tuple | None:
    if not isinstance(record, dict) or record.keys() != {*_DESCRIPTOR_FIELDS, *outcome_fields}:
        return None
    key = tuple(record[k] for k in _DESCRIPTOR_FIELDS)
    mode, tokens, reqs, bound, uniform, query, loras, ubatches = key
    if (type(mode) is str and mode == "FULL" and all(_positive_int(v) for v in (tokens, reqs, ubatches))
            and all(v is None or _positive_int(v) for v in (bound, uniform, query))
            and type(loras) is int and loras >= 0):
        return key
    return None


def _owner_replayed(owner: Any) -> bool:
    if (not isinstance(owner, dict) or owner.get("capture_complete") is not True
            or "capture_error" not in owner or owner["capture_error"] is not None):
        return False
    inventory, successes, failures = (owner.get(k) for k in ("captured", "replays", "replay_failures"))
    if not all(isinstance(records, list) for records in (inventory, successes, failures)):
        return False
    captured = {_descriptor(record) for record in inventory}
    if not captured or None in captured or len(captured) != len(inventory):
        return False
    replayed = set()
    for record in successes:
        key = _descriptor(record, "count")
        if key not in captured or key in replayed or not _positive_int(record["count"]):
            return False
        replayed.add(key)
    # Fail closed (tessera#2433): the producer keeps success and failure counts apart with no
    # order, so a success cannot be shown to follow a failure.  Any recorded failure, of a
    # captured descriptor or not, disqualifies the attempt.
    return replayed == captured and not failures


def valid_dispatch_attempt(attempt: Any) -> bool:
    """Require the launcher's opaque UUID hex value."""
    return type(attempt) is str and re.fullmatch(r"[0-9a-f]{32}", attempt) is not None


def replayed_everything(graph: dict, tensor_parallel_size: int, dispatch_attempt: str | None = None) -> bool:
    """Require every rank and prove replay coverage within each process and owner."""
    processes = graph.get("processes") if isinstance(graph, dict) else None
    if (not isinstance(processes, list) or not _positive_int(tensor_parallel_size)
            or not valid_dispatch_attempt(dispatch_attempt)):
        return False
    ranks, histories = set(), set()
    for process in processes:
        if not isinstance(process, dict):
            return False
        rank, pid, owners = (process.get(k) for k in ("rank", "pid", "owner_evidence"))
        emitter_rank = process.get("emitter_rank")
        if (type(rank) is not int or not 0 <= rank < tensor_parallel_size
                or type(emitter_rank) is not int or emitter_rank != rank or process.get("final") is not True
                or process.get("attempt") != dispatch_attempt
                or not _positive_int(pid) or (rank, pid) in histories
                or not isinstance(owners, dict) or not owners):
            return False
        if any(not isinstance(key, str) or not re.fullmatch(r"\w+@[0-9a-f]+", key)
               or not _owner_replayed(owner) for key, owner in owners.items()):
            return False
        ranks.add(rank)
        histories.add((rank, pid))
    return len(ranks) == tensor_parallel_size


def attestation(receipt: dict, arm: dict) -> dict:
    """The scope one equal arm attests."""
    return {"execution_mode": "compiled", "image": receipt["runtime"]["image"],
            "model_config_sha256": receipt["model"]["config_sha256"],
            "tessera_src_sha256": receipt["tessera"]["src_sha256"],
            **{f: arm[f] for f in ARM_SCOPE_FIELDS},
            "fabric": receipt["runtime"].get("fabric"), "arm": arm["name"]}


def finish(receipt: dict) -> dict:
    """Set each arm's ``equal``, the ``attests`` list and the ``verdict`` from the rule."""
    why = population_refusal(receipt)
    for arm in receipt["arms"]:
        arm["replayed_everything"] = replayed_everything(
            arm["graph"], arm["tensor_parallel_size"], arm.get("dispatch_attempt"))
        arm["equal"] = why is None and arm_equal(arm)
    receipt["attests"] = [attestation(receipt, a) for a in receipt["arms"] if a["equal"]]
    receipt["verdict"] = ("equal" if receipt["arms"] and all(a["equal"] for a in receipt["arms"])
                          else "not_equal")
    return receipt


def verify(receipt: dict, serve: dict) -> str | None:
    """Why this receipt does not attest ``serve`` as graph-equals-eager, or None when it does.

    ``serve`` names every :data:`SCOPE_FIELDS` value of the serve the consumer
    is about to publish.  The receipt's own rule is re-applied, so a receipt
    edited to say ``equal`` without equal arms is refused.
    """
    try:
        why = _schema_refusal(receipt)
        if why:
            return why
        if not isinstance(serve, Mapping):
            return f"the serve is a {type(serve).__name__}, not a mapping of {list(SCOPE_FIELDS)}"
        missing = [f for f in SCOPE_FIELDS if f not in serve]
        if missing:
            return f"the serve does not name {missing}"
        why = fabric_refusal(serve["fabric"], serve["tensor_parallel_size"])
        if why:
            return f"the serve's {why}"
        return _verify(receipt, serve)
    except Exception as exc:  # noqa: BLE001 -- public boundary refuses every malformed input
        # A receipt or serve the rule cannot read attests nothing: a reason, never an exception
        # a caller might not treat as a refusal, and never formatting an untrusted value.
        return f"malformed receipt ({type(exc).__name__})"


def equality_refusal(receipt: Any) -> str | None:
    """Why this is not a v2 receipt whose own rule says ``equal``, or None. Scope-free.

    What a contract cell's compiled ``graph_equality`` record cites
    (``contract._compiled_graph_equality_scope``): the cell names its own
    scope, so this checks only that the receipt is well formed and equal by
    the rule; a card's serve is matched by :func:`verify`.
    """
    try:
        return _schema_refusal(receipt) or _rederive(receipt)[1]
    except Exception as exc:  # noqa: BLE001 -- the same public-boundary rule as verify
        return f"malformed receipt ({type(exc).__name__})"


#: The owner the observer names for the target model's graphs (vLLM's V2 runner).
TARGET_OWNER = "ModelCudaGraphManager"


def replayed_regimes(arm: dict) -> set[str]:
    """The regimes of the target FULL graphs an arm replayed, in the contract's words.

    The regime is the forward's total rows, as ``dispatch_spec.regime_of_m``
    and the census read it: ``decode`` is a one-token forward, ``batch`` any
    larger one (four one-token requests, or the M = 1 + k step of one-step MTP).
    """
    found = set()
    for process in arm["graph"]["processes"]:
        for key, owner in process["owner_evidence"].items():
            if key.partition("@")[0] != TARGET_OWNER:
                continue
            for record in owner["replays"]:
                found.add("decode" if record["tokens"] == 1 else "batch")
    return found


def citation_refusal(receipt: Any, *, image: str, regime: str) -> str | None:
    """Why ``receipt`` cannot be a compiled cell's ``graph_equality`` citation, or None.

    The cell names its image and regime, so the receipt must be equal by the
    rule (:func:`equality_refusal`), measured on that image, and every graph
    arm must have replayed a target graph of that regime.
    """
    why = equality_refusal(receipt)
    if why:
        return why
    try:
        if receipt["runtime"]["image"] != image:
            return f"the receipt measured image {receipt['runtime']['image']!r}, not the cell's {image!r}"
        missing = [arm["name"] for arm in receipt["arms"] if regime not in replayed_regimes(arm)]
    except Exception as exc:  # noqa: BLE001 -- the same public-boundary rule as verify
        return f"malformed receipt ({type(exc).__name__})"
    if missing:
        return (f"graph arm(s) {missing} replayed no target {regime} graph (decode: a one-token "
                "forward; batch: two or more tokens)")
    return None


def _schema_refusal(receipt: Any) -> str | None:
    if not isinstance(receipt, dict):
        return f"schema {type(receipt).__name__!r} is not {SCHEMA}"
    schema = receipt.get("schema")
    if isinstance(schema, str) and schema == SCHEMA_V1:
        return (f"a {SCHEMA_V1} receipt names no fabric, so it cannot attest a card's serve; "
                f"produce a {SCHEMA} receipt")
    if not isinstance(schema, str) or schema != SCHEMA:
        shown = repr(schema) if isinstance(schema, str) else type(schema).__name__
        return f"schema {shown} is not {SCHEMA}"
    return None


def _rederive(receipt: dict) -> tuple[dict | None, str | None]:
    """The receipt re-derived by the rule, and why it is not ``equal`` (None when it is)."""
    why = population_refusal(receipt)
    if why:
        return None, why
    rederived = finish({**receipt, "arms": [arm.copy() for arm in receipt["arms"]]})
    for entry in rederived["attests"]:
        why = fabric_refusal(entry["fabric"], entry["tensor_parallel_size"])
        if why:
            return None, f"the receipt's arm {entry['arm']}: {why}"
    if rederived["verdict"] != receipt.get("verdict") or rederived["verdict"] != "equal":
        bad = [a["name"] for a in rederived["arms"] if not a["equal"]]
        return None, f"verdict is {rederived['verdict']!r} by the rule (arms not equal: {bad})"
    return rederived, None


def _verify(receipt: dict, serve: dict) -> str | None:
    rederived, why = _rederive(receipt)
    if why:
        return why
    want = {f: canonical(serve[f]) for f in SCOPE_FIELDS}
    for entry in rederived["attests"]:
        if all(canonical(entry[f]) == want[f] for f in SCOPE_FIELDS):
            return None
    nearest = min(rederived["attests"],
                  key=lambda e: sum(canonical(e[f]) != want[f] for f in SCOPE_FIELDS))
    differ = [f for f in SCOPE_FIELDS if canonical(nearest[f]) != want[f]]
    return (f"no attested arm has this serve's scope; nearest ({nearest['arm']}) differs in "
            f"{differ}")


__all__ = ["ARM_HEADER_FIELDS", "ARM_SCOPE_FIELDS", "FABRICS", "NO_FABRIC", "SHARED_ARM_SCOPE", "SCHEMA", "SCHEMA_V1", "SCOPE_FIELDS", "SPARSE_THRESHOLD_KEYS",
           "TARGET_OWNER", "arm_equal", "citation_refusal", "equality_refusal",
           "attestation", "canonical", "fabric_refusal", "finish", "replayed_everything",
           "replayed_regimes", "sparse_threshold", "valid_dispatch_attempt", "verify"]
