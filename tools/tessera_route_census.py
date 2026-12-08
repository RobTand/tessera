#!/usr/bin/env python3
"""Census of the dispatch routes a served Tessera checkpoint executes.

The ``lane_eligibility`` cells in ``tessera/serving/runtime_contract.json``
state which route the plugin *executes*.  This script is the serve-side
observation behind such a cell: it loads a Tessera checkpoint through
``vllm.LLM`` in one process, runs a prefill-shaped forward and a decode-shaped
forward, then reads the route record every Tessera module wrote
(``tessera.serving.telemetry.read_route``) from inside the worker.  No log line
is parsed: the record is the same scalars the route tests assert on, read from
the same objects the serve dispatched through.

It exits non-zero unless every Tessera module, in both shapes, reports
``state == "served"``, a ``<family>:<mode>`` policy equal to the family the
checkpoint declares for that module, that route's activation contract, and a
``(symbol, decoder)`` pair the route owns for the driven regime (the streamed
FP8 route reports the window-GEMV pair wherever the lane prepared, and the
materialised tile under the stock GEMM in the batch regime alone -- the shapes
above the lane's max M, which no one-row forward can be -- with the streamed
BF16 route the same shape over ``torch.mm``) -- so the JSON it writes is a
receipt only when the run also passed.

AND WHAT THE CONTRACT SAYS IT EXECUTES.  Since ``lane_eligibility`` schema v4
a cell publishes ``executes`` -- the ``(symbol, decoder)`` launches the route
makes at that cell's regime, residency and rungs -- so "does the serve match
the document" is finally a question with an answer, and this is where it has
to be asked: the cell is DERIVED from the dispatch table, which proves the
document agrees with the code, and only a serve proves the code agrees with
the machine.  ``census.cell_launch_agreement`` joins every record to the cell
covering its ``(platform, family, structure, regime, residency, rung)`` and
explicit runtime image/execution mode, the
``cell_launch_agreement`` block lands in the receipt, and a disagreement is a
refusal.  A module at a rung no cell covers is ``unattested``, which is the
only negative signal a closed-world table has and is not a failure. Compiled
dense agreement is unsupported: its trace combines launches as ``a+b`` for a
graph serving every M. A compiled routed-MoE record may agree only when its
cell and observation name a single launch. Unsupported observations are counted
as unattested and retain their exact records. A CUDA-graph-only serve
(compilation mode NONE, ``FULL_DECODE_ONLY``) censused with ``--graph-mode
full_replay`` (tessera#702) is the exception: no trace ran, so every record is
one concrete launch. A replay writes no record and vLLM runs an M1 warm-up
after capture, so the generation phase is the target's launches recorded
inside its FULL capture at the step's M (``install_capture_census``; TP 1,
in-process engine). Those launches join
``full_replay`` cells as eager records join eager cells. A control request
(a fresh prompt, then generated tokens) must leave every record at its
prefill shape, or a generation step ran Python and did not replay
(``replay_control_problems``). The graph receipt (``tessera.graph_receipt``)
attests the replay itself.

AND ONE QUESTION THE PER-MODULE CHECK CANNOT ASK.  Everything above is a check
on AGREEMENT, and agreement is what a void experiment produces: every regime
of the streamed FP8 route legitimately admits the window-GEMV pair OR the
torch window decode, so a serve in which the GEMV lane prepared for *nothing*
passes module by module.  Issue #104 is what that cost -- four censuses logged
112 of 112 modules refusing the lane at load, every receipt recorded one route
and ``problems: []``, and the two arms of the experiment were one lane state
wearing two names.  So ``--require-lane`` (or the artifact's own
``requires_lanes``, stamped by ``export_tessera_serving.py --require-lane``)
names the lane the arm was BUILT to exercise, and a phase in which that lane
took zero modules is a REFUSAL.  The ``lane_engagement`` block is written
either way -- decoder counts per phase, and ``all_required_engaged`` as
``true``/``false``/``null``, the third meaning nobody said what to require --
so a gate can tell "nothing was required" from "everything required was
engaged".  ``lane_refusals`` carries what the load path recorded when a lane
could not prepare, so the receipt says WHY it took nothing.

AND ONE RANK IS NOT A WORLD.  ``LLM.apply_model`` returns one result per
worker and this tool read ``[0]``, so a census could only ever describe rank 0
-- and a receipt of rank 0 alone reads identically at world size 1 and at world
size 8, which is why no Tessera artifact has a per-rank route histogram and no
contract cell can name a world size from a receipt.  The topology arguments
(``--tensor-parallel-size``, ``--distributed-executor-backend {mp,ray}``,
``--nnodes``, ``--node-rank``, ``--master-addr``, ``--master-port``) are
declared by ``tessera.serving.topology``, validated before the first model load
and passed to ``LLM(...)`` unchanged; the per-module checks then run on EVERY
rank, and ``census.join_rank_histograms`` sums the ranks into the ``histogram``
the attestation reads.  Above one rank the receipt gains two blocks -- a
``topology`` block holding what was asked for beside the world that answered,
and a ``ranks`` list of ``tessera.rank-census/1`` records naming each rank's id,
world size, node, device, platform token and runtime image.  Both are ADDITIVE
and appear only when the world has more than one rank: at one rank the joined
record IS the receipt, byte for byte what this tool wrote before the arguments
existed, and the blocks' absence is what says world size 1.

usage::

    tessera_route_census.py <checkpoint-dir> <out.json> \
        --runtime-image <repository@sha256:digest> \
        [--expect-modules N] [--prompt-tokens 64] [--gpu-memory-utilization 0.3] \
        [--tensor-parallel-size N] [--distributed-executor-backend {mp,ray}] \
        [--nnodes N] [--node-rank 0] [--master-addr HOST] [--master-port PORT]

The unused root-Docker two-box driver was deleted. A replacement must bind
both checkouts and pinned images before it runs this tool with Ray and TP2.

The two forwards it drives are the two regimes ``lane_eligibility`` declares.
The census calls them by the shape it drove (``prefill``, ``decode``) because
its receipt is keyed by those names and served receipts quote them; the
contract calls them ``batch`` and ``decode``.  One table maps the pair --
``tessera.serving.contract.CENSUS_PHASE_REGIMES`` -- the census resolves its
phase names through it and stamps the contract's word into every histogram
entry, and ``load_serving_contract`` refuses a contract whose declared regimes
are not exactly that table's values.  So a per-(family, regime) expectation can
join the two sides, and a rename or a third regime fails before the first model
load rather than at a per-module ``KeyError`` after two.

UNDER THE ONE-STEP MTP DRAFT (``--draft-routes``) NO FORWARD IS ONE ROW.  Each
generation step verifies k+1 = 2 tokens on the target and the draft's one
forward per step runs over the same two, so the decode phase can never show the
contract's decode regime.  ``census_phase_plan`` derives this run's table from
the speculative config instead of editing the contract's: prefill expects M =
the prompt, the generation phase expects M = k+1 (the batch regime, so batch
cells), and every record is checked against that exact M.  A target at M1 means
the draft was not engaged and is refused; an M1 draft call is inconsistent with
k = 1 and is refused.  The receipt stamps ``decode_regime_served: false``,
``num_speculative_tokens`` and ``generation_step_m`` so its scope travels with
it: the one-row attestation belongs to a census taken without a draft.
``--speculative-config`` without ``--draft-routes`` censuses the body alone
under the same plan (tessera#702: Qwen4's MTP draft is BF16 pass-through, with
no route to observe). A checkpoint that declares a Tessera draft target is
refused there, because that target reports no route.

Run it inside the serving image with the plugin installed, through
``experiments/tessera_plugin_run.sh`` (the same container the KL dumps ran in);
``TESSERA_SERVE_MODE`` selects the residency exactly as it does for ``vllm
serve``.  Through that wrapper and no other: ``--runtime-image`` is checked
against the reference the launcher resolved from docker's own ``RepoDigests``
and declared into the container, and a run the launcher declared no image for
refuses before the first model load (issue #132).  A declaration, not an
attestation: a host process can export the same pair by hand, which is why the
receipt records the mechanism beside the name.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from tessera.checkpoint_identity import CHECKPOINT_SIDECAR_NAMES


#: The regimes this tool can actually drive, in the contract's vocabulary: one
#: many-row forward and one one-row forward.  It is a statement about this
#: tool's two ``llm.generate`` calls, not about the contract -- which is why a
#: regime declared there and absent here is a refusal below rather than a
#: silently unobserved cell.
DRIVEN_REGIMES = ("batch", "decode")
_LOAD_OVERRIDES = (
    "VLLM_MODEL_REDIRECT_PATH", "VLLM_USE_MODELSCOPE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_LORA_RESOLVER_CACHE_DIR", "VLLM_LORA_RESOLVER_HF_REPO_LIST", "VLLM_TEST_FORCE_LOAD_FORMAT",
)


def checkpoint_sidecar_hashes(checkpoint, *, expected=None):
    """Hash sidecars for the campaign checker, which can inspect older exports."""
    from tessera.checkpoint_identity import checkpoint_sidecar_bytes, checkpoint_sidecar_digests

    observed = checkpoint_sidecar_digests(checkpoint_sidecar_bytes(checkpoint))
    if expected is not None and observed != expected:
        raise ValueError("checkpoint sidecars changed during census; no served receipt is valid")
    return observed


def census(model):
    """Runs inside the worker: every module carrying a route record."""
    from tessera.serving.telemetry import read_route
    out = {}
    for name, mod in model.named_modules():
        rec = read_route(mod)
        if rec is not None:
            if hasattr(mod, "tessera_routed_groups"):
                rec["routed_groups"] = mod.tessera_routed_groups
            out[name] = rec
    return out


def _load_view_binding(path):
    info = os.stat(path, follow_symlinks=False)
    return {"device": info.st_dev, "inode": info.st_ino,
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "mount_namespace": os.stat("/proc/self/ns/mnt").st_ino}


def rank_identity(model, load_path=None):
    """Runs inside the worker: which rank read the records beside this, and where.

    A route record says what a module executed; it never says which rank's
    shard of that module executed it, on which box, in which image.  At one
    rank that omission is invisible -- there is one of everything -- and above
    one rank it is the whole question, so the identity is read in the worker
    process rather than assumed by the driver.

    The rank and the world size come from vLLM's own world group, which is the
    table the engine itself dispatches on; ``torch.distributed`` is the
    fallback for a build that exposes no group.  The image is the launcher's
    declaration as THIS rank's environment carries it (issue #132): a two-box
    serve can straddle two images, and the head's copy is evidence about the
    head alone.
    """
    import os
    import socket

    import torch
    from tessera.serving.backend import platform_of_this_process
    from tessera.serving.runtime_image import CENSUS_IMAGE_ENV

    rank = local_rank = None
    world_size = None
    try:
        from vllm.distributed.parallel_state import get_world_group
        group = get_world_group()
        rank, world_size = int(group.rank), int(group.world_size)
        local_rank = int(getattr(group, "local_rank", 0))
    except Exception:  # noqa: BLE001 -- the fallback below is the same question
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                rank, world_size = int(dist.get_rank()), int(dist.get_world_size())
        except Exception:  # noqa: BLE001
            pass
    if rank is None or world_size is None:
        rank, world_size = 0, 1
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    return {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "node": socket.gethostname(),
        "device": torch.cuda.get_device_name(current_device) if current_device is not None else None,
        "platform_token": (
            platform_of_this_process(torch, device=current_device)
            if current_device is not None else None
        ),
        "runtime_image": os.environ.get(CENSUS_IMAGE_ENV),
        **({"load_view_binding": _load_view_binding(load_path)} if load_path is not None else {}),
    }


def declared_in_module_space(model, targets):
    """Runs inside the worker: the checkpoint's target names, in vLLM's namespace.

    ``config_groups`` targets are written in the CHECKPOINT's namespace;
    ``named_modules()`` -- where every route record is read from -- is the
    namespace vLLM built.  For a model class that declares an
    ``hf_to_vllm_mapper`` those are different strings for the same module,
    which is why vLLM hands the quant config the mapper at load and why
    ``TesseraConfig.apply_vllm_mapper`` exists.

    Returns ``None`` when the class declares no mapper -- then checkpoint space
    IS module space, which is the case for every census taken before this
    (Qwen3-0.6B) and is why the omission never showed.  A target the mapper
    DROPS maps to ``None``: the runtime builds no module for it, and the caller
    reports that rather than passing the unmapped name through.

    The mapper is the runtime's own table, replayed here, not restated.
    """
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    if mapper is None:
        return None
    from tessera.serving.weights_mapper import module_name_mapper
    unstacked = module_name_mapper(mapper)
    out = {}
    for target in targets:
        if "." not in target or target.startswith("re:"):
            out[target] = target      # a module class name or a regex, not a path
            continue
        mapped = unstacked.apply_list([target])
        out[target] = mapped[0] if mapped else None
    return out


# The stock draft's module on the eugr image (Tessera's fd4a15126 interface),
# accepted by name as before. Any other module must be the one a source-digest
# recognized interface names (tessera.serving.mtp_draft_lifetime).
_EUGR_DRAFT_MODULE = "vllm.models.glm5next.nvidia.mtp"
# The stock Qwen4 draft's module (vLLM dae9b505a), tessera#2747.
_QWEN4_DRAFT_MODULE = "vllm.models.qwen4_exp.nvidia.mtp"


def _recognized_draft_interface():
    """``(class module, in-code rename or None)`` of the GLM MTP draft interface
    the running vLLM matches by source digest, or None (tessera#769).

    Imported only when the draft is not the eugr class: the lifetime module
    imports torch, and the pure CI has none.
    """
    from tessera.serving import mtp_draft_lifetime

    return mtp_draft_lifetime.recognized_draft_interface()


def draft_declared_in_module_space(model, targets):
    """Resolve original GLM MTP declarations against the actual draft tree.

    The stock draft's ``hf_to_vllm_mapper`` strips the multimodal source
    prefix, and its model class inserts ``mtp_block`` below its speculative
    layer. A draft that applies that rename inside ``load_weights`` instead
    (the nightly-20260929 class) is accepted only through the interface
    recognized by source digest, whose rename is replayed here. Reuse Tessera's one model-owned namespace rule, then require each
    selected target to exist in this draft's ``named_modules``. Body targets
    are deliberately absent from this separate model, not missing routes.
    """
    cls = type(model)
    if cls.__name__ == "Qwen4ExpMTP":
        return qwen4_draft_declared_in_module_space(model, targets)
    recognized = None
    if cls.__name__ == "Glm5NextMTP" and cls.__module__ != _EUGR_DRAFT_MODULE:
        recognized = _recognized_draft_interface()
    if (cls.__name__ != "Glm5NextMTP"
            or (cls.__module__ != _EUGR_DRAFT_MODULE
                and (recognized is None or cls.__module__ != recognized[0]))):
        raise ValueError("draft census requires the stock Glm5NextMTP model class")
    from tessera.serving.weights_mapper import PrefixRename, glm5next_mtp_module_prefix

    mapped = declared_in_module_space(model, targets)
    if mapped is None and recognized is not None and recognized[1] is not None:
        # The class renames in its own load_weights and declares no mapper
        # (tessera#749); the recognized interface names that rule, the one the
        # serving config adopts for the same draft.
        mapped = declared_in_module_space(
            SimpleNamespace(hf_to_vllm_mapper=PrefixRename(*recognized[1])), targets)
    if mapped is None:
        raise ValueError("Glm5NextMTP exposes no source-name mapper")
    config = model.config
    modules = {name for name, _ in model.named_modules()}
    out = {}
    for source, base in mapped.items():
        if base is None:
            raise ValueError(f"Glm5NextMTP mapper drops declared target {source!r}")
        actual = glm5next_mtp_module_prefix(
            base, architecture="Glm5NextMTPModel",
            first_layer=getattr(config, "num_hidden_layers", None),
            count=getattr(config, "num_nextn_predict_layers", None))
        if actual is None:
            continue
        if actual not in modules:
            raise ValueError(
                f"Glm5NextMTP has no module {actual!r} for checkpoint target {source!r}")
        if actual in out.values():
            raise ValueError(
                f"two checkpoint targets map to the same Glm5NextMTP module {actual!r}")
        out[source] = actual
    if not out:
        raise ValueError("Glm5NextMTP has no declared Tessera target in its speculative layer range")
    return out


def qwen4_draft_declared_in_module_space(model, targets):
    """Resolve checkpoint Qwen4 MTP declarations against the stock Qwen4ExpMTP draft tree.

    The draft's own ``load_weights`` renames a checkpoint ``mtp.*`` name to
    ``model.*`` (``_remap_mtp_weight_name``, read off the draft's own module), so
    the declared ``mtp.layers.{i}.<rest>`` is the draft module
    ``model.layers.{i}.<rest>``. Its quant method was built under the runtime
    prefix ``mtp.layers.{num_hidden_layers + i}``, which the serving config
    resolves (tessera#2738) and also accepts as a declaration; that spelling is
    normalized to the checkpoint's first (``weights_mapper.qwen4_mtp_source_prefix``).
    Body targets are absent from the separate draft.
    """
    from tessera.serving.weights_mapper import qwen4_mtp_source_prefix

    cls = type(model)
    if cls.__module__ != _QWEN4_DRAFT_MODULE:
        raise ValueError("draft census requires the stock Qwen4ExpMTP model class")
    remap = getattr(sys.modules.get(cls.__module__), "_remap_mtp_weight_name", None)
    if remap is None:
        raise ValueError("Qwen4ExpMTP exposes no checkpoint-name rule")
    config = getattr(model, "config", None)
    modules = {name for name, _ in model.named_modules()}
    out = {}
    for source in targets:
        if not source.startswith("mtp."):
            continue
        checkpoint = qwen4_mtp_source_prefix(
            source, architectures=["Qwen4ExpMTP"],
            first_layer=getattr(config, "num_hidden_layers", None),
            count=getattr(config, "mtp_num_hidden_layers", None)) or source
        actual = remap(checkpoint)
        if actual not in modules:
            raise ValueError(f"Qwen4ExpMTP has no module {actual!r} for checkpoint target {source!r}")
        if actual in out.values():
            raise ValueError(f"two checkpoint targets map to the same Qwen4ExpMTP module {actual!r}")
        out[source] = actual
    if not out:
        raise ValueError("Qwen4ExpMTP has no declared Tessera target")
    return out


def on_every_rank_model(fn, *fargs):
    """Wrap ``fn(model, *fargs)`` as a ``collective_rpc`` callable for every rank.

    ``LLM.apply_model(fn)`` sends ``fn`` as an RPC ARGUMENT, and vLLM's
    multiprocess and ray executors write RPC arguments with the stdlib pickler.
    That pickler refuses a lambda outright ("Can't pickle local object") and
    writes a function of this script as a reference to ``__main__``, which a
    worker process whose ``__main__`` is vLLM's or ray's cannot resolve.  One
    rank never noticed: the in-process executor calls ``fn`` without pickling.
    The first TP2 census on image X died on the name-map lambda
    (2026-09-27 01:08Z).  A callable passed as the RPC METHOD is written with
    cloudpickle, which carries a ``__main__`` function by value, so every rank
    gets the same code the head runs.  The result is one entry per rank, as
    ``apply_model`` returned.
    """
    def call(worker):
        return fn(worker.get_model(), *fargs)
    return call


#: The draft slots a target vocabulary module is installed in (tessera#2747 PR 1).
SHARED_VOCABULARY_SLOTS = ("lm_head", "model.embed_tokens")


def shared_vocabulary_slots(worker, draft):
    """The draft's vocabulary slots that hold the target's own module (the same object).

    Such a module is the target's, observed and checked by the body census; its
    route record in the draft carries no draft declaration. Any other slot is a
    draft module and stays subject to the draft's checks.
    """
    target = {id(module) for module in worker.get_model().modules()}
    return {name for name, module in draft.named_modules()
            if name in SHARED_VOCABULARY_SLOTS and id(module) in target}


def draft_census(worker, draft):
    """``census(draft)`` without the target's shared vocabulary modules."""
    shared = shared_vocabulary_slots(worker, draft)
    return {name: record for name, record in census(draft).items() if name not in shared}


def draft_worker_inventory(worker, targets):
    """Return small draft observations from one worker, never its model object.

    ``LLM.apply_model`` exposes only the target model. The stock worker's
    ``get_draft_model`` is the separate speculative owner, and
    ``LLM.collective_rpc`` calls this function on every worker.
    """
    draft = worker.get_draft_model()
    if draft is None:
        raise ValueError("the worker has no draft model to census")
    return {"name_mapping": draft_declared_in_module_space(draft, targets),
            "records": draft_census(worker, draft), "identity": rank_identity(draft),
            "lane_refusals": lane_refusals(draft)}


def draft_tessera_modules(worker):
    """Runs inside the worker: every module of the loaded draft that Tessera serves.

    vLLM ``dae9b505a`` can install the target's ``lm_head`` (and its embedding)
    on the drafter (``spec_decode/eagle/utils.share_target_lm_head``), so a
    Tessera target module can run inside a draft whose own weights pass
    through. Every module Tessera serves holds a Tessera quant method, and
    only Tessera methods write route records, so the method is the test. A
    vocabulary slot (``lm_head``, ``model.embed_tokens``) that IS the target's
    module (the same object, tessera#2747) runs the target's census records and
    is not a draft module this census misses; no other slot is exempt.
    """
    draft = worker.get_draft_model()
    if draft is None:
        raise ValueError("the worker has no draft model to inspect")
    target = {id(module) for module in worker.get_model().modules()}
    return sorted(name for name, module in draft.named_modules()
                  if not (id(module) in target and name in ("lm_head", "model.embed_tokens"))
                  and type(getattr(module, "quant_method", None)).__module__.startswith("tessera"))


def body_only_draft_problems(names_by_rank):
    """Why a body-only MTP census cannot attest this serve: its draft runs Tessera modules."""
    return [f"{'' if len(names_by_rank) == 1 else f'rank {rank} '}the MTP draft runs Tessera "
            f"module(s) {names[:3]} (a shared target lm_head or embedding, or a declared draft "
            "target), which a body-only census does not observe; census the draft with "
            "--draft-routes or pass those modules through"
            for rank, names in enumerate(names_by_rank) if names]


def clear_draft_route_records(worker):
    """Remove only stale route telemetry before a measured draft forward.

    vLLM may run a draft during warmup. A latest-record census without a fresh
    boundary could quote that warmup after a request which never drafted.
    Route attributes are observations only; this touches no model parameters
    or serving state. The next ``emit_route`` must recreate every field.
    """
    draft = worker.get_draft_model()
    if draft is None:
        raise ValueError("the worker has no draft model to census")
    from tessera.serving.telemetry import ATTR_PREFIX, ROUTE_FIELDS
    cleared = 0
    for _, module in draft.named_modules():
        fields = vars(module)
        for field in ROUTE_FIELDS:
            if fields.pop(ATTR_PREFIX + field, None) is not None:
                cleared += 1
    return cleared


def arm_draft_forward_observer(worker, targets, policy_prefixes):
    """Snapshot scalar draft routes after each actual eager model forward.

    Stock ``SpecDecodeBaseProposer.propose`` invokes ``self.model(...)`` after
    target prefill. A latest-record read after generation can miss its M>1
    first call when a later M1 call overwrites telemetry. Hooks live only for
    this census arm; neither model outputs nor tensors are retained.
    """
    draft = worker.get_draft_model()
    if draft is None:
        raise ValueError("the worker has no draft model to observe")
    if hasattr(worker, "_tessera_draft_forward_observer"):
        raise ValueError("a Tessera draft forward observer is already armed")
    mapping = draft_declared_in_module_space(draft, targets)
    from tessera.serving.scheme import parse_eager_shape, regime_of_m

    clear_draft_route_records(worker)
    shared = shared_vocabulary_slots(worker, draft)
    state = {"draft": draft, "mapping": mapping, "calls": 0,
             "by_regime": {}, "unclassified_calls": 0, "mixed_shape_calls": 0}

    def before(_module, _inputs):
        clear_draft_route_records(worker)

    def after(module, _inputs, _output):
        state["calls"] += 1
        records = {name: record for name, record in census(module).items()
                   if name not in shared
                   and str(record.get("policy", "")).startswith(policy_prefixes)}
        try:
            ms = {parse_eager_shape(record.get("shape"))[0]
                  for record in records.values()}
        except ValueError:
            state["unclassified_calls"] += 1
            return
        if not ms:
            state["unclassified_calls"] += 1
            return
        if len(ms) != 1:
            state["mixed_shape_calls"] += 1
            return
        m = next(iter(ms))
        regime = regime_of_m(m)
        observed = state["by_regime"].setdefault(
            regime, {"calls": 0, "first": records, "first_m": m})
        observed["calls"] += 1
        observed["latest"] = records
        observed["latest_m"] = m

    pre = draft.register_forward_pre_hook(before)
    try:
        post = draft.register_forward_hook(after)
    except BaseException:
        pre.remove()
        raise
    state["handles"] = (pre, post)
    worker._tessera_draft_forward_observer = state
    return {"name_mapping": mapping, "armed": True}


def disarm_draft_forward_observer(worker):
    """Remove both hooks even if reading the compact observation fails."""
    state = getattr(worker, "_tessera_draft_forward_observer", None)
    if state is None:
        raise ValueError("no Tessera draft forward observer is armed")
    try:
        return {"name_mapping": state["mapping"],
                "identity": rank_identity(state["draft"]),
                "lane_refusals": lane_refusals(state["draft"]),
                "calls": state["calls"], "by_regime": state["by_regime"],
                "unclassified_calls": state["unclassified_calls"],
                "mixed_shape_calls": state["mixed_shape_calls"]}
    finally:
        for handle in state["handles"]:
            handle.remove()
        del worker._tessera_draft_forward_observer


def draft_observations_from_forward(rows, regime, *, snapshot):
    """Convert per-call scalar snapshots to the existing draft route validator."""
    return [{"identity": row["identity"], "name_mapping": row["name_mapping"],
             "lane_refusals": row["lane_refusals"],
             "records": row["by_regime"].get(regime, {}).get(snapshot, {})}
            for row in rows]


def draft_forward_observer_problems(rows, *, arm):
    problems = []
    for index, row in enumerate(rows):
        for field in ("unclassified_calls", "mixed_shape_calls"):
            if row[field]:
                problems.append(f"draft {arm} response {index}: {row[field]} {field}")
        if not row["calls"]:
            problems.append(f"draft {arm} response {index}: no model forward hook fired")
    return problems


def checkpoint_operators(groups):
    """Read the operator for each target before the body and draft names are mapped."""
    from tessera.metadata import module_activation_contract

    return {target: module_activation_contract(group["scheme"]["family"], group["scheme"], target)
            for group in groups for target in group.get("targets", ())}


def partition_glm_mtp_targets(config, declared):
    """Split original checkpoint declarations by the GLM model's spec range."""
    if (config.get("model_type") != "glm5_next"
            or config.get("architectures") != ["Glm5NextForConditionalGeneration"]):
        raise ValueError("draft census requires the GLM5Next multimodal checkpoint architecture")
    text = config.get("text_config") or {}
    start = text.get("num_hidden_layers")
    count = text.get("num_nextn_predict_layers")
    if (type(start) is not int or start < 0 or type(count) is not int or count <= 0):
        raise ValueError("GLM draft census needs a positive explicit MTP layer range")
    pattern = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
    body, draft = {}, {}
    for target, value in declared.items():
        match = pattern.match(target)
        if match is not None and start <= int(match.group(1)) < start + count:
            draft[target] = value
        else:
            body[target] = value
    if not body or not draft:
        raise ValueError("GLM draft census needs both body and MTP Tessera targets")
    return body, draft


def partition_qwen4_mtp_targets(config, declared):
    """Split Qwen4 checkpoint declarations into the body's and the MTP draft's.

    A Qwen4 checkpoint names its draft ``mtp.*`` (``mtp.layers.{i}`` for
    ``i < mtp_num_hidden_layers``), or, as the serving config also accepts, by
    the runtime index ``num_hidden_layers + i``. A layer index in neither range
    is refused, because the draft builds no such layer.
    """
    if config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("Qwen4 draft census requires the Qwen4MoeForConditionalGeneration "
                         "checkpoint architecture")
    text = config.get("text_config") or config
    count, first = text.get("mtp_num_hidden_layers"), text.get("num_hidden_layers")
    if type(count) is not int or count <= 0 or type(first) is not int or first < 0:
        raise ValueError("Qwen4 draft census needs positive num_hidden_layers and "
                         "mtp_num_hidden_layers")
    layer = re.compile(r"^mtp\.layers\.(\d+)\.")
    body, draft = {}, {}
    for target, value in declared.items():
        if not target.startswith("mtp."):
            body[target] = value
            continue
        match = layer.match(target)
        index = None if match is None else int(match.group(1))
        if index is not None and not (index < count or first <= index < first + count):
            raise ValueError(f"declared MTP target {target!r} is outside the draft's {count} "
                             f"layer(s) (checkpoint 0..{count - 1}, runtime "
                             f"{first}..{first + count - 1})")
        draft[target] = value
    if not body or not draft:
        raise ValueError("Qwen4 draft census needs both body and MTP Tessera targets")
    return body, draft


def partition_mtp_targets(config, declared):
    """The body's and the draft's declarations, by the checkpoint's own architecture."""
    if config.get("architectures") == ["Qwen4MoeForConditionalGeneration"]:
        return partition_qwen4_mtp_targets(config, declared)
    return partition_glm_mtp_targets(config, declared)


def parse_mtp_speculative_config(raw, *, world):
    """Only the pinned stock one-step GLM MTP path this census can observe."""
    if not isinstance(raw, str):
        raise ValueError("--speculative-config needs an explicit JSON object")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--speculative-config is not JSON: {exc}") from exc
    allowed = {"method", "num_speculative_tokens", "draft_tensor_parallel_size",
               "attention_backend", "kv_cache_dtype", "moe_backend"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("--speculative-config must use only the supported one-step MTP fields")
    if value.get("method") != "mtp" or type(value.get("num_speculative_tokens")) is not int \
            or value["num_speculative_tokens"] != 1:
        raise ValueError("an MTP census requires method mtp and exactly one speculative token")
    if type(world) is not int or world < 1:
        raise ValueError("draft census needs a positive tensor-parallel world")
    draft_world = value.get("draft_tensor_parallel_size", 1)
    if type(draft_world) is not int or draft_world != world:
        raise ValueError("draft tensor-parallel size must equal the censused target world")
    for name in ("attention_backend", "kv_cache_dtype", "moe_backend"):
        if name in value and (not isinstance(value[name], str) or not value[name]):
            raise ValueError(f"--speculative-config {name} must be a nonempty string")
    return value


def census_phase_plan(speculative_config=None, *, prompt_tokens=None):
    """This run's phase -> regime table and the M each phase must have run.

    WITHOUT SPECULATIVE DECODING this is ``contract.CENSUS_PHASE_REGIMES``
    unchanged and no M is expected beyond its regime: the prefill phase is a
    many-row forward and the decode phase the one-row forward, which is every
    census written before the draft arm existed.

    UNDER THE ONE-STEP MTP DRAFT THERE IS NO ONE-ROW FORWARD.  With
    ``num_speculative_tokens = k = 1`` every generation step verifies the
    sampled token plus the one draft token, so the target runs M = k+1 = 2, and
    the proposer's single forward per step runs over the same k+1 scheduled
    tokens.  Asking that generation phase for the contract's decode regime is
    unsatisfiable by construction: the GLM-5.3 BAL TP2 census
    ``u4-BAL-20260928T0540Z-2c-r5`` refused 264 correct body records (M2 on
    the batch launch pair) and found no draft decode record at all, because
    the observer saw five draft calls and every one was M>1.  The phase label
    is what the census asked for and the record's shape is what the machine
    ran; here the plan asks for what the machine CAN run, and asks for it
    exactly -- the prompt length for prefill and k+1 for a generation step --
    so a target at M1 (the draft was not engaged) is still a refusal.

    The contract's table is not edited: its phase names identify the two
    phases and its regime vocabulary is the one ``regime_of_m`` maps into.
    ``decode_regime_served`` says, as a value, that such a census attests no
    one-row forward; that belongs to the census taken without a draft.
    """
    from tessera.serving.contract import CENSUS_PHASE_REGIMES
    from tessera.serving.scheme import regime_of_m

    canonical = dict(CENSUS_PHASE_REGIMES)
    phase_of = {regime: phase for phase, regime in canonical.items()}
    prefill_phase, generation_phase = phase_of["batch"], phase_of["decode"]
    plan = {"phase_regimes": canonical, "expected_m": None,
            "prefill_phase": prefill_phase, "generation_phase": generation_phase,
            "num_speculative_tokens": None, "generation_step_m": None,
            "decode_regime_served": True}
    if speculative_config is None:
        return plan
    k = speculative_config.get("num_speculative_tokens")
    if type(k) is not int or k != 1:
        raise ValueError("the census phase plan knows only num_speculative_tokens == 1")
    step_m = k + 1
    if type(prompt_tokens) is not int or prompt_tokens <= step_m:
        raise ValueError(
            f"a {prompt_tokens!r}-token prompt cannot be told apart from a k+1={step_m} "
            "generation step; the prefill phase needs a longer prompt")
    expected = {prefill_phase: prompt_tokens, generation_phase: step_m}
    regimes = {phase: regime_of_m(m) for phase, m in expected.items()}
    plan.update(phase_regimes={phase: regimes[phase] for phase in canonical},
                expected_m={phase: expected[phase] for phase in canonical},
                num_speculative_tokens=k, generation_step_m=step_m,
                decode_regime_served="decode" in regimes.values())
    return plan


def expected_m_problem(shape, phase, plan, *, draft=False):
    """Why an eager record did not run the M ``plan`` expects of ``phase``."""
    from tessera.serving.scheme import parse_eager_shape as _parse
    expected = (plan.get("expected_m") or {}).get(phase)
    if expected is None:
        return None
    try:
        m, _, _ = _parse(shape)
    except ValueError as exc:
        return str(exc)
    if m == expected:
        return None
    k = plan["num_speculative_tokens"]
    if phase != plan["generation_phase"]:
        return (f"shape M{m} is not the M{expected} of one full prefill of the "
                f"{expected}-token prompt")
    if m == 1 and not draft:
        return (f"shape M1 is a one-row forward, but with num_speculative_tokens={k} every "
                f"generation step verifies k+1={expected} tokens: the MTP draft was not engaged")
    return (f"shape M{m} is not the k+1=M{expected} every generation step runs with "
            f"num_speculative_tokens={k}")


def draft_observations_by_phase(arms, *, plan):
    """Which observed draft call stands for which census phase, and what refuses.

    Under the one-step draft every draft forward is multi-row: the first runs
    over the prompt after the target's prefill, and every later one over a
    generation step's k+1 tokens.  So both phases come out of the observer's
    ``batch`` bucket -- prefill from its ``first`` call, the generation phase
    from its ``latest`` -- and the two must be distinct calls at the M the plan
    expects, or one record would be quoted as two phases.  A ``decode`` bucket
    (an M1 draft call) is inconsistent with ``num_speculative_tokens = 1``.
    """
    prefill, generation = plan["prefill_phase"], plan["generation_phase"]
    k, expected = plan["num_speculative_tokens"], plan["expected_m"]
    problems = []
    for arm, rows in arms.items():
        problems.extend(draft_forward_observer_problems(rows, arm=arm))
        for index, row in enumerate(rows):
            tag = f"draft {arm} response {index}"
            one_row = row["by_regime"].get("decode")
            if one_row:
                problems.append(
                    f"{tag}: {one_row['calls']} one-row (M1) draft forward(s), which is "
                    f"inconsistent with num_speculative_tokens={k}: every draft forward of a "
                    f"k={k} step runs over the target's k+1={k + 1} scheduled tokens")
    observed = arms["decode_arm"]
    for index, row in enumerate(observed):
        tag = f"draft decode_arm response {index}"
        batch = row["by_regime"].get("batch")
        if not batch:
            problems.append(f"{tag}: no multi-row draft forward was observed")
            continue
        if batch["calls"] < 2:
            problems.append(
                f"{tag}: {batch['calls']} multi-row draft forward; the prefill and generation "
                "phases would quote the same call")
        if batch.get("first_m") != expected[prefill]:
            problems.append(f"{tag}: first draft forward ran M{batch.get('first_m')}, not the "
                            f"M{expected[prefill]} prompt")
        if batch.get("latest_m") != expected[generation]:
            problems.append(f"{tag}: latest draft forward ran M{batch.get('latest_m')}, not the "
                            f"k+1=M{expected[generation]} generation step")
    by_phase = {generation: draft_observations_from_forward(observed, "batch", snapshot="latest"),
                prefill: draft_observations_from_forward(observed, "batch", snapshot="first")}
    sources = {generation: "decode_arm/latest_batch", prefill: "decode_arm/first_batch"}
    draft_expected = dict(expected)
    if "batch_arm" in arms:
        # N prompts in one step: its first call is no single-prompt prefill, so
        # it is held to the regime its phase declares, not to one prompt's M.
        by_phase[prefill] = draft_observations_from_forward(
            arms["batch_arm"], "batch", snapshot="first")
        sources[prefill] = "batch_arm/first_batch"
        draft_expected[prefill] = None
    return by_phase, sources, draft_expected, problems


def projection_structure_problem(structure, kind, *, exact_name):
    from tessera.serving.census import STRUCTURE_BY_RECORD_KIND
    from tessera.serving.dispatch_spec import STRUCTURES

    if structure not in STRUCTURES or STRUCTURE_BY_RECORD_KIND.get(str(kind)) != structure:
        return f"structure={structure!r} kind={kind!r} must identify the same supported projection"
    if not exact_name and kind != "moe":
        return f"structure={structure!r} kind={kind!r} requires an exact declaration name"
    return None


def validate_draft_route_records(observations_by_phase, *, source_to_module,
                                 draft_declared, draft_structures, target_identities, phase_regimes,
                                 mode, policy_prefixes, contract_for, expected,
                                 symbol_base, shape_problem, phase_plan=None,
                                 declared_contracts=None):
    """Validate compact draft RPC observations without an engine or device.

    The output keeps original source ownership and actual draft module names
    separate. An RPC list is not a world merely because its rank *set* matches:
    cardinality, exact integer identities, and each rank's target identity all
    have to agree before any route is credited.
    """
    world = len(target_identities)
    families = {source_to_module[source]: family
                for source, family in draft_declared.items()}
    structures = {source_to_module[source]: draft_structures[source] for source in draft_declared}
    rank_records = {rank: {} for rank in range(world)}
    rank_refusals = {rank: {} for rank in range(world)}
    rank_identity = {}
    phase_records, phase_owners, problems = {}, {}, []
    invalid_credit = False
    for phase, observations in observations_by_phase.items():
        phase_records[phase], phase_owners[phase] = {}, {}
        if (not isinstance(observations, list) or len(observations) != world
                or any(not isinstance(row, dict)
                       or not isinstance(row.get("identity"), dict)
                       or type(row["identity"].get("rank")) is not int
                       or type(row["identity"].get("world_size")) is not int
                       for row in observations)):
            problems.append(f"draft {phase}: incomplete, duplicate or invalid rank identities")
            invalid_credit = True
            continue
        ranks = [row["identity"]["rank"] for row in observations]
        if sorted(ranks) != list(range(world)):
            problems.append(f"draft {phase}: incomplete or duplicate rank identities {ranks!r}")
            invalid_credit = True
            continue
        by_rank = {row["identity"]["rank"]: row for row in observations}
        for rank in range(world):
            row = by_rank[rank]
            tag = f"draft rank {rank} {phase}"
            identity = row["identity"]
            if identity["world_size"] != world:
                problems.append(f"{tag}: world size differs from target TP{world}")
                invalid_credit = True
            if rank in rank_identity and identity != rank_identity[rank]:
                problems.append(f"{tag}: worker identity changed between draft phases")
                invalid_credit = True
            rank_identity[rank] = identity
            target_row = target_identities[rank] if isinstance(target_identities[rank], dict) else None
            if target_row is None:
                problems.append(f"{tag}: target worker identity is missing or invalid")
                invalid_credit = True
            else:
                for field in ("local_rank", "node", "device", "platform_token", "runtime_image"):
                    in_draft, in_target = field in identity, field in target_row
                    got, want = identity.get(field), target_row.get(field)
                    if in_draft != in_target or got != want or type(got) is not type(want):
                        problems.append(f"{tag}: {field} differs from the target worker")
                        invalid_credit = True
            if row.get("name_mapping") != source_to_module:
                problems.append(f"{tag}: source-to-module mapping differs across ranks")
            refusals = row.get("lane_refusals")
            if not isinstance(refusals, dict):
                problems.append(f"{tag}: lane refusal inventory is missing or invalid")
                refusals = {}
            rank_refusals[rank][phase] = refusals
            for name, reason in sorted(refusals.items()):
                problems.append(f"{tag}: lane refused {name}: {reason}")
            raw = row.get("records")
            if not isinstance(raw, dict):
                problems.append(f"{tag}: draft route inventory is missing or invalid")
                raw = {}
            tess = {name: record for name, record in raw.items()
                    if str(record.get("policy", "")).startswith(policy_prefixes)}
            rank_records[rank][phase] = tess
            if not tess:
                problems.append(f"{tag}: no MTP module reports a fresh Tessera route")
            owner, join_problems = join_records_to_declared(tess, families)
            problems.extend(f"{tag}: {message}" for message in join_problems)
            for name, record in tess.items():
                qualified = name if world == 1 else f"rank{rank}/{name}"
                phase_records[phase][qualified] = record
                source_module = owner.get(name)
                family = families.get(source_module)
                if family is None:
                    problems.append(f"{tag}: {name} has no original checkpoint declaration")
                    continue
                kind = record.get("kind")
                if problem := projection_structure_problem(
                        structures[source_module], kind, exact_name=name == source_module):
                    problems.append(f"{tag}: {name} {problem}")
                    invalid_credit = True
                    del owner[name]
                    continue
                phase_owners[phase][qualified] = source_module
                if record.get("state") != "served":
                    problems.append(f"{tag}: {name} state={record.get('state')!r}")
                want_contract = (declared_contracts or {}).get(source_module, contract_for[family])
                if record.get("contract") != want_contract:
                    problems.append(f"{tag}: {name} activation contract disagrees")
                if record.get("policy") != f"{family}:{mode}":
                    problems.append(f"{tag}: {name} residency/family policy disagrees")
                problem = ((expected_m_problem(record.get("shape"), phase, phase_plan,
                                               draft=True)
                            if phase_plan is not None else None)
                           or shape_problem(record.get("shape"), phase_regimes[phase]))
                if problem is not None:
                    problems.append(f"{tag}: {name}: {problem}")
                wanted = expected(family, phase_regimes[phase], kind, want_contract)
                symbol = (symbol_base(record.get("symbol", ""))
                          if kind == "moe" else record.get("symbol"))
                if (symbol, record.get("decoder")) not in wanted:
                    problems.append(f"{tag}: {name} did not take its declared launch pair")
            missing = sorted(set(families) - set(owner.values()))
            if missing:
                problems.append(f"{tag}: {len(missing)} MTP declarations report no fresh route")
    return (phase_records, phase_owners, rank_records, rank_identity, problems, rank_refusals,
            invalid_credit)


def required_draft_native_decoders(families_by_module, *, native_decoder,
                                   supported_families, structures=None, contracts=None):
    """Require the exact native decoder for every selected draft module.

    ``native_decoder(family, structure, operator)`` names it; a family whose
    decoder depends on the structure and operator (E2M1) gets one per pair.
    """
    families = set(families_by_module.values())
    unsupported = families - set(supported_families)
    if unsupported:
        raise ValueError(f"unsupported draft native decoder family: {sorted(unsupported)!r}")
    keys = sorted({(family, (structures or {}).get(module), (contracts or {}).get(module))
                   for module, family in families_by_module.items()},
                  key=lambda key: tuple(map(str, key)))
    return list(dict.fromkeys(native_decoder(*key) for key in keys))


def draft_native_decoder(family, structure, operator, *, platform):
    """The native decoder a draft module of ``family`` must report on ``platform``.

    FP8 and BF16 drafts require their routed window class decoder (the GLM
    draft's contract). An E2M1 draft requires the one native launch its
    structure and activation operator own on this platform (tessera#2747).
    """
    from tessera.serving.scheme import TESSERA_NVFP4, launch_pairs

    if family != TESSERA_NVFP4:
        from tessera.serving import moe_route   # imports torch; the E2M1 path needs none
        return moe_route.native_decoder(family, token=platform)
    decoders = {decoder for regime in ("decode", "batch")
                for _, decoder in launch_pairs(family, structure=structure, regime=regime,
                                               mode="resident", platform=platform,
                                               activation_contract=operator,
                                               include_experimental=True)}
    if len(decoders) != 1:
        raise ValueError(f"the {family} {structure} draft at {operator!r} has no single native "
                         f"decoder on {platform!r}: {sorted(decoders)}")
    return decoders.pop()


def join_records_to_declared(records, declared):
    """Find candidate declarations for structure and name validation.

    vLLM attaches the stack's quant method to its ``routed_experts`` child.
    A MoE record can join to its sole declared ancestor. A ``routed_experts``
    record needs its direct parent. For other kinds, use that parent only to
    diagnose a mismatch.
    """
    owner, problems = {}, []
    for name, record in records.items():
        if name in declared:
            owner[name] = name
            continue
        parent = name.removesuffix(".routed_experts")
        if record.get("kind") != "moe":
            if parent in declared:
                owner[name] = parent
            continue
        parents = sorted(d for d in declared if name.startswith(d + "."))
        if len(parents) == 1 and (parent == name or parent in declared):
            owner[name] = parents[0]
        elif len(parents) > 1:
            problems.append(
                f"{name} is an expert record under {len(parents)} declared targets "
                f"{parents}; a stack belongs to one declaration or to none")
    return owner, problems


def draft_declared_structures(module_schemes, draft_declared):
    from tessera.serving.dispatch_spec import STRUCTURE_DENSE

    return {name: module_schemes[name].get("structure", STRUCTURE_DENSE) for name in draft_declared}


def declared_rung(scheme):
    """One cell rung only when every declared group and role has that rung."""
    if scheme.get("structure") == "routed_moe":
        groups = list((scheme.get("groups") or {}).values())
    else:
        groups = [scheme]
    rates = []
    for group in groups:
        value = group.get("q256")
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values or any(v is None for v in values):
            return None
        rates.extend(int(v) for v in values)
    distinct = set(rates)
    return next(iter(distinct)) if len(distinct) == 1 else None


def parse_eager_shape(value):
    """Read telemetry.route_shape's canonical concrete M:N:K spelling.

    The grammar lives in ``scheme`` beside ``regime_of_m``, because the census
    tool and the shared cell matcher must read a shape the same way or one of
    them attests a regime the other would refuse.  Kept here as a name its
    existing callers already import.
    """
    from tessera.serving.scheme import parse_eager_shape as _parse
    return _parse(value)


def driven_phase_pair(phase_regimes):
    """``(many-row phase, generation phase)`` of one run's phase table.

    The contract's table maps one phase to each regime, and that is how the
    pair is read.  A speculative census maps both to ``batch``
    (``census_phase_plan``), so there the pair is named by the contract's own
    phase names -- never by dict order, and never by a literal here.
    """
    decode_phase = next((p for p, regime in phase_regimes.items() if regime == "decode"), None)
    if decode_phase is not None:
        batch_phase = next(p for p, regime in phase_regimes.items() if regime == "batch")
        return batch_phase, decode_phase
    from tessera.serving.contract import CENSUS_PHASE_REGIMES
    phase_of = {regime: phase for phase, regime in CENSUS_PHASE_REGIMES.items()}
    pair = phase_of["batch"], phase_of["decode"]
    if set(phase_regimes) != set(pair):
        raise ValueError(f"phase table {dict(phase_regimes)!r} names no decode phase and is "
                         f"not keyed by the contract's phases {list(pair)}")
    return pair


def phase_shape_problems(records_by_phase, *, phase_regimes, compiled=False,
                         require_each_owner=False, phase_plan=None):
    """Every eager record's own shape against the regime its phase declares.

    Callers requiring owner coverage first join records into owner space; that
    arm additionally refuses a missing or unchanged shape at any owner.  Both
    arms then read EACH record, because a phase attests the forward that ran
    and not the one it was named after: an aggregate "the two phases differ
    somewhere" passes a census in which one module kept its prefill record
    while another moved, and passes an eight-row forward filed under the decode
    phase (#207).  The M -> regime rule is ``scheme.eager_regime_problem``, the
    same one ``census.cell_launch_agreement`` applies to a covered record.

    ``phase_plan`` (``census_phase_plan``) adds the exact M each phase must
    have run where the run knows it -- under the one-step MTP draft, the
    prompt length and k+1 -- and one mismatch is one problem naming both.
    """
    from tessera.serving.scheme import eager_regime_problem
    batch_phase, decode_phase = driven_phase_pair(phase_regimes)
    batch, decode = records_by_phase[batch_phase], records_by_phase[decode_phase]
    if compiled:
        # Trace-time M is symbolic. Children may differ between phases even
        # under one declared owner, so validate records without pairing names.
        bad = [(phase, name, record.get("shape"))
               for phase in (batch_phase, decode_phase)
               for name, record in sorted(records_by_phase[phase].items())
               if not str(record.get("shape", "")).startswith("M*:")]
        problems = ([f"compiled records must be shape-polymorphic (M*); got {bad[:3]}"]
                    if bad else [])
        if require_each_owner and (not batch or not decode):
            problems.append("both driven phases need shape evidence")
        return problems
    if not batch or not decode:
        return ["both driven phases need shape evidence"] if require_each_owner else []
    shapes = [(name, batch[name].get("shape", ""), decode[name].get("shape", ""))
              for name in batch if name in decode]
    problems = []
    if require_each_owner:
        missing = sorted(set(batch) ^ set(decode))
        bad = [name for name, p, d in shapes
               if not isinstance(p, str) or not p or not isinstance(d, str) or not d or p == d]
        problems = ([f"each owner needs distinct nonempty eager shapes in both driven phases; "
                     f"missing={missing}, unchanged/missing shape={bad}"] if missing or bad else [])
    for phase, records in sorted(records_by_phase.items()):
        for owner, record in sorted(records.items()):
            why = ((expected_m_problem(record.get("shape"), phase, phase_plan)
                    if phase_plan is not None else None)
                   or eager_regime_problem(record.get("shape"), phase_regimes.get(phase)))
            if why is not None:
                problems.append(f"{phase} {owner}: {why}")
    return problems


def _witness_rank_maps(receipt):
    """Read the observed world and records keyed by their actual rank."""
    ranks = receipt.get("ranks") or []
    world = (receipt.get("topology") or {}).get("observed_world_size")
    problems = []
    if world is not None and (type(world) is not int or world < 1):
        return None, {}, ["observed_world_size must be a positive integer"]
    if not ranks:
        world = 1 if world is None else world
        maps = {0: receipt.get("records") or {}} if world == 1 else {}
        return world, maps, problems
    if not isinstance(ranks, list):
        return world, {}, ["ranks must be a list of rank records"]
    if world is None:
        worlds = {row.get("world_size") for row in ranks
                  if isinstance(row, dict) and type(row.get("world_size")) is int
                  and row["world_size"] > 0}
        if len(worlds) != 1:
            return None, {}, ["rank records must name one observed world_size"]
        world = next(iter(worlds))
    maps = {}
    for row in ranks:
        if not isinstance(row, dict):
            problems.append("each rank record must be an object")
            continue
        rank = row.get("rank")
        if type(rank) is not int or not 0 <= rank < world:
            problems.append(f"rank {rank!r} is outside observed world {world}")
            continue
        if type(row.get("world_size")) is not int or row["world_size"] != world:
            problems.append(f"rank {rank} world_size differs from observed world {world}")
            continue
        if rank in maps:
            problems.append(f"rank {rank} occurs more than once")
            continue
        records = row.get("records") or {}
        if not isinstance(records, dict):
            problems.append(f"rank {rank} records must be an object")
            continue
        maps[rank] = records
    return world, maps, problems


def graph_phase_witness(*, eager_receipt, capture_receipt, graph_launches, phase_regimes):
    """Which phase facts an eager receipt and a graph capture receipt jointly state.

    Eager and capture observations stay separate: eager shapes can state eager
    rows, while capture shapes state only what the capture observed, never
    current graph rows. Equal stale shapes credit nothing. Both ranks of each
    receipt join under rank scope; a missing rank blocks aggregate claims.
    Zero launches yield no phase credit. Problems name every gap. The block
    carries facts, and no admission verdict.
    """
    from tessera.serving.scheme import eager_regime_problem
    batch_phase, decode_phase = driven_phase_pair(phase_regimes)
    launched = (isinstance(graph_launches, int) and not isinstance(graph_launches, bool)
                and graph_launches > 0)
    eager_world, eager_ranks, eager_problems = _witness_rank_maps(eager_receipt)
    capture_world, capture_ranks, capture_problems = _witness_rank_maps(capture_receipt)
    phases = {}
    problems = [f"eager: {problem}" for problem in eager_problems]
    problems.extend(f"capture: {problem}" for problem in capture_problems)
    if not launched:
        problems.append("no graph replay observed; a witness without replayed graphs yields no phase credit")
    if eager_world != capture_world:
        problems.append(f"eager world {eager_world} differs from capture world {capture_world}; scopes do not join")
    world = max(eager_world or 0, capture_world or 0)
    scope_ok = (launched and eager_world is not None and eager_world == capture_world
                and not eager_problems and not capture_problems)
    for rank in range(world):
        if not eager_ranks.get(rank):
            problems.append(f"rank {rank} eager evidence missing; aggregate phase claims blocked")
            scope_ok = False
        if not capture_ranks.get(rank):
            problems.append(f"rank {rank} capture evidence missing; aggregate phase claims blocked")
            scope_ok = False
    for phase in (batch_phase, decode_phase):
        entries = {}
        stated = scope_ok
        for rank in range(world):
            eager = eager_ranks.get(rank, {})
            capture = capture_ranks.get(rank, {})
            names = sorted(set(eager.get(phase, {}) or {}) | set(capture.get(phase, {}) or {}))
            if not names:
                problems.append(f"{phase} rank {rank}: neither side names a module")
                stated = False
            for name in names:
                owner = name if world == 1 else f"rank{rank}/{name}"
                eshape = ((eager.get(phase, {}) or {}).get(name) or {}).get("shape") or ""
                cshape = ((capture.get(phase, {}) or {}).get(name) or {}).get("shape") or ""
                if not eshape:
                    problems.append(f"{phase} {owner}: eager control states no shape")
                    eager_ok = False
                elif eager_regime_problem(eshape, phase_regimes.get(phase)) is not None:
                    problems.append(f"{phase} {owner}: eager control shape {eshape} misses its regime")
                    eager_ok = False
                else:
                    eager_ok = True
                if not cshape:
                    problems.append(f"{phase} {owner}: capture states no shape")
                stated = stated and eager_ok
                entries[owner] = {"eager_shape": eshape, "capture_shape": cshape,
                                  "eager_states_rows": eager_ok and scope_ok,
                                  "graph_states_rows": False}
        phases[phase] = {"regime": phase_regimes.get(phase), "owners": entries,
                         "eager_rows_stated": stated,
                         "graph_rows_stated": False,
                         "graph_note": "capture shapes are capture-time; replay runs no Python"}
    block = {"schema": "tessera.graph-phase-witness/2", "eager_world": eager_world,
             "capture_world": capture_world, "phases": phases,
             "graph_launches": graph_launches if launched else 0,
             "replay_observed": launched}
    return block, problems


_WITNESS_FLAGS = ("--witness-eager-receipt", "--witness-graph-receipt", "--witness-profile-launches")


def witness_main(argv=None):
    """Join two retained receipts into explicit phase facts. Loads no model.

    Exit 0 names complete evidence, never admission.
    """
    import argparse
    ap = argparse.ArgumentParser(
        description="Join an eager control receipt and a graph capture receipt into explicit "
                    "phase facts. Loads no model. Starts no engine.")
    ap.add_argument("--witness-eager-receipt", required=True, metavar="PATH",
                    help="A served eager receipt path. Its concrete shapes state eager rows only.")
    ap.add_argument("--witness-graph-receipt", required=True, metavar="PATH",
                    help="A served graph capture receipt path. Its shapes are capture-time only.")
    ap.add_argument("--witness-profile-launches", type=int, default=0, metavar="N",
                    help="Graph replays the profile observed. Zero means unobserved.")
    ap.add_argument("out", metavar="OUT", help="Witness output path.")
    args = ap.parse_args(argv)
    if args.witness_profile_launches < 0:
        ap.error("--witness-profile-launches must be >= 0")
    try:
        with open(args.witness_eager_receipt) as fh:
            eager = json.load(fh)
        with open(args.witness_graph_receipt) as fh:
            capture = json.load(fh)
    except (OSError, ValueError) as exc:
        ap.error(f"cannot read a witness receipt: {exc}")
    from tessera.serving.contract import CENSUS_PHASE_REGIMES
    block, problems = graph_phase_witness(
        eager_receipt=eager, capture_receipt=capture,
        graph_launches=args.witness_profile_launches, phase_regimes=CENSUS_PHASE_REGIMES)
    with open(args.out, "w") as fh:
        json.dump({"witness": block, "problems": problems}, fh, indent=1, sort_keys=True)
    print(json.dumps({"eager_rows_stated": {phase: entry["eager_rows_stated"]
                                            for phase, entry in block["phases"].items()},
                      "graph_rows_stated": {phase: entry["graph_rows_stated"]
                                            for phase, entry in block["phases"].items()},
                      "replay_observed": block["replay_observed"]}, indent=1))
    for problem in problems:
        print("PROBLEM:", problem)
    print(f"-> {args.out}")
    return 0 if not problems else 1


def _capability_or_none(torch):
    """The device's compute capability, or ``[]`` where it has none.

    A DIAGNOSTIC, not a key.  On HIP ``get_device_capability`` answers with
    the GCN major/minor -- gfx1201 answers ``(12, 0)``, the tuple NVIDIA's
    sm_120 answers with -- so this value can never again be the thing a cell
    is joined on.  It stays in the receipt because it is what an NVIDIA
    reader has always looked at, and it is allowed to be absent.
    """
    try:
        return list(torch.cuda.get_device_capability(0))
    except Exception:  # noqa: BLE001 -- a receipt field never breaks a receipt
        return []


def all_structure_agreement(records_by_phase, *, cells, phase_regimes, platform,
                            declared_rungs, record_owners, families_by_route,
                            runtime_image=None, execution_mode=None, kernel_build=None,
                            world_size: int = 1, graph_mode="none"):
    """Check each observed structure against its own cells, using declared owners.

    This aggregates existing per-structure checks; it publishes no new cells.
    Missing ownership, mixed rungs, and structures with no cells remain
    unattested. Exact recorded symbols remain in the census records.
    """
    from tessera.serving.census import (
        CELL_AGREEMENT_SCHEMA, STRUCTURE_BY_RECORD_KIND, cell_launch_agreement)
    from tessera.serving.scheme import moe_census_symbol_base as census_symbol_base

    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    structures = sorted({STRUCTURE_BY_RECORD_KIND.get(str(record.get("kind")), "unknown")
                         for records in records_by_phase.values()
                         for record in records.values()})
    runtime = {"image": runtime_image, "execution_mode": execution_mode}
    if kernel_build is not None:
        runtime["kernel_build"] = kernel_build
    if graph_mode != "none":
        runtime["graph_mode"] = graph_mode
    if world_size != 1:
        runtime["world_size"] = world_size
    blocks, problems = {}, []
    for structure in structures:
        phases, verdicts, unsupported_reasons = {}, [], set()
        for phase, records in sorted(records_by_phase.items()):
            selected = {name: record for name, record in records.items()
                        if STRUCTURE_BY_RECORD_KIND.get(str(record.get("kind")), "unknown")
                        == structure}
            owners = record_owners.get(phase, {})
            rungs = {name: declared_rungs.get(owners.get(name)) for name in selected}
            block, failures = cell_launch_agreement(
                {phase: selected}, cells=cells, phase_regimes=phase_regimes,
                platform=platform, structure=structure, rungs_by_module=rungs,
                families_by_route=families_by_route,
                runtime_image=runtime_image, execution_mode=execution_mode, kernel_build=kernel_build,
                world_size=world_size, graph_mode=graph_mode,
                symbol_alias=census_symbol_base if structure == "routed_moe" else None)
            phases.update(block["phases"])
            verdicts.append(block["agrees"])
            problems.extend(failures)
            if block.get("unsupported_reason"):
                unsupported_reasons.add(block["unsupported_reason"])
        agrees = (False if False in verdicts else True if True in verdicts else None)
        blocks[structure] = {"schema": CELL_AGREEMENT_SCHEMA, "platform": platform,
                             "structure": structure, "runtime": dict(runtime),
                             "phases": phases, "agrees": agrees}
        if unsupported_reasons:
            blocks[structure]["unsupported_reasons"] = sorted(unsupported_reasons)
    verdicts = [block["agrees"] for block in blocks.values()]
    return {"schema": "tessera.cell-launch-agreement.by-structure/1", "platform": platform,
            "runtime": runtime, "structures": blocks,
            "agrees": False if False in verdicts else True if True in verdicts else None}, problems


def lane_refusals(model):
    """Runs inside the worker: every module whose LANE refused at load.

    A load fact, read once, never from ``apply()``: what the route record
    cannot say is that the lane the artifact was built to exercise took
    nothing, and a stderr warning is not a value a gate reads -- 112 of them
    scrolled past under four censuses that each reported ``problems: []``
    (issue #104).
    """
    from tessera.serving.telemetry import read_lane_refusal
    out = {}
    for name, mod in model.named_modules():
        refusal = read_lane_refusal(mod)
        if refusal is not None:
            out[name] = refusal
    return out


def _git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 -- provenance is best effort, the check is not
        return None


def memory_budget_kwargs(args):
    """The engine's memory budget, assembled where a test can read it.

    ``--gpu-memory-utilization`` is a fraction of the DEVICE's total memory, and
    vLLM sizes the KV cache to FILL whatever that fraction leaves after weights
    and activation -- so on a device whose allocator is capped below the
    fraction, the KV fill is what reaches the cap and the model's own kernels
    OOM.  That is not a hypothesis: the two-layer mixed dense census on
    ``denseA8A16-layers0-1-20260917`` asked for 24.0 GiB on sparklina, the
    a4cap plugin verified that exact 24.0 GiB fraction, vLLM then computed
    17.26 GiB of KV from it, and the attention kernel died 23.30 GiB into the
    cap (``-20260917T055226Z``).  A bound on the KV cache itself is the fix,
    and it is the flag the served campaign's own launcher already carries.  At
    the default 0 nothing is added, so a command line written before this
    argument builds the engine it always did.
    """
    kwargs = {"gpu_memory_utilization": args.gpu_memory_utilization}
    if args.kv_cache_memory_bytes:
        kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_bytes
    return kwargs


def scheduler_kwargs(args):
    """The engine's concurrency limit, assembled where a test can read it.

    vLLM builds the hybrid model's Mamba block cache out of the same KV budget,
    so bounding the KV cache bounds that cache too -- and compiled mode refuses
    before capture when ``max_num_seqs`` exceeds the blocks available, which is
    not a statement about the device.  Measured on sparklina at 1 GiB of KV:
    123 Mamba blocks against vLLM's default ``max_num_seqs`` of 256, so
    ``--compiled`` refused with ``ValueError: max_num_seqs (256) exceeds
    available Mamba cache blocks (123)`` and measured no graph at all.  The
    limit is vLLM's own scheduler field, and 0 leaves the engine's default.
    The separate batched-token cap is also forwarded only when explicitly
    provided, so a memory-bounded census can match the successful serving
    configuration without changing older commands.
    """
    kwargs = {}
    if args.max_num_seqs:
        kwargs["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens:
        kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    return kwargs


def _json_object(text):
    """argparse type: a JSON object, refused by name at parse time."""
    import argparse
    import json
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not valid JSON: {exc}")
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def compilation_kwargs(args):
    """vLLM's compilation_config, only when the command line named one.

    Absent, the engine build is exactly what it was before this flag existed.
    """
    if args.compilation_config is None:
        return {}
    return {"compilation_config": args.compilation_config}


def torch_compile_disabled_by_config(config):
    """True when the named compilation_config disables the Torch trace.

    Mode NONE keeps CUDA graphs but runs no Torch trace. Records keep
    concrete capture shapes. Replay runs no Python. Such records cannot
    meet the shape-polymorphic check.
    """
    if not isinstance(config, dict):
        return False
    mode = config.get("mode")
    if isinstance(mode, str):
        return mode.upper() == "NONE"
    if isinstance(mode, int) and not isinstance(mode, bool):
        return mode == 0
    return False


def torch_trace_active(*, compiled, compilation_config):
    """True when a non-eager engine ran a Torch trace (issue #1062).

    ``--compiled`` alone names the engine mode (enforce_eager=False), not the
    trace. With compilation_config mode NONE the engine keeps CUDA graphs but
    runs no Torch trace. Its records keep concrete capture shapes. Such records
    can never meet the shape-polymorphic check, and they state capture time
    only. Replay runs no Python.
    """
    return bool(compiled) and not torch_compile_disabled_by_config(compilation_config)


#: The cell graph modes a census can attest (``contract.cell_runtime_scope``).
GRAPH_MODES = ("none", "full_replay")
#: The one CUDA-graph mode a full_replay census was inspected under (tessera#702): FULL decode
#: graphs, prefill outside the graph (and, under compilation mode NONE, eager).
FULL_REPLAY_CUDAGRAPH_MODE = "FULL_DECODE_ONLY"


def graph_mode_refusal(graph_mode, *, compiled, compilation_config):
    """Why this run cannot attest ``graph_mode``, or None.

    ``full_replay`` reads each module's launch at capture, which is a concrete
    shape only when no Torch trace ran, and it holds the generation phase to
    the FULL decode graph only under :data:`FULL_REPLAY_CUDAGRAPH_MODE`.
    """
    if graph_mode == "none":
        return None
    if not compiled or torch_trace_active(compiled=compiled, compilation_config=compilation_config):
        return "needs --compiled with compilation_config mode NONE (CUDA graphs, no Torch trace)"
    mode = compilation_config.get("cudagraph_mode")
    if not isinstance(mode, str) or mode.upper() != FULL_REPLAY_CUDAGRAPH_MODE:
        return f"needs cudagraph_mode {FULL_REPLAY_CUDAGRAPH_MODE}, got {mode!r}"
    return None


def install_capture_census(cudagraph_utils, observe=None, fields=None):
    """Record the target's route records at each FULL capture, keyed by its descriptor.

    A replay writes no record, and vLLM ``dae9b505a`` runs an M1 dummy forward
    after ``capture_model`` (``gpu_worker``), so the records left when ``LLM()``
    returns are not the captured launches. The target's
    ``ModelCudaGraphManager.capture`` names the model; the base capture loop
    calls each descriptor's ``forward_fn(FULL)`` inside the capture. Only the
    routes emitted during that call are kept (``telemetry.observe_routes``):
    a record written before it, such as ``compute_logits``' ``lm_head`` record
    from startup profiling, is not the captured forward's. Host metadata only.
    In-process engines only: a worker in another process never sees this patch.
    Returns ``{(num_tokens, num_reqs): records}``, filled as the engine captures.
    """
    if observe is None:
        from tessera.serving.telemetry import ROUTE_FIELDS, observe_routes
        observe, fields = observe_routes, ROUTE_FIELDS
    base, model_manager = cudagraph_utils.CudaGraphManager, cudagraph_utils.ModelCudaGraphManager
    model_capture, capture = model_manager.capture, base.capture
    captured, state = {}, {"model": None}

    def capture_target(self, model, *args, **kwargs):
        state["model"] = model
        try:
            return model_capture(self, model, *args, **kwargs)
        finally:
            state["model"] = None

    def capture_with_census(self, create_forward_fn, *args, **kwargs):
        model = state["model"] if isinstance(self, model_manager) else None
        if model is None:
            return capture(self, create_forward_fn, *args, **kwargs)

        def create(desc):
            forward_fn = create_forward_fn(desc)

            def forward(mode):
                if getattr(mode, "name", None) != "FULL":
                    return forward_fn(mode)
                with observe() as events:
                    out = forward_fn(mode)
                names = {id(module): name for name, module in model.named_modules()}
                records = {}
                for layer, values in events:  # the last emission per module wins
                    if id(layer) in names and values is not None:
                        record = {k: v for k, v in values.items() if k in fields}
                        if hasattr(layer, "tessera_routed_groups"):
                            record["routed_groups"] = layer.tessera_routed_groups
                        records[names[id(layer)]] = record
                captured[(desc.num_tokens, desc.num_reqs)] = records
                return out
            return forward
        return capture(self, create, *args, **kwargs)

    model_manager.capture = capture_target
    base.capture = capture_with_census
    return captured


def generation_capture(captured, step_m):
    """The records of the one-request FULL capture at the generation step's M, or raise."""
    records = captured.get((step_m, 1))
    if records is None:
        raise SystemExit(f"full_replay: no FULL capture of one request at M{step_m}; captured "
                         f"(tokens, requests) {sorted(captured)}")
    return records


def replay_control_problems(records_by_rank, *, prompt_m, generated_tokens):
    """Why a full_replay census's control request shows that generation did not replay.

    The control is a fresh prompt of ``prompt_m`` tokens that shares no
    prefix block with the census prompt, then two or more generated tokens.
    A replayed step runs no Python, so after it every record still holds the
    control's prefill. A record at any other M ran Python on a generation
    step, so its graph did not replay, and the capture-time read does not
    describe that step.
    """
    problems = []
    if type(generated_tokens) is not int or generated_tokens < 2:
        problems.append(f"replay control generated {generated_tokens!r} token(s); no "
                        "generation step ran, so no replay was observed")
    from tessera.serving.scheme import parse_eager_shape
    for rank, records in enumerate(records_by_rank):
        tag = "" if len(records_by_rank) == 1 else f"rank {rank} "
        for name, record in sorted(records.items()):
            try:
                m = parse_eager_shape(record.get("shape"))[0]
            except ValueError as exc:
                problems.append(f"{tag}replay control: {name} {exc}")
                continue
            if m != prompt_m:
                problems.append(
                    f"{tag}replay control: {name} last ran Python at M{m}, not the control "
                    f"prefill M{prompt_m}: a generation step ran Python, so its CUDA graph "
                    "did not replay")
    return problems


def compiled_attestation(*, compiled, compilation_config, graph_mode="none"):
    """What a non-eager census attests about the shapes it recorded; None for eager."""
    if not compiled:
        return None
    if torch_trace_active(compiled=compiled, compilation_config=compilation_config):
        return "routes_only_shapes_unattested"
    if graph_mode == "full_replay":
        return "capture_time_launches_replay_by_graph_receipt"
    return "capture_time_shapes_unattested"


def engine_backend_kwargs(args):
    """The engine's backend choices, assembled where a test can read it.

    A census builds its engine with ``LLM(...)`` and nothing else, so a model
    that serves only under a named attention backend or KV cache dtype could
    not be loaded at all.  GLM-5.3-Flash on sm_121 is that model: its MLA
    serves through the opt-in GLM53 NoPE backend (``glm53_nope``, enabled by
    ``TESSERA_RESEARCH_GLM53_NOPE=1``), which registers as ``CUSTOM`` and
    accepts only ``fp8_ds_mla``.  The serving image has no environment variable
    for either, so a missing argument here is a checkpoint no census can
    measure and a cell nobody can earn (issue #618).  Each field is vLLM's own
    engine argument, passed unchanged; at the defaults nothing is added, so a
    command line written before these arguments builds the engine it always
    did.
    """
    kwargs = {key: getattr(args, key) for key in ("tokenizer", "tokenizer_mode", "engram_config")
              if getattr(args, key) is not None}
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend
    if args.kv_cache_dtype:
        kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.moe_backend:
        kwargs["moe_backend"] = args.moe_backend
    if args.kernel_config is not None:
        kwargs["kernel_config"] = args.kernel_config
    if args.trust_remote_code:
        kwargs["trust_remote_code"] = True
    return kwargs


def engine_scope_kwargs(args):
    """Record only explicit stock engine scope changes; keep old defaults."""
    return {"language_model_only": True} if args.language_model_only else {}


def required_decoder_coverage(tessera_by_phase, required):
    """Did the decoder this arm exists to measure take every module?

    THE HOLE THIS CLOSES.  The per-module check in ``main`` compares each
    record's ``(symbol, decoder)`` pair against the pairs its route OWNS, and a
    route that still publishes a materialised fallback owns that pair too.  So
    a receipt can be green with every module on the fallback, and
    ``lane_engagement.all_required_engaged`` is ``null`` when nothing was
    required -- which is what every census written before this argument said.
    Naming the decoder makes the claim a value read by a gate: every Tessera
    module, in both driven phases, must report it; and a named decoder that
    took zero modules is the same refusal from the other side, which is issue
    #104's shape one field over.

    Emitted whether or not anything was required, so a receipt written without
    the argument still says so instead of leaving a reader to infer it.
    """
    block = {"required": list(required), "phases": {}}
    problems = []
    for phase in sorted(tessera_by_phase):
        records = tessera_by_phase[phase]
        counts = collections.Counter(r.get("decoder") for r in records.values())
        seen = dict(sorted(counts.items(), key=lambda item: str(item[0])))
        block["phases"][phase] = {"modules": len(records), "decoders": seen}
        if not required:
            continue
        for decoder in required:
            if not counts.get(decoder):
                problems.append(
                    f"{phase}: no module reports required decoder {decoder!r}; saw {seen!r}")
        off_decoder = sorted(name for name, r in records.items()
                             if r.get("decoder") not in required)
        if off_decoder:
            problems.append(
                f"{phase}: {len(off_decoder)} module(s) do not report a required decoder "
                f"{sorted(required)!r}, e.g. {off_decoder[:3]}")
    return block, problems


def expected_pairs(family, regime, kind, activation_contract=None, *, compiled, platform):
    """The ``(symbol, decoder)`` pairs a module of ``family`` may report.

    Module level so the census's own tests can read it without driving a
    serve.  Every set comes from the route that owns the dispatch -- never a
    second spelling here.  A routed expert stack is not its family's dense
    route, so ``kind == "moe"`` reads the expert route's set; the NVFP4 native
    stack's fused pair is experimental, and ``launch_pairs``' default view
    keeps the cell validator on the attested dispatch.
    """
    from tessera.serving import (
        bf16_route, fp8_gemv, moe_route, nvfp4_moe_route, nvfp4_route)
    from tessera.serving.scheme import TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4

    from tessera.serving.scheme import launch_pairs

    if kind == "moe":
        pairs = (nvfp4_moe_route.census_expected(compiled=compiled, platform=platform)
                 if family == TESSERA_NVFP4 else
                 moe_route.census_expected(compiled=compiled, platform=platform, family=family))
    else:
        route = {TESSERA_FP8: fp8_gemv, TESSERA_BF16: bf16_route, TESSERA_NVFP4: nvfp4_route}[family]
        pairs = route.census_expected(compiled=compiled, platform=platform)
    return pairs[regime] & launch_pairs(
        family, structure="routed_moe" if kind == "moe" else "dense", regime=regime,
        activation_contract=activation_contract, platform=platform, include_experimental=True)


def identity_topology_problems(identities, *, require_world_size=False, ordered=False,
                               platform=None, runtime_image=None, require_runtime_image=False):
    """Require complete, consistent rank identities before trusting world_size or crediting cells."""
    if not isinstance(identities, (list, tuple)) or not identities or any(
            not isinstance(row, dict) for row in identities):
        return ["worker identities must be a non-empty list of rank objects"]
    world_size = len(identities)
    ranks = []
    for row in identities:
        rank = row.get("rank")
        if type(rank) is not int:
            return [f"worker identity rank must be an integer, got {rank!r}"]
        ranks.append(rank)
    expected_ranks = list(range(world_size))
    if (ranks if ordered else sorted(ranks)) != expected_ranks:
        return [
            f"{world_size} worker(s) answered and they call themselves {ranks if ordered else sorted(ranks)}; a joined "
            "census must cover each rank of the world exactly once"]
    problems = []
    present = ["world_size" in row for row in identities]
    if require_world_size and not all(present):
        problems.append("every worker identity must report integer world_size")
    elif any(present):
        if not all(present):
            problems.append("worker identities disagree on whether world_size is reported")
        else:
            invalid_world = False
            for row in identities:
                declared = row["world_size"]
                if type(declared) is not int or declared < 1:
                    problems.append(f"worker rank {row['rank']} reported invalid world_size {declared!r}")
                    invalid_world = True
            if not invalid_world:
                declared_world = {row["world_size"] for row in identities}
                if declared_world != {world_size}:
                    problems.append(
                        f"{world_size} worker(s) answered but they report world size(s) {sorted(declared_world)}; "
                        "a receipt must not name a world only part of it served")
    if require_runtime_image and (not isinstance(runtime_image, str) or not runtime_image):
        problems.append("census runtime_image must be a non-empty string before crediting contract cells")
    for row in identities:
        rank = row["rank"]
        if "local_rank" in row and (type(row["local_rank"]) is not int or row["local_rank"] < 0):
            problems.append(f"worker rank {rank} reported invalid local_rank {row['local_rank']!r}")
        if platform is not None:
            got_platform = row.get("platform_token")
            if not isinstance(got_platform, str) or not got_platform or got_platform != platform:
                problems.append(f"worker rank {rank} reported platform_token {got_platform!r} != {platform!r}")
        if require_runtime_image or runtime_image is not None:
            got_image = row.get("runtime_image")
            if not isinstance(got_image, str) or not got_image:
                problems.append(f"worker rank {rank} reported missing or invalid runtime_image {got_image!r}")
            elif isinstance(runtime_image, str) and runtime_image and got_image != runtime_image:
                problems.append(f"worker rank {rank} reported runtime_image {got_image!r} != {runtime_image!r}")
    return problems


def reply_count_problems(world_size, phases_by_rank, refusals_by_rank):
    """Require every phase and refusal reply list to match the observed world_size."""
    problems = []
    if len(refusals_by_rank) != world_size:
        problems.append(
            f"refusals_by_rank has {len(refusals_by_rank)} entries for {world_size} worker(s)")
    for phase, per_rank in phases_by_rank.items():
        if len(per_rank) != world_size:
            problems.append(
                f"{phase}: observed {len(per_rank)} rank record map(s) for {world_size} worker(s)")
    return problems


def validate_census_observations(*, phases_by_rank, identities, refusals_by_rank, declared,
                                 declared_rungs, phase_plan, mode, platform, runtime_image,
                                 execution_mode, compiled, compilation_config=None,
                                 cells, contract_for, expected,
                                 symbol_for, symbol_base, families_by_route, policy_prefixes,
                                 allow_fallback_decoder=False, expect_modules=None,
                                 required_lanes=(), lane_decoders=None, manifest_lanes=(),
                                 require_decoder=(), draft=None, kernel_build=None, module_schemes=None,
                                 declared_contracts=None, graph_mode="none"):
    """Every check a census makes on what its forwards recorded, without an engine or device.

    ``main`` gathers the observations -- per-rank route records per phase,
    worker identities, lane refusals and, for the MTP draft, the forward
    observer's per-rank rows -- and this turns them into the receipt's blocks
    and its problems.  It is module level so a served receipt can be REPLAYED:
    the problems a stored receipt carries must be the problems its own records
    produce, and a fix to a check can be shown on the records that exposed it.
    ``phase_plan`` is ``census_phase_plan``'s table for the run.
    ``compilation_config`` separates the Torch trace from CUDA-graph-only
    capture: only a real trace takes the shape-polymorphic arm, while a
    graph-only run keeps concrete shapes and states capture time only.
    ``graph_mode`` ``full_replay`` (tessera#702) joins those capture-time
    launches to ``full_replay`` cells; the caller reads the generation phase at
    capture (``main``), because a replay writes no record.
    """
    from tessera.metadata import module_activation_contract
    from tessera.serving.dispatch_spec import STRUCTURE_DENSE, launch_pairs
    from tessera.serving.census import (
        STRUCTURE_BY_RECORD_KIND, join_rank_histograms, lane_engagement, phase_histogram, routed_group_problems)
    from tessera.serving.scheme import eager_regime_problem

    phase_regimes = phase_plan["phase_regimes"]
    problems = []
    if draft is not None:
        draft_by_phase, draft_phase_sources, draft_expected_m, observer_problems = (
            draft_observations_by_phase(draft["arms"], plan=phase_plan))
        problems.extend(observer_problems)
    topology_problems = identity_topology_problems(
        identities, require_world_size=True, ordered=True,
        platform=platform, runtime_image=runtime_image,
        require_runtime_image=bool(cells))
    world_size = len(identities) if isinstance(identities, (list, tuple)) else 0
    if world_size > 0:
        topology_problems.extend(reply_count_problems(world_size, phases_by_rank, refusals_by_rank))
    invalid_topology = bool(topology_problems)
    problems.extend(topology_problems)
    rank_count = (min([world_size, len(refusals_by_rank), *(len(p) for p in phases_by_rank.values())])
                  if world_size > 0 else 0)
    phases = {phase: (per_rank[0] if per_rank else {}) for phase, per_rank in phases_by_rank.items()}
    # THE PER-MODULE CHECKS RUN ON EVERY RANK.  Each rank serves its own shard
    # of every module and writes its own route record, so a check run on the
    # head alone would pass a world in which rank 1 fell back on every unit.
    # At one rank the loop below runs once and every problem string it can
    # write is the string it wrote before -- the rank tag appears only above
    # one rank, because a receipt that is the same observation must be the
    # same bytes.
    histogram_by_rank = []
    record_owner_by_rank = []
    tessera_by_rank = []
    invalid_structure = False
    trace = torch_trace_active(compiled=compiled, compilation_config=compilation_config)
    for rank in range(rank_count):
        tag = "" if world_size == 1 else f"rank {rank} "
        rank_histogram = {}
        rank_owner = {}
        rank_tessera = {}
        for phase, per_rank in phases_by_rank.items():
            recs = per_rank[rank]
            tess = {n: r for n, r in recs.items() if str(r.get("policy", "")).startswith(policy_prefixes)}
            other = {n: r for n, r in recs.items() if n not in tess}
            rank_tessera[phase] = tess
            rank_histogram[phase] = phase_histogram(
                tess, regime=phase_regimes[phase], other_route_modules=len(other))
            if not tess:
                problems.append(f"{tag}{phase}: no module reports a Tessera route")
            owner, join_problems = join_records_to_declared(tess, declared)
            rank_owner[phase] = owner
            problems.extend(f"{tag}{phase}: {m}" for m in join_problems)
            for name, r in tess.items():
                target = owner.get(name, name)
                scheme = (module_schemes or {}).get(target)
                kind = r.get("kind")
                structure = (scheme.get("structure", STRUCTURE_DENSE) if scheme is not None
                             else STRUCTURE_BY_RECORD_KIND.get(str(kind)))
                if problem := projection_structure_problem(structure, kind, exact_name=name == target):
                    problems.append(f"{tag}{phase}: {name} {problem}")
                    invalid_structure = True
                    owner.pop(name, None)
                    continue
                family = declared.get(target)
                if family is None:
                    problems.append(
                        f"{tag}{phase}: {name} took a Tessera route but the checkpoint declares none for it")
                    continue
                operator = module_activation_contract(family, scheme, target) if scheme else (declared_contracts or {}).get(target, contract_for[family])
                problems.extend(f"{tag}{phase}: {name} {p}" for p in routed_group_problems(r, scheme, world_size))
                if r["state"] != "served":
                    problems.append(f"{tag}{phase}: {name} state={r['state']!r} reason={r.get('reason')!r}")
                if r["contract"] != operator:
                    problems.append(f"{tag}{phase}: {name} contract={r['contract']!r} != {operator!r}")
                if r["policy"] != f"{family}:{mode}":
                    problems.append(f"{tag}{phase}: {name} policy={r['policy']!r} != declared {family}:{mode}")
                # The (symbol, decoder) pair, not each half alone: the streamed FP8
                # route reports the GEMV pair wherever the lane prepared and the
                # kernel-decoded tile under the stock GEMM above the lane's max M
                # (``fp8_gemv.census_expected`` owns the sets), and a half-wise
                # comparison would read either half as a refusal on every module
                # that legitimately took the other launch.
                want = expected(family, phase_regimes[phase], kind, operator)
                if not trace and scheme:
                    want = want & launch_pairs(
                        family, structure=structure, regime=phase_regimes[phase],
                        mode=mode, platform=platform, activation_contract=operator, include_experimental=True)
                # The expert route's symbol carries the backend the RUNTIME picked
                # (``...modular_kernel:TRITON``), which no expectation of ours may
                # pin; the entry point is what this compares and the histogram
                # above keeps every exact string, backend and all.
                got_symbol = symbol_base(r["symbol"]) if kind == "moe" else r["symbol"]
                if ((got_symbol, r.get("decoder")) not in want
                        and not (allow_fallback_decoder and operator == contract_for[family]
                                 and r["symbol"] == symbol_for[family])):
                    problems.append(
                        f"{tag}{phase}: {name} (symbol, decoder)={(r['symbol'], r.get('decoder'))!r} "
                        f"not in {sorted(want)!r}; without --allow-fallback-decoder a serve must "
                        "report a pair its route owns")
            missing = sorted(set(declared) - set(owner.values()))
            if missing:
                problems.append(
                    f"{tag}{phase}: {len(missing)} declared Tessera modules report no route, e.g. {missing[:3]}")
            # PER RANK, NOT OVER THE WORLD.  ``--expect-modules`` names what the
            # CHECKPOINT declares, and every rank builds a module for every
            # declared target -- it holds a shard of it.  Comparing the joined
            # count would refuse a correct two-rank serve for serving twice.
            if expect_modules is not None and len(tess) != expect_modules:
                problems.append(
                    f"{tag}{phase}: {len(tess)} Tessera modules, the checkpoint declares {expect_modules}")
        # Shape evidence belongs to each participant, before world aggregation.
        problems.extend(f"{tag}{m}" for m in phase_shape_problems(
            rank_tessera, phase_regimes=phase_regimes, compiled=trace,
            phase_plan=phase_plan))
        histogram_by_rank.append(rank_histogram)
        record_owner_by_rank.append(rank_owner)
        tessera_by_rank.append(rank_tessera)
    # THE JOINED HISTOGRAM IS THE SUM OVER RANKS, and it is what the
    # attestation reads.  At one rank it is that rank's histogram unchanged.
    histogram = join_rank_histograms(histogram_by_rank) if histogram_by_rank else {}
    record_owner = record_owner_by_rank[0] if record_owner_by_rank else {}
    # THE TESSERA RECORDS ARE WHAT THIS RECEIPT ATTESTS, so they are what the
    # shape and agreement checks below read: a record from another quant
    # method's route is observed and counted, never used as evidence for a
    # Tessera regime.
    # ONE NAMESPACE OVER THE WHOLE WORLD.  Every rank names its modules the
    # same, so merging the ranks' records under their own names would count one
    # module once however many ranks served it -- the engagement and agreement
    # blocks would then read identically at every world size.  Above one rank
    # the name carries the rank that observed it; at one rank it is the module
    # name it always was, and the blocks below are the bytes they always were.
    def _qualified(rank, name):
        return name if world_size == 1 else f"rank{rank}/{name}"

    tessera_by_phase = {
        phase: {_qualified(rank, n): r
                for rank, by_phase in enumerate(tessera_by_rank)
                for n, r in by_phase[phase].items()}
        for phase in phases_by_rank}
    record_owner_world = {
        phase: {_qualified(rank, n): owner
                for rank, by_phase in enumerate(record_owner_by_rank)
                for n, owner in by_phase[phase].items()}
        for phase in phases_by_rank}
    if compiled and not trace and graph_mode == "none":
        problems.append(
            "cuda-graph-only capture states capture time only: replay runs no Python, "
            "so concrete shapes grant no logical row credit")

    # LANE ENGAGEMENT.  The per-module check above is a check on AGREEMENT, and
    # the decode regime legitimately admits both the GEMV pair and the
    # materialised one -- so a serve in which the lane prepared for NOTHING
    # passes it module by module.  This asks the question that cannot: did the
    # lane this arm requested take any units at all (issue #104)?  Emitted
    # unconditionally so a receipt written without --require-lane still carries
    # the decoder counts a gate would need.
    refusals_world = {_qualified(rank, name): reason
                      for rank, by_module in enumerate(refusals_by_rank)
                      for name, reason in by_module.items()}
    engagement, engagement_problems = lane_engagement(
        tessera_by_phase, required_lanes=required_lanes, lane_decoders=lane_decoders or None,
        refusals_by_phase={phase: refusals_world for phase in phases})
    engagement["declared_by_artifact"] = manifest_lanes
    problems.extend(engagement_problems)

    # THE DECODER, NAMED RATHER THAN LEFT TO A READER.  ``lane_engagement``
    # answers a lane question and reports ``all_required_engaged: null`` when
    # the census was told of none, so a receipt can be green while every module
    # took a route's fallback.  ``--require-decoder`` turns "the native decoder
    # ran" into the thing the exit status is computed from.
    decoder_coverage, decoder_problems = required_decoder_coverage(
        tessera_by_phase, list(require_decoder))
    problems.extend(decoder_problems)

    # WHAT THE CONTRACT SAYS THIS SERVE EXECUTES, against what it executed.
    # ``lane_eligibility`` cells publish ``executes`` since schema v4 (#111), a
    # value DERIVED from the dispatch table -- which proves the document agrees
    # with the code.  Only a serve proves the code agrees with the machine, so
    # the join is made here, per module, in both phases, under the actual
    # image and execution mode. Compiled dense records retain an explicit
    # unsupported result; a routed single-launch observation can be checked.
    agreement_world = max(world_size, 1)
    agreement, agreement_problems = all_structure_agreement(
        tessera_by_phase, cells=() if invalid_topology else cells,
        phase_regimes=phase_regimes,
        platform=platform,
        declared_rungs=declared_rungs, record_owners=record_owner_world,
        families_by_route=families_by_route,
        runtime_image=runtime_image, execution_mode=execution_mode, kernel_build=kernel_build,
        world_size=agreement_world, graph_mode=graph_mode)
    if invalid_structure or invalid_topology:
        agreement["agrees"] = False
    problems.extend(agreement_problems)
    draft_receipt = None
    if draft is not None:
        batch_phase = phase_plan["prefill_phase"]
        source_to_module = draft["source_to_module"]
        draft_declared, draft_rungs = draft["declared"], draft["rungs"]
        draft_families = {source_to_module[name]: family
                          for name, family in draft_declared.items()}
        draft_module_rungs = {source_to_module[name]: draft_rungs[name]
                              for name in draft_declared}
        draft_module_contracts = (
            {source_to_module[name]: draft["contracts"][name]
             for name in draft_declared if name in draft["contracts"]}
            if draft.get("contracts") else None
        )
        (draft_phase_records, draft_phase_owners, draft_rank_records,
         draft_rank_identity, draft_problems, draft_rank_refusals, draft_invalid_credit) = (
            validate_draft_route_records(
                draft_by_phase, source_to_module=source_to_module,
                draft_declared=draft_declared, draft_structures=draft["structures"],
                target_identities=identities,
                phase_regimes=phase_regimes, mode=mode,
                policy_prefixes=policy_prefixes, contract_for=contract_for,
                expected=expected, symbol_base=symbol_base,
                shape_problem=eager_regime_problem,
                phase_plan=dict(phase_plan, expected_m=draft_expected_m),
                declared_contracts=draft_module_contracts))
        problems.extend(draft_problems)
        draft_agreement, draft_agreement_problems = all_structure_agreement(
            draft_phase_records, cells=() if (invalid_topology or draft_invalid_credit) else cells,
            phase_regimes=phase_regimes, platform=platform,
            declared_rungs=draft_module_rungs, record_owners=draft_phase_owners,
            families_by_route=families_by_route,
            runtime_image=runtime_image, execution_mode=execution_mode, kernel_build=kernel_build,
            world_size=agreement_world)
        if draft_invalid_credit or invalid_topology:
            draft_agreement["agrees"] = False
        problems.extend(f"draft: {message}" for message in draft_agreement_problems)
        required_draft_decoder = required_draft_native_decoders(
            draft_families, native_decoder=draft["native_decoder"],
            supported_families=draft["supported_families"],
            structures={source_to_module[name]: draft["structures"][name]
                        for name in draft_declared},
            contracts=draft_module_contracts)
        draft_decoder_coverage, draft_decoder_problems = required_decoder_coverage(
            draft_phase_records, required_draft_decoder)
        problems.extend(f"draft: {message}" for message in draft_decoder_problems)
        draft_receipt = {
            "schema": "tessera.serving.draft_route_census.v1",
            "speculative_config": draft["speculative_config"],
            "source_declarations": dict(draft_declared),
            "source_to_module": source_to_module,
            "rungs_by_source": draft_rungs,
            "requested_batch_prompts": draft["batch_prompts"],
            "measured_phases": list(draft_by_phase),
            "phase_sources": draft_phase_sources,
            # The M each draft phase was held to; null where only its regime is
            # (the N-prompt batch arm's first call is no single-prompt prefill).
            "phase_expected_m": draft_expected_m,
            "batch_measured": (batch_phase in draft_by_phase
                               and all(row["records"] for row in draft_by_phase[batch_phase])),
            "forward_observer": {
                "mechanism": "eager nn.Module forward pre/post hooks",
                "snapshot": "first and latest multi-row actual draft calls",
                "arms": draft["arms"],
            },
            "records": draft_rank_records[0],
            "ranks": [{"identity": draft_rank_identity.get(rank),
                       "records": draft_rank_records[rank],
                       "lane_refusals": draft_rank_refusals[rank]}
                      for rank in range(world_size)],
            "decoder_coverage": draft_decoder_coverage,
            "cell_launch_agreement": draft_agreement,
        }
    return {"problems": problems, "histogram": histogram,
            "histogram_by_rank": histogram_by_rank, "record_owner": record_owner,
            "records": phases, "lane_engagement": engagement,
            "decoder_coverage": decoder_coverage, "cell_launch_agreement": agreement,
            "draft": draft_receipt}


def parse_args(argv=None, env=None):
    """Resolve the explicit runtime context before importing a serving runtime."""
    from tessera.serving.topology import add_topology_arguments, validate_topology_arguments
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--runtime-image", required=True,
                    help="exact repository@sha256:digest; cross-checked against the "
                         "reference the container launcher resolved from docker's "
                         "RepoDigests and DECLARED into this container, so it binds cell "
                         "agreement to the image the launcher named rather than to a "
                         "string that was typed. A launcher declaration, never a check "
                         "the container itself makes: a host process can export the same "
                         "pair by hand, and the receipt records which mechanism named the "
                         "image")
    ap.add_argument("--kernel-build", default=(os.environ if env is None else env).get("TESSERA_KERNEL_BUILD"),
                    help="Use the declared kernel build for cell lookup.")
    ap.add_argument("--expect-modules", type=int, default=None,
                    help="number of Tessera modules the checkpoint declares")
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=0, metavar="BYTES",
                    help="bound the engine's KV cache to this many bytes, inside the budget "
                         "--gpu-memory-utilization already names. vLLM sizes the KV cache to "
                         "FILL whatever that fraction leaves after weights and activation, so "
                         "on a serve whose torch allocator is capped below the fraction the KV "
                         "fill is what reaches the cap: the two-layer mixed dense census asked "
                         "for 24.0 GiB on a 121.63 GiB device and vLLM computed 17.26 GiB of KV "
                         "from it, which OOM'd the model's own attention kernel 23.30 GiB into a "
                         "24.00 GiB cap. 0 (the default) leaves vLLM to size it, which is what "
                         "every receipt written before this flag did.")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-num-seqs", type=int, default=0, metavar="N",
                    help="cap the engine's concurrent sequences; 0 leaves vLLM's default "
                         "(256) alone. A bounded KV cache also bounds the Mamba block cache "
                         "vLLM builds from the same budget, and compiled mode refuses before "
                         "capture when max_num_seqs exceeds the available Mamba blocks: the "
                         "two-layer mixed dense census held 123 blocks at 1 GiB of KV, so "
                         "compiled capture refused at the default 256 rather than measuring "
                         "a graph.")
    ap.add_argument("--max-num-batched-tokens", type=int, default=0, metavar="N",
                    help="pass vLLM's scheduler token cap unchanged; 0 leaves its default. "
                         "A bounded GLM census can reproduce the served batch/memory scope")
    ap.add_argument("--compiled", action="store_true",
                    help="load with enforce_eager=False instead of eager. "
                         "With Torch compilation the route records carry M star. "
                         "The record comes from the trace. "
                         "A route that cannot pass the trace fails here. "
                         "With compilation mode NONE the engine keeps CUDA graphs but runs "
                         "no Torch trace. Records keep concrete capture shapes. "
                         "The census checks them as concrete and states capture time only.")
    ap.add_argument("--compilation-config", type=_json_object, default=None, metavar="JSON",
                    help="a JSON object passed unchanged to vLLM as compilation_config. "
                         "It requires --compiled. "
                         "Without it a compiled GLM-5.3 census stops at engine start. "
                         "The receipt records it beside runtime execution mode. "
                         "Compiled records attest routes only. Shapes stay unattested. "
                         "Mode NONE with --compiled means CUDA graphs only. "
                         "It keeps CUDA graphs but disables the Torch trace. "
                         "Its records keep capture shapes. Replay runs no Python. "
                         "The census states capture time only.")
    ap.add_argument("--graph-mode", choices=GRAPH_MODES, default="none",
                    help="the cell graph_mode this census attests. none (default): the "
                         "records join eager or traced cells. full_replay: a CUDA-graph-only "
                         "serve (--compiled, compilation mode NONE, cudagraph_mode "
                         f"{FULL_REPLAY_CUDAGRAPH_MODE}, TP 1, in-process engine); the "
                         "generation phase is the target's launches recorded inside its FULL "
                         "capture at the step's M, and joins full_replay cells. "
                         "Replay is attested by the graph receipt, not here.")
    ap.add_argument("--allow-fallback-decoder", action="store_true",
                    help="accept a module decoded by the pure-torch fallback instead of the "
                         "native span-2 kernel; without it a fallback serve REFUSES, because a "
                         "receipt must not claim the native route for bytes another decoder made")
    ap.add_argument("--require-lane", action="append", default=None, metavar="LANE",
                    help="a lane this arm was BUILT to exercise, named by the extension "
                         "module_name_prefix runtime_contract.json publishes it under (e.g. "
                         "tessera_window_gemv). The census then REFUSES a phase in which that "
                         "lane took zero modules: an arm that requested a route and got no "
                         "units on it measured the fallback, not the lane (issue #104). "
                         "Repeatable. Without it the engagement block is still written -- with "
                         "all_required_engaged null, which is how a gate tells 'nothing was "
                         "required' from 'everything required was engaged'.")
    ap.add_argument("--no-manifest-lanes", action="store_true",
                    help="ignore requires_lanes in the checkpoint's tessera_serving_manifest.json; "
                         "by default an artifact that DECLARES which lane it was built for is "
                         "believed, so the requirement travels with the bytes rather than with a "
                         "shell history")
    ap.add_argument("--require-decoder", action="append", default=None, metavar="DECODER",
                    help="a decoder EVERY Tessera module must report, in both driven phases "
                         "(e.g. native_window_gemm). Repeatable. Without it the per-module check "
                         "only asks that a record's (symbol, decoder) pair be one its route OWNS, "
                         "and a route that still publishes a materialised fallback owns that pair "
                         "too -- so a green receipt can describe a serve in which the launch the "
                         "arm exists to measure never ran. A named decoder that takes zero "
                         "modules is the same refusal from the other side (issue #104).")
    ap.add_argument("--attention-backend", default=None, metavar="NAME",
                    help="vLLM's attention_backend engine argument, passed unchanged (e.g. "
                         "CUSTOM for the GLM53 NoPE backend); unset leaves vLLM's choice")
    ap.add_argument("--kv-cache-dtype", default=None, metavar="DTYPE",
                    help="vLLM's kv_cache_dtype engine argument, passed unchanged (the GLM53 "
                         "NoPE backend accepts only fp8_ds_mla); unset leaves vLLM's default")
    ap.add_argument("--tokenizer", help="Local tokenizer path inside the checkpoint.")
    ap.add_argument("--tokenizer-mode", help="Tokenizer mode for the serving engine.")
    ap.add_argument("--engram-config", type=_json_object, metavar="JSON",
                    help="Engram configuration object for the serving engine.")
    ap.add_argument("--moe-backend", default=None, metavar="NAME",
                    help="vLLM's moe_backend engine argument, passed unchanged; unset leaves "
                         "vLLM's choice")
    ap.add_argument("--kernel-config", default=None, metavar="JSON",
                    help="vLLM's kernel_config engine argument as a JSON object, e.g. "
                         "'{\"enable_flashinfer_autotune\": false}'; unset leaves vLLM's default")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="pass trust_remote_code=True to the engine")
    ap.add_argument("--language-model-only", action="store_true",
                    help="pass stock language_model_only=True; receipt records text-only scope")
    ap.add_argument("--speculative-config", default=None, metavar="JSON",
                    help="explicit one-step MTP speculative_config JSON. With --draft-routes the "
                         "GLM draft is censused too; without it the census attests the body "
                         "only, at M = k+1, and refuses a checkpoint that declares a Tessera "
                         "draft target (its records would be missing)")
    ap.add_argument("--draft-routes", action="store_true",
                    help="also observe the separate stock Glm5NextMTP or Qwen4ExpMTP draft "
                         "on every worker")
    ap.add_argument("--draft-batch-prompts", type=int, default=0, metavar="N",
                    help="drive an additional N-request, two-output-token draft arm; 0 uses "
                         "only the normal decode arm's per-forward snapshots. Only actual "
                         "observed draft M>1 can attest batch")
    add_topology_arguments(ap)
    ap.add_argument("--tessera-commit", default=None,
                    help="the host's `git rev-parse HEAD` for the Tessera checkout under test; "
                         "inside a container a worktree's .git pointer resolves nowhere and the "
                         "receipt would carry None")
    args = ap.parse_args(argv)
    # BEFORE the first model load, like every other check in this function: a
    # topology mistake found after two 85-160 s loads is one found at the cost
    # of the run.
    validate_topology_arguments(ap, args)
    if args.draft_routes:
        try:
            args.speculative_config = parse_mtp_speculative_config(
                args.speculative_config, world=args.tensor_parallel_size)
        except ValueError as exc:
            ap.error(str(exc))
        # Before the first model load, like the rest: a prompt no longer than a
        # k+1 generation step makes the two phases the same shape, and the
        # census then cannot tell which record is which (census_phase_plan).
        step_m = args.speculative_config["num_speculative_tokens"] + 1
        if args.prompt_tokens <= step_m:
            ap.error(f"--prompt-tokens must exceed the k+1={step_m} tokens of one MTP "
                     "generation step, or prefill and generation are the same shape")
        if args.compiled:
            ap.error("GLM MTP draft census requires eager execution")
        if args.draft_batch_prompts < 0:
            ap.error("--draft-batch-prompts must be nonnegative")
        if args.max_num_seqs and args.draft_batch_prompts > args.max_num_seqs:
            ap.error("--draft-batch-prompts exceeds --max-num-seqs")
    elif args.draft_batch_prompts:
        ap.error("--draft-batch-prompts requires --draft-routes")
    elif args.speculative_config is not None:
        # A body-only MTP census (tessera#702 A4): the draft is not observed, so its weights
        # must pass through; a declared draft target has no record and is refused below.
        try:
            args.speculative_config = parse_mtp_speculative_config(
                args.speculative_config, world=args.tensor_parallel_size)
        except ValueError as exc:
            ap.error(str(exc))
        if args.prompt_tokens <= args.speculative_config["num_speculative_tokens"] + 1:
            ap.error("--prompt-tokens must exceed the k+1 tokens of one MTP generation step, "
                     "or prefill and generation are the same shape")
    # A byte count, refused where it is typed: a negative budget would reach the
    # engine as a nonsense cap, and a census is two 85-160 s model loads.
    if args.kv_cache_memory_bytes < 0:
        ap.error("--kv-cache-memory-bytes must be >= 0 (0 leaves vLLM to size the cache)")
    if args.max_num_seqs < 0:
        ap.error("--max-num-seqs must be >= 0 (0 leaves vLLM's own default)")
    if args.max_num_batched_tokens < 0:
        ap.error("--max-num-batched-tokens must be >= 0 (0 leaves vLLM's own default)")
    # A JSON object or nothing, refused where it is typed: a malformed value
    # would otherwise surface as an engine error after the model started loading.
    if args.kernel_config is not None:
        try:
            args.kernel_config = json.loads(args.kernel_config)
        except ValueError as exc:
            ap.error(f"--kernel-config is not JSON: {exc}")
        if not isinstance(args.kernel_config, dict):
            ap.error("--kernel-config must be a JSON object")
    from tessera.serving.contract import require_runtime_image
    from tessera.serving.runtime_image import RuntimeImageError, declared_reference

    try:
        args.runtime_image = require_runtime_image(args.runtime_image, "--runtime-image")
    except ValueError as exc:
        ap.error(str(exc))
    # THE IMAGE IS A JOIN KEY, NOT A LABEL (issue #132).  It scopes every cell
    # this census resolves, so an operator's string that named other bytes
    # would produce a `covered` verdict for a runtime nobody measured, in a
    # receipt shaped exactly like a correct one.  Nothing inside a container
    # can ask the daemon what it is running, so the launcher transcribes
    # `docker image inspect`'s RepoDigests into the environment and this is
    # where the claim meets that table.  Before the first model load, and with
    # no way to opt out: a stamped `operator_asserted` receipt would be the
    # same defect wearing a field name -- and for the same reason this one is
    # published as the launcher's DECLARATION, which is all the mechanism is.
    try:
        args.runtime_image_declaration = declared_reference(args.runtime_image, env=env)
    except RuntimeImageError as exc:
        ap.error(f"--runtime-image {args.runtime_image}: {exc}")
    if args.compilation_config is not None and not args.compiled:
        ap.error("--compilation-config requires --compiled (an eager engine has no compilation)")
    why = graph_mode_refusal(args.graph_mode, compiled=args.compiled,
                             compilation_config=args.compilation_config)
    if not why and args.graph_mode == "full_replay" and args.tensor_parallel_size != 1:
        why = "records captures in-process, so it needs --tensor-parallel-size 1"
    if why:
        ap.error(f"--graph-mode {args.graph_mode}: {why}")
    if args.speculative_config is not None and torch_trace_active(
            compiled=args.compiled, compilation_config=args.compilation_config):
        # The receipt states generation_step_m and decode_regime_served from the plan, and only
        # a concrete shape proves the generation step ran at that M; a trace records M*.
        ap.error("an MTP census needs concrete shapes: eager, or --compiled with "
                 "compilation_config mode NONE (no Torch trace)")
    # No refusal for mode NONE here: a CUDA-graph-only run loads and measures,
    # and the census below states capture time only (issue #1062). The refusal
    # lives where the bytes are decided, as a problem, never as a parse error.
    args.execution_mode = "compiled" if args.compiled else "eager"
    return args


def main() -> int:
    if any(flag in sys.argv[1:] for flag in _WITNESS_FLAGS):
        return witness_main()
    args = parse_args()
    if (args.nnodes or 1) != 1:
        raise ValueError("multi-node census requires worker checkpoint attestation before load")
    for name in _LOAD_OVERRIDES:
        if os.environ.get(name):
            raise ValueError(f"checkpoint load override is forbidden: {name}")

    from tessera.checkpoint_identity import open_census_checkpoint

    source = Path(args.model).resolve(strict=True)
    tokenizer = None
    if args.tokenizer is not None:
        try:
            tokenizer = Path(args.tokenizer).resolve(strict=True).relative_to(source)
        except (OSError, ValueError) as exc:
            raise ValueError("--tokenizer must name a path inside the checkpoint") from exc
    with open_census_checkpoint(source, tokenizer=tokenizer,
                                weight_manifest_schema="prismaquant.weight_content_manifest/1") as checkpoint:
        if tokenizer is not None:
            path = checkpoint[0] / tokenizer
            if not path.exists():
                raise ValueError("--tokenizer must name a path in the verified load view")
            args.tokenizer = str(path)
        return _run_census(args, checkpoint)


def _verify_loaded_engine_binding(llm, load_path, tokenizer, spec):
    engine = getattr(llm, "llm_engine", None)
    config = getattr(engine, "vllm_config", None)
    if config is None or not hasattr(config, "speculative_config"):
        raise ValueError("missing resolved vLLM engine configuration")

    def check_path(value, expected, label):
        if not isinstance(value, str) or Path(value) != expected or expected.resolve() != expected:
            raise ValueError(f"resolved vLLM {label} differs from the verified load view")

    def check_model(model, label):
        check_path(getattr(model, "model", None), load_path, label)
        check_path(getattr(model, "tokenizer", None), tokenizer, f"{label} tokenizer")
        for name in ("hf_config_path", "model_weights"):
            value = getattr(model, name, None)
            if value is not None and (name != "model_weights" or value != ""):
                check_path(value, load_path, f"{label} {name}")

    check_model(getattr(config, "model_config", None), "model")
    if hasattr(engine, "model_config"):
        check_model(engine.model_config, "engine model")
    resolved = config.speculative_config
    if (resolved is None) != (spec is None):
        raise ValueError("resolved vLLM speculative configuration differs from the request")
    if resolved is not None:
        for name in ("method", "num_speculative_tokens"):
            if getattr(resolved, name, None) != spec[name]:
                raise ValueError(f"resolved vLLM speculative {name} differs from the request")
        for name in ("target_model_config", "draft_model_config"):
            model = getattr(resolved, name, None)
            if model is not None:
                check_model(model, f"speculative {name}")
        model = getattr(resolved, "model", None)
        if model is not None:
            check_path(model, load_path, "speculative model")


def _run_census(args, checkpoint):
    load_path, config_raw, manifest, sidecars, verify_checkpoint = checkpoint
    # The census function must run in the process that holds the model.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    import tessera
    import tessera.serving as serving
    from tessera.serving import bf16_route, fp8_route, moe_route, nvfp4_route
    from tessera.serving.census import rank_census_record
    from tessera.serving.contract import (
        CENSUS_PHASE_REGIMES, PAYLOAD_FAMILY_BY_ROUTE, load_serving_contract)
    from tessera.serving.scheme import (
        ROUTES, TESSERA_BF16, TESSERA_FAMILIES, TESSERA_FP8, TESSERA_MODE_ENV, TESSERA_NVFP4)
    from tessera.serving.telemetry import DECODER_NATIVE_SPAN2, DECODER_TORCH_WINDOW
    from tessera.serving.backend import platform_of_this_process
    from tessera.serving.topology import topology_kwargs, topology_record

    # THE PLATFORM THIS SERVE RAN ON, read the one honest way (#452/#457).
    # This used to be spelt ``f"sm_{capability[0]}{capability[1]}"`` at the
    # join below.  On a ROCm torch ``get_device_capability`` answers with the
    # GCN major/minor, and gfx1201 answers ``(12, 0)`` -- so an AMD census
    # would have minted ``sm_120``, joined every record to whatever an NVIDIA
    # sm_120 cell published, and reported agreement or disagreement about a
    # platform the serve was not on.  ``gcnArchName`` is the key
    # ``lane_eligibility.platforms`` is written in, and the module that reads
    # it is the module the build and the certification harness read it from.
    # Resolved BEFORE the first model load: it is a join key of every cell
    # this receipt resolves, and a receipt tool must not fail at a per-module
    # lookup with two loaded models behind it.
    served_platform = platform_of_this_process(torch)
    if served_platform is None:
        raise SystemExit(
            "this box names no platform token (no CUDA/HIP device answered), so no "
            "lane_eligibility cell can be joined to what it serves. A census without a "
            "platform key is a receipt about nothing.")

    # The executed A-side contract each route stamps on its layers: the value a
    # cell publishes, compared here against what the serve recorded.
    contract_for = {TESSERA_NVFP4: nvfp4_route.ACTIVATION_CONTRACT,
                    TESSERA_FP8: fp8_route.ACTIVATION_CONTRACT,
                    TESSERA_BF16: bf16_route.ACTIVATION_CONTRACT}
    # The decoder each route's retired launch used, kept for the coverage check
    # below and the ``--allow-fallback-decoder`` escape hatch -- not the
    # expectation, which ``expected_pairs`` reads from the routes above.  The
    # NVFP4 dense dispatch stamps the fused pair unconditionally; the old
    # ``native_span2`` decoder names what the shipped cells' receipts ran.
    decoder_for = {TESSERA_NVFP4: DECODER_NATIVE_SPAN2, TESSERA_FP8: DECODER_TORCH_WINDOW,
                   TESSERA_BF16: DECODER_TORCH_WINDOW}
    # The GEMM each route's retired launch invoked, off the route table rather
    # than a literal here, kept for the ``--allow-fallback-decoder`` escape
    # hatch below -- not the expectation, which ``expected_pairs`` reads from
    # the routes.  The dense NVFP4 dispatch no longer calls this symbol; the
    # fused kernel does.
    symbol_for = {family: ROUTES[family]["gemm_symbol"] for family in TESSERA_FAMILIES}
    # The streamed FP8 route serves two launches where the lane prepared: the
    # window GEMV, which BOTH regimes may report (the one-row forward always
    # takes it, and so does the two-row tile), and the kernel-decoded tile
    # under ``_scaled_mm``, which only the batch regime can -- it is the
    # branch ``decode_is_gemv`` refuses, and every M that refuses is above one
    # row.  Where the lane did not prepare, the torch window decode, at any M.
    # The streamed BF16 route is the same shape over ``torch.mm``.  The NVFP4
    # dense route stamps its fused ``(a4_span2_gemm, native_span2_gemm)`` pair
    # at every M, and the native NVFP4 expert stack its grouped pair.  The
    # pairs each regime may report live where the dispatch lives (the routes'
    # own ``census_expected``), not in a second spelling here.
    # PER ``(platform, family)``: on a platform whose contract entry executes
    # null for a family, nothing of that family loads, so the expectation is
    # the empty set and any record is a disagreement (``census.platform_
    # expectation``).  On sm_121 and on any platform the contract has not
    # reached, these are the sets they always were.
    #
    # A ROUTED EXPERT STACK IS NOT ITS FAMILY'S DENSE ROUTE.  The stack serves
    # under the same family (same wire, same activation contract) and a
    # different dispatch, so the expectation is taken from the route that owns
    # it -- ``moe_route.census_expected`` for FP8 and BF16, ``nvfp4_moe_route`` for the
    # native NVFP4 stack -- which also says why the FP8 symbol is compared
    # without the runtime's backend suffix and why no contract cell publishes
    # the native pairs yet.  ``expected_pairs`` (module level, tested) holds
    # this routing; the closure below only binds this serve's arguments.
    def _expected(family, regime, kind, operator):
        return expected_pairs(family, regime, kind, operator,
                              compiled=torch_trace_active(
                                  compiled=args.compiled,
                                  compilation_config=args.compilation_config),
                              platform=served_platform)
    missing = sorted(set(TESSERA_FAMILIES) - (set(contract_for) & set(decoder_for)))
    if missing:
        raise SystemExit(
            f"this census has no expectation for {missing}; a family the plugin serves and "
            "the census does not know would be counted as a mismatch on every module. Add "
            "its contract and decoder above rather than widening the comparison.")

    # ONE regime vocabulary (issue #61).  ``load_serving_contract`` refuses a
    # contract whose ``lane_eligibility.regimes`` are not exactly this table's
    # values, and the phase names below are resolved THROUGH the table rather
    # than written a second time here.  Both checks run before the first model
    # load (85-160 s each in tessera-bf16-route-served-2026-09-02.md), because
    # the one outcome a receipt tool must not have is failing at a per-module
    # lookup with two loaded models behind it.
    load_serving_contract()
    undrivable = sorted(set(CENSUS_PHASE_REGIMES.values()) - set(DRIVEN_REGIMES))
    if undrivable:
        raise SystemExit(
            f"the contract declares the regime(s) {undrivable}, which this census does not "
            f"drive (it drives {list(DRIVEN_REGIMES)}). A declared regime no forward exercises "
            "is a cell nothing observes; add the forward here rather than widening the table.")
    phase_of = {regime: phase for phase, regime in CENSUS_PHASE_REGIMES.items()}
    if len(phase_of) != len(CENSUS_PHASE_REGIMES):
        raise SystemExit(
            f"CENSUS_PHASE_REGIMES maps two phases onto one regime ({dict(CENSUS_PHASE_REGIMES)}); "
            "the join is then ambiguous in the direction this tool reads it.")
    batch_phase, decode_phase = phase_of["batch"], phase_of["decode"]

    # THE LANE THE ARM REQUESTED, resolved BEFORE the first model load: a lane
    # name this build publishes no decoder for must fail in a second, not after
    # two 85-160 s loads.  The artifact's own declaration is read first, so the
    # requirement travels with the bytes (export_tessera_serving.py --require-lane
    # stamps requires_lanes into the manifest) rather than depending on whoever
    # types the census command.
    required_lanes = list(args.require_lane or ())
    manifest_lanes = []
    if not args.no_manifest_lanes:
        manifest_lanes = list(manifest.get("requires_lanes") or ())
    for lane in manifest_lanes:
        if lane not in required_lanes:
            required_lanes.append(lane)
    lane_decoders = {}
    from tessera.serving.contract import lane_decoder as _lane_decoder
    for lane in required_lanes:
        lane_decoders[lane] = _lane_decoder(lane)      # raises on an unpublished lane
    if required_lanes:
        print(f"[census] required lane(s): "
              + ", ".join(f"{lane} -> decoder {lane_decoders[lane]!r}" for lane in required_lanes)
              + (f" (declared by the artifact: {manifest_lanes})" if manifest_lanes else ""),
              flush=True)

    cfg = json.loads(config_raw)
    qc = cfg.get("quantization_config", {})
    groups = qc.get("config_groups", {})
    tessera_groups = {k: g for k, g in groups.items()
                      if g.get("scheme", {}).get("family") in TESSERA_FAMILIES}
    # Which family the checkpoint declares for each module: the route the serve
    # must have taken, module by module (a mixed checkpoint has both).
    module_schemes = {t: g["scheme"] for g in tessera_groups.values() for t in g.get("targets", [])}
    declared = {t: scheme["family"] for t, scheme in module_schemes.items()}

    # THE RUNG PER MODULE, the one fact a route record does not carry and the
    # last key a cell is resolved by.  A fused module's ``q256`` is a per-role
    # LIST since contract v6; a group whose members disagree resolves to no
    # rung, so its modules land in the honest ``unattested`` bucket rather than
    # borrowing one member's cell.
    declared_rungs = {t: declared_rung(scheme) for t, scheme in module_schemes.items()}
    declared_contracts = checkpoint_operators(tessera_groups.values())
    if args.draft_routes:
        body_declared, draft_declared = partition_mtp_targets(cfg, declared)
        draft_rungs = {name: declared_rungs[name] for name in draft_declared}
        draft_structures = draft_declared_structures(module_schemes, draft_declared)
        draft_contracts = {name: declared_contracts[name] for name in draft_declared}
        declared_rungs = {name: declared_rungs[name] for name in body_declared}
        declared_contracts = {name: declared_contracts[name] for name in body_declared}
        declared = body_declared

    problems = []
    t0 = time.time()
    checkpoint_binding = _load_view_binding(load_path)
    # THE TOPOLOGY REACHES THE ENGINE UNCHANGED.  At the default single-process
    # topology these kwargs are ``tensor_parallel_size=1`` and nothing else --
    # the engine's own default -- so a command line written before the topology
    # group existed builds the same engine it always did.
    captured = None
    if args.graph_mode == "full_replay":
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise SystemExit("full_replay records captures in this process: the engine must run "
                             "in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0)")
        from vllm.v1.worker.gpu import cudagraph_utils
        captured = install_capture_census(cudagraph_utils)
    llm = LLM(model=str(load_path), enforce_eager=not args.compiled, max_model_len=args.max_model_len,
              seed=0, **memory_budget_kwargs(args), **scheduler_kwargs(args),
              **compilation_kwargs(args), **engine_backend_kwargs(args), **engine_scope_kwargs(args),
              **topology_kwargs(args),
              **({"speculative_config": args.speculative_config}
                 if args.speculative_config is not None else {}))
    _verify_loaded_engine_binding(llm, load_path, Path(args.tokenizer or load_path),
                                  args.speculative_config)

    # CHECKPOINT NAMES ARE NOT MODULE NAMES, and this join is made in module
    # space.  ``config_groups`` targets are written in the CHECKPOINT's
    # namespace; ``named_modules()`` -- where every route record above is read
    # from -- is the namespace vLLM built.  For a model class that declares an
    # ``hf_to_vllm_mapper`` the two differ, and vLLM hands the quant config the
    # mapper for exactly this reason (``TesseraConfig.apply_vllm_mapper``).
    # This tool did not: on Qwen3-0.6B, which declares no mapper, the two
    # spaces coincide and every census so far was taken there.  On
    # ``Glm5NextForConditionalGeneration`` the mapper is
    # ``{"model.language_model." -> "language_model.model.", ...}``, so without
    # this NOTHING joins and every served module is reported as one the
    # checkpoint declares no wire for -- a refusal that says the opposite of
    # what is true.  The table is the RUNTIME's (the model class's own mapper),
    # replayed here rather than restated.
    name_map = llm.collective_rpc(
        on_every_rank_model(declared_in_module_space, list(declared)))[0]
    if name_map is not None:
        dropped = sorted(t for t, m in name_map.items() if m is None)
        if dropped:
            problems.append(
                f"the model's hf_to_vllm_mapper drops {len(dropped)} declared target(s), "
                f"e.g. {dropped[:3]}; the runtime builds no module for them")
        declared = {name_map[t] or t: f for t, f in declared.items()}
        declared_rungs = {name_map[t] or t: r for t, r in declared_rungs.items()}
        module_schemes = {name_map[t] or t: s for t, s in module_schemes.items() if t in name_map}
        declared_contracts = {name_map[t] or t: c for t, c in declared_contracts.items()}
    draft_names = None
    if args.draft_routes:
        # ``apply_model`` calls WorkerBase.apply_model -> get_model(): target
        # only. The worker callable returns names/records, never an nn.Module.
        draft_start = llm.collective_rpc(
            draft_worker_inventory, args=(list(draft_declared),))
        draft_names = [row["name_mapping"] for row in draft_start]
        if any(names != draft_names[0] for names in draft_names[1:]):
            problems.append("MTP draft name mappings differ across ranks")
    tok = llm.get_tokenizer()
    text = ("The receipt names the route the serve took, for every module, "
            "in both the prefill and the decode shape. ") * 20
    ids = tok.encode(text, add_special_tokens=False)[: args.prompt_tokens]
    prompt = {"prompt_token_ids": ids}
    prefixes = tuple(f"{family}:" for family in TESSERA_FAMILIES)
    # WHICH M EACH PHASE MUST HAVE RUN.  The contract's table without a draft;
    # under the one-step MTP draft there is no one-row forward to ask for, so
    # the generation phase expects k+1 and prefill the prompt (``census_phase_plan``).
    try:
        phase_plan = census_phase_plan(args.speculative_config, prompt_tokens=len(ids))
    except ValueError as exc:
        raise SystemExit(f"census phase plan: {exc}") from exc

    # EVERY RANK, NOT THE HEAD.  ``apply_model`` returns one result per worker
    # and this tool took ``[0]``, so a census could only ever describe rank 0 --
    # and a receipt of rank 0 alone reads identically at world size 1 and at
    # world size 8.  The list is kept whole from here down; the head's element
    # is still what the single-rank receipt publishes, byte for byte.
    phases_by_rank = {}
    # A FULL replay runs no Python, so a replayed step writes no record: under full_replay the
    # generation phase is the launches the target CAPTURED at the generation step's M, recorded
    # inside the capture (install_capture_census). Its shapes are held to that M like any other.
    step_m = 1 + (args.speculative_config or {}).get("num_speculative_tokens", 0)
    captured_by_rank = ([generation_capture(captured, step_m)]
                        if captured is not None else None)
    # One forward over M = len(ids) rows, sample one token, stop.
    outs = llm.generate([prompt], SamplingParams(max_tokens=1, temperature=0.0))
    phases_by_rank[batch_phase] = llm.collective_rpc(on_every_rank_model(census))
    # The stock proposer calls its nn.Module for each draft forward. Read each
    # call at its boundary: a later M1 may overwrite a real prompt-length M>1
    # draft record before LLM.generate returns. The hooks are census-only and
    # removed even when generation fails.
    draft_observer_arms = {}
    if args.draft_routes:
        llm.collective_rpc(arm_draft_forward_observer,
                           args=(list(draft_declared), prefixes))
    try:
        outs = llm.generate([prompt], SamplingParams(max_tokens=8, temperature=0.0))
    finally:
        if args.draft_routes:
            draft_observer_arms["decode_arm"] = llm.collective_rpc(
                disarm_draft_forward_observer)
    phases_by_rank[decode_phase] = (captured_by_rank if captured_by_rank is not None
                                    else llm.collective_rpc(on_every_rank_model(census)))
    generated = outs[0].outputs[0].text
    control = None
    if args.graph_mode == "full_replay":
        # THE CONTROL FOR THE CAPTURE READ. A fresh prompt (rotated by one token, so no prefix
        # block is shared and its prefill runs in full) and a few generated tokens; afterwards
        # every record must still hold that prefill, or a generation step ran Python.
        control_ids = ids[1:] + ids[:1]
        control_out = llm.generate([{"prompt_token_ids": control_ids}],
                                   SamplingParams(max_tokens=4, temperature=0.0))
        control = {"prompt_m": len(control_ids),
                   "generated_tokens": len(control_out[0].outputs[0].token_ids),
                   "records_by_rank": llm.collective_rpc(on_every_rank_model(census))}
    if args.draft_routes and args.draft_batch_prompts:
        llm.collective_rpc(arm_draft_forward_observer,
                           args=(list(draft_declared), prefixes))
        try:
            llm.generate([prompt] * args.draft_batch_prompts,
                         SamplingParams(max_tokens=2, temperature=0.0))
        finally:
            draft_observer_arms["batch_arm"] = llm.collective_rpc(
                disarm_draft_forward_observer)
    # Load facts, so once and after the forwards: which modules' lane refused
    # to prepare, and why.  Same for every phase by construction.
    refusals_by_rank = llm.collective_rpc(on_every_rank_model(lane_refusals))
    draft_tessera = (llm.collective_rpc(draft_tessera_modules)
                     if args.speculative_config is not None and not args.draft_routes else None)
    identities = llm.collective_rpc(on_every_rank_model(rank_identity, str(load_path)))
    topo_problems = identity_topology_problems(
        identities, require_world_size=True, platform=served_platform,
        runtime_image=args.runtime_image, require_runtime_image=True)
    if topo_problems:
        raise SystemExit(topo_problems[0])
    for identity in identities:
        if (identity.get("node") != os.uname().nodename
                or identity.get("load_view_binding") != checkpoint_binding):
            raise ValueError(f"worker checkpoint attestation failed for rank {identity.get('rank')}")
    world_size = len(identities)
    requested_world = topology_kwargs(args)["tensor_parallel_size"]
    if world_size != requested_world:
        raise SystemExit(
            f"--tensor-parallel-size {requested_world} was asked for and {world_size} worker(s) "
            "answered; pipeline, data and context parallel stay 1 here, so the world this census "
            "observed must be the world it requested")
    reply_problems = reply_count_problems(world_size, phases_by_rank, refusals_by_rank)
    if reply_problems:
        raise SystemExit(reply_problems[0])
    # Ordered by rank, never by the order the executor happened to answer in.
    order = sorted(range(world_size), key=lambda i: int(identities[i]["rank"]))
    identities = [identities[i] for i in order]
    refusals_by_rank = [refusals_by_rank[i] for i in order]
    phases_by_rank = {phase: [per_rank[i] for i in order]
                      for phase, per_rank in phases_by_rank.items()}
    phases = {phase: per_rank[0] for phase, per_rank in phases_by_rank.items()}
    refusals = refusals_by_rank[0]

    mode = os.environ.get(TESSERA_MODE_ENV, "")
    checked = validate_census_observations(
        phases_by_rank=phases_by_rank, identities=identities,
        refusals_by_rank=refusals_by_rank, declared=declared, declared_rungs=declared_rungs,
        declared_contracts=declared_contracts, module_schemes=module_schemes,
        phase_plan=phase_plan, mode=mode, platform=served_platform,
        runtime_image=args.runtime_image, execution_mode=args.execution_mode,
        kernel_build=args.kernel_build,
        compiled=args.compiled, compilation_config=args.compilation_config,
        graph_mode=args.graph_mode,
        cells=load_serving_contract()["lane_eligibility"]["cells"],
        contract_for=contract_for, expected=_expected, symbol_for=symbol_for,
        symbol_base=moe_route.census_symbol_base,
        families_by_route=PAYLOAD_FAMILY_BY_ROUTE, policy_prefixes=prefixes,
        allow_fallback_decoder=args.allow_fallback_decoder,
        expect_modules=args.expect_modules, required_lanes=required_lanes,
        lane_decoders=lane_decoders, manifest_lanes=manifest_lanes,
        require_decoder=list(args.require_decoder or ()),
        draft=({"arms": draft_observer_arms, "declared": draft_declared,
                "rungs": draft_rungs, "contracts": draft_contracts, "structures": draft_structures, "source_to_module": draft_names[0],
                "speculative_config": args.speculative_config,
                "batch_prompts": args.draft_batch_prompts,
                "native_decoder": lambda family, structure, operator: draft_native_decoder(
                    family, structure, operator, platform=served_platform),
                "supported_families": {TESSERA_FP8, TESSERA_BF16, TESSERA_NVFP4}}
               if args.draft_routes else None))
    problems.extend(checked["problems"])
    if draft_tessera is not None:
        problems.extend(body_only_draft_problems([draft_tessera[i] for i in order]))
    if control is not None:
        problems.extend(replay_control_problems(
            [control["records_by_rank"][i] for i in order],
            prompt_m=control["prompt_m"], generated_tokens=control["generated_tokens"]))
    histogram, histogram_by_rank = checked["histogram"], checked["histogram_by_rank"]
    record_owner, engagement = checked["record_owner"], checked["lane_engagement"]
    decoder_coverage, agreement = checked["decoder_coverage"], checked["cell_launch_agreement"]
    draft_receipt = checked["draft"]
    receipt = {
        "schema": "tessera.serving.route_census/2",
        "checkpoint": os.path.abspath(args.model),
        "checkpoint_identity": verify_checkpoint(),
        "quant_method": qc.get("quant_method"),
        "compiled": bool(args.compiled),
        "runtime": {"image": args.runtime_image, "execution_mode": args.execution_mode},
        # The compilation config the engine was told to use (null: vLLM's
        # default), and the limit of what a non-eager observation attests. A
        # Torch trace names the routes that ran, not the regime each launch
        # served (census.py marks compiled dense records unsupported and joins
        # a compiled routed record only to a single-launch cell). A graph-only
        # observation (mode NONE) attests capture time only: replay runs no
        # Python, so its shapes state no logical rows.
        "compilation_config": args.compilation_config,
        "compiled_attestation": compiled_attestation(
            compiled=args.compiled, compilation_config=args.compilation_config,
            graph_mode=args.graph_mode),
        # WHAT THE ENGINE WAS ALLOWED TO SPEND, and whether the KV cache was
        # bounded separately from the fraction that leaves room for it.  A
        # receipt whose budget is inferred from whoever typed the command is
        # exactly the gap that OOM'd the run this flag was added for.
        "memory_budget": memory_budget_kwargs(args),
        # The other half of the engine's configured shape: a capped KV budget
        # also caps the Mamba block cache, and a concurrency limit above the
        # blocks available is a capture refusal rather than a measurement.
        "scheduler": scheduler_kwargs(args),
        # The backends the engine was told to use.  A cell earned under a named
        # attention backend or KV cache dtype serves only under it, so the
        # receipt carries them beside the budget rather than in a shell history.
        "engine_backends": engine_backend_kwargs(args),
        **({"engine_scope": engine_scope_kwargs(args)} if args.language_model_only else {}),
        # WHERE THAT SCOPE CAME FROM.  The image above is a join key of every
        # cell this receipt resolves; this says which mechanism established it
        # and carries the launcher's record verbatim, so a reader can redo the
        # join rather than trust the name.  Its ABSENCE is the discriminator
        # for a receipt written before #132, when the value was whatever the
        # operator typed.
        "runtime_image_declaration": args.runtime_image_declaration,
        "checkpoint_sidecars": sidecars,
        "tessera_config_groups": len(tessera_groups),
        "declared_names_mapped_to_module_space": name_map is not None,
        "declared_name_mapping": name_map,
        "prompt_tokens": len(ids),
        "generated_text": generated,
        "declared_families": dict(sorted(collections.Counter(declared.values()).items())),
        "env": {TESSERA_MODE_ENV: mode or None,
                "VLLM_DISABLED_KERNELS": os.environ.get("VLLM_DISABLED_KERNELS"),
                "TESSERA_RESEARCH_GLM53_NOPE": os.environ.get("TESSERA_RESEARCH_GLM53_NOPE")},
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__,
                     "tessera": getattr(tessera, "__version__", None),
                     "tessera_serving": getattr(serving, "__version__", None),
                     "tessera_commit": args.tessera_commit or _git_head(
                         os.path.dirname(os.path.dirname(os.path.dirname(
                             os.path.abspath(tessera.__file__))))),
                     "python": platform.python_version()},
        "cell_launch_agreement": agreement,
        # The token is the KEY; the capability is kept beside it as a
        # diagnostic and is no longer the key, because on HIP it is not one
        # (gfx1201 and sm_120 both answer (12, 0)).
        "device": {"name": identities[0].get("device") or torch.cuda.get_device_name(
                       torch.cuda.current_device() if torch.cuda.is_available() else 0),
                   "platform_token": served_platform,
                   "capability": list(_capability_or_none(torch))},
        "elapsed_s": round(time.time() - t0, 1),
        "histogram": histogram,
        "lane_engagement": engagement,
        # The decoder half of the same question, and the one a fallback cannot
        # pass: emitted whether or not anything was named.
        "decoder_coverage": decoder_coverage,
        "lane_refusals": refusals,
        "records": phases,
        # Which declared target each record was joined to.  For a dense
        # module that is the identity; for an expert stack it names the
        # declaration the RoutedExperts child served, so the join is a
        # value a reader can check rather than a rule they must trust.
        "record_owner": record_owner,
        "problems": problems,
        "verdict": "served" if not problems else "REFUSED",
    }
    if args.kernel_build is not None:
        receipt["runtime"]["kernel_build"] = args.kernel_build
    if args.graph_mode != "none":
        receipt["runtime"]["graph_mode"] = args.graph_mode
        receipt["phase_sources"] = {phase_plan["generation_phase"]: "graph_capture"}
        receipt["captured_descriptors"] = [list(key) for key in sorted(captured)]
        receipt["replay_control"] = {
            "prompt_m": control["prompt_m"], "generated_tokens": control["generated_tokens"],
            "shapes": sorted({str(r.get("shape")) for records in control["records_by_rank"]
                              for r in records.values()})}
    if draft_receipt is not None:
        receipt["draft"] = draft_receipt
    if args.speculative_config is not None:
        # THE SCOPE TRAVELS WITH THE RECEIPT.  Under the one-step MTP draft no
        # forward is one row, so this census attests the generation step at
        # k+1 on the batch cells and says, as a value, that it served no decode
        # regime: the one-row attestation belongs to a census without a draft.
        receipt.update({
            "decode_regime_served": phase_plan["decode_regime_served"],
            "num_speculative_tokens": phase_plan["num_speculative_tokens"],
            "generation_step_m": phase_plan["generation_step_m"],
            "phase_regimes": phase_plan["phase_regimes"],
            "phase_expected_m": phase_plan["expected_m"],
        })
    # THE WORLD, WRITTEN ONLY WHERE THERE IS ONE.  At a single rank the joined
    # record IS the receipt: a ``ranks`` list would restate it once and a
    # ``topology`` block would state the engine's own default, and both would
    # change the bytes of every single-rank receipt this tool has ever written
    # -- receipts that are quoted, diffed and re-read.  So the blocks appear
    # exactly when they carry something the joined record cannot: more than one
    # rank.  Their ABSENCE is the discriminator, and it means world size 1.
    if world_size > 1:
        topology = topology_record(args)
        topology["observed_world_size"] = world_size
        receipt["topology"] = topology
        receipt["ranks"] = [
            rank_census_record(
                rank=int(identity["rank"]), world_size=world_size,
                node=identity["node"], platform_token=identity["platform_token"],
                runtime_image=identity.get("runtime_image"), device=identity.get("device"),
                local_rank=identity.get("local_rank"),
                histogram=histogram_by_rank[index],
                lane_refusals=refusals_by_rank[index],
                records={phase: per_rank[index] for phase, per_rank in phases_by_rank.items()})
            for index, identity in enumerate(identities)]

    with open(args.out, "w") as fh:
        json.dump(receipt, fh, indent=1, sort_keys=True)
    print(json.dumps({k: receipt[k] for k in ("verdict", "histogram", "lane_engagement",
                                              "env", "device", "elapsed_s")},
                     indent=1))
    for p in problems:
        print("PROBLEM:", p)
    print(f"-> {args.out}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
