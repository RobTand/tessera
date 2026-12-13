"""Which token counts a CUDA-graph serve replays in a larger graph, and which ops it switches.

Two backends ask the same questions of a vLLM configuration: the research GLM53
NoPE backend (``glm53_nope``, tessera#508) and the serving path on the vLLM
nightly stack, which runs the image's own GLM5-next attention (tessera#702).
Both answer whether a graph serve runs eager's arithmetic, and the answer has
the same two halves on both:

- the OP IMPLEMENTATIONS a compilation mode selects.  GLM5-next is not
  torch-compiled by vLLM ("does not support torch.compile"), yet any
  compilation mode other than NONE resolves ``custom_ops`` to ``["none"]`` and
  the two RMS-norm IR ops to ``native`` rather than eager's ``["all"]`` and
  ``["vllm_c", "native"]`` (``config/vllm.py``; ``platforms/cuda.py``,
  ``get_default_ir_op_priority``), so the graph serve computes other
  arithmetic than the eager one it is compared with;
- the PADDED REPLAY.  vLLM's V2 runner (``CudaGraphManager``) runs a batch of n
  tokens in the smallest captured graph of its family that holds it, and some
  kernels pick their reduction by token count, so a batch replayed in a larger
  graph is another computation;
- the FROZEN HOST BRANCH.  A FULL capture builds its attention metadata at
  ``max_seq_len = max_model_len`` "so the graph is valid at any replay", and a
  replay re-runs no Python, so a host-side branch on ``max_seq_len`` is frozen
  at its long-context side.  GLM5-next's indexer takes such a branch at its
  ``index_topk`` (tessera#702 cause 2).  :func:`branch_capture_bounds` names
  one capture per side of every such threshold, and :func:`branch_bound` the
  one a step replays (``glm53_graphs`` installs them).

Pure: no vLLM import at module level.  Enum members are compared by NAME and a
resolved mode is constructed from the input's own enum class, so the CPU tests
drive these with doubles and the answers are vLLM's own members at serve time.
"""
from __future__ import annotations

import bisect
from typing import Any

__all__ = ["EAGER_IR_OPS", "branch_bound", "branch_capture_bounds", "graph_mode",
           "graph_options", "num_draft_tokens", "op_implementation_gap", "padded_families",
           "padded_token_counts"]

#: The op implementations compilation mode NONE resolves, which the eager
#: reference runs: vLLM appends custom op ``"all"`` unless inductor compiles
#: (``config/vllm.py``), and CUDA orders both IR ops ``vllm_c`` before
#: ``native`` without codegen (``platforms/cuda.py``,
#: ``get_default_ir_op_priority``). Every other compilation mode defaults to
#: ``"none"`` and ``native``.
EAGER_IR_OPS = ("rms_norm", "fused_add_rms_norm")


def _name(member: Any) -> str | None:
    return getattr(member, "name", None)


def graph_options(compilation: Any) -> dict[str, Any]:
    """Live compilation inputs to graph selection, operator choice and replay.

    Keep resolved defaults, including False and empty lists. Only unset options
    can be absent from the launch that a receipt describes.
    """
    fields = ("mode", "cudagraph_mode", "splitting_ops", "use_breakable_cudagraph",
              "custom_ops", "pass_config", "cudagraph_capture_sizes", "max_cudagraph_capture_size",
              "decode_cudagraph_capture_request_sizes", "max_decode_cudagraph_capture_requests",
              "max_decode_cudagraph_capture_tokens")
    return {name: value for name in fields if (value := getattr(compilation, name, None)) is not None}


def graph_mode(compilation: Any) -> Any:
    """The CUDA-graph mode vLLM will run for the FlashInfer sparse MLA backends.

    ``resolve_cudagraph_mode_and_sizes`` settles the mode after the backend is
    chosen, from the least capable metadata builder. The sparse MLA builder
    (``FlashInferMLASparseMetadataBuilder``) supports ``UNIFORM_BATCH``, never
    ``ALWAYS``, so a ``FULL`` request loses its mixed-batch half there: to
    ``FULL_AND_PIECEWISE`` when attention is a splitting op, and to
    ``FULL_DECODE_ONLY`` otherwise. The verdict judges the mode that will run.
    Returns ``None`` for an unset mode (vLLM's NONE).
    """
    mode = compilation.cudagraph_mode
    if mode is None:
        return None
    if _name(mode) == "FULL":
        return (type(mode).FULL_AND_PIECEWISE
                if compilation.splitting_ops_contain_attention()
                else type(mode).FULL_DECODE_ONLY)
    return mode


def num_draft_tokens(config: Any) -> int:
    spec = config.speculative_config
    return int(spec.num_speculative_tokens or 0) if spec is not None else 0


def padded_families(config: Any, graph: Any) -> list[tuple[str, list[int]]]:
    """Each graph family's token counts that replay a larger captured graph than their own.

    vLLM's V2 runner (``CudaGraphManager._init_candidates``) runs a batch of n
    tokens in the smallest captured graph of its family that holds it; a
    FULL candidate comes before a piecewise one, and a batch larger than
    every graph of its family runs eager, unpadded. With k draft tokens a
    decode request carries q = 1 + k query tokens, and the families are:

    - the FULL graphs for uniform decode batches (``FULL_DECODE_ONLY``, and
      ``FULL_AND_PIECEWISE``'s FULL half): each capture size rounded up to
      whole requests of q tokens, kept up to ``max_num_seqs`` requests and
      the largest capture size. Without a drafter this is the decode batch
      of n requests; with one, the target's verification of n requests, and
      the drafter's first step, which dispatches on the target's padded
      count (``AutoRegressiveSpeculator.propose``) and so pads with it;
    - the drafter's later steps, k >= 2 (``init_cudagraph_manager``): FULL
      graphs of one token per request, at the capture sizes up to
      ``max_num_seqs``, in any mode with FULL decode graphs; eager otherwise;
    - mixed batches (``PIECEWISE``, and ``FULL_AND_PIECEWISE``'s piecewise
      half): every capture size. Under ``PIECEWISE`` uniform batches take
      these graphs too.

    These are the families of the autoregressive speculator, which vLLM runs
    for method ``mtp``.  Where vLLM resolved ``decode_cudagraph_capture_request_sizes``
    (``dae9b505a``), the decode family is that request grid.
    """
    options = graph_options(config.compilation_config)
    sizes = sorted(set(options.get("cudagraph_capture_sizes", ())))
    name = _name(graph)
    if not sizes or name in (None, "NONE"):
        return []
    max_num_seqs = config.scheduler_config.max_num_seqs
    draft = num_draft_tokens(config)
    query = 1 + draft
    families = []
    full = name in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
    requests = options.get("decode_cudagraph_capture_request_sizes")
    if full and requests is not None:
        # vLLM dae9b505a keys decode graphs by the resolved request grid; the token list
        # also holds prefill sizes, which no decode batch replays.
        captured = _captured_decode_requests(options, requests, max_num_seqs, query)
        if captured:
            families.append(("target verification and draft prefill" if draft else "decode",
                             [n * query for n in range(1, captured[-1]) if n not in captured]))
    elif full:
        ceiling = min(max_num_seqs * query, sizes[-1])
        uniform = {-(-n // query) * query for n in sizes}
        uniform = sorted(n for n in uniform if n <= ceiling)
        if uniform:
            families.append(("target verification and draft prefill" if draft else "decode",
                             [n * query for n in range(1, max_num_seqs + 1)
                              if n * query < uniform[-1] and n * query not in uniform]))
    if full and draft >= 2:
        steps = [n for n in sizes if n <= max_num_seqs]
        if steps:
            families.append(("draft decode",
                             [n for n in range(1, steps[-1]) if n not in steps]))
    if name in ("PIECEWISE", "FULL_AND_PIECEWISE"):
        families.append(("mixed", [n for n in range(1, sizes[-1]) if n not in sizes]))
    return [(family, counts) for family, counts in families if counts]


def _captured_decode_requests(options: dict, requests: Any, max_num_seqs: int,
                              query: int) -> list[int]:
    """The request counts vLLM dae9b505a captures decode graphs at, for one query length.

    ``compilation.decode_cudagraph_capture_shapes``: the token cap
    (``decode_cudagraph_capture_max_tokens``, unbounded while unresolved)
    limits the requests a graph holds; the first size above the limit is
    captured at it, and larger ones are unreachable, so their batches run
    eager, unpadded.
    """
    cap = options.get("max_cudagraph_capture_size") or max_num_seqs * query
    cap = min(cap, options.get("max_decode_cudagraph_capture_tokens") or cap)
    limit = min(max_num_seqs, cap // query)
    sizes = sorted(set(requests))
    reachable = sizes[: bisect.bisect_left(sizes, limit) + 1]
    return sorted({min(n, limit) for n in reachable}) if limit >= 1 else []


def padded_token_counts(config: Any, graph: Any) -> list[int]:
    """Token counts that replay a larger captured graph than their own, in any family."""
    return sorted({n for _, counts in padded_families(config, graph) for n in counts})


def op_implementation_gap(config: Any) -> str | None:
    """How this configuration's op implementations differ from eager's, or None."""
    custom = list(graph_options(config.compilation_config).get("custom_ops", ()))
    gaps = []
    if "all" not in custom or any(str(op).startswith("-") for op in custom):
        gaps.append(f"custom_ops resolves to {custom}, not ['all']")
    priority = config.kernel_config.ir_op_priority
    for op in EAGER_IR_OPS:
        order = list(getattr(priority, op, None) or ())
        if order[:1] != ["vllm_c"]:
            gaps.append(f"IR op {op} resolves to {order}, not ['vllm_c', 'native']")
    return "; ".join(gaps) or None



def branch_capture_bounds(thresholds: Any, max_model_len: int) -> tuple[int, ...]:
    """The ``max_seq_len`` each class of FULL graphs is captured at, ascending.

    A host branch of the form ``max_seq_len <= t`` splits the steps a serve can
    run at ``t``: every step at or below it takes one side, every step above it
    the other. One class per side of every threshold below ``max_model_len``,
    each captured at its own upper end, which is vLLM's own worst-case capture
    argument applied inside the class rather than across the whole range: a
    class's steps all take the branch its capture took. The last bound is
    ``max_model_len`` itself, the bound vLLM captures at. A threshold at or
    above ``max_model_len`` splits nothing a serve can run.
    """
    if max_model_len < 1:
        raise ValueError(f"max_model_len must be positive; got {max_model_len}")
    below = sorted({int(t) for t in thresholds if 0 < int(t) < max_model_len})
    return (*below, int(max_model_len))


def branch_bound(bounds: tuple[int, ...], max_seq_len: int) -> int:
    """The class a step with this ``max_seq_len`` replays: the smallest bound that holds it."""
    for bound in bounds:
        if max_seq_len <= bound:
            return bound
    raise ValueError(f"max_seq_len {max_seq_len} exceeds every captured bound {list(bounds)}")
