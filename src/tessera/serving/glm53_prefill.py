"""GLM-5.3 (Glm5Next) prefill overrides for the KDA convolution and mHC.

``TesseraConfig.get_quant_method`` installs these overrides during model construction.
:func:`.glm53_graphs.pin_eager_operators` sets the default ``custom_ops`` for Tessera Glm5Next graph serves.

**The KDA prefill conv, per q/k/v slice.**  The pinned KDA layer runs one
short causal conv over the merged q|k|v channels and splits its token-major
output, so q, k and v reach FlashKDA as row-strided views, and FlashKDA's
dense-stride contract makes ``_flashkda_prefill`` copy all three
(``.contiguous()``, 3 x [T, 4096] bf16 per KDA layer).  The conv is
independent per channel, so running it once per slice is the same arithmetic
(vLLM's own comment says so of the merge), and each call's ``empty_like``
output on a channel-last slice is dense token-major, so FlashKDA's copies
become no-ops.  :func:`install_kda_conv_split` rebinds
``Glm5NextLinearAttention._forward`` to the stock method compiled from its own
source with that one block replaced (:data:`KDA_STOCK_CONV_BLOCK`), only when
both touched files are byte-identical to an inspected interface and the block
occurs exactly once; the stock decorator is applied to the result.  A conv
bias (stock passes ``q_conv1d.bias`` with the merged 3P-channel weight, so it
is ``None`` on every inspected serve) keeps the stock merged call.

Environment:

- ``TESSERA_GLM53_KDA_CONV_SPLIT``: ``on`` or ``off`` (default ``off`` until a
  served A/B lands).
- ``TESSERA_GLM53_MHC_FUSED``: ``1`` installs :mod:`tessera.serving.mhc_fusion`
  (one fused kernel per split-k mHC site, bitwise to stock at the stock split,
  #783); unset or ``0`` (the default) keeps the stock mHC kernels.

Decline (stock behaviour, one warning): the model is not Glm5Next, or a touched
module's sha256 is not an inspected interface's.
"""
from __future__ import annotations

# vLLM is optional and absent from the device-less development interpreter.
# pyright: reportMissingImports=false

import logging
from pathlib import Path
import threading
from typing import Any, Callable

from .glm53_interface import cached_install, is_glm5next
from .stock_interface import InspectedInterface as _Interface
from .stock_interface import import_modules, match_modules


_log = logging.getLogger(__name__)

_INSTALL_LOCK = threading.Lock()
_INSTALLED: dict[tuple[str, int], Any] = {}


# ------------------------------------------------------------- KDA conv per slice

#: The modules the KDA conv-split rebind reads or depends on, in digest order: the layer whose
#: ``_forward`` is recompiled, and the conv whose wrapper and kernel must honour slice strides.
KDA_MODULES = (
    "vllm.models.glm5next.common.kda",
    "vllm.model_executor.layers.mamba.ops.causal_conv1d",
)

#: sha256 of each module in KDA_MODULES order, read inside the image named at ``mhc_fusion._INTERFACES``.
_KDA_INTERFACES = (
    _Interface("nightly-20260929", (
        "efd6fdca3110176e7e4aa8b5a7543b6840690b3d4c01dee48d45d246611b4eea",
        "cb16cc9250c4195c09d6d83b43bba607c2d749b621d8d135a920443d1577265f",
    )),
)

KDA_CLASS, KDA_METHOD, KDA_DECORATOR = "Glm5NextLinearAttention", "_forward", "eager_break_during_capture"

#: The stock prefill conv block of ``Glm5NextLinearAttention._forward``, verbatim with its
#: indentation; it must occur exactly once in the method's source.
KDA_STOCK_CONV_BLOCK = """\
            qkv_ns = causal_conv1d_fn(
                qkv_ns.transpose(0, 1),
                conv_weights,
                conv_bias,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata_narrowed,
            ).transpose(0, 1)
            q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)
"""

KDA_SPLIT_CONV_BLOCK = """\
            q_ns, k_ns, v_ns = _tessera_glm53_conv_split(
                causal_conv1d_fn,
                qkv_ns,
                conv_weights,
                conv_bias,
                conv_state,
                has_initial_state,
                non_spec_state_indices_tensor,
                non_spec_query_start_loc,
                attn_metadata_narrowed,
                self.local_projection_size,
            )
"""


def kda_conv_split_mode() -> str:
    from .flags import latched_mode
    return latched_mode("TESSERA_GLM53_KDA_CONV_SPLIT", modes=("on", "off"),
                        meaning="split KDA convolution", unset_help="", default="off")


def conv_split(conv_fn: Callable, qkv: Any, weight: Any, bias: Any, conv_state: Any,
               has_initial_state: Any, cache_indices: Any, query_start_loc: Any, metadata: Any,
               p: int) -> tuple[Any, Any, Any]:
    """The KDA prefill conv once per q/k/v slice: three dense token-major [T, p] outputs.

    ``qkv`` is the merged [T, 3p] projection.  Each call sees a channel-last (p, T) slice of
    it, the matching rows of the merged weight and the matching channels of ``conv_state``
    (which it updates in place, as the merged call does), and allocates its own output with
    ``empty_like``, which on that slice is dense token-major.  With a conv bias, or a shape
    that is not 3p channels, this is the stock merged call and split.
    """
    x = qkv.transpose(0, 1)
    if bias is not None or x.shape[0] != 3 * p or weight.shape[0] != 3 * p or conv_state.shape[1] != 3 * p:
        out = conv_fn(x, weight, bias, activation="silu", conv_states=conv_state,
                      has_initial_state=has_initial_state, cache_indices=cache_indices,
                      query_start_loc=query_start_loc, metadata=metadata).transpose(0, 1)
        return out.split(p, dim=-1)
    outs = []
    for i in range(3):
        sl = slice(i * p, (i + 1) * p)
        outs.append(conv_fn(x[sl], weight[sl], None, activation="silu", conv_states=conv_state[:, sl],
                            has_initial_state=has_initial_state, cache_indices=cache_indices,
                            query_start_loc=query_start_loc, metadata=metadata).transpose(0, 1))
    return outs[0], outs[1], outs[2]


def recompile_kda_forward(module: Any) -> tuple[Callable | None, str]:
    """``KDA_CLASS.KDA_METHOD`` compiled from ``module``'s source with the conv block replaced.

    Returns ``(function, "")`` with the stock decorator applied, or ``(None, why)``.  Reads the
    file the digest check covered; the function's globals are a copy of the module's plus the
    helper, so nothing is added to vLLM's namespace.  :func:`.method_rebuild.rebuild_method`
    compiles it (see that module for why the read and the compile live apart).
    """
    from .method_rebuild import rebuild_method

    path = getattr(module, "__file__", None)
    try:
        src = Path(path).read_text() if path else None
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    if src is None:
        return None, "module has no source file"
    ns = dict(vars(module))
    ns["_tessera_glm53_conv_split"] = conv_split
    method, why = rebuild_method(src, ns, KDA_CLASS, KDA_METHOD, KDA_DECORATOR, KDA_STOCK_CONV_BLOCK,
                                 KDA_SPLIT_CONV_BLOCK,
                                 f"<tessera glm53_prefill: {KDA_CLASS}.{KDA_METHOD} conv split>",
                                 block_name="the stock conv block")
    if method is None:
        return None, why
    decorator = getattr(module, KDA_DECORATOR, None)
    if decorator is None:
        return None, f"{KDA_DECORATOR} not in {module.__name__}"
    new = decorator(method)
    new._tessera_kda_conv_split = True  # type: ignore[attr-defined]
    return new, ""


def install_kda_conv_split(config: Any) -> bool:
    """Rebind ``Glm5NextLinearAttention._forward`` when this serve is the inspected one."""
    if kda_conv_split_mode() == "off":
        return False
    return cached_install(_INSTALLED, ("kda", id(config)), config, _install_kda_conv_split)


def _install_kda_conv_split(config: Any) -> bool:
    reasons = [] if config is not None and is_glm5next(config) else ["not a Glm5Next model"]
    modules = None
    if not reasons:
        modules, why = import_modules(KDA_MODULES)
        if modules is None:
            reasons = [why]
        else:
            interface, why = match_modules(modules, KDA_MODULES, _KDA_INTERFACES)
            if interface is None:
                reasons = [why]
    if not reasons:
        cls = getattr(modules[0], KDA_CLASS, None)
        if cls is None:
            reasons = [f"{KDA_CLASS} not in {KDA_MODULES[0]}"]
        elif getattr(getattr(cls, KDA_METHOD, None), "_tessera_kda_conv_split", False):
            return True
        else:
            new, why = recompile_kda_forward(modules[0])
            if new is None:
                reasons = [why]
    if reasons:
        _log.warning("tessera.glm53_prefill: KDA conv split declined, stock %s.%s: %s",
                      KDA_CLASS, KDA_METHOD, "; ".join(reasons))
        return False
    setattr(cls, KDA_METHOD, new)
    _log.warning("tessera.glm53_prefill: KDA conv split installed (interface %s): the prefill conv "
                 "runs per q/k/v slice, so FlashKDA's q/k/v copies are no-ops", interface.name)
    return True


def install_for_current_config() -> None:
    """Called from ``TesseraConfig.get_quant_method`` during model construction."""
    try:
        from vllm import config as vllm_config
    except Exception:  # noqa: BLE001 - no vLLM, nothing to install
        return
    getter = getattr(vllm_config, "get_current_vllm_config_or_none", None)
    current = getter() if getter is not None else None
    if current is None:
        return
    from .mhc_fusion import install_mhc_fusion

    with _INSTALL_LOCK:
        install_kda_conv_split(current)
        install_mhc_fusion(current)
