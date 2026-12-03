"""Fill the output of the inspected IMG-N ShortConv custom op during profiling."""
from functools import wraps
import hashlib
import inspect
import logging
from pathlib import Path
import sys

from .ext import STOCK_NVFP4_T2

_MODULE = "vllm.model_executor.layers.mamba.short_conv"
_DIGEST = STOCK_NVFP4_T2["qualified_runtime"]["source_digests"][_MODULE]


def _profile_output(original):
    # During profiling, IMG-N ShortConv returns finite states without filling output.
    # The custom op consumes output. Copy the states so active rows reach the finiteness check.
    @wraps(original)
    def forward(hidden_states, output):
        result = original(hidden_states=hidden_states, output=output)
        if result is not None:
            output.copy_(result)
        return result
    return forward


def install_short_conv_profile_output(context=None):
    module = sys.modules.get(_MODULE)
    cls = getattr(module, "ShortConv", None)
    if cls is None:
        return
    if context is None:
        try:
            from vllm.config import get_current_vllm_config_or_none
        except ImportError:
            return
        compilation = getattr(get_current_vllm_config_or_none(), "compilation_config", None)
        context = getattr(compilation, "static_forward_context", None)
    pending = {id(conv): conv for conv in (context or {}).values()
               if type(conv) is cls and "forward_cuda" not in vars(conv)}
    if not pending:
        return
    try:
        digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        params = tuple(inspect.signature(cls.forward_cuda).parameters)
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        logging.getLogger(__name__).info("ShortConv profile output declined: %s", exc)
        return
    if digest != _DIGEST or params != ("self", "hidden_states", "output"):
        logging.getLogger(__name__).info("ShortConv profile output declined: source or forward_cuda signature differs from IMG-N")
        return
    for conv in pending.values():
        conv.forward_cuda = _profile_output(conv.forward_cuda)
