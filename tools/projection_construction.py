"""Runtime construction helpers for the projection smoke test and census."""


def _free_port() -> int:
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _set_default_torch_dtype():
    """vLLM moved this helper between 0.28 point builds; find it, do not pin it."""
    try:
        from vllm.utils.torch_utils import set_default_torch_dtype
    except ImportError:
        from vllm.model_executor.model_loader.weight_utils import (  # type: ignore
            set_default_torch_dtype)
    return set_default_torch_dtype


def _checkpoint_name(prefix, mapper):
    wire_name = prefix + ".weight"
    candidates = [old + wire_name[len(new):] for old, new in mapper.orig_to_new_prefix.items()
                  if wire_name.startswith(new)]
    if len(candidates) != 1 or mapper.apply_list(candidates) != [wire_name]:
        raise ValueError(f"{prefix}: the runtime mapper has no unique checkpoint name")
    return candidates[0][:-len(".weight")]
