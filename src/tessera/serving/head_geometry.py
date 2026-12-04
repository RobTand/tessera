"""Shared LM-head geometry and family gate for producer and serving route."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Mapping

from .dispatch_spec import e2m1_shape_reason, mainloop_column_reason
from .scheme import STRUCTURE_DENSE, TESSERA_BF16, TESSERA_FP8, TESSERA_NVFP4

#: The families whose dense method has been served through a head-shaped
#: layer by a test.  A family is added here WITH that test.
HEAD_FAMILIES = (TESSERA_FP8, TESSERA_BF16, TESSERA_NVFP4)


def require_head_geometry(scheme: Mapping, prefix: str, layer, *, families=HEAD_FAMILIES) -> None:
    """Refuse a head this route cannot serve."""
    family = scheme.get("family")
    if family not in families:
        raise ValueError(
            f"tessera target {prefix!r} is the LM head ({type(layer).__name__}) at family "
            f"{family!r}. This operation supports head families {list(families)}.")
    structure = scheme.get("structure", STRUCTURE_DENSE)
    if structure != STRUCTURE_DENSE:
        raise ValueError(
            f"tessera target {prefix!r} is the LM head, and its scheme declares structure "
            f"{structure!r}; a head is one dense module.")
    try:
        org = int(layer.org_vocab_size)
        padded = int(layer.num_embeddings_padded)
        total = int(layer.num_embeddings)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"tessera target {prefix!r}: the LM head layer {type(layer).__name__} carries no "
            "vocabulary geometry (org_vocab_size, num_embeddings_padded, num_embeddings) "
            "before its quant method is chosen, so its padding cannot be checked.") from exc
    rows = int(scheme.get("rows", -1))
    if total != org or padded != org or rows != org:
        raise ValueError(
            f"tessera target {prefix!r}: the checkpoint declares a {rows}-row head, and vLLM "
            f"builds it with org_vocab_size={org}, num_embeddings={total} and "
            f"num_embeddings_padded={padded}. A Tessera head is served only unpadded and "
            "without added vocabulary: the padded rows would have to be on the wire, and "
            "nothing writes them.")


def require_export_head_geometry(family: str, prefix: str, rows: int, columns: int,
                                 local_rows: int, tp_size: int) -> None:
    """Check one rank of the uniform vocabulary split before encoding."""
    padded = local_rows * tp_size
    require_head_geometry(
        {"family": family, "rows": rows}, prefix,
        SimpleNamespace(org_vocab_size=rows, num_embeddings=rows, num_embeddings_padded=padded),
    )
    reason = (e2m1_shape_reason(local_rows, columns) if family == TESSERA_NVFP4
              else mainloop_column_reason(family, columns))
    if reason is not None:
        raise ValueError(f"{prefix}: {reason}")
