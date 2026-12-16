"""Rank-local row gathers of an input vocabulary: the token-id check and the MCW1 shard.

``MCW1EmbeddingShard`` holds one vLLM vocabulary rank of an MCW1 unit as the
rank's own ``O(1)`` row slice and gathers it with ``mcw1_gather`` (CUDA, HIP
or CPU). ``tessera.serving.embedding`` builds it for an ``embedding_gather``
scheme with body MCW1. It is the module ``runtime_contract.json`` names as the
loader of the ``tessera_mcw1_gather_`` extension.
"""
from __future__ import annotations

import torch

from ..fused_frame import parse_fused
from ..mcw1_wire import parse_mcw1_header, slice_mcw1_rows


def require_token_ids(ids, rows):
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"embedding token IDs require int32 or int64, got {ids.dtype}")
    torch._assert_async(((ids >= 0) & (ids < rows)).all(), "embedding token ID outside vocabulary")


class MCW1EmbeddingShard(torch.nn.Module):
    """Rows ``[start, stop)`` of one MCW1 unit, held as their own ``O(1)`` slice.

    The resident buffers are the slice's planes and nothing else: FP16
    scales, the guarded labels and, for kind 1, the tile headers and the
    guarded carry blob. An empty rank holds none. The bands are the slice's
    own, so a rank wholly on one side of ``split_row`` is a uniform unit.
    """

    def __init__(self, unit, start, stop, device, dtype):
        super().__init__()
        from ..mcw1_gather import mcw1_gather_decoder_name

        if dtype != torch.bfloat16:
            raise ValueError(f"MCW1 decodes to bfloat16 rows (WIRE.md A4); params_dtype is {dtype}")
        device = torch.device(device)
        self.rows, self.columns = stop - start, parse_mcw1_header(unit).D
        self.decoder = mcw1_gather_decoder_name(device)
        if not self.rows:
            return
        from ..mcw1 import mcw1_to_tensors
        from ..mcw1_gather import mcw1_gather_extension, mcw1_gather_supported, validate_mcw1_planes

        planes = mcw1_to_tensors(slice_mcw1_rows(unit, start, stop), device="cpu", validate_carries=True)
        header = planes.header
        self.kind, self.k_hot, self.k_cold, self.split_row = header.kind, header.k_hot, header.k_cold, header.split_row
        validate_mcw1_planes(planes.scales, planes.labels, cols=self.columns, k=self.k_hot, kind=self.kind,
                             hdr=planes.hdr, blob=planes.blob, split_row=self.split_row,
                             k_cold=self.k_cold if self.split_row else None)
        if device.type == "cuda":
            supported, reason = mcw1_gather_supported(device)
            if not supported:
                raise ValueError(f"MCW1 gather cannot serve on {device}: {reason}")
            mcw1_gather_extension(device)
        for name in ("scales", "labels", "hdr", "blob"):  # kind 0 has no hdr or blob: a None buffer holds 0 B
            tensor = getattr(planes, name)
            self.register_buffer(name, None if tensor is None else tensor.to(device), persistent=False)

    def forward(self, ids):
        if not self.rows:
            return ids.new_zeros((*ids.shape, self.columns), dtype=torch.bfloat16)
        from ..mcw1_gather import mcw1_gather

        require_token_ids(ids, self.rows)
        return mcw1_gather(ids, self.scales, self.labels, cols=self.columns, k=self.k_hot, kind=self.kind,
                           hdr=self.hdr, blob=self.blob, split_row=self.split_row,
                           k_cold=self.k_cold if self.split_row else None)


def prepare_mcw1_embedding(blob, scheme, target, start, stop, device, dtype):
    """The rank's MCW1 shard of a fused ``embed_tokens`` member whose header is the declared unit."""
    members = parse_fused(blob)
    if [(member.name, member.rows) for member in members] != [("embed_tokens", scheme["rows"])]:
        raise ValueError(f"{target}: an MCW1 wire holds one embed_tokens member of {scheme['rows']} rows")
    header = parse_mcw1_header(members[0].blob)
    fields = ("kind", "k_hot", "k_cold", "split_row")
    if ((header.N, header.D, *(getattr(header, f) for f in fields))
            != (scheme["rows"], scheme["columns"], *(scheme[f] for f in fields))):
        raise ValueError(f"{target}: the MCW1 header ({header.N}x{header.D}, "
                         f"{[getattr(header, f) for f in fields]}) differs from the declared scheme")
    return MCW1EmbeddingShard(members[0].blob, start, stop, device, dtype)
