"""The loader of the MCW1 row-gather extension behind an input ``embedding_gather``.

``runtime_contract.json`` names this module as the loader of ``tessera_mcw1_gather_``.
The contract reader takes each ``loaded_by`` module as an import edge of
``serving.contract``, so this loader imports nothing: ``serving.embedding``'s
shard hands it the gather's platform check and builder from ``mcw1_gather``.
"""
from __future__ import annotations


def load_mcw1_gather(device, supported, build) -> None:
    """Refuse a GPU that ``supported`` refuses, by name, then build or load its extension with ``build``.

    A CPU shard runs the exact integer reference and loads nothing.
    """
    if device.type == "cuda":
        ok, reason = supported(device)
        if not ok:
            raise ValueError(f"MCW1 gather cannot serve on {device}: {reason}")
        build(device)
