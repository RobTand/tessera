#!/usr/bin/env python
"""Emit the producer's explicit expert projection without encoding or serving.

Public entry point: ``python -m tessera.producer_plan``. Consumers call it as a
subprocess, keeping serving imports in the producer process and source grammar
in the exporter. The installed-package output is ``tessera.expert_projection.v1``.
The source seal binds the checkpoint; the geometry reads its headers.
Optional stat-bound caching reuses fenced shard hashes and records their receipt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tessera.export_serving import project_expert_plan, quantizable
from tessera.cached_unit import read_manifest
from tessera.checkpoint_identity import source_identity
from tessera.source_digest_cache import SourceDigestCache


def producer_projection(src: Path, stack_plan: Path, *, digest_cache=None, target_platform: str | None = None) -> dict:
    """Assemble the producer-owned geometry and whole-source seal."""
    _shards, dense, packed, routed = quantizable(src)
    projected = project_expert_plan({**dense, **packed, **routed},
                                    json.loads((src / "config.json").read_text()),
                                    read_manifest(stack_plan), target_platform=target_platform)
    projected["source"] = source_identity(src, digest_cache=digest_cache)
    return projected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--stack-plan", type=Path, required=True)
    parser.add_argument("--target-platform", help="price routed lookup tables for this platform (for example, sm_86)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-digest-cache", type=Path,
                        help="existing trusted shard-digest directory; record reuse in output")
    args = parser.parse_args(argv)
    cache = (SourceDigestCache(args.source_digest_cache, source=args.src)
             if args.source_digest_cache is not None else None)
    projected = producer_projection(args.src, args.stack_plan, digest_cache=cache, target_platform=args.target_platform)
    if cache is not None:
        projected["source_digest_cache"] = cache.receipt()
    args.out.write_text(json.dumps(projected, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
