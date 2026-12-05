"""Pull one pinned Hugging Face checkpoint revision into a local directory.

``pull`` is the transport, with no network of its own: the caller gives
``fetch(repo, sha, filename) -> cached path`` and the revision's listed file
sizes. It fetches the loader files, the tokenizer assets and the shards that
``model.safetensors.index.json`` names, checks that each fetched path is a
regular file with the listed byte size, checks that ``out`` does not hold a
different pull, and links each file into ``out`` as a symlink to the shared
blob cache.

It selects nothing. A revision is one published tier (prismaquant#5869
``native_revision``); choosing a tier for a custom budget is
``CheckpointCatalog.select`` in prismaquant, and it stays there.

A revision's ``tessera_serving_manifest.json`` declares its heads in
``optional_heads`` (``{"vision": bool, "mtp": bool}``). A requested head the
revision does not hold is refused. Any declared head that the caller did not
request is skipped shard by shard with the caller's ``head_of(tensor)`` rule:
a shard is skipped only when every tensor in it belongs to an unrequested
declared head, so requested heads and mixed shards are always kept. Skipping
requires an indexed revision and ``head_of``. The skipped revision's index and
manifest are linked unchanged, so readers take ``skipped_files`` from the
receipt.

``main`` is the CLI. Only it imports ``huggingface_hub``, and it resolves a
branch, tag or tier name to the commit SHA it records.
"""
import argparse
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path

from .checkpoint_files import AUXILIARY_SUFFIXES, _leaf, checkpoint_names, read_serving_manifest

SCHEMA = "tessera.metal-pull.v1"
CONFIG, MANIFEST = "config.json", "tessera_serving_manifest.json"
INDEX, SINGLE = "model.safetensors.index.json", "model.safetensors"
HEADS = ("vision", "mtp")


def pull(repo: str, revision: str, out: Path, *, vision: bool = False, mtp: bool = False,
         fetch: Callable[[str, str, str], Path], expected_sizes: Mapping[str, int],
         head_of: Callable[[str], str | None] | None = None,
         requested_revision: str | None = None) -> dict:
    """Link the files of ``repo`` at commit ``revision`` into ``out``; return the receipt."""
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"revision must be a lowercase 40-hex commit SHA, got {revision!r}")
    # Nested names (``manifests/index.json``, the catalog files on ``main``) are not loader files.
    leaves = {name for name in expected_sizes if "/" not in name}
    for name in (CONFIG, MANIFEST):
        if name not in leaves:
            raise ValueError(f"revision {revision} has no {name}")
    paths: dict[str, Path] = {}

    def get(name: str) -> Path:
        if name not in paths:
            paths[name] = Path(fetch(repo, revision, name)).resolve()
        return paths[name]

    manifest = read_serving_manifest(get(MANIFEST))
    if not isinstance(manifest, dict):
        raise ValueError(f"{MANIFEST} must be a JSON object")
    heads = manifest.get("optional_heads", {})
    if not (isinstance(heads, dict) and heads.keys() <= set(HEADS)
            and all(type(value) is bool for value in heads.values())):
        raise ValueError(f"invalid optional_heads in {MANIFEST}: {heads!r}")
    for head, wanted in zip(HEADS, (vision, mtp), strict=True):
        if wanted and not heads.get(head):
            raise ValueError(f"revision {revision} holds no {head} head")
    drop = {head for head, wanted in zip(HEADS, (vision, mtp), strict=True) if heads.get(head) and not wanted}
    if drop and (head_of is None or INDEX not in leaves):
        raise ValueError(
            f"revision {revision} holds unrequested head(s) {sorted(drop)}: "
            "an indexed revision and head_of are required to skip them")
    if INDEX in leaves:
        index_doc = read_serving_manifest(get(INDEX))
        if not (isinstance(index_doc, dict) and isinstance(index_doc.get("weight_map"), dict)
                and index_doc["weight_map"]):
            raise ValueError(f"{INDEX} must contain a non-empty JSON object weight_map")
        owners: dict[str, list[str]] = {}
        for tensor, shard in index_doc["weight_map"].items():
            if not isinstance(shard, str):
                raise ValueError(f"{INDEX} weight_map[{tensor!r}] must be a string shard name")
            owners.setdefault(_leaf(shard), []).append(tensor)
    elif SINGLE in leaves:
        owners = {SINGLE: []}
    else:
        raise ValueError(f"revision {revision} has neither {INDEX} nor {SINGLE}")
    missing = sorted(set(owners) - leaves)
    if missing:
        raise ValueError(f"{INDEX} names shards the revision does not hold: {missing}")
    skipped = sorted(shard for shard, tensors in owners.items()
                     if drop and tensors and all(head_of(tensor) in drop for tensor in tensors))
    wanted = sorted(({name for name in leaves if name.endswith(AUXILIARY_SUFFIXES)} | set(owners)) - set(skipped))
    files: dict[str, int] = {}
    for name in wanted:
        expected = expected_sizes.get(name)
        if type(expected) is not int or expected < 0:
            raise ValueError(f"{name} has invalid listed size {expected!r}")
        path = get(name)
        if not path.is_file():
            raise ValueError(f"{name} fetched path {path} is not a regular file")
        size = path.stat().st_size
        if size != expected:
            raise ValueError(f"{name} is {size} bytes, the revision lists {expected}")
        files[name] = size
    if out.exists() or out.is_symlink():
        if not out.is_dir() or out.is_symlink():
            raise ValueError(f"{out} already exists and is not a directory")
        existing = set(checkpoint_names(out))
        if existing and (
            existing != set(wanted)
            or any(not (out / name).is_symlink() or (out / name).resolve() != paths[name] for name in wanted)
        ):
            extra = sorted(existing - set(wanted))
            detail = f" (unexpected entries: {extra})" if extra else ""
            raise ValueError(f"{out} holds a different pull{detail}")
    else:
        out.mkdir(parents=True)
    for name in wanted:
        link = out / name
        if not link.is_symlink():
            link.symlink_to(paths[name])
    return dict(schema=SCHEMA, repo=repo, revision=revision,
                requested_revision=revision if requested_revision is None else requested_revision,
                vision=vision, mtp=mtp, files=files, skipped_files=skipped, total_bytes=sum(files.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tessera.metal_pull", description=__doc__.split("\n")[0])
    parser.add_argument("repo")
    parser.add_argument("--revision", required=True, help="branch, tag, tier name or 40-hex commit SHA")
    parser.add_argument("--vision", action="store_true",
                        help="include declared vision head (omitting a declared head requires library head_of)")
    parser.add_argument("--mtp", action="store_true",
                        help="include declared MTP head (omitting a declared head requires library head_of)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--json", action="store_true", help="print the receipt as JSON")
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().repo_info(args.repo, revision=args.revision, files_metadata=True)
    if not isinstance(getattr(info, "sha", None), str):
        raise ValueError(f"{args.repo}@{args.revision} returned no commit SHA")
    siblings = getattr(info, "siblings", None)
    if not siblings:
        raise ValueError(f"{args.repo}@{args.revision} returned no file listing")
    receipt = pull(args.repo, info.sha, args.out, vision=args.vision, mtp=args.mtp,
                   fetch=lambda repo, sha, name: Path(hf_hub_download(repo, name, revision=sha)),
                   expected_sizes={sibling.rfilename: sibling.size for sibling in siblings},
                   requested_revision=args.revision)
    print(json.dumps(receipt, sort_keys=True) if args.json else
          f"{args.repo}@{info.sha}: {len(receipt['files'])} files, {receipt['total_bytes']} bytes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
