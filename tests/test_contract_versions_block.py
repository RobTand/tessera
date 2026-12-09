"""``versions`` says one thing per field, and every field is validated (#131).

Until lane-eligibility schema v6 ``versions.attested_on`` did double duty: it
was read as "the toolchain this contract was written against" AND as "the
runtime the cells were measured on", and it was factually wrong for the two
``routed_moe`` cells, which were measured on a different image and a
different vLLM build than the block named.  The block was required by the
validator and nothing inside it was checked.

v6 separates the two meanings.  The toolchain a cell was measured on lives on
the CELL (``runtime.vllm``, ``runtime.torch``, beside the image and modes it
already scoped -- ``tests/test_serving_runtime_scope.py``), read from each
cell's own receipt.  ``versions`` keeps only what is about the package:
``tessera`` (the distribution version), ``plugin_entry_point`` (the entry
point the wheel declares) and ``default_serve_image`` -- the ONE serve-image
pin every harness reads (``runtime_image.PIN_CONTRACT_FIELD``), which must be
an image some cell attests, because a default nobody measured is not a pin.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

import pytest

from tessera.serving.contract import (
    PLUGIN_ENTRY_POINT,
    VERSIONS_KEYS,
    contract_path,
    load_serving_contract,
    require_runtime_image,
    validate_serving_contract,
)
from tessera.serving.runtime_image import PIN_CONTRACT_FIELD


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def _with_versions(contract, versions):
    doc = copy.deepcopy(contract)
    doc["versions"] = versions
    return doc


def test_versions_is_closed_and_says_nothing_about_a_measured_runtime(contract):
    assert VERSIONS_KEYS == frozenset({"tessera", "plugin_entry_point", "default_serve_image"})
    assert set(contract["versions"]) == VERSIONS_KEYS
    assert "attested_on" not in contract["versions"]


def test_the_pin_is_the_default_serve_image_and_is_an_attested_cell_image(contract):
    assert PIN_CONTRACT_FIELD == ("versions", "default_serve_image")
    pin = contract["versions"]["default_serve_image"]
    assert require_runtime_image(pin) == pin
    attested = {cell["runtime"]["image"] for cell in contract["lane_eligibility"]["cells"]}
    assert pin in attested


def test_the_default_serve_image_is_the_dense_cells_image(contract):
    """Check the default image against the dense and routed scopes on each platform."""
    block = contract["lane_eligibility"]
    pin = contract["versions"]["default_serve_image"]
    by_platform = {}
    for cell in block["cells"]:
        by_platform.setdefault(cell["platform"], {}).setdefault(
            cell["structure"], set()).add(cell["runtime"]["image"])
    assert by_platform, "no platform has cells; the premise moved"
    for platform, by_structure in by_platform.items():
        serve_image = block["platforms"][platform]["serve_image"]
        # Since contract v38 (tessera#604) sm_121 publishes dense cells on a
        # second image too -- the GLM serving image, resident-only -- so the
        # claim is that the serve image is one of the dense images, not the
        # only one.  The pin's own dense cells did not move.
        assert serve_image in by_structure["dense"], platform
        routed_images = by_structure.get("routed_moe", set())
        if platform == "gfx1201":
            assert by_structure["dense"] == routed_images == {serve_image}
        else:
            assert serve_image not in routed_images, platform
    assert pin in {block["platforms"][p]["serve_image"] for p in by_platform}
    for platform, entry in block["platforms"].items():
        if platform not in by_platform:
            assert entry["serve_image"] is None, (
                f"{platform} names a serve image with no cell to have measured it")


def test_the_entry_point_is_the_one_the_package_registers(contract):
    assert PLUGIN_ENTRY_POINT == "tessera = tessera.serving:register"
    assert contract["versions"]["plugin_entry_point"] == PLUGIN_ENTRY_POINT


def test_attested_on_is_refused_not_ignored(contract):
    """A reader that still wrote the old block must learn, at load, that it
    no longer means anything."""
    versions = {**contract["versions"],
                "attested_on": {"vllm": "0.28.0", "torch": "2.13.0", "image": "x", "device": "y"}}
    with pytest.raises(ValueError, match=r"versions carries unknown field\(s\) \['attested_on'\]"):
        validate_serving_contract(_with_versions(contract, versions))


@pytest.mark.parametrize("missing", sorted(VERSIONS_KEYS))
def test_every_versions_field_is_required(contract, missing):
    versions = {k: v for k, v in contract["versions"].items() if k != missing}
    with pytest.raises(ValueError, match=rf"versions is missing \['{missing}'\]"):
        validate_serving_contract(_with_versions(contract, versions))


def test_a_default_image_no_cell_attests_is_refused(contract):
    unattested = "example/runtime@sha256:" + "c" * 64
    versions = {**contract["versions"], "default_serve_image": unattested}
    with pytest.raises(ValueError, match="no lane_eligibility cell attests"):
        validate_serving_contract(_with_versions(contract, versions))


def test_a_floating_tag_is_refused_as_the_default_image(contract):
    versions = {**contract["versions"], "default_serve_image": "vllm/vllm-openai:latest"}
    with pytest.raises(ValueError, match="digest reference"):
        validate_serving_contract(_with_versions(contract, versions))


def test_a_wrong_entry_point_or_empty_version_is_refused(contract):
    versions = {**contract["versions"], "plugin_entry_point": "tessera = tessera:register"}
    with pytest.raises(ValueError, match="plugin_entry_point"):
        validate_serving_contract(_with_versions(contract, versions))
    versions = {**contract["versions"], "tessera": ""}
    with pytest.raises(ValueError, match="versions.tessera must be a non-empty string"):
        validate_serving_contract(_with_versions(contract, versions))


# --- the packaged contract may not name a path only this fleet can open (#181) ---
# ``runtime_contract.json`` ships inside the wheel.  Its changelog prose carried
# three paths to one person's boxes -- ``/mnt/shared/tessera-runs/...``,
# ``/home/rob/tessera-runs/...`` -- which is a pointer no reader who installed
# the distribution can follow, and which goes public with the tag.
#
# THE RULE IS DERIVED, NOT A ROSTER of the three strings that were removed.  A
# distribution does not know its own install prefix at authoring time: a wheel
# unpacks under whatever ``site-packages`` the environment has, an editable
# install under the checkout, a container under neither.  So an absolute
# filesystem path written into a distributed data file *cannot* name anything
# inside the distribution -- it always names the author's box.  The evidence
# grammar already reached the same conclusion for the field a gate reads
# (``evidence.kl[].receipt`` must be a repository path under
# ``docs/measurements/``, ``test_cell_evidence.py``); this file holds the prose
# to it, because a changelog entry is what a person reads when a gate has
# nothing to say.
#
# Two claims, because "no absolute path" alone is satisfiable by deleting the
# evidence pointer, which would be worse than an unfollowable one:
#
# * nothing in the packaged document is an absolute path;
# * every repository path it does name resolves in this checkout.
#
# A URL is not refused: ``https://host/path`` is exactly what a reader outside
# these boxes *can* open, and the lookbehind lets it through on purpose.

ROOT = Path(__file__).resolve().parents[1]

#: A POSIX absolute path: a ``/`` that opens a token rather than separating
#: one.  The lookbehind is what keeps a URL (``https://host/x`` -- the ``/``s
#: follow ``:`` and ``/``) and a bare separator (``gate/up``, ``112/112``)
#: out of the match, so the rule refuses locations and not punctuation.
_ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9_.:/+~-])/[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]*)+")

#: The top-level directories of the repository, read from the tree rather than
#: listed here: a roster would go stale the day one is added or renamed.
_REPO_DIRS = sorted(p.name for p in ROOT.iterdir()
                    if p.is_dir() and not p.name.startswith("."))
_REPO_PATH = re.compile(
    r"(?<![A-Za-z0-9_.:/+~-])(?:%s)/[A-Za-z0-9_./+-]+" % "|".join(_REPO_DIRS))


def _strings(value, where="runtime_contract"):
    """Every string in the document, with the field that carries it."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{where}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _strings(item, f"{where}[{i}]")
    elif isinstance(value, str):
        yield where, value


def _hits(document, pattern):
    return [(where, match.group(0))
            for where, text in _strings(document)
            for match in pattern.finditer(text)]


def test_the_packaged_contract_names_no_absolute_path(contract):
    """No field, prose included, may point at a filesystem outside the wheel."""
    found = _hits(contract, _ABSOLUTE_PATH)
    assert found == [], (
        "the packaged contract names absolute path(s) no installed reader can open; "
        "point at a tracked receipt, the experiment that produced it, or say in words "
        f"that the artifact is a build-box run log: {found}")


def test_the_rule_catches_a_path_a_reader_cannot_open():
    """The green test above is not vacuous: it detects what it forbids.

    On a synthetic document, not the real one, so the control says what the
    rule does rather than what today's contract happens to contain.  One
    planted path per shape that was actually removed -- a shared mount, a home
    directory -- in prose rather than in a receipt field, because prose is
    where the validator does not look.  The mount and the user are invented:
    ``test_box_artifacts.py`` forbids a test file from naming a real box
    address space, and that rule and this one are the same rule read at two
    altitudes.
    """
    for planted in ("/example-mount/tessera-runs/some-checkpoint",
                    "/home/someone/tessera-runs/census.json"):
        doctored = {"changelog": [{"change": f"measured on {planted}, streamed, eager"}]}
        assert _hits(doctored, _ABSOLUTE_PATH) == [
            ("runtime_contract.changelog[0].change", planted)]


def test_a_url_and_a_separator_are_not_absolute_paths():
    """The rule refuses locations, not every ``/`` in the document."""
    doctored = {"changelog": [{"change": (
        "see https://github.com/RobTand/tessera/issues/181; gate/up; 112/112; "
        "docs/measurements/tessera-gemv-lane-reachable-2026-09-03.md")}]}
    assert _hits(doctored, _ABSOLUTE_PATH) == []


def test_every_repository_path_the_contract_names_resolves(contract):
    """A relative pointer is only better than an absolute one if it exists."""
    missing = [(where, token) for where, token in _hits(contract, _REPO_PATH)
               if not (ROOT / token.split("::")[0].rstrip(".,;)")).exists()]
    assert missing == [], f"the contract names repository path(s) that are not here: {missing}"


def test_the_raw_file_carries_nothing_the_parsed_document_hides():
    """The same rule over the bytes that ship, so a key or a comment-shaped
    string cannot smuggle a host path past the walker."""
    raw = contract_path().read_text(encoding="utf-8")
    # ``json.loads`` then re-dump would normalise escapes; scan the text the
    # wheel actually carries, minus the JSON structure the walker covers.
    found = sorted({m.group(0) for m in _ABSOLUTE_PATH.finditer(raw)})
    assert found == [], f"the shipped bytes name absolute path(s): {found}"


def test_the_document_is_still_the_json_it_claims_to_be():
    """Guard for the edit that removes a path: prose is inside a JSON string."""
    raw = contract_path().read_text(encoding="utf-8")
    assert json.loads(raw)["schema"] == "tessera.runtime-contract.v1"
