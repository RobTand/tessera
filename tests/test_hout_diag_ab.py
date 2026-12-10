"""The tessera#2909 A/B driver's pairing: what a paired result certifies.

``experiments/hout_diag_ab.py`` pairs a ``none`` arm with a ``hout`` arm.
These tests drive its pure pairing logic with hand-built report entries; the
encodes and the KL themselves need a model and are not run here.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "hout_diag_ab", Path(__file__).resolve().parents[1] / "experiments" / "hout_diag_ab.py")
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)

SETUP = {"model_sha256": "m" * 64, "calibration_sha256": "c" * 64,
         "encoder_source_sha256": "e" * 64, "rung": "E2M1x2:448"}


def _digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _arm(kl, *, plane=(10, 10), blob=(20, 20), setup=None, population="p" * 64):
    return {"setup": dict(SETUP, **(setup or {})), "population": population,
            "kl_per_seq": kl, "kl_mean": sum(kl) / len(kl), "blobs_sha256": _digest(kl),
            "unit_plane_bytes_sha256": _digest(plane), "unit_blob_bytes_sha256": _digest(blob)}


def test_matched_bytes_needs_equal_blob_lengths_too():
    """Equal plane bytes are not equal artifacts: a CHANNEL global's ratio
    can take another varint length.  Pre-fix (58f6a3713) ``matched_bytes``
    read ``exact_bytes`` alone, and the driver had no ``paired``:
    ``AttributeError: module 'hout_diag_ab' has no attribute 'paired'``."""
    none = _arm([1.0, 2.0, 3.0])
    same = ab.paired(none, _arm([0.5, 1.5, 2.0]))
    assert same["matched_plane_bytes"] and same["matched_blob_bytes"] and same["matched_bytes"]
    assert same["hout_better_seqs"] == 3 and same["seqs"] == 3
    longer = ab.paired(none, _arm([0.5, 1.5, 2.0], blob=(20, 21)))
    assert longer["matched_plane_bytes"] and not longer["matched_blob_bytes"]
    assert not longer["matched_bytes"]


def test_a_stale_arm_from_another_setup_or_population_is_refused():
    """A resumed run must not pair a ``none`` arm from one experiment with a
    ``hout`` arm from another.  Pre-fix (58f6a3713) the driver paired any two
    report entries under one rung: ``Failed: DID NOT RAISE <class
    'ValueError'>``."""
    none = _arm([1.0, 2.0, 3.0])
    hout = [0.5, 1.5, 2.0]
    with pytest.raises(ValueError, match="'population'"):
        ab.paired(none, _arm(hout, population="q" * 64))
    for field in ("model_sha256", "calibration_sha256", "encoder_source_sha256", "rung"):
        with pytest.raises(ValueError, match=repr(field)):
            ab.paired(none, _arm(hout, setup={field: "x"}))
    with pytest.raises(ValueError, match="'calibration_sha256'"):
        ab.agree([SETUP, dict(SETUP, calibration_sha256="d" * 64)], "resumed encode tasks")
    assert ab.agree([SETUP, dict(SETUP)], "resumed encode tasks") == SETUP


def test_split_reuse_population_shape_and_unequal_kl_counts_refuse(tmp_path):
    """Pre-fix (dfdd0f4c9): replacing calibration.pt reused stale cal/*.pt files,
    3x4 vs 4x3 token layouts shared one population hash, and unequal kl_per_seq
    lengths (3 vs 4) silently zipped to 3 pairs."""
    import torch

    cal = {"H": {"u": torch.eye(4)}, "hout": {"u": torch.ones(4)}, "provenance": {"n": 1}}
    torch.save(cal, tmp_path / "calibration.pt")
    sha1 = ab.prepare_calibration_split(tmp_path)
    assert ab.prepare_calibration_split(tmp_path) == sha1
    # tessera#2937: mutating a split shard or provenance.json while calibration.pt stays intact refuses.
    shard_path = tmp_path / "cal" / "u.pt"
    orig_shard = shard_path.read_bytes()
    torch.save({"H": torch.eye(4), "hout": torch.ones(4) * 9.0}, shard_path)
    with pytest.raises(ValueError, match="u"):
        ab.prepare_calibration_split(tmp_path)
    with pytest.raises(ValueError, match="u"):
        ab.verify_calibration_shard(tmp_path / "cal", "u")
    shard_path.write_bytes(orig_shard)
    assert ab.prepare_calibration_split(tmp_path) == sha1
    prov_path = tmp_path / "cal" / "provenance.json"
    orig_prov = prov_path.read_bytes()
    prov_path.write_text(json.dumps({"n": 999}))
    with pytest.raises(ValueError, match="provenance"):
        ab.prepare_calibration_split(tmp_path)
    prov_path.write_bytes(orig_prov)
    assert ab.prepare_calibration_split(tmp_path) == sha1
    cal2 = {"H": {"u": torch.eye(4) * 2.0}, "hout": {"u": torch.ones(4)}, "provenance": {"n": 2}}
    torch.save(cal2, tmp_path / "calibration.pt")
    with pytest.raises(ValueError, match="calibration_sha256"):
        ab.prepare_calibration_split(tmp_path)

    tokens = torch.arange(12, dtype=torch.int64)
    p34 = ab.population_digest("m" * 64, "t" * 64, tokens.reshape(3, 4))
    p43 = ab.population_digest("m" * 64, "t" * 64, tokens.reshape(4, 3))
    assert p34 != p43

    with pytest.raises(ValueError, match="kl_per_seq"):
        ab.paired(_arm([1.0, 2.0, 3.0]), _arm([0.5, 1.5, 2.0, 2.5]))
