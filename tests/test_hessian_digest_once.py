"""A Hessian the checked owner already digested is not digested again.

``ReferenceHessians.__getitem__`` digests the H it hands out against its
commitment; ``ActivationSource._require_sealed_unit`` then digested the same
bytes a second time on a memo miss.  The second digest now comes from the first
only for the very tensor the owner served, unwritten since, whose bytes still
fingerprint the same.  Anything else is digested inline, as before.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tessera import tensor_digest
from tessera.errors import GrammarError
from tessera.export import ActivationSource
from reuse_authority_fixture import CANONICAL_CAPTURE
from hessian_reference_support import reference  # noqa: F401  (pytest fixture)


class _Digests:
    """Counts ``tensor_identity`` calls over a tensor of the unit's size."""

    def __init__(self, monkeypatch, numel):
        self.calls = 0
        original = tensor_digest.tensor_identity

        def counted(tensor):
            if tensor.numel() == numel:
                self.calls += 1
            return original(tensor)

        monkeypatch.setattr(tensor_digest, 'tensor_identity', counted)


def _source(handoff):
    source = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    return source, source._seal()


def test_a_served_unit_is_digested_once(reference, monkeypatch):
    handoff, _, H, _, _ = reference
    source, seal = _source(handoff)
    digests = _Digests(monkeypatch, H['a'].numel())
    served = source.hessians['a']
    source._require_sealed_unit(seal, 'a', served)
    assert digests.calls == 1
    source.hessians.close()


def test_a_unit_edited_after_it_was_served_is_refused(reference):
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    served = source.hessians['a']
    served[0, 0] += 1
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', served)
    source.hessians.close()


def test_a_copy_of_the_served_unit_is_digested_again(reference, monkeypatch):
    handoff, _, H, _, _ = reference
    source, seal = _source(handoff)
    served = source.hessians['a']
    digests = _Digests(monkeypatch, H['a'].numel())
    source._require_sealed_unit(seal, 'a', served.clone())
    assert digests.calls == 1
    tampered = served.clone()
    tampered[1, 1] += 1
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', tampered)
    source.hessians.close()


def test_one_units_digest_does_not_vouch_for_another(reference):
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    a = source.hessians['a']
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'b', a)
    source.hessians.close()
