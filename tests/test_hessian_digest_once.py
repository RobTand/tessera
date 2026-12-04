"""A disk-backed reference Hessian consumed through ``for_unit`` is digested once.

``ReferenceHessians._read_and_verify`` authenticates the file and digests the
fresh private clone it hands straight to ``ActivationSource.for_unit``, so the
tensor never reaches external code before the seal check.  Any exposed tensor
handed to ``_require_sealed_unit`` -- including one read inside
``torch.inference_mode()`` or edited via a NumPy alias with a sum-preserving
swap -- is always digested inline against the seal.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tessera import tensor_digest
from tessera.errors import GrammarError
from tessera.export import ActivationSource, _SEAL_PREFETCH_ENV
from tessera.manifest import ScalePlaneKind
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
    source = ActivationSource.from_capture(
        handoff, canonical_capture=CANONICAL_CAPTURE, ldlq_sigma=None,
    )
    return source, source._seal()


def _word_sum_preserving_edit(tensor):
    """Mutate two 32-bit words by +1 and -1 in place: changes the bytes while
    preserving ``host_fingerprint``'s raw int32 word sum on any >=2-word tensor."""
    raw = tensor.view(torch.int32).reshape(-1)
    assert raw.numel() >= 2
    raw[0] = raw[0] + 1
    raw[1] = raw[1] - 1


def test_for_unit_digests_a_reference_hessian_once(reference, monkeypatch):
    handoff, _, H, _, _ = reference
    source, _ = _source(handoff)
    digests = _Digests(monkeypatch, H['a'].numel())
    kwargs = source.for_unit(
        'a.weight', H['a'].shape[0], 'cpu', scale_plane=ScalePlaneKind.CHANNEL,
    )
    assert digests.calls == 1
    assert torch.equal(kwargs['refit_metric'], H['a'].float())
    source.hessians.close()


def test_prefetch_off_keeps_the_inline_digest(reference, monkeypatch):
    monkeypatch.setenv(_SEAL_PREFETCH_ENV, '0')
    handoff, _, H, _, _ = reference
    source, _ = _source(handoff)
    digests = _Digests(monkeypatch, H['a'].numel())
    source.for_unit(
        'a.weight', H['a'].shape[0], 'cpu', scale_plane=ScalePlaneKind.CHANNEL,
    )
    assert digests.calls == 2
    source.hessians.close()


def test_inference_mode_sum_preserving_edit_is_refused(reference):
    """An inference tensor has no ``_version``; a +1/-1 raw-word edit preserves
    ``host_fingerprint`` too and must still be refused by SHA-256."""
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    with torch.inference_mode():
        served = source.hessians['a']
        before_fp = tensor_digest.host_fingerprint(served)
        _word_sum_preserving_edit(served)
        assert tensor_digest.host_fingerprint(served) == before_fp
    with pytest.raises(RuntimeError):
        _ = served._version
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', served)
    source.hessians.close()


def test_numpy_alias_sum_preserving_edit_is_refused(reference):
    """Editing through a NumPy view preserves ``_version`` and a +1/-1 raw-word
    edit preserves ``host_fingerprint``; exposed tensors must still fail closed."""
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    served = source.hessians['a']
    before_version = served._version
    before_fp = tensor_digest.host_fingerprint(served)
    raw = served.view(torch.int32).numpy().reshape(-1)
    raw[0] += 1
    raw[1] -= 1
    assert served._version == before_version
    assert tensor_digest.host_fingerprint(served) == before_fp
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', served)
    source.hessians.close()


def test_one_units_digest_does_not_vouch_for_another(reference):
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    a = source.hessians['a']
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'b', a)
    source.hessians.close()
