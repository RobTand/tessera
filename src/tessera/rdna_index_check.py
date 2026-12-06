"""Bound-check the RDNA fragment index planes of W4A16, W4A8 and W4A4 before a launch."""
import weakref

from .errors import GrammarError

_OWNED = {}


def _evict(ref, key):
    if _OWNED.get(key, (None,))[0] is ref:
        del _OWNED[key]


def check_rdna_indices(wire, *, tiles, projections, groups, words_per_slot_rate, own=False):
    """Refuse expert_offsets, rate_offsets and kperm values that index outside the planes.

    The kernels use these values as raw offsets, so the host reads caller planes on every call:
    a write through ``tensor.data`` leaves the version counter unchanged. A serving owner passes
    ``own=True`` for the copies it made and holds. The check reads them once and then trusts those
    tensors at this geometry, so the owner's forwards and HIP graph captures read nothing. During a
    capture, planes that no owner checked are refused by name, because the host read cannot run.
    Each index plane must share the words device, so the capture check sees every plane's device.
    """
    planes = (wire.expert_offsets, wire.rate_offsets, wire.kperm)
    for name, plane in zip(("expert_offsets", "rate_offsets", "kperm"), planes):
        if plane.device != wire.words.device:
            raise GrammarError(f"{name} must share the words device ({wire.words.device}, got {plane.device})")
    experts = planes[0].numel() - 1
    if (min(experts, groups) < 1 or planes[0].ndim != 1 or planes[1].shape != (experts, groups + 1)
            or planes[2].shape != (experts, groups)):
        raise GrammarError("index planes need expert_offsets [E+1], rate_offsets [E, groups+1] and kperm [E, groups]")
    key, state = id(planes[0]), (tiles, projections, groups, words_per_slot_rate, wire.words.numel())
    entry = _OWNED.get(key)
    if entry and entry[3] == state and all(ref() is t for ref, t in zip(entry, planes)):
        return
    if planes[0].is_cuda:
        import torch

        with torch.cuda.device(planes[0].device):  # the capture state belongs to the planes' device
            if torch.cuda.is_current_stream_capturing():
                raise GrammarError("a graph capture cannot read index planes on the host: check them with "
                                   "own=True before the capture")
    ends, prefixes, permutations = (t.tolist() for t in planes)
    if ends[0] != 0 or ends[-1] != wire.words.numel():
        raise GrammarError("expert_offsets must cover the complete words plane")
    for i, (prefix, perm) in enumerate(zip(prefixes, permutations)):
        rates = [hi - lo for lo, hi in zip(prefix, prefix[1:])]
        if prefix[0] or rates != sorted(rates) or not 1 <= rates[0] <= rates[-1] <= 8:
            raise GrammarError("rate_offsets must start at zero and contain sorted rates in 1..8")
        if ends[i + 1] - ends[i] != words_per_slot_rate * tiles * projections * prefix[-1]:
            raise GrammarError("expert_offsets and rate_offsets disagree on the number of words")
        if sorted(perm) != list(range(groups)):
            raise GrammarError("kperm must contain every original K group once")
    if own:
        _OWNED[key] = (weakref.ref(planes[0], lambda ref: _evict(ref, key)),
                       *(weakref.ref(t) for t in planes[1:]), state)
