"""Bound-check the RDNA fragment index planes of W4A16, W4A8 and W4A4 before a launch."""
import weakref

from .errors import GrammarError

_CHECKED = {}


def _evict(ref, key):
    if _CHECKED.get(key, (None,))[0] is ref:
        del _CHECKED[key]


def check_rdna_indices(wire, *, experts, tiles, projections, groups, words_per_slot_rate):
    """Refuse expert_offsets, rate_offsets, kperm and table_index values that index outside the planes.

    The kernels use these values as raw offsets. The host reads them once for each tensor identity
    and version, so a wire rebuilt on the same tensors, a repeated forward or a graph capture reads
    nothing. An inference tensor has no version counter, so the host reads it on every call.
    """
    if min(experts, tiles, projections, groups) < 1:
        raise GrammarError(f"RDNA index geometry needs positive experts, tiles, projections and groups, got "
                           f"{(experts, tiles, projections, groups)}")
    planes = (wire.expert_offsets, wire.rate_offsets, wire.kperm)
    if planes[0].shape != (experts + 1,) or planes[1].shape != (experts, groups + 1) or planes[2].shape != (experts, groups):
        raise GrammarError("index planes need expert_offsets [E+1], rate_offsets [E, groups+1] and kperm [E, groups]")
    index = getattr(wire, "table_index", None)
    bank = None
    if index is not None:
        bank = wire.tables.size(0)
        planes += (index,)
    key = id(planes[0])
    tracked = not any(t.is_inference() for t in planes)
    if tracked:
        state = (experts, tiles, projections, groups, words_per_slot_rate, wire.words.numel(), bank, *(t._version for t in planes))
        entry = _CHECKED.get(key)
        if entry and entry[-1] == state and all(ref() is t for ref, t in zip(entry, planes)):
            return
    if index is not None and any(not 0 <= slot < bank for slot in index.tolist()):
        raise GrammarError(f"table_index must select a bank row in 0..{bank - 1}")
    ends, prefixes, permutations = (t.tolist() for t in planes[:3])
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
    if tracked:
        _CHECKED[key] = (weakref.ref(planes[0], lambda ref: _evict(ref, key)),
                         *(weakref.ref(t) for t in planes[1:]), state)
