"""End-to-end cross-tier generation binding for TP rank span assembly (tessera#2933)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tessera.alphabet import E4M3_GRID  # noqa: E402
from tessera.container import parse_head  # noqa: E402
from tessera.decode import reconstruct_unit  # noqa: E402
from tessera.export import encode_linear  # noqa: E402
from tessera.manifest import ScalePlaneKind  # noqa: E402
from tessera.serving.tier_store import (  # noqa: E402
    LoopbackRdmaTransport, RdmaRemoteRamdiskTier, TierStore)
from tessera.slicing import slice_unit  # noqa: E402
from tessera.tp_assemble import assemble_rank_unit_from_spans  # noqa: E402
from tessera.tp_byte_slices import (  # noqa: E402
    plan_tp_byte_slices, rank_window, verified_generations, verified_unit_generation)
from tessera.unit_codec import parse_unit_artifact  # noqa: E402


def _encode_pair():
    blobs = []
    for seed in (101, 202):
        torch.manual_seed(seed)
        res = encode_linear(
            torch.randn(32, 64), grid=E4M3_GRID, q256=784, scale_refit=0,
            scale_plane=ScalePlaneKind.CHANNEL, trellis_weighting="scale")
        blobs.append(res.blob)
    return blobs[0], blobs[1]


def test_cross_tier_stale_generation_rank_assembly_is_refused_and_matching_generation_passes():
    """Audit #2 P0-2 reproducer: a fast tier with a fresh header prefix and a slow
    tier with a stale blob of the same unit_id must never assemble under the fresh
    parent digest; matching verified generations assemble bit-for-bit."""
    fresh, stale = _encode_pair()
    fresh_head, stale_head = parse_head(fresh), parse_head(stale)
    uid = fresh_head.manifest.branch.unit_id
    assert len(fresh) == len(stale) and stale_head.manifest.branch.unit_id == uid
    fresh_gen = verified_unit_generation(fresh)
    stale_gen = verified_unit_generation(stale)
    assert fresh_gen != stale_gen

    spans = plan_tp_byte_slices(fresh_head, axis="column", tp_rank=0, tp_size=2)
    assert spans and all(span.generation == fresh_gen for span in spans)

    # Positive control: fresh header prefix (Tier 1) + fresh full blob (Tier 2) assemble bit-exact.
    prefix_tier = RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({uid: fresh[:fresh_head.region_offset]}, generations={uid: fresh_gen}),
        memoryview(bytearray(len(fresh))), bandwidth_bytes_per_s=2.0, name="fresh_prefix")
    fresh_full_tier = RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({uid: fresh}, generations=verified_generations({uid: fresh})),
        memoryview(bytearray(len(fresh))), bandwidth_bytes_per_s=1.0, name="fresh_full")
    ok_store = TierStore([prefix_tier, fresh_full_tier])
    fetched, sources = {}, set()
    for span in spans:
        buf = torch.empty(span.length_bytes, dtype=torch.uint8)
        sources.add(ok_store.read_into(span, buf))
        fetched[span] = buf.numpy().tobytes()
    assert sources == {"fresh_prefix", "fresh_full"}
    got = assemble_rank_unit_from_spans(fresh_head, fetched, axis="column", tp_rank=0, tp_size=2)
    want = slice_unit(parse_unit_artifact(fresh), cols=rank_window(fresh_head.manifest.geometry.columns, 0, 2))
    assert torch.equal(reconstruct_unit(got.unit, got.forests, got.code),
                       reconstruct_unit(want, got.forests, got.code))
    assert got.unit.parent_digest == fresh_gen

    # Negative control 1: fresh header prefix (Tier 1) + stale full blob (Tier 2).
    stale_full_tier = RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({uid: stale}, generations=verified_generations({uid: stale})),
        memoryview(bytearray(len(stale))), bandwidth_bytes_per_s=1.0, name="stale_full")
    mixed_store = TierStore([prefix_tier, stale_full_tier])
    for span in spans:
        buf = torch.empty(span.length_bytes, dtype=torch.uint8)
        if span.plane == "header":
            assert mixed_store.read_into(span, buf) == "fresh_prefix"
        else:
            with pytest.raises(KeyError, match=f"for generation {fresh_gen.hex()[:16]}"):
                mixed_store.read_into(span, buf)

    # Negative control 2: unattested Tier 2 holding stale blob is also refused.
    unattested_tier = RdmaRemoteRamdiskTier(
        LoopbackRdmaTransport({uid: stale}), memoryview(bytearray(len(stale))),
        bandwidth_bytes_per_s=1.0, name="unattested")
    payload_span = next(span for span in spans if span.plane != "header")
    with pytest.raises(KeyError, match="for generation"):
        TierStore([prefix_tier, unattested_tier]).read_into(
            payload_span, torch.empty(payload_span.length_bytes, dtype=torch.uint8))


def test_mid_fetch_transport_refresh_cannot_mix_generations():
    """R1 P0 reproducer (Flux f7bF6iPRbYs): publishing a second verified blob
    mid-fetch between generation check and transport read must fail closed."""
    fresh, stale = _encode_pair()
    fresh_head = parse_head(fresh)
    uid = fresh_head.manifest.branch.unit_id
    fresh_gen = verified_unit_generation(fresh)
    stale_gen = verified_unit_generation(stale)
    spans = plan_tp_byte_slices(fresh_head, axis="column", tp_rank=0, tp_size=2)
    assert len(spans) >= 2

    class _MidFetchRefreshTransport(LoopbackRdmaTransport):
        def __init__(self):
            super().__init__({uid: fresh}, generations={uid: fresh_gen})
            self.reads = 0
            self.checks_on_final = 0

        def unit_generation(self, unit_id):
            got = super().unit_generation(unit_id)
            if self.reads == len(spans) - 1:
                self.checks_on_final += 1
                if self.checks_on_final == 2:
                    self._entries[uid] = (memoryview(stale), stale_gen)
            return got

        def read_generation(self, unit_id, generation, offset, into):
            done = super().read_generation(unit_id, generation, offset, into)
            self.reads += 1
            return done

    transport = _MidFetchRefreshTransport()
    store = TierStore([RdmaRemoteRamdiskTier(
        transport, memoryview(bytearray(len(fresh))),
        bandwidth_bytes_per_s=1.0, name="refreshing")])
    for i, span in enumerate(spans):
        buf = torch.empty(span.length_bytes, dtype=torch.uint8)
        if i < len(spans) - 1:
            assert store.read_into(span, buf) == "refreshing"
        else:
            with pytest.raises(ValueError, match=f"generation is {stale_gen.hex()[:16]}; requested {fresh_gen.hex()[:16]}"):
                store.read_into(span, buf)
    assert transport.reads == len(spans) - 1 and transport.checks_on_final == 2
