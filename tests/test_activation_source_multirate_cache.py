"""Check metric validation and reuse of verified Hessians across scale planes."""
import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tessera import activation_source, compensate
from tessera.activation_source import DEFAULT_LDLQ_SIGMA, ActivationSource, column_importance_tensor
from tessera.errors import GrammarError
from tessera.export import HESSIAN_IDENTITY
from tessera.hessian_capture import COLLECTION_SCHEMA, ReferenceHessians
from tessera.manifest import RotationState, ScalePlaneKind
from reuse_authority_fixture import CANONICAL_CAPTURE
from hessian_reference_support import PROVENANCE, build_reference, flip_stored, write_json

PLANES = (ScalePlaneKind.LUT, ScalePlaneKind.CHANNEL, ScalePlaneKind.S6B)


def _spd(seed):
    """A dense SPD 4x4: its LDL factor is not the identity at any block."""
    A = torch.randn(4, 4, generator=torch.Generator().manual_seed(seed))
    return A @ A.T + torch.eye(4)


@pytest.fixture
def dense(tmp_path, monkeypatch):
    monkeypatch.delenv("TESSERA_SEAL_PREFETCH", raising=False)
    handoff, payload, H, canonical, _ = build_reference(
        tmp_path, H={"a": _spd(1), "b": _spd(2)})
    return handoff, payload["provenance"], H, canonical.parent / "inputs"


def _source(handoff, **settings):
    settings.setdefault("ldlq_block", 2)
    return ActivationSource.from_capture(
        handoff, canonical_capture=CANONICAL_CAPTURE, **settings)


@pytest.mark.parametrize("alpha", ["nan", "inf", "-inf"])
def test_nonfinite_diagonal_power_is_invalid(alpha):
    with pytest.raises(GrammarError, match="finite"):
        ActivationSource({}, PROVENANCE, refit_objective=f"h^{alpha}")


@pytest.mark.parametrize("sigma", [None, 1., .25])
def test_rank_one_refits_share_damping_across_planes_and_cache_hits(tmp_path, sigma):
    x = torch.tensor([0., 1., 2., 3.])
    H = torch.outer(x, x)
    expected = compensate.regularize_hessian(H, sigma_reg=sigma or DEFAULT_LDLQ_SIGMA)
    h = expected.diagonal() / expected.diagonal().mean()
    settings = dict(ldlq_sigma=sigma, ldlq_block=2,
                    refit_objective={"lut16": "hessian", "channel": "hessian"},
                    refit_objective_trailing={"lut16": "h^1.0", "channel": "h^-1"})
    disk = _source(build_reference(tmp_path, H={"a": H})[0], **settings)
    with disk.hessians:
        for source in (ActivationSource({"a": H}, PROVENANCE, **settings), disk):
            for plane in (ScalePlaneKind.CHANNEL, ScalePlaneKind.LUT):
                kw = source.for_unit("a", 4, scale_plane=plane)
                assert torch.equal(kw["refit_metric"], expected)
                assert torch.equal(kw["refit_metric_trailing"], h if plane is ScalePlaneKind.LUT else h.pow(-1))
                if sigma is not None:
                    assert torch.equal(kw["hessian_diag"], H.diagonal())
                kw["refit_metric"].zero_()


@pytest.mark.parametrize("field", ["Hessian", "refit_metric"])
@pytest.mark.parametrize("value, reason", [(1., "symmetric"), (float("nan"), "finite"), (1e100, "finite")])
def test_invalid_off_diagonal_cannot_reach_ldl_or_refit(field, value, reason):
    H = torch.eye(2, dtype=torch.float64)
    H[0, 1] = value
    with pytest.raises(GrammarError, match=f"{field}.*{reason}"):
        if field == "Hessian":
            source = ActivationSource({"a": H}, PROVENANCE, ldlq_block=1)
            source.for_unit("a", 2, scale_plane=ScalePlaneKind.CHANNEL)
        else:
            column_importance_tensor(torch.ones(1, 2), ldl=torch.eye(2), ldl_block=1, refit_metric=H)


@pytest.mark.parametrize("ridge", [0, 1e-2])
def test_rotation_removes_capture_skew_before_channels_cancel(ridge):
    v = torch.tensor([1.5] * 4 + [-1.5] * 4)
    H = torch.outer(v, v) + ridge * torch.eye(8)
    H[0, 4] += 5e-6
    H[4, 0] -= 5e-6
    source = ActivationSource({"a": H}, PROVENANCE, ldlq_block=2, refit_objective="hessian")
    expected = (H[0, 0] - 2.25) * torch.eye(8)
    expected[4, 4] += 18  # v is the fourth non-constant Hadamard column.
    expected = compensate.regularize_hessian(expected, sigma_reg=1.)
    assert torch.equal(source.for_unit("a", 8, rotation=RotationState.R_IN_ONLY)["refit_metric"], expected)
    assert H[0, 4] != H[4, 0]


@pytest.mark.parametrize("ridge, with_diagonals", [(0, False), (1, False), (0, True)])
def test_rotation_allows_cancellation_on_quiet_channels(ridge, with_diagonals):
    v = torch.tensor([[2.0**45, 0, 0, 0, -2.0**45, 0, 0, 0],
                      [2.0**35, 0, 0, 0, 0, -2.0**35, 1, -1]])
    H = v.T @ v + ridge * torch.eye(8)
    source = ActivationSource({"a": H}, PROVENANCE, ldlq_block=2, refit_objective="hessian")
    # Inverse Hadamard of [4096, 1, ..., 1] amplifies the cancelled channel.
    weight = torch.tensor([[4103.] + [4095.] * 7]) / 8**0.5
    kw = source.for_unit("a", 8, rotation=RotationState.R_IN_ONLY,
                         with_diagonals=with_diagonals, weight=weight)
    metric = kw["refit_metric"]
    if with_diagonals:
        assert metric[0, 5] == metric[5, 0]
    else:
        assert metric[4, 4] >= 2.0**89
    _, diag = column_importance_tensor(
        torch.ones(1, 8), ldl=kw["ldl"], ldl_block=2, refit_metric=metric)
    assert torch.equal(diag, metric.diagonal().double())


def test_capture_roundoff_does_not_hide_asymmetry_between_quiet_channels():
    H = torch.eye(4)
    H[0, 0] = 2.0**90
    H[1, 2] = 1e-5
    source = ActivationSource({"a": H}, PROVENANCE, ldlq_sigma=None, refit_objective="hessian")
    assert torch.equal(source.for_unit("a", 4)["refit_metric"],
                       compensate.regularize_hessian(H, sigma_reg=DEFAULT_LDLQ_SIGMA))
    H[1, 2] = 1e-3
    with pytest.raises(GrammarError, match="Hessian must be symmetric"):
        ActivationSource({"a": H}, PROVENANCE, ldlq_sigma=None).for_unit(
            "a", 4, scale_plane=ScalePlaneKind.CHANNEL)


def test_diagonal_transport_refuses_off_diagonal_overflow_without_ldl():
    H = torch.eye(4)
    H[0, 1] = H[1, 0] = torch.finfo(H.dtype).max
    source = ActivationSource({"a": H}, PROVENANCE, ldlq_sigma=None)
    with pytest.raises(GrammarError, match="transported Hessian.*finite"):
        source.for_unit("a", 4, scale_plane=ScalePlaneKind.CHANNEL, with_diagonals=True,
                        weight=torch.tensor([[1., 1., 0., 0.]]))


def _reads(monkeypatch):
    """The unit names every reference owner reads, in order."""
    reads = []
    original = ReferenceHessians._read_and_verify

    def counted(self, name):
        reads.append(name)
        return original(self, name)

    monkeypatch.setattr(ReferenceHessians, "_read_and_verify", counted)
    return reads


def _same(got, want):
    assert got.keys() == want.keys()
    for name, value in want.items():
        if isinstance(value, torch.Tensor):
            assert got[name].dtype == value.dtype and torch.equal(got[name], value), name
        else:
            assert got[name] == value, name


def test_every_plane_of_one_unit_reads_and_factors_it_once(dense, monkeypatch):
    handoff, _, _, _ = dense
    source = _source(handoff)
    reads = _reads(monkeypatch)
    factors = []
    original = compensate.block_ldl
    monkeypatch.setattr(compensate, "block_ldl",
                        lambda H, block: factors.append(block) or original(H, block))
    for plane in PLANES:
        source.for_unit("a.weight", 4, "cpu", scale_plane=plane)
    assert reads == ["a"]
    assert factors == [2]
    source.hessians.close()


@pytest.mark.parametrize("rotation", [RotationState.NONE, RotationState.R_IN_ONLY])
@pytest.mark.parametrize("settings", [
    dict(refit_reach_floor=True, refit_objective_trailing="h^0.5",
         refit_gauss_seidel={"lut16": True}),
    dict(ldlq_block={"max_penalty": 1.02}),
    dict(ldlq_block=1, refit_objective="hessian", refit_objective_trailing="hessian"),
    dict(ldlq_sigma=None),
])
def test_a_held_unit_is_bit_exact_with_an_unheld_encode(dense, monkeypatch, settings, rotation):
    """The oracle is a plain mapping over the same H, which is never held."""
    handoff, provenance, H, _ = dense
    source = _source(handoff, **settings)
    oracle = ActivationSource(H, dict(provenance), **dict({"ldlq_block": 2}, **settings))
    reads = _reads(monkeypatch)
    for plane in PLANES + PLANES:
        _same(source.for_unit("a.weight", 4, "cpu", scale_plane=plane, rotation=rotation),
              oracle.for_unit("a.weight", 4, "cpu", scale_plane=plane, rotation=rotation))
    assert reads == ["a"]
    source.hessians.close()


def test_a_held_unit_hands_out_copies(dense, monkeypatch):
    handoff, provenance, H, _ = dense
    source = _source(handoff, refit_objective_trailing="hessian")
    want = ActivationSource(H, dict(provenance), ldlq_block=2,
                            refit_objective_trailing="hessian").for_unit(
        "a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    reads = _reads(monkeypatch)
    for _ in range(2):
        served = source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
        _same(served, want)
        assert served["refit_metric"] is served["refit_metric_trailing"]
        served["ldl"].fill_(float("nan"))
        served["refit_metric"].fill_(float("nan"))
    _same(source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL), want)
    assert reads == ["a"]
    source.hessians.close()


@pytest.mark.parametrize("collection", [False, True])
@pytest.mark.parametrize("between", [(), ("other",)])
def test_siblings_share_one_verified_factor(tmp_path, monkeypatch, collection, between):
    from tessera.alphabet import E4M3_GRID
    from tessera.linear_encoding import encode_linear_planes

    H = {"w1": _spd(1), "other": _spd(2), "w3": _spd(1)}
    oracle = ActivationSource(H, PROVENANCE, ldlq_block=2)
    if collection:
        handoff = tmp_path / "both.collection.references.json"
        children = [build_reference(tmp_path / name, H={name: H[name]})[0] for name in sorted(H)]
        write_json(handoff, dict(schema=COLLECTION_SCHEMA, units=sorted(H),
            references=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in children], capture_sha256=oracle.capture_sha256()))
    else:
        handoff = build_reference(tmp_path, H=H)[0]
    if between:
        monkeypatch.setenv("TESSERA_SEAL_PREFETCH", "0")
    source = _source(handoff)
    names = ("w1", *between, "w3")
    weights = torch.randn(len(names), 16, 4, generator=torch.Generator().manual_seed(9))
    plane = ScalePlaneKind.CHANNEL
    opts = dict(grid=E4M3_GRID, q256=768, scale_plane=plane, window_bits=6,
                group=4, half=2, stamp=lambda: None, scale_refit=1)
    expected = [oracle.for_unit(n, 4, scale_plane=plane) for n in names]
    reads = _reads(monkeypatch)
    factors, cholesky = [], []
    factor, chol = compensate.block_ldl, torch.linalg.cholesky
    monkeypatch.setattr(compensate, "block_ldl", lambda h, b: factors.append(b) or factor(h, b))
    monkeypatch.setattr(torch.linalg, "cholesky", lambda h: cholesky.append(h.shape) or chol(h))
    with source.hessians:
        for n, w, want in zip(names, weights, expected):
            got = source.for_unit(n + ".weight", 4, scale_plane=plane)
            _same(got, want)
            assert (encode_linear_planes(w, **got, **opts)[0].blob ==
                    encode_linear_planes(w, **want, **opts)[0].blob)
            for field in ("ldl", "hessian_diag", "refit_metric"):
                got[field].zero_()
        assert reads == ["w1", *between]
        assert factors == [2] * len(reads) and cholesky == [(4, 4)] * len(reads)
        assert source.hessians.receipt()["verified_units"] == sorted(reads)


def test_concurrent_siblings_share_a_disk_read(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    source = _source(build_reference(tmp_path, H={"w1": _spd(1), "w3": _spd(1)})[0])
    reads = _reads(monkeypatch)
    with source.hessians, ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda n: source.for_unit(n, 4, scale_plane=ScalePlaneKind.CHANNEL),
                        ("w1", "w3"))
        _same(a, b)
        assert len(reads) == 1


@pytest.mark.parametrize("bound,limit", [("ENTRIES", 2), ("BYTES", 2 * (16 + 16 + 4) * 4)])
def test_lru_refreshes_hits_and_evicts_by_either_bound(tmp_path, monkeypatch, bound, limit):
    monkeypatch.setattr(activation_source, "DEFAULT_METRIC_CACHE_" + bound, limit, raising=False)
    source = _source(build_reference(tmp_path, H={n: _spd(i) for i, n in enumerate("abc")})[0])
    reads = _reads(monkeypatch)
    with source.hessians:
        for name in "abacab":
            source.for_unit(name, 4, scale_plane=ScalePlaneKind.CHANNEL)
        assert reads == list("abcb")


@pytest.mark.parametrize("bound,limit", [("ENTRIES", 0), ("BYTES", 0), ("BYTES", (16 + 16 + 4) * 4 - 1)])
def test_no_retention_outside_the_budget(dense, monkeypatch, bound, limit):
    monkeypatch.setattr(activation_source, "DEFAULT_METRIC_CACHE_" + bound, limit, raising=False)
    source = _source(dense[0])
    reads = _reads(monkeypatch)
    with source.hessians:
        for plane in PLANES:
            source.for_unit("a", 4, scale_plane=plane)
        assert reads == ["a"] * len(PLANES)


def test_cache_separates_shapes_devices_and_rotations(dense, monkeypatch):
    handoff, _, _, inputs = dense
    source = _source(handoff)
    reads = _reads(monkeypatch)
    with source.hessians:
        def get(width=4, device="cpu", rotation=RotationState.NONE):
            return source.for_unit("a.weight", width, device, scale_plane=ScalePlaneKind.CHANNEL,
                                   rotation=rotation)

        original = get()
        get(rotation=RotationState.R_IN_ONLY)
        _same(get(device=torch.device("cpu:0"), rotation=RotationState.NONE.value), original)
        assert reads == ["a", "a"]
        with pytest.raises(GrammarError, match=r"H is \(4, 4\) for 8 input features"):
            get(width=8)
        (inputs / "a.pt").write_bytes(b"changed")
        with pytest.raises(GrammarError, match="does not load"):
            get(device="meta")
        _same(get(), original)


@pytest.mark.parametrize("k", [16, 32, 64])
@pytest.mark.parametrize("scale_grid", ["po2", "ue4m3"])
def test_minor10_sibling_refits_are_identical_to_single_encodes(tmp_path, monkeypatch, k, scale_grid):
    from tessera import export
    from tessera.alphabet import E2M1_GRID, tuple_grid
    from tessera.manifest import scale_group_weights

    g = torch.Generator().manual_seed(3119)
    weights = torch.randn(2, 4, 64, generator=g)
    a = torch.randn(64, 64, generator=g)
    h = a @ a.T + torch.eye(64)
    capture = {"w1": h, "w3": h.clone()}
    handoff = build_reference(tmp_path, H=capture)[0]
    names = ["w1.weight", "w3.weight"]
    opts = dict(grid=tuple_grid(E2M1_GRID, 2), q256=896, scale_plane=ScalePlaneKind.LUT,
                scale_group_k=k, scale_grid=scale_grid, verify=True)
    stamp = export.encoder_fixture_id()
    reads = _reads(monkeypatch)
    profiles = set()
    for refits in range(5):
        settings = dict(ldlq_block=32, refit_objective="h^1.0" if refits else "plain")
        source = _source(handoff, **settings)
        oracle = ActivationSource(capture, PROVENANCE, **settings)
        with source.hessians:
            per_unit = [source.for_unit(n, 64, scale_plane=ScalePlaneKind.LUT) for n in names]
            batch = export.encode_linears_planes(weights, names=names, per_unit=per_unit,
                                                scale_refit=refits, **opts)
        for name, w, (out, unit, _) in zip(names, weights, batch):
            single, alone, _ = export.encode_linear_planes(
                w, name=name, scale_refit=refits, **oracle.for_unit(name, 64, scale_plane=ScalePlaneKind.LUT),
                **opts)
            assert out.blob == single.blob
            assert unit.scale_refit == alone.scale_refit == refits
            parsed = export.parse_unit_artifact(out.blob)
            m = parsed.manifest
            assert (m.schema_minor, m.scale_grid, m.body_recipe) == (10, scale_grid, "shaped-l14")
            assert (m.geometry.half_weights, m.geometry.group_weights) == (k, scale_group_weights(k))
            exponents = parsed.unit.scale_lut[parsed.unit.scale_refine.long()] >> 3
            assert m.max_span == int(exponents.max() - exponents.min())
            assert m.encoder_fixture_id == stamp
            profiles.add(m.encoder_profile_id)
    assert len(profiles) == 1
    assert reads == ["w1"] * 5


def test_only_a_private_disk_read_is_held(dense, monkeypatch):
    """A caller-owned H is proved again at every call, so an edit is refused."""
    handoff, provenance, H, _ = dense
    reads = _reads(monkeypatch)
    disk = _source(handoff)
    for plane in PLANES:
        disk.for_unit("a.weight", 4, "cpu", scale_plane=plane)
    assert reads == ["a"]

    mapping = {name: value.clone() for name, value in H.items()}
    plain = ActivationSource(mapping, dict(provenance), ldlq_block=2)
    plain.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    mapping["a"][0, 0] += 1.0
    with pytest.raises(GrammarError, match="digests to"):
        plain.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.LUT)

    resident = {name: value.clone() for name, value in H.items()}
    bound = _source(handoff, resident_hessians=resident)
    bound.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    resident["a"][0, 0] += 1.0
    with pytest.raises(GrammarError, match="digests to"):
        bound.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.LUT)
    bound.hessians.close()

    # Bound after a disk read: the held unit is not served past the binding.
    disk.hessians.bind_resident({name: value * 2 for name, value in H.items()})
    with pytest.raises(GrammarError, match="digests to"):
        disk.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    assert reads == ["a", "a", "a", "a"]
    disk.hessians.close()


def test_a_closed_owner_refuses_a_held_unit(dense, monkeypatch):
    handoff, _, _, _ = dense
    source = _source(handoff)
    reads = _reads(monkeypatch)
    with source.hessians:
        for plane in PLANES:
            source.for_unit("a.weight", 4, "cpu", scale_plane=plane)
    assert reads == ["a"]
    with pytest.raises(GrammarError, match="owner is closed"):
        source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)


def test_with_diagonals_is_never_held(dense, monkeypatch):
    """``Du`` is fitted to the weight, so the metric is not the unit's alone."""
    handoff, provenance, H, _ = dense
    source = _source(handoff)
    oracle = ActivationSource(H, dict(provenance), ldlq_block=2)
    reads = _reads(monkeypatch)
    weight = torch.randn(8, 4, generator=torch.Generator().manual_seed(3))
    calls = [{}, {}, dict(with_diagonals=True, weight=weight),
             dict(with_diagonals=True, weight=weight * 2), {}, {}]
    for extra in calls:
        _same(source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL, **extra),
              oracle.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL, **extra))
    assert reads == ["a", "a", "a"]
    source.hessians.close()


def test_a_plain_trailing_leg_is_refused_on_a_held_unit(dense, monkeypatch):
    handoff, _, _, _ = dense
    source = _source(handoff, refit_objective_trailing="plain")
    reads = _reads(monkeypatch)
    source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.S6B)
    with pytest.raises(GrammarError, match="refit_objective_trailing='plain'"):
        source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    assert reads == ["a"]
    source.hessians.close()


def test_a_held_unit_serves_its_verified_bytes_and_the_next_read_refuses_a_changed_file(
        dense, monkeypatch):
    """The held bytes are the committed ones; the changed file is caught on its read."""
    monkeypatch.setattr(activation_source, "DEFAULT_METRIC_CACHE_ENTRIES", 2, raising=False)
    handoff, provenance, H, inputs = dense
    source = _source(handoff)
    want = ActivationSource(H, dict(provenance), ldlq_block=2).for_unit(
        "a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    reads = _reads(monkeypatch)
    source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.LUT)
    flip_stored(inputs / "a.pt")
    _same(source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL), want)
    source.for_unit("b.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    _same(source.for_unit("a.weight", 4, scale_plane=ScalePlaneKind.CHANNEL), want)
    source.for_unit("b", 4, scale_plane=ScalePlaneKind.CHANNEL)
    source.for_unit("b", 4, rotation=RotationState.R_IN_ONLY, scale_plane=ScalePlaneKind.CHANNEL)
    with pytest.raises(GrammarError, match="differs from its commitment"):
        source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    assert reads == ["a", "b", "b", "a"]
    source.hessians.close()


def test_prefetch_disabled_and_replaced_metadata_preserve_hold_and_refusal(
        dense, monkeypatch):
    """Holding does not depend on ``TESSERA_SEAL_PREFETCH``, and replacing the
    metadata file still refuses even when the unit is held."""
    handoff, provenance, H, _ = dense
    monkeypatch.setenv("TESSERA_SEAL_PREFETCH", "0")
    source = _source(handoff)
    oracle = ActivationSource(H, dict(provenance), ldlq_block=2)
    reads = _reads(monkeypatch)
    for plane in PLANES:
        _same(source.for_unit("a.weight", 4, "cpu", scale_plane=plane),
              oracle.for_unit("a.weight", 4, "cpu", scale_plane=plane))
    assert reads == ["a"]
    # Replace the metadata file atomically so its inode changes; the key check
    # must still refuse before consulting the held unit.
    replacement = handoff.with_suffix(".tmp")
    replacement.write_bytes(handoff.read_bytes())
    replacement.replace(handoff)
    with pytest.raises(GrammarError, match="replaced"):
        source.for_unit("a.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    source.hessians.close()


def _diagonal_checks(monkeypatch):
    sizes = []
    allclose = torch.allclose

    def count(a, b, **kwargs):
        if kwargs.get("atol") == 1e-5 and a.ndim in (3, 4):
            sizes.append(a.numel())
        return allclose(a, b, **kwargs)

    monkeypatch.setattr(torch, "allclose", count)
    return sizes


@pytest.mark.parametrize("inference", [False, True])
def test_repeated_planes_reuse_one_ldl_check_and_write_the_same_bytes(dense, monkeypatch, inference):
    from tessera.alphabet import E4M3_GRID
    from tessera.linear_encoding import encode_linear_planes, encode_linears_planes

    source = _source(dense[0], refit_objective="plain")
    checks = _diagonal_checks(monkeypatch)
    weights = torch.randn(2, 16, 4, generator=torch.Generator().manual_seed(37))
    opts = dict(grid=E4M3_GRID, window_bits=6, group=4, half=2, stamp=lambda: None)
    with source.hessians, torch.inference_mode(inference):
        for index, (plane, q256) in enumerate(((ScalePlaneKind.CHANNEL, 768),
                                               (ScalePlaneKind.LUT, 1024))):
            kwargs = dict(opts, scale_plane=plane, q256=q256)
            extras = [source.for_unit("a.weight", 4, scale_plane=plane) for _ in weights]
            cached = [encode_linear_planes(w, **kwargs, **kw)[0].blob
                      for w, kw in zip(weights, extras)]
            joined = encode_linears_planes(weights, per_unit=extras, **kwargs)
            assert [item[0].blob for item in joined] == cached
            assert checks == ([8] if index == 0 else [])
            raw = [dict(kw, ldl=kw["ldl"].clone()) for kw in extras]
            checks.clear()
            mixed = encode_linears_planes(weights, per_unit=[raw[0], extras[1]], **kwargs)
            assert [item[0].blob for item in mixed] == cached
            assert checks == [8]
            for w, kw, blob in zip(weights, raw, cached):
                assert encode_linear_planes(w, **kwargs, **kw)[0].blob == blob
            # Only the first raw factor passed the joined check. Inference copies have no version.
            assert checks == ([8, 8, 8] if inference else [8, 8])
            checks.clear()


def test_only_the_validated_factor_and_block_skip_the_diagonal_check(dense, monkeypatch):
    from tessera.alphabet import E4M3_GRID
    from tessera.linear_encoding import encode_linear_planes, encode_linears_planes

    source = _source(dense[0], refit_objective="plain")
    weight = torch.ones(16, 4)
    kwargs = dict(grid=E4M3_GRID, window_bits=6, q256=768, group=4, half=2,
                  stamp=lambda: None, scale_refit=0)
    with source.hessians:
        extra = source.for_unit("a.weight", 4, scale_plane=ScalePlaneKind.CHANNEL)
        invalid = torch.zeros_like(extra["ldl"])
        error = "diagonal blocks are not the identity"
        with pytest.raises(GrammarError, match=error):
            encode_linear_planes(weight, **dict(extra, ldl=invalid), **kwargs)
        with pytest.raises(GrammarError, match=error):
            encode_linears_planes([weight, weight], per_unit=[extra, dict(extra, ldl=invalid)], **kwargs)
        with pytest.raises(GrammarError, match=error):
            encode_linear_planes(weight, **dict(extra, ldl_block=4), **kwargs)
        with pytest.raises(GrammarError, match="block_ldl at block 2"):
            encode_linear_planes(weight, **dict(extra, ldl_block=1), **kwargs)
        with torch.inference_mode():
            extra["ldl"][:1].zero_()
        with pytest.raises(GrammarError, match=error):
            encode_linear_planes(weight, **extra, **kwargs)
        monkeypatch.setattr(compensate, "block_ldl", lambda H, block: torch.zeros_like(H))
        with pytest.raises(GrammarError, match=error):
            source.for_unit("b.weight", 4, scale_plane=ScalePlaneKind.CHANNEL)


@pytest.mark.parametrize("invalid", [lambda L: L[:2], lambda L: L.double(),
                                     lambda L: L.to("meta"), lambda L: L.T,
                                     lambda L: L.to_sparse()],
                         ids=["shape", "dtype", "device", "strides", "layout"])
def test_invalid_factor_metadata_cannot_enter_the_cache(dense, monkeypatch, invalid):
    source = _source(dense[0])
    monkeypatch.setattr(compensate, "block_ldl", lambda H, block: invalid(torch.eye(4)))
    with source.hessians, pytest.raises(GrammarError, match="block_ldl must return"):
        source.for_unit("a.weight", 4, scale_plane=ScalePlaneKind.CHANNEL)


# --- a held-out Hessian must not be able to shape bytes ---
# ``capture_h_full.py --eval-h-out`` writes the held-out second moment in the
# same shape as the fit capture and carrying the *same* three
# ``HESSIAN_IDENTITY`` fields. That is deliberate: a scorer has to be able to
# prove the two halves came from one split. It is also exactly what makes the
# file dangerous -- it is indistinguishable from the fit capture to every guard
# downstream, so an encode against it would be stamped with the fit capture's
# identity and then scored on the rows it was fitted to. The separating fact is
# a machine-readable ``hessian_role``; the payload's ``role`` field is prose
# and no guard reads prose.


def _payload(tmp_path, name, **extra):
    provenance = {"text_sha256": "abc", "fit_tokens": 16384,
                  "fit_ids_sha256": "def", "eval_ids_sha256": "ghi", **extra}
    path = tmp_path / name
    torch.save({"H": {"unit": torch.eye(4)}, "provenance": provenance}, path)
    return path


def test_a_held_out_capture_is_refused_as_an_encode_source(tmp_path):
    path = _payload(tmp_path, "eval.pt", hessian_role="held-out")
    with pytest.raises(GrammarError) as caught:
        ActivationSource.from_capture(path)
    message = str(caught.value)
    assert "held-out" in message and "must not shape bytes" in message


def test_the_identity_fields_alone_cannot_tell_the_two_apart(tmp_path):
    """Why the marker has to exist: the guard that was there passes both."""
    fit = _payload(tmp_path, "fit.pt")
    ev = _payload(tmp_path, "eval.pt", hessian_role="held-out")
    import torch as _t
    a, b = (_t.load(p, map_location="cpu", weights_only=False)["provenance"]
            for p in (fit, ev))
    assert all(a[f] == b[f] for f in HESSIAN_IDENTITY)


def test_a_capture_written_before_the_marker_still_loads(tmp_path):
    """Absent means a fit capture from before the field existed, not unknown."""
    assert ActivationSource.from_capture(_payload(tmp_path, "old.pt"))


def test_an_explicit_fit_marker_loads(tmp_path):
    assert ActivationSource.from_capture(
        _payload(tmp_path, "fit.pt", hessian_role="fit"))


def test_ldl_feedback_scan_follows_the_checked_storage(dense, monkeypatch):
    from tessera.alphabet import E4M3_GRID
    from tessera.linear_encoding import encode_linear_planes

    source = _source(dense[0], refit_objective="plain")
    w = torch.randn(16, 4, generator=torch.Generator().manual_seed(11))
    scans = []
    finite = torch.Tensor.isfinite

    def count(t):
        if t.shape == (4, 4) and t.dtype == torch.float32:
            scans.append(t.data_ptr())
        return finite(t)

    def encode(ldl, q=768, block=2):
        return encode_linear_planes(w, stamp=lambda: None, grid=E4M3_GRID, q256=q,
                                    window_bits=6, group=4, half=2, scale_refit=0,
                                    ldl=ldl, ldl_block=block)[0].blob

    with source.hessians:
        def factor():
            return source.for_unit("a.weight", 4, scale_plane=ScalePlaneKind.CHANNEL)["ldl"]

        original = factor()
        raw = original.clone()
        rates = (512, 768, 1024, 512, 768, 1024)
        monkeypatch.setattr(torch.Tensor, "isfinite", count)
        expected = [encode(raw, q) for q in rates]
        assert scans == [raw.data_ptr()]
        assert [encode(factor(), q) for q in rates] == expected
        assert scans == [raw.data_ptr()]
        with pytest.raises(GrammarError, match="block_ldl at block 2"):
            encode(original, block=1)
        for changed, value in ((raw, float("inf")), (original, float("nan"))):
            changed[3, 0] = value
            with pytest.raises(GrammarError, match="feedback blocks must be finite"):
                encode(changed)
        with torch.inference_mode():
            unversioned = factor().clone()
        for other in (unversioned, factor().double(), factor().T, torch._neg_view(-factor())):
            scans.clear()
            assert encode(other) == encode(other)
            assert len(scans) == 2
        overflow = factor().double()
        overflow[3, 0] = 1e100
        with pytest.raises(GrammarError, match="feedback blocks must be finite"):
            encode(overflow)


def test_a_routed_sigma_shares_the_cache_keyed_by_sigma_and_factors_as_a_fresh_source(dense, monkeypatch):
    """``with_ldlq_sigma`` (tessera#3184): the oracle is a fresh source at each sigma."""
    handoff, provenance, H, _ = dense
    source = _source(handoff, ldlq_sigma=0.05)
    assert source.with_ldlq_sigma(0.05) is source
    routed = source.with_ldlq_sigma(1.0)
    off = routed.with_ldlq_sigma(-1.0)
    assert (source.ldlq_sigma, routed.ldlq_sigma, off.ldlq_sigma) == (0.05, 1.0, None)
    assert routed.hessians is source.hessians is off.hessians
    assert routed._metrics is source._metrics is off._metrics
    reads = _reads(monkeypatch)
    oracles = [ActivationSource(H, dict(provenance), ldlq_block=2, ldlq_sigma=s.ldlq_sigma)
               for s in (source, routed, off)]
    with source.hessians:
        for _ in range(2):
            for sibling, oracle in zip((source, routed, off), oracles):
                for plane in PLANES:
                    _same(sibling.for_unit("a.weight", 4, "cpu", scale_plane=plane),
                          oracle.for_unit("a.weight", 4, "cpu", scale_plane=plane))
        # One verified read per sigma; the second pass is served from the shared cache.
        assert reads == ["a"] * 3
    dense_ldl, routed_ldl = (o.for_unit("a", 4, scale_plane=ScalePlaneKind.CHANNEL)["ldl"] for o in oracles[:2])
    assert not torch.equal(dense_ldl, routed_ldl)


@pytest.mark.parametrize("first", ["root", "child", "grandchild"])
def test_sigma_siblings_seal_once_whichever_seals_first(monkeypatch, first):
    monkeypatch.delenv("TESSERA_SEAL_PREFETCH", raising=False)
    root = ActivationSource({"a": _spd(1)}, PROVENANCE, ldlq_block=2, ldlq_sigma=0.05,
                            hout_diags={"a": torch.ones(4)})
    child = root.with_ldlq_sigma(1.0)
    family = dict(root=root, child=child, grandchild=child.with_ldlq_sigma(-1))
    assert not any("_capture_seal" in vars(s) for s in family.values())
    digest = family[first].capture_sha256()
    assert all(s.capture_sha256() == digest for s in family.values())
    for name in ("_capture_seal", "_seal_memo", "_seal_memo_lock", "_hout", "hout_diags"):
        assert len({id(vars(s)[name]) for s in family.values()}) == 1, name


@pytest.mark.parametrize("sigma", [0, 0.0, -0.0, float("nan"), float("inf"), float("-inf"), True, False])
def test_a_routed_sigma_that_is_not_finite_and_nonzero_is_refused(sigma):
    source = ActivationSource({}, PROVENANCE, ldlq_sigma=0.05)
    with pytest.raises(GrammarError, match="LDLQ regulariser"):
        source.with_ldlq_sigma(sigma)
    with pytest.raises(GrammarError, match="LDLQ regulariser"):
        ActivationSource({}, PROVENANCE, ldlq_sigma=sigma)
    with pytest.raises(GrammarError, match="prices nothing"):
        ActivationSource({}, PROVENANCE, ldlq_block={"max_penalty": 1.02}).with_ldlq_sigma(-1.0)
