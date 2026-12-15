"""E4M3 block scales share one wire and resident price across group widths."""
from dataclasses import replace
import hashlib
import json

import pytest

from tessera import manifest, resident_pricing as price, table_plan
from tessera.alphabet import BF16_GRID, E4M3_GRID, grid_for_name
from tessera.errors import GrammarError, ManifestError

FP8 = "TESSERA_FP8"
KS = (32, 64, 128, 256)
MX = manifest.ScalePlaneKind.MX
PAIR = grid_for_name("E2M1x2")
BAD_PLANES = ("mx", "MX", 3, 2, 99, True)


@pytest.mark.parametrize("plane", BAD_PLANES)
def test_scale_resolvers_require_enum(plane):
    with pytest.raises(GrammarError, match="scale_plane"):
        manifest.resolve_mx_scale_group(E4M3_GRID, plane, None, 32, 16)
    for grid in (E4M3_GRID, PAIR):
        with pytest.raises(GrammarError, match="scale_plane"):
            manifest.resolve_scale_settings(grid, plane, None, None, 32, 16)


@pytest.mark.parametrize("spelling,k", [(None, 32), ("po2", None)])
def test_lut_settings_require_lut_plane(spelling, k):
    for plane in (manifest.ScalePlaneKind.CHANNEL, manifest.ScalePlaneKind.S6B):
        with pytest.raises(GrammarError, match="scale_plane"):
            manifest.resolve_scale_settings(PAIR, plane, spelling, k, 32, 16)


def test_cache_requires_the_selected_plane():
    torch = pytest.importorskip("torch")
    from tessera import cached_unit as cache

    def derive(weight, name, unit, grid, q, **options):
        return cache.encoding_input_identity(weight, name, grid, q, **options)

    w = torch.zeros(4, 64)
    p = dict(tensor="x.weight", source_tensor="x.weight", source_layout="dense", source_slice=None,
             expert=0, projection="gate_proj", group="w13", rows=4, cols=64)
    kind = manifest.ScalePlaneKind
    for grid, k, selected, expected, invalid in (
        (E4M3_GRID, None, kind.CHANNEL, "channel", (kind.S6B, kind.LUT)),
        (E4M3_GRID, 32, MX, "mx", (kind.CHANNEL, kind.S6B, kind.LUT)),
        (PAIR, None, kind.LUT, "lut16", (kind.CHANNEL, kind.S6B, MX)),
        (PAIR, 32, kind.LUT, "lut16", (kind.CHANNEL, kind.S6B, MX)),
        (BF16_GRID, None, kind.CHANNEL, "channel", (kind.S6B, kind.LUT, MX)),
    ):
        for identity, args in ((cache.encoding_input_identity, ("x.weight",)),
                               (cache.unit_input_identity, (p,)),
                               (cache.CachedUnitIdentity(derive, None), ("x.weight", None))):
            control = identity(w, *args, grid, 896, scale_group_k=k)
            assert control["recipe"]["plane"] == expected
            assert identity(w, *args, grid, 896, scale_group_k=k, scale_plane=selected) == control
            for plane in (*BAD_PLANES, *invalid):
                with pytest.raises(ValueError, match="scale_plane"):
                    identity(w, *args, grid, 896, scale_group_k=k, scale_plane=plane)


def test_mx_tiers_and_byte_geometry():
    assert manifest.MX_SCALE_GROUP_KS == price.MX_SCALE_GROUP_KS == KS
    for tier, expected, wire in (("fp8", (128, 256), manifest.MX_FP8_TIER_KS),
                                 ("blackwell", KS, manifest.MX_BLACKWELL_TIER_KS)):
        assert price.mx_scale_groups_for_tier(tier) == wire == expected
        for k in expected:
            assert price.require_mx_scale_group_for_tier(k, tier) == k
            assert price.mx_scale_bytes(3, 512, k) == 1536 // k
    for k in (True, 32., 1, 16, 96, 512):
        with pytest.raises(GrammarError, match="scale_group_k"):
            manifest.require_mx_scale_group_k(k)
        with pytest.raises(ValueError, match="scale_group_k"):
            price.mx_scale_bytes(4, 512, k)
    for rows, cols in ((0, 256), (4, 0), (4, 192), (True, 256)):
        with pytest.raises(ValueError):
            price.mx_scale_bytes(rows, cols, 128)
    for tier, k in (("fp8", 64), ("a16", 256), ("blackwell", 32.)):
        with pytest.raises(ValueError):
            price.require_mx_scale_group_for_tier(k, tier)


def test_rdna_mx_roles():
    role = dict(rows=8, cols=256, window_bits=14, rates=(4,) * 256)
    mx = dict(role, scale_group_k=128)
    assert price.rdna_roles_eligible([mx])
    for k in (32, 64, 128.0):
        assert not price.rdna_roles_eligible([dict(role, scale_group_k=k)])
    assert not price.rdna_roles_eligible([dict(mx, cols=192, rates=(4,) * 192)])
    assert not price.rdna_roles_eligible([role, mx])
    with pytest.raises(ValueError, match="scale_group_k"):
        price.rdna_dense_resident_bytes(FP8, 16, 256, [role, mx], backend="gfx1201")


def test_mx_dense_and_routed_prices():
    role = dict(rows=8, cols=256, window_bits=14, rates=(4,) * 256)
    for fn, extra in ((price.routed_window_unit_resident_bytes, {}),
                      (price.dense_fused_role_resident_bytes, dict(native_library="e4m3mma")),
                      (price.dense_triton_role_resident_bytes, {})):
        kw = dict(role, tile_rows=512, **extra)
        channel = fn(FP8, **kw)
        for k in KS:
            assert fn(FP8, **kw, scale_group_k=k) == channel - 32 + 2048 // k
        with pytest.raises(ValueError, match="scale_group_k"):
            fn("TESSERA_BF16", **(kw | (dict(native_library="value") if extra else {})), scale_group_k=128)
    for backend in price.RDNA_PRICING_PLATFORMS:
        args = (FP8, 8, 256, [role])
        channel = price.rdna_dense_resident_bytes(*args, backend=backend)
        assert price.rdna_dense_resident_bytes(*args, backend=backend, scale_group_k=128) == channel - 64 + 16
        with pytest.raises(ValueError, match="scale_group_k"):
            price.rdna_dense_resident_bytes(*args, backend=backend, scale_group_k=64)

    layouts = [dict(role, expert=e, projection=name, table_sha256="a" * 64,
                    group="w2" if name == "down_proj" else "w13")
               for name in price.ROUTED_LUT_PROJECTIONS for e in range(2)]
    mixed = [dict(part, scale_group_k=(128, 256)[part["expert"]]) for part in layouts]
    for fn, kwargs in ((price.lut_stack_resident_bytes, dict(tile_rows=512, table_element_bytes=1,
                                                             table_plan=table_plan.routed_table_plan)),
                       (price.rdna_routed_stack_resident_bytes, dict(backend="gfx1201",
                                                                    table_plan=table_plan.rdna_routed_table_plan))):
        units, other = fn(FP8, 2, layouts, **kwargs)
        assert fn(FP8, 2, mixed, **kwargs) == (units - 6 * 32 + 3 * (16 + 8), other)
        with pytest.raises(ValueError, match="scale_group_k"):
            fn(FP8, 2, mixed[:-1] + layouts[-1:], **kwargs)
    next(p for p in mixed if p["projection"] == "up_proj" and p["expert"] == 0)["scale_group_k"] = 256
    with pytest.raises(ValueError, match="scale_group_k"):
        price.rdna_routed_stack_resident_bytes(FP8, 2, mixed, backend="gfx1201",
                                               table_plan=table_plan.rdna_routed_table_plan)


def test_mx_cache_and_legacy_controls():
    torch = pytest.importorskip("torch")
    from tessera import cached_unit, export
    from tessera.wire_recipes import _recipe_kwargs, served_recipe

    w = torch.arange(256).view(4, 64).float()
    name = "x.weight"
    source = export.ActivationSource({"x": torch.diag(torch.arange(1., 65))},
        dict(text_sha256="a" * 64, fit_ids_sha256="b" * 64, fit_tokens=32), ldlq_block=32)
    # Cloud CPU controls from staging 1d893135d8b0.
    expected = {"E4M3": "a752d5fa505090921c8c6b1628c458e2e97b4527c64fdcfae33f6da889cd1cfb",
                "E2M1x2": "af875b2e849bd33a12e6750764bcf21c9e8a135077f37f5a1dbe236c733c47d1"}
    legacy = [source.config_block()]
    for grid in (E4M3_GRID, PAIR):
        identity = cached_unit.encoding_input_identity(w, name, grid, 896, activation=source)
        del identity["encoder_source_sha256"]  # The package seal tracks every source edit.
        legacy.append(identity)
        blob = export.encode_linear(w, name=name, grid=grid, q256=896, scale_refit=0,
                                    **_recipe_kwargs(served_recipe(grid, 896))).blob
        assert hashlib.sha256(blob).hexdigest() == expected[grid.name]
    mx32 = export.encode_linear(w, name=name, grid=E4M3_GRID, q256=896, scale_plane=MX, scale_refit=0)
    assert hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest() == (
        "27ae509cba517009171e7322ba6eb823741a9521586f8ce76418c045c5373954")
    assert hashlib.sha256(mx32.blob).hexdigest() == "48061bf9374b7aea84c812ea638eca55ac0f520a3c90ea79df22773dabf12256"
    assert cached_unit.encoder_fixture_id().hex() == "3c999ca1b87ef69cc6b8d12863a98508cc6985761bd3c0f48aff2dc1eeec98c3"
    metric = source.for_unit(name, 64, scale_plane=MX)
    assert torch.equal(metric["refit_metric"], metric["hessian_diag"])
    assert replace(source, refit_objective={"mx": "diagonal"}).objective_for(MX) == "diagonal"
    for grid, options in ((BF16_GRID, dict(scale_group_k=32)), (E4M3_GRID, dict(scale_group_k=16)),
                          (E4M3_GRID, dict(scale_grid="po2")), (E4M3_GRID, dict(scale_group_k=128))):
        with pytest.raises(ValueError):
            cached_unit.encoding_input_identity(w, name, grid, 896, **options)
        with pytest.raises(GrammarError):
            export.encode_linear(w, grid=grid, q256=896, scale_refit=0, **options)
    with pytest.raises(GrammarError, match="scale_plane"):
        export.encode_linear(w, grid=E4M3_GRID, q256=896, scale_plane=manifest.ScalePlaneKind.CHANNEL,
                             scale_group_k=32, scale_refit=0)
    for k in (32, 64):
        identity = cached_unit.encoding_input_identity(w, name, E4M3_GRID, 896, scale_group_k=k, scale_refit=0)
        assert identity["recipe"]["plane"] == "mx" and "scale_grid" not in identity["recipe"]
        blob = export.encode_linear(w, name=name, grid=E4M3_GRID, q256=896, scale_group_k=k, scale_refit=0).blob
        if k == 32:
            assert blob == mx32.blob
            assert identity == cached_unit.encoding_input_identity(w, name, E4M3_GRID, 896,
                                                                   scale_plane=MX, scale_refit=0)
        record = cached_unit.make_unit_record(blob, identity, filename="x.wire")
        accepted = cached_unit.verify_cached_unit(blob, record, identity)
        assert accepted.manifest.geometry.group_weights == k
        wrong = dict(identity, recipe=dict(identity["recipe"], scale_group_k=64 if k == 32 else 32))
        with pytest.raises(ValueError, match="scale_group_k"):
            cached_unit.make_unit_record(blob, wrong, filename="x.wire")


def test_mx_checkpoint_replay_and_cuts(tmp_path):
    torch = pytest.importorskip("torch")
    from tessera import decode, export
    from tessera.slicing import slice_unit
    from tessera.unit_codec import parse_unit_artifact

    w = torch.randn(4, 512, generator=torch.Generator().manual_seed(443))
    report = export.export_checkpoint({"x.weight": w}, {"x.weight": 1024}, tmp_path, grid=E4M3_GRID,
                                      scale_group_k=128, scale_refit=0)
    config = export.read_checkpoint_config(tmp_path)
    settings = export.encode_settings_from_config(config)
    assert settings["group"] == 128 and settings["scale_plane"] is MX
    with pytest.raises(GrammarError, match="scale_group_k"):
        export.encode_settings_from_config(dict(config, scale=dict(config["scale"], group=128.0)))
    blob = export.encode_linear(w, name="x.weight", grid=E4M3_GRID, q256=1024, **settings).blob
    assert blob == report.units[0].blob
    parsed = parse_unit_artifact(blob)
    shard = slice_unit(parsed, cols=(128, 384))
    assert torch.equal(decode.reconstruct_unit(shard, E4M3_GRID, None),
                       decode.reconstruct_unit(parsed.unit, E4M3_GRID, None)[:, 128:384])
    with pytest.raises(GrammarError):
        slice_unit(parsed, cols=(64, 320))
    with pytest.raises(ManifestError, match="col_offset"):
        replace(parsed.manifest, shard=manifest.ShardOrigin(0, 64, 4, 1024, bytes(32)))


def test_mx_serving_plan():
    from tessera.serving_plan import module_scheme_key, planned_scale_group_k, validate_serving_plan

    stack = "model.layers.0.mlp.experts"
    unit = stack + ".1.down_proj"
    bare = dict(grid="E4M3", q256=1024)
    assert planned_scale_group_k(bare, unit) is None
    for k in KS:
        entry = dict(bare, scale_group_k=256, unit_scale_group_k={unit: k})
        validate_serving_plan({stack: entry, "x.weight": dict(bare, scale_group_k=k)})
        assert planned_scale_group_k(entry, unit + ".weight") == k
        assert planned_scale_group_k(entry, stack + ".0.down_proj") == 256
        assert module_scheme_key(E4M3_GRID, 1024, scale_group_k=k)[3] == "MX"
    assert module_scheme_key(E4M3_GRID, 1024)[3] == "CHANNEL"
    for bad in (16, None, True, 32., "32", 96):
        for choice in (dict(bare, scale_group_k=bad), dict(entry, unit_scale_group_k={unit: bad})):
            with pytest.raises(ValueError, match="scale_group_k"):
                validate_serving_plan({stack: choice})
    for choice in (dict(bare, unit_scale_group_k={unit: 128}), dict(entry, grid="BF16")):
        with pytest.raises(ValueError, match="scale_group_k"):
            validate_serving_plan({stack: choice})
