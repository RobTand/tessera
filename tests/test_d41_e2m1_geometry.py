"""Research reader checks and E2M1 measurement-adapter contracts."""
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from tessera.alphabet import SERIALISABLE_GRIDS, grid_for_name
from tessera.compact_prep import prepare_span2_compact
from tessera.unit_artifact import parse_compact_wire
from tessera.errors import GrammarError
from tessera.export import TCQ_RECIPE, encode_linear, served_recipe, wire_recipe
from tessera.manifest import BodyKind, body_rate_cap
from tessera.structure import STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE


@pytest.mark.parametrize("q,structure",
    [(q, STRUCTURE_ROUTED_MOE) for q in (129, 255, 257, 383, 385, 511, 513, 639, 641, 767, 769, 895)]
    + [(q, STRUCTURE_DENSE) for q in (129, 383, 641, 895, 896)])
def test_actual_wire_codes_and_scales(q, structure):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.kernel_a4_wire import decode_wire_codes
    from tessera.unit_artifact import parse_unit_artifact
    from tessera.stock import materialize_stock
    from tessera.planes import PlaneKind
    grid = grid_for_name("E2M1x2")
    recipe = wire_recipe(grid, q)
    source = torch.linspace(-0.2, 0.2, 32 * 256).reshape(32, 256).to(torch.bfloat16)
    encoded = encode_linear(source, grid=grid, q256=q, body=recipe.body,
                            span=recipe.span, scale_plane=recipe.scale_plane,
                            window_bits=recipe.window_bits, window_seed=recipe.window_seed)
    wire = parse_compact_wire(encoded.blob, device="cpu")
    unit = prepare_a4_wire_compact(wire, device="cpu")
    parsed = parse_unit_artifact(encoded.blob, device="cpu")
    reference = materialize_stock(parsed.unit, parsed.forests, parsed.code)
    codes, scales = decode_wire_codes(unit)
    assert torch.equal(codes, reference["weight_packed"])
    assert torch.equal(scales, reference["weight_scale"].view(torch.uint8))
    assert max(unit.layout["column_field_end_bits"]) <= unit.body.numel() * 8
    if unit.body_kind == "tcq":
        assert unit.body.numel() == len(wire.metadata.chunks[PlaneKind.BODY])



@pytest.mark.parametrize("window_bits", [16])
def test_packed_reader_refuses_windows_outside_served_and_research_widths(window_bits):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.errors import GrammarError
    from tessera.manifest import BodyKind, ScalePlaneKind
    source = torch.linspace(-0.2, 0.2, 8 * 32).reshape(8, 32).to(torch.bfloat16)
    encoded = encode_linear(source, grid=grid_for_name("E2M1x2"), q256=640,
        body=BodyKind.WINDOW, span=1, scale_plane=ScalePlaneKind.LUT, window_bits=window_bits)
    wire = parse_compact_wire(encoded.blob, device="cpu")
    with pytest.raises(GrammarError, match="packed A4 geometry requires"):
        prepare_a4_wire_compact(wire, device="cpu")


def test_served_reader_widths_come_from_the_recipe_owner():
    from tessera.export import E2M1X2_SERVED_RECIPE, E2M1X2_SERVED_WINDOW_BITS, E2M1X2_SUBCAP_WINDOW_BITS
    grid = grid_for_name("E2M1x2")
    assert (E2M1X2_SERVED_WINDOW_BITS, E2M1X2_SUBCAP_WINDOW_BITS) == (14, 12)
    for q, structure in ((640, STRUCTURE_DENSE), (641, STRUCTURE_ROUTED_MOE),
            (895, STRUCTURE_ROUTED_MOE), (896, STRUCTURE_DENSE)):
        recipe = served_recipe(grid, q, structure)
        assert recipe.to_config() == E2M1X2_SERVED_RECIPE.to_config()
        assert recipe.window_bits == E2M1X2_SERVED_WINDOW_BITS


@pytest.mark.parametrize("q,structure",
    [(640, STRUCTURE_DENSE), (641, STRUCTURE_ROUTED_MOE),
     (895, STRUCTURE_ROUTED_MOE), (896, STRUCTURE_DENSE)])
def test_served_window_reader_matches_stock_bytes(q, structure):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.kernel_a4_wire import decode_wire_codes
    from tessera.stock import materialize_stock
    from tessera.unit_artifact import parse_unit_artifact
    grid = grid_for_name("E2M1x2")
    recipe = served_recipe(grid, q, structure)
    source = torch.linspace(-0.2, 0.2, 32 * 256).reshape(32, 256).to(torch.bfloat16)
    encoded = encode_linear(source, grid=grid, q256=q, body=recipe.body,
                            span=recipe.span, scale_plane=recipe.scale_plane,
                            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
                            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)
    wire = parse_compact_wire(encoded.blob, device="cpu")
    unit = prepare_a4_wire_compact(wire, device="cpu")
    parsed = parse_unit_artifact(encoded.blob, device="cpu")
    reference = materialize_stock(parsed.unit, parsed.forests, parsed.code)
    codes, scales = decode_wire_codes(unit)
    assert torch.equal(codes, reference["weight_packed"])
    assert torch.equal(scales, reference["weight_scale"].view(torch.uint8))
    assert max(unit.layout["column_field_end_bits"]) <= unit.body.numel() * 8
    assert unit.window_bits == recipe.window_bits == 14


@pytest.mark.parametrize("structure,q", [(STRUCTURE_ROUTED_MOE, 641), (STRUCTURE_DENSE, 640)])
def test_served_row_cut_matches_stock_bytes_and_keeps_history(structure, q):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.kernel_a4_wire import decode_wire_codes
    from tessera.slicing import slice_unit
    from tessera.stock import materialize_stock
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact
    grid = grid_for_name("E2M1x2")
    recipe = served_recipe(grid, q, structure)
    source = (torch.randn(64, 256, generator=torch.Generator().manual_seed(13)) * 0.04).to(torch.bfloat16)
    encoded = encode_linear(source, grid=grid, q256=q, body=recipe.body,
        span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
        window_seed=recipe.window_seed, window_sigma=recipe.window_sigma,
        channel_sigma=recipe.channel_sigma)
    parent = parse_unit_artifact(encoded.blob, device="cpu")
    shard = slice_unit(parent, rows=(32, 64))
    _, _, blob = build_unit_artifact(shard, "history", parent.forests, q * grid.arity, parent.code)
    parsed = parse_unit_artifact(blob, device="cpu")
    reference = materialize_stock(parsed.unit, parsed.forests, parsed.code)
    unit = prepare_a4_wire_compact(parse_compact_wire(blob, device="cpu"), device="cpu")
    assert bool(unit.initial.any()), "the canonical row cut carries actual nonzero history"
    codes, scales = decode_wire_codes(unit)
    assert torch.equal(codes, reference["weight_packed"])
    assert torch.equal(scales, reference["weight_scale"].view(torch.uint8))


@pytest.mark.parametrize("structure", [STRUCTURE_ROUTED_MOE, STRUCTURE_DENSE])
def test_actual_row_cut_keeps_incoming_history(structure):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.kernel_a4_wire import decode_wire_codes
    from tessera.slicing import slice_unit
    from tessera.stock import materialize_stock
    from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact
    grid = grid_for_name("E2M1x2")
    recipe = wire_recipe(grid, 895)
    source = (torch.randn(64, 256, generator=torch.Generator().manual_seed(13)) * 0.04).to(torch.bfloat16)
    encoded = encode_linear(source, grid=grid, q256=895, body=recipe.body,
        span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
        window_seed=recipe.window_seed)
    parent = parse_unit_artifact(encoded.blob, device="cpu")
    shard = slice_unit(parent, rows=(32, 64))
    _, _, blob = build_unit_artifact(shard, "history", parent.forests, 895 * grid.arity, parent.code)
    parsed = parse_unit_artifact(blob, device="cpu")
    reference = materialize_stock(parsed.unit, parsed.forests, parsed.code)
    unit = prepare_a4_wire_compact(parse_compact_wire(blob, device="cpu"), device="cpu")
    assert bool(unit.initial.any()), "the canonical row cut carries actual nonzero history"
    codes, scales = decode_wire_codes(unit)
    assert torch.equal(codes, reference["weight_packed"])
    assert torch.equal(scales, reference["weight_scale"].view(torch.uint8))


@pytest.mark.parametrize("mode", ["1", "0"])
def test_actual_serialized_profiles_require_equal_current_expert_label_tables(mode, monkeypatch):
    from tessera.compact_prep import prepare_a4_wire_compact
    from tessera.errors import GrammarError
    from tessera.kernel_a4_wire import PreparedA4Wire, decode_wire_codes
    from tessera.stock import materialize_stock
    from tessera.trellis import ConvCode
    from tessera.unit_artifact import parse_unit_artifact
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", mode)
    grid = grid_for_name("E2M1x2")
    recipe = TCQ_RECIPE
    source = (torch.randn(64, 256, generator=torch.Generator().manual_seed(27)) * 0.04).to(torch.bfloat16)
    units = []
    for code in (ConvCode(memory=3), ConvCode(memory=3, generators=(0o5, 0o7))):
        encoded = encode_linear(source, grid=grid, q256=895, code=code, body=recipe.body,
            span=recipe.span, scale_plane=recipe.scale_plane)
        parsed = parse_unit_artifact(encoded.blob, device="cpu")
        reference = materialize_stock(parsed.unit, parsed.forests, parsed.code)
        unit = prepare_a4_wire_compact(parse_compact_wire(encoded.blob, device="cpu"), device="cpu")
        codes, scales = decode_wire_codes(unit)
        assert torch.equal(codes, reference["weight_packed"])
        assert torch.equal(scales, reference["weight_scale"].view(torch.uint8))
        units.append(unit)
    assert units[0].memory == units[1].memory
    assert units[0].layout == units[1].layout
    assert not torch.equal(units[0].labels, units[1].labels)
    with pytest.raises(GrammarError, match="current TCQ label tables"):
        PreparedA4Wire(units, torch.tensor(896.0, dtype=torch.float32))



def _load_geometry_adapter():
    """Import the measurement adapter file without adding packages."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[1] / "experiments" / "t4_code" / "bench_geometry_e2m1.py"
    spec = importlib.util.spec_from_file_location("bench_geometry_e2m1_bound", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_rounding_envelope_uses_full_ulp_and_rejects_corruption():
    """A synthetic cancellation residual exercises the actual production gate.

    This is a bound-policy control, not a claim that a GPU produced the value.
    The initial RN-only coefficient rejects the first residual; corruption
    outside the conservative envelope must still be rejected.
    """
    adapter = _load_geometry_adapter()
    expected = torch.zeros(1, 1, dtype=torch.float32)
    adapter.check_packed_fp4_arithmetic(
        torch.full_like(expected, 2.0**-14), expected, 1.0, k=256)
    with pytest.raises(AssertionError):
        adapter.check_packed_fp4_arithmetic(
            torch.full_like(expected, 2.0**-8), expected, 1.0, k=256)



def test_diagnostic_pass_does_not_certify_unspecified_native_arithmetic():
    adapter = _load_geometry_adapter()
    output = torch.zeros(1, 1, dtype=torch.float32)
    receipt = adapter.check_packed_fp4_arithmetic(output, output, 1.0, k=256)
    assert receipt["status"] == "conditional_diagnostic_only"
    assert receipt["native_arithmetic_qualified"] is False


def test_arithmetic_gate_compares_the_actual_float32_values_without_rounding_the_difference():
    adapter = _load_geometry_adapter()
    # Float32 subtraction loses 2^-25. Put the allowance halfway between
    # that rounded difference (one) and the actual difference (one + 2^-25).
    _, unit_receipt = adapter.derive_packed_fp4_arithmetic_bound(1.0, k=256)
    magnitude = (1.0 + 2.0**-26) / unit_receipt["coefficient"]
    with pytest.raises(AssertionError):
        adapter.check_packed_fp4_arithmetic(
            torch.ones(1, 1, dtype=torch.float32),
            torch.full((1, 1), -2.0**-25, dtype=torch.float32), magnitude, k=256)


def test_arithmetic_gate_refuses_outputs_outside_the_float32_contract():
    adapter = _load_geometry_adapter()
    output = torch.zeros(1, 1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float32 native and reference"):
        adapter.check_packed_fp4_arithmetic(output, output, 1.0, k=256)


def test_operand_magnitude_does_not_round_below_the_exact_contraction():
    adapter = _load_geometry_adapter()
    actual = adapter.dense_packed_fp4_operand_magnitude(
        torch.tensor([[1.0, 2.0**-25]], dtype=torch.float32),
        torch.ones(1, 2, dtype=torch.float32))
    # Both terms and this exact sum fit float64. The old float32 matmul
    # returns one, losing the second term before it prices the allowance.
    assert actual >= 1.0 + 2.0**-25


def test_arithmetic_gate_refuses_a_contraction_outside_the_gamma_domain():
    adapter = _load_geometry_adapter()
    expected = torch.zeros(1, 1, dtype=torch.float32)
    k = int(1.0 / torch.finfo(torch.float32).eps) // 2
    with pytest.raises(ValueError, match=r"steps \* epsilon below one"):
        adapter.check_packed_fp4_arithmetic(expected, expected, 1.0, k=k)


def test_equal_infinities_do_not_pass_the_arithmetic_gate():
    adapter = _load_geometry_adapter()
    overflow = torch.full((1, 1), float("inf"), dtype=torch.float32)
    with pytest.raises(ValueError, match="finite native and reference"):
        adapter.check_packed_fp4_arithmetic(overflow, overflow, 1.0, k=256)


def test_old_fixed_allowance_under_bounds_cancellation_heavy_magnitudes():
    """The production gate allows a residual relative to the operand sum."""
    adapter = _load_geometry_adapter()
    expected = torch.zeros(1, 64)
    adapter.check_packed_fp4_arithmetic(torch.full_like(expected, 1e-4), expected, 10.0, k=256)


def test_old_fixed_allowance_over_bounds_small_magnitudes():
    """The production gate refuses corruption even when outputs are tiny."""
    adapter = _load_geometry_adapter()
    expected = torch.zeros(1, 64)
    with pytest.raises(AssertionError):
        adapter.check_packed_fp4_arithmetic(torch.full_like(expected, 1e-6), expected, 1e-4, k=256)


@pytest.mark.parametrize("k", [1, 16, 64, 129, 255, 257])
def test_bound_refuses_lengths_outside_the_actual_packed_reader(k):
    adapter = _load_geometry_adapter()
    with pytest.raises(ValueError, match="multiple of 128"):
        adapter.derive_packed_fp4_arithmetic_bound(1.0, k=k)


@pytest.mark.parametrize("steps,epsilon", [
    (-1, 2.0**-23), (True, 2.0**-23), (0.5, 2.0**-23),
    (1, 0.0), (1, -2.0**-23), (1, float("nan")),
    (1, float("inf")), (1, 1.0),
])
def test_gamma_refuses_invalid_operation_counts_and_precision(steps, epsilon):
    adapter = _load_geometry_adapter()
    with pytest.raises(ValueError):
        adapter._rounding_gamma(steps, epsilon)


def test_actual_bound_api_smoke_retains_precision_and_native_assumptions():
    import json
    adapter = _load_geometry_adapter()
    for k in (128, 256, 1024, 1536, 4096):
        output = torch.zeros(1, 1, dtype=torch.float32)
        receipt = adapter.check_packed_fp4_arithmetic(output, output, 1.0, k=k)
        assert receipt["u_fp32"] == 2.0**-24
        assert receipt["epsilon_fp32"] == 2.0**-23
        assert receipt["packed_reader_k_tiles"] == k // 128
        assert receipt["native_steps"] == 2 * k + 3
        assert receipt["reference_steps"] == 2 * k + 2
        assert receipt["arithmetic_qualified"] is False
        assert receipt["native_arithmetic_qualified"] is False
        assert receipt["intermediate_domain_established"] is False
        assert receipt["reference_rounding"].startswith("ASSUMPTION:")
        assert receipt["magnitude_rounding"].startswith("ASSUMPTION:")
        print(json.dumps({"actual_bound_api_smoke": receipt}, sort_keys=True))


def test_bound_uses_the_last_aligned_gamma_length_and_exact_zero():
    adapter = _load_geometry_adapter()
    last = (2**22 - 2) // 128 * 128
    tolerances, receipt = adapter.derive_packed_fp4_arithmetic_bound(0.0, k=last)
    assert tolerances == {"atol": 0.0, "rtol": 0.0}
    assert receipt["native_steps"] * receipt["epsilon_fp32"] < 1
    with pytest.raises(ValueError, match=r"steps \* epsilon below one"):
        adapter.derive_packed_fp4_arithmetic_bound(0.0, k=last + 128)


def test_subnormal_output_diagnostic_does_not_establish_the_intermediate_domain():
    adapter = _load_geometry_adapter()
    subnormal = torch.tensor([[2.0**-149]], dtype=torch.float32)
    receipt = adapter.check_packed_fp4_arithmetic(subnormal, subnormal, 1.0, k=128)
    assert receipt["arithmetic_qualified"] is False
    assert receipt["intermediate_domain_established"] is False


def test_family_catalog_enumerates_every_serializable_e2m1_rung():
    adapter = _load_geometry_adapter()
    grids = [g for g in SERIALISABLE_GRIDS.values() if g.name.startswith("E2M1")]
    result = adapter.catalog()["families"]
    assert len(result) == len(grids)
    for grid in grids:
        family = result[f"TESSERA_E2M1_K{grid.arity}"]
        low = Fraction(256, grid.arity)
        high = Fraction(body_rate_cap(wire_recipe(grid).body, grid) * 256, grid.arity)
        assert low.denominator == high.denominator == 1
        assert [r["q256"] for r in family["rungs"]] == list(range(int(low), int(high) + 1))
        for row in family["rungs"]:
            q = row["q256"]
            assert row["research_recipe"] == wire_recipe(grid, q).to_config()
            assert row["served_recipes"]["routed"] == served_recipe(grid, q, STRUCTURE_ROUTED_MOE).to_config()
            assert row["served_recipes"]["dense"] == served_recipe(grid, q, STRUCTURE_DENSE).to_config()


def test_served_window_refusals_are_actual_preparer_refusals():
    adapter = _load_geometry_adapter()
    grid = grid_for_name("E2M1x2")
    source = torch.linspace(-0.2, 0.2, 32 * 256).reshape(32, 256).to(torch.bfloat16)
    for q, kind in ((641, "routed"), (640, "dense")):
        structure = STRUCTURE_ROUTED_MOE if kind == "routed" else STRUCTURE_DENSE
        recipe = served_recipe(grid, q, structure)
        encoded = encode_linear(source, grid=grid, q256=q, **adapter.recipe_kwargs(recipe))
        wire = parse_compact_wire(encoded.blob, device="cpu")
        refusal = adapter.owner_refusal(grid, q, kind)
        with pytest.raises(GrammarError) as caught:
            prepare_span2_compact(wire, device="cpu")
        assert refusal["reason"] in str(caught.value)
        assert refusal["owner"] == "tessera.compact_prep.prepare_span2_compact"
        assert adapter.exact_bits(grid, q, 32, 256, recipe) == encoded.exact_bytes * 8


def test_scalar_is_not_silently_sent_to_tuple_reader():
    from tessera.kernel_a4 import build_code_nibbles
    adapter = _load_geometry_adapter()
    grid = grid_for_name("E2M1")
    lo, hi = adapter.bounds(grid)
    for q in (lo, hi):
        refusal = adapter.owner_refusal(grid, q, "routed")
        assert refusal["owner"] == "tessera.kernel_a4.build_code_nibbles"
        with pytest.raises(GrammarError, match="defined for arity 2"):
            build_code_nibbles(torch.zeros(8, dtype=torch.uint8), points=2, arity=grid.arity)


def test_served_tuple_recipes_refuse_the_span2_tcq_preparer():
    adapter = _load_geometry_adapter()
    grid = grid_for_name("E2M1x2")
    lo, hi = adapter.bounds(grid)
    for q in range(lo, hi + 1):
        for kind, structure in (("routed", STRUCTURE_ROUTED_MOE), ("dense", STRUCTURE_DENSE)):
            recipe = served_recipe(grid, q, structure)
            assert recipe.body is BodyKind.WINDOW
            refusal = adapter.owner_refusal(grid, q, kind)
            assert refusal["owner"] == "tessera.compact_prep.prepare_span2_compact"
            assert refusal["actual_window_bits"] == recipe.window_bits



@pytest.mark.parametrize("strided", ["expert_offsets", "route_ids"])
def test_prepared_dispatch_requires_contiguous_indices(monkeypatch, strided):
    from tessera import kernel_a4_wire as wire

    plane = torch.zeros(16, dtype=torch.uint8)
    unit = wire.A4WireUnit(plane, plane, plane, plane, plane, plane, plane, plane, plane,
                           64, 128, 6, 14, "window", 1.0, {})
    prepared = wire.PreparedA4Wire([unit], torch.ones(1))
    monkeypatch.setattr(wire, "require_native_fp4_mma", lambda *args: None)
    def quantize(*args):
        pytest.fail("accepted a strided dispatch for a unit-stride kernel")
    monkeypatch.setattr(wire, "a4_quantize_activation", quantize)
    indices = dict(expert_offsets=torch.tensor([0, 2], dtype=torch.int32),
                   route_ids=torch.tensor([0, 1], dtype=torch.int32))
    indices[strided] = indices[strided].repeat_interleave(2)[::2]
    with pytest.raises(GrammarError, match="contiguous"):
        prepared(torch.zeros((2, 128), dtype=torch.bfloat16), **indices, num_routes=2)


def _lower_a4_ttir(kernel, types, const):
    """Lower an A4 Triton kernel to public-function TTIR on CPU and map argument names."""
    import re
    from importlib import import_module
    from tessera import kernel_a4 as a4

    name = a4.native_fp4_backend()
    if name is None:
        pytest.skip("Triton required for CPU TTIR lowering")
    compiler = import_module(f"{name}.compiler")
    ir = import_module(f"{name}._C.libtriton").ir
    target = import_module(f"{name}.backends.compiler").GPUTarget("cuda", 120, 32)
    backend = compiler.make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    pointers = iter(types.split())
    signature = {k: "constexpr" if k in const else next(pointers, "i32") for k in kernel.arg_names}
    source = compiler.ASTSource(kernel, signature, const)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)
    assert module.verify()
    text = str(module).split("tt.func private", 1)[0]
    args = re.findall(r"(%[\w.-]+): ", text.split("tt.func public", 1)[1].split("\n", 1)[0])
    names = dict(zip((k for k in signature if k not in const), args, strict=True))
    return text, names


def _ttir_defs(text):
    import re

    defs = {}
    for line in text.splitlines():
        match = re.match(r"\s*(%[\w.-]+)\s*=\s*([\w.]+)\s+(.*)", line)
        if not match:
            continue
        lhs, op, rest = match.group(1), match.group(2), match.group(3).split(" loc(", 1)[0]
        body, _, typ = rest.partition(" : ")
        defs[lhs] = (op, re.findall(r"%[\w.-]+", body), typ.strip())
    return defs


def _ttir_ptr_root(defs, value):
    seen = set()
    while value in defs and value not in seen:
        seen.add(value)
        op, ops, _ = defs[value]
        if op in ("tt.splat", "tt.addptr", "tt.broadcast", "tt.expand_dims") and ops:
            value = ops[0]
        else:
            break
    return value


def _ttir_ancestors(defs, roots):
    seen = set()
    stack = list(roots)
    while stack:
        val = stack.pop()
        if val in seen:
            continue
        seen.add(val)
        if val in defs:
            stack.extend(defs[val][1])
    return seen


def _is_i64_type(typ):
    return bool(typ) and typ.strip().rstrip(">").endswith("i64")


@pytest.fixture(scope="module")
def a4_pointer_products(request):
    """Read the index products that feed each kernel's pointer additions in TTIR."""
    import re
    from tessera import kernel_a4 as a4, kernel_a4_wire as wire

    kernels = {
        "dense": (a4._a4_span2_gemm_kernel, "*u8 *u8 *u8 *u8 *u8 *u8 *u8 *i32 *u8 *fp32 *fp32"),
        "grouped": (a4._a4_span2_grouped_kernel,
                    "*u8 *u8 *i32 *i32 *u8 *u8 *u8 *u8 *u8 *i32 *u8 *fp32 *fp32"),
        "wire": (wire._a4_wire_gemm_kernel,
                 "*u8 *u8 *u8 *i64 *u8 *i32 *u8 *i32 *i32 *u8 *u8 *fp32 *i32 *i32 *fp32"),
    }
    kernel, types = kernels[request.param]
    const = dict(MEMORY=6, BK=128, BM=64, BN=64)
    const.update(dict(L=14, WINDOW=True, GROUPED=True) if request.param == "wire" else dict(PAD=8, RATE=7))
    text, names = _lower_a4_ttir(kernel, types, const)
    products = dict(re.findall(r"(%[\w.-]+) = arith\.muli .*? : (\S+)", text))
    splats = dict(re.findall(r"(%[\w.-]+) = tt\.splat (%[\w.-]+) :", text))
    additions = re.findall(r"tt\.addptr (%[\w.-]+), (%[\w.-]+) :", text)

    def check(pointer):
        operands = [products.get(offset) for base, offset in additions if splats.get(base, base) == names[pointer]]
        assert operands and all(t and t.rstrip(">").endswith("i64") for t in operands), (pointer, operands)

    return request.param, check


@pytest.mark.parametrize("a4_pointer_products", ["grouped", "wire"], indirect=True)
def test_a4_expert_base_products(a4_pointer_products):
    kind, check = a4_pointer_products
    planes = {"grouped": ("select_ptr", "label_ptr", "point_ptr", "nibbles_ptr",
              "lut_ptr", "label_lut_ptr", "code_ptr"), "wire": ("body", "codes", "initial", "nibbles", "lut")}
    for plane in planes[kind]:
        check(plane)


@pytest.mark.parametrize("a4_pointer_products", ["dense", "grouped", "wire"], indirect=True)
def test_a4_output_row_products(a4_pointer_products):
    kind, check = a4_pointer_products
    check({"dense": "out_ptr", "grouped": "partial_ptr", "wire": "out"}[kind])


@pytest.mark.parametrize("a4_pointer_products", ["dense", "grouped", "wire"], indirect=True)
def test_a4_activation_row_products(a4_pointer_products):
    kind, check = a4_pointer_products
    for plane in (("a", "sa") if kind == "wire" else ("a_ptr", "a_scale_ptr")):
        check(plane)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("window", [True, False])
def test_a4_wire_gemm_scale_index_uses_int64_products(grouped, window):
    """_a4_wire_gemm_kernel's scale-nibble address widens its group*rows product to int64."""
    from tessera import kernel_a4_wire as wire

    types = "*u8 *u8 *u8 *i64 *i32 *i64 *u8 *i32 *i32 *u8 *u8 *fp32 *i32 *i32 *fp32"
    const = dict(MEMORY=6, L=14, WINDOW=window, GROUPED=grouped, BK=128, BM=64, BN=64)
    text, names = _lower_a4_ttir(wire._a4_wire_gemm_kernel, types, const)
    defs = _ttir_defs(text)
    nib_adds = [
        (lhs, ops[1], typ.split(",")[-1].strip())
        for lhs, (op, ops, typ) in defs.items()
        if op == "tt.addptr" and len(ops) >= 2 and _ttir_ptr_root(defs, ops[0]) == names["nibbles"]
    ]
    assert len(nib_adds) >= (2 if grouped else 1), nib_adds
    narrow_add = [(lhs, off_typ) for lhs, _off, off_typ in nib_adds if not _is_i64_type(off_typ)]
    assert not narrow_add, f"narrow nibbles addptr offsets: {narrow_add}"

    anc = _ttir_ancestors(defs, [off for _lhs, off, _typ in nib_adds])
    row_mulis = [
        (lhs, defs[lhs][2])
        for lhs in anc
        if lhs in defs and defs[lhs][0] == "arith.muli"
        and names["rows"] in _ttir_ancestors(defs, [lhs])
    ]
    assert row_mulis, "expected group*rows product feeding nibbles pointer"
    narrow_muli = [(lhs, typ) for lhs, typ in row_mulis if not _is_i64_type(typ)]
    assert not narrow_muli, f"narrow scale index products: {narrow_muli}"


@pytest.mark.parametrize("window", [True, False])
def test_wire_dump_kernel_index_and_bounds_use_int64_products(window):
    """_wire_dump_kernel widens element index, live/scale bounds, and nibble index to int64."""
    from tessera import kernel_a4_wire as wire

    types = "*u8 *i64 *i32 *i64 *u8 *i32 *i32 *u8 *u8 *u8 *u8"
    const = dict(MEMORY=6, L=14, WINDOW=window, BLOCK=128)
    text, names = _lower_a4_ttir(wire._wire_dump_kernel, types, const)
    defs = _ttir_defs(text)

    for pointer in ("out", "scales", "nibbles"):
        adds = [
            (lhs, ops[1], typ.split(",")[-1].strip())
            for lhs, (op, ops, typ) in defs.items()
            if op == "tt.addptr" and len(ops) >= 2 and _ttir_ptr_root(defs, ops[0]) == names[pointer]
        ]
        assert adds, f"missing addptr for {pointer}"
        narrow_add = [(lhs, off_typ) for lhs, _off, off_typ in adds if not _is_i64_type(off_typ)]
        assert not narrow_add, f"narrow {pointer} addptr offsets: {narrow_add}"
        anc = _ttir_ancestors(defs, [off for _lhs, off, _typ in adds])
        mulis = [(lhs, defs[lhs][2]) for lhs in anc if lhs in defs and defs[lhs][0] == "arith.muli"]
        assert mulis, f"expected index product feeding {pointer}"
        narrow_muli = [(lhs, typ) for lhs, typ in mulis if not _is_i64_type(typ)]
        assert not narrow_muli, f"narrow index products feeding {pointer}: {narrow_muli}"

    bound_cmps = [
        (lhs, ops, typ)
        for lhs, (op, ops, typ) in defs.items()
        if op == "arith.cmpi"
        and {names["rows"], names["cols"]} <= _ttir_ancestors(defs, [lhs])
    ]
    assert len(bound_cmps) >= 2, f"expected live and slive bounds: {bound_cmps}"
    narrow_cmp = [(lhs, typ) for lhs, _ops, typ in bound_cmps if not _is_i64_type(typ)]
    assert not narrow_cmp, f"narrow dump bound comparisons: {narrow_cmp}"
    bound_anc = _ttir_ancestors(defs, [lhs for lhs, _ops, _typ in bound_cmps])
    bound_mulis = [
        (lhs, defs[lhs][2])
        for lhs in bound_anc
        if lhs in defs and defs[lhs][0] == "arith.muli"
        and names["rows"] in _ttir_ancestors(defs, [lhs])
    ]
    assert len(bound_mulis) >= 2, f"expected rows*(cols//2) and rows*(cols//16) products: {bound_mulis}"
    narrow_bound = [(lhs, typ) for lhs, typ in bound_mulis if not _is_i64_type(typ)]
    assert not narrow_bound, f"narrow dump bound products: {narrow_bound}"
