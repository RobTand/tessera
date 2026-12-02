"""Shared fixtures for dense fused window tests."""
import pytest
from tessera import window_gemm as wg                     # noqa: E402
import fused_bound as fb                                  # noqa: E402
from window_gemm_grouped_support import Expert  # noqa: E402
# One role: two 128-row N blocks, eight 32-column K steps (split-K up to 8).
ROWS, COLS = 256, 256


def _role(family, *, rows=ROWS, cols=COLS, seed=700, init=None, rates=None,
          quantizer="native"):
    """One dense role at rate 4 (unless ``rates``), as the Triton lane freezes
    it: the definition-side ``Expert`` and its ``PreparedWindowGemm``."""
    expert = Expert(rows, cols, rates or (4,) * cols, seed, family=family, init=init)
    bundle = wg.prepare_window_gemm(
        expert.unit, block_m=64, block_n=64, block_k=64,
        quantizer=quantizer if family == "e4m3" else None)
    return expert, bundle


def _a64(family, xq, a):
    """The scaled fp64 A operand: ``xq * a_scale`` for E4M3, the bf16 x for value."""
    return xq.double() * a.double()[:, None] if family == "e4m3" else xq.double()


def _bound(expert, family, xq, a, s):
    """Return the FP64 reference and dtype-derived error bound for a K split."""
    return fb.dense_bound(family, _a64(family, xq, a), fb.fp64_weight(expert, family),
                          expert.cols, s)


def _within(fused, oracle, what, *, triton=None):
    """``fused`` within the derived bound of the fp64 reference per element
    and, given the ``triton`` lane's output over the same wire (one pass,
    ``S = 1``: its bound is at most the fused one), within twice the bound of
    it -- both lanes sit inside the bound.  Prints the worst ratios."""
    r, bound = oracle
    ratio = fb.check_within(fused, r, bound, f"{what}: fused vs the fp64 reference")
    line = f"DENSE-BOUND {what} fused/bound={ratio:.4f}"
    if triton is not None:
        t_ratio = fb.check_within(triton, r, bound, f"{what}: Triton vs the fp64 reference")
        pair = fb.check_within(fused, triton.double(), bound, f"{what}: fused vs Triton", scale=2.0)
        line += f" triton/bound={t_ratio:.4f} pair/(2*bound)={pair:.4f}"
    print(line)
    return ratio


def _tessera():
    return (pytest.importorskip("tessera.fused"), pytest.importorskip("tessera.export"),
            pytest.importorskip("tessera.stock"), pytest.importorskip("tessera.decode"),
            pytest.importorskip("tessera.alphabet"))


def _scheme(family, rows, cols, roles, wire_bytes, q256=1024):
    from tessera.serving.scheme import TESSERA_BF16, TESSERA_FP8

    e4m3 = family == "e4m3"
    return {"family": TESSERA_FP8 if e4m3 else TESSERA_BF16, "grid": "E4M3" if e4m3 else "BF16",
            "body": "WINDOW", "plane": "CHANNEL", "q256": q256, "rows": rows, "columns": cols,
            "wire_bytes": wire_bytes, "roles": [[n, r] for n, r in roles]}


def _whole_plan(declared):
    from tessera.serving.sharding import plan_shard

    roles = [(str(n), int(r)) for n, r in declared["roles"]]
    columns = int(declared["columns"])
    rows = sum(r for _, r in roles)
    return plan_shard("test", roles=roles, columns=columns,
                      out_partitions=[r for _, r in roles], in_size=columns,
                      tp_rank=0, tp_size=1, input_size=columns, output_size=rows)


def _module(blob, scheme):
    from tessera.serving.native_window import prepare_dense_native_module
    from tessera.serving.scheme import parse_compact_blob_for_scheme, validate_tessera_scheme

    declared = validate_tessera_scheme(scheme, "test")
    compact = parse_compact_blob_for_scheme(blob, scheme, "test", device="cuda")
    return prepare_dense_native_module(compact, _whole_plan(declared),
                                       family=scheme["family"], device="cuda")
