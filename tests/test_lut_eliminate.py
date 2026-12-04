"""The fused LUT elimination keeps the entries the reference elimination keeps.

``lut_fused.eliminate_fused`` runs every round of ``_fit_lut``'s greedy
backward elimination in one launch, over the targets sorted once so that each
entry owns one run of them.  Its per-target term and its ``argmin`` are the
reference's; its per-entry sum has an order of its own, because the reference's
``index_add_`` is atomic on CUDA and has none.

- On the CPU, under the Triton interpreter, every decision the kernel makes --
  the sorted runs, the split of a dropped entry's targets, the neighbours'
  re-sums, the first-least drop -- is held to the reference on the CPU, inside
  real ``_fit_lut`` brackets.  The interpreter proves the control flow and the
  decisions, not NVPTX rounding.
- On CUDA, the kernel against the reference on the device, where the targets
  make every loss an exact float and so the order cannot matter, and the
  reference against itself, which is the race the fused order removes.
"""
import json
import subprocess
import sys

import pytest
import torch
from child_env import child_env

import tessera.encode as enc
from tessera.lut_fused import eliminate_fused, fused_available, lut_eliminate_refusal

cuda = pytest.mark.skipif(not fused_available(),
                          reason="the fused LUT elimination is a CUDA path and needs triton")

# The child replaces ``_mul``'s inline asm, which the interpreter cannot run, with the
# plain multiply it stands for, then fits each case with the reference elimination and
# the fused kernel side by side on the same arguments.
_INTERPRETED = r'''
import json
import sys

import torch
import triton
import triton.language as tl  # noqa: F401 -- the interpreter requires it in a kernel's globals

import tessera.encode as enc
import tessera.lut_fused as lf


@triton.jit
def _mul(a, b):
    return a * b


lf._build_mul = lambda: _mul


def lift(fn):
    """The interpreter runs a kernel's source in its module's globals, not its closure."""
    fn = getattr(fn, "fn", fn)
    if not hasattr(fn, "__code__"):
        return
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        if not hasattr(lf, name):
            setattr(lf, name, cell.cell_contents)
            lift(cell.cell_contents)


lift(lf._kernels().eliminate)
real = enc._lut_eliminate_reference
dispatch = enc._lut_eliminate
seen, admitted = [], []


def spy(s, w, table, entries, ordered):
    admitted.append(ordered)
    return dispatch(s, w, table, entries, ordered)


enc._lut_eliminate = spy


def both(s, w, table, entries):
    want = real(s, w, table, entries)
    got = lf.eliminate_fused(s, w, table, entries)
    seen.append({"n": s.numel(), "bracket": table.numel(), "entries": entries,
                 "want": want.tolist(), "got": got.tolist(), "admitted": admitted[-1]})
    return want


enc._lut_eliminate_reference = both
for n, dist, entries, seed in json.loads(sys.argv[1]):
    g = torch.Generator().manual_seed(seed)
    if dist == "halves":
        t = torch.exp(torch.randn(n, generator=g) * 0.7)
        w = torch.exp(torch.randn(n, generator=g) * 1.2)
    elif dist == "wide":
        t = torch.exp(torch.randn(n, generator=g) * 2.0)
        w = torch.rand(n, generator=g) * 50 + 1e-3
    elif dist == "lattice":
        t = torch.randint(1, 200, (n,), generator=g).float() / 32
        w = torch.randint(1, 4, (n,), generator=g).float()
    elif dist == "dead":
        t = torch.exp(torch.randn(n, generator=g) * 0.7)
        w = torch.exp(torch.randn(n, generator=g))
        w = torch.where(torch.rand(n, generator=g) < 0.25, torch.zeros_like(w), w)
    elif dist == "flat":        # every target at one midpoint of the grid
        t = torch.full((n,), 3.125)
        w = torch.ones(n)
    else:                       # "clipped" / "sunk": a target far above / below the grid
        t = torch.exp(torch.randn(n, generator=g) * 0.7)
        t[0] = 2.0 ** 40 if dist == "clipped" else -(2.0 ** 40)
        w = torch.exp(torch.randn(n, generator=g))
    gs = float(2.0 ** (torch.floor(torch.log2(t.max())).item() - 6.0))
    if dist in ("clipped", "sunk"):
        gs = 2.0 ** -6
    enc._fit_lut(t, w, gs, entries, swaps=0)
print(json.dumps(seen))
'''

CASES = [
    (1, "halves", 16, 1), (2, "lattice", 16, 2), (131, "halves", 16, 3),
    (2051, "wide", 16, 4), (4096, "lattice", 16, 5), (4096, "dead", 16, 6),
    (1000, "flat", 16, 7), (20000, "halves", 8, 8), (20000, "lattice", 4, 9),
    (65536, "halves", 16, 10), (65536, "wide", 16, 11), (4096, "clipped", 16, 12),
    (4096, "sunk", 16, 13),
]


def test_the_interpreted_kernel_keeps_what_the_reference_keeps():
    pytest.importorskip("triton")
    env = child_env(TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, "-c", _INTERPRETED, json.dumps(CASES)], env=env,
                          capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, proc.stderr[-4000:]
    seen = json.loads(proc.stdout.splitlines()[-1])
    assert len(seen) == len(CASES), seen
    for case, fit in zip(CASES, seen):
        # A target above the grid can round two entries' distances equal, so the
        # sorted runs are no longer the reference's assignment: refused, not compared.
        assert fit["admitted"] == (case[1] not in ("clipped", "sunk")), (case, fit)
        if fit["admitted"]:
            assert fit["got"] == fit["want"], (case, fit)
    # Only the one- and two-target units have no round to run.
    assert sum(fit["bracket"] > fit["entries"] for fit in seen) >= len(CASES) - 2, seen


def test_refusals_name_their_reason():
    cpu = torch.ones(200)
    assert lut_eliminate_refusal(cpu, cpu, cpu[:20], 16) == "targets are on cpu"
    if not fused_available():
        return
    s = torch.rand(4096, device="cuda") + 1
    grid = enc.e4m3_positive_values("cuda")
    assert "float64" in lut_eliminate_refusal(s.double(), s.double(), grid[40:70], 16)
    assert "not one [n]" in lut_eliminate_refusal(s, s[:-1], grid[40:70], 16)
    assert "one program holds" in lut_eliminate_refusal(s, s, grid[40:50], 16)
    assert lut_eliminate_refusal(s, s, grid[40:70], 16) is None


def _exact_unit(n, seed):
    """Targets on a 1/8 lattice in [1, 8) and unit weights: every loss is an exact float."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.randint(8, 64, (n,), device="cuda", generator=g).float() / 8
    return t, torch.ones(n, device="cuda")


@cuda
@pytest.mark.parametrize("n", [128, 1024, 3000])
def test_the_fused_elimination_is_the_reference_on_exact_losses(n):
    t, w = _exact_unit(n, seed=n)
    grid = enc.e4m3_positive_values("cuda")
    table = grid[(grid >= 1.0) & (grid <= 10.0)]
    # The E4M3 values in [1, 10] are multiples of 2^-3, as the targets are, so every
    # gap is a multiple of 2^-3 no wider than 9, every term a multiple of 2^-6 no
    # larger than 81, and every partial sum a multiple of 2^-6 below 2^18: exact in
    # float32 in any order, which is the claim the comparison stands on.
    assert torch.equal(table * 8, (table * 8).round())
    assert n * 81 < 2 ** 18
    want = enc._lut_eliminate_reference(t, w, table, 16)
    assert torch.equal(eliminate_fused(t, w, table, 16), want)


def test_subnormal_underflow_global_scale_falls_back_to_reference(monkeypatch):
    """A tiny ``global_scale`` that rounds low E4M3 entries into subnormals or
    duplicate zeros violates the strictly-normal spacing guard and must route
    to ``_lut_eliminate_reference`` (never ``eliminate_fused``)."""
    called = []
    real_elim = enc._lut_eliminate

    def spy(s, w, table, entries, ordered):
        called.append(ordered)
        return real_elim(s, w, table, entries, ordered)

    monkeypatch.setattr(enc, "_lut_eliminate", spy)
    gs = float(2.0 ** -145)
    grid = enc.e4m3_positive_values() * gs
    targets = torch.tensor([0.0, float(grid[-1])] * 32, dtype=torch.float32)
    weights = torch.ones_like(targets)
    enc._fit_lut(targets, weights, gs, swaps=0)
    assert called == [False]


@cuda
def test_the_reference_elimination_is_a_race_on_cuda():
    """A measurement, not a gate: how often ``index_add_``'s atomics move a drop.

    Records whether thirty-two reference runs of one LMoE-sized unit agree; the
    fused elimination is one answer by construction.  Never fails on a
    disagreement, which is the finding it exists to report.
    """
    g = torch.Generator(device="cuda").manual_seed(11)
    t = torch.exp(torch.randn(65536, device="cuda", generator=g) * 0.7)
    w = torch.exp(torch.randn(65536, device="cuda", generator=g) * 1.2)
    grid = enc.e4m3_positive_values("cuda") * float(2.0 ** -6)
    table = grid[(grid >= float(t.min()) / 2) & (grid <= float(t.max()) * 2)]
    runs = {tuple(enc._lut_eliminate_reference(t, w, table, 16).tolist()) for _ in range(32)}
    fused = {tuple(eliminate_fused(t, w, table, 16).tolist()) for _ in range(4)}
    print(f"reference tables over 32 runs: {len(runs)}; fused over 4: {len(fused)}")
    assert len(fused) == 1
