"""Shape guards on the kernel lane's wrappers -- the §6 P0-rows8 / P0-colshalf
findings of the 2026-09-02 math audit.

Every GEMV here derives its addressing from two divisibilities the packer
already enforces and the wrappers did not re-state:

* **``cols % half == 0``.**  Six of the seven wrappers that group columns by
  ``half`` computed ``cols // half`` and never checked the remainder.  With
  one the GEMVs cover ``(cols // half) * half`` columns and the rest vanish
  from the dot product silently; the GEMM instead reads scale group
  ``cols // half`` of a ``cols // half``-group plane, which is one past the
  end.  (The audit named five; ``nvfp4_gemv_sliced`` is the sixth.)
* **``rows % 8 == 0``.**  ``tessera_gemv_sliced`` and ``tessera_gemv_wide``
  derive constant sub-byte shifts from a byte-aligned column start
  (``kernel.py`` "with ``rows % 8 == 0`` the point plane is byte-aligned
  outright").  ``tessera_gemm`` says so and checks; those two said so and
  did not.

A third guard is not a divisibility but a length: ``cols`` is the reduction,
so the activation has to hold ``cols`` elements.  Every GEMV loads ``x_ptr +
k`` unmasked in k -- the mask is on the weight tile -- so a shorter vector is
a read past its own storage rather than a shorter dot product, and the
wrappers took one.  (``kernel._dense_activation``, which is also where the
strides of a non-contiguous activation are normalised; that half needs a
launch to observe and lives in ``tests/test_kernel.py``.)

No artifact can encode these shapes -- ``lane_planes.pack_kernel_planes``
refuses ``rows % 8`` and ``pack_scale_nibbles`` cannot reshape a partial
group -- so this is a guard on a hand-built call, not a fix to any bytes.
That is also why it is testable here: the refusal precedes the launch, so it
is reachable with no GPU at all.  The "not over-broad" half of each test says
only that a legal shape gets *past* the guards; what the launch then does
with placeholder planes is not this file's business.
"""

from collections import defaultdict
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: The shape grammar these tests pin lives in ``tessera.kernel``, which imports
#: Triton at module scope.  Triton is a CUDA-only dependency, so on an x86 CI
#: box the import is an *absence*, not a failure -- but at module level it
#: aborts collection for the whole file and the run reports an error where it
#: should report a skip.  Skip here so the same suite is runnable everywhere.
pytest.importorskip("triton", reason="tessera.kernel imports Triton (CUDA-only)")

from tessera import kernel                                             # noqa: E402
from tessera.errors import GrammarError                                # noqa: E402

HALF = 16
#: A column count that is not a whole number of 16-groups, and a row count
#: that does not byte-align a column plane.
BAD_COLS, GOOD_COLS = 1000, 1024
BAD_ROWS, GOOD_ROWS = 1002, 1024


def _u8(n=64):
    return torch.zeros(n, dtype=torch.uint8)


def _f32(n=64):
    return torch.zeros(n, dtype=torch.float32)


def _call(name, rows, cols, x=None, rate=3, memory=6):
    """Invoke one wrapper with placeholder planes at ``(rows, cols)``.

    The tensors are deliberately dummies: every guard under test is a shape
    check on the scalar arguments and fires before a plane is read.

    They are also deliberately **on the CPU**, even when the box has a GPU.
    That is what keeps ``test_a_legal_shape_is_not_refused`` safe: Triton
    refuses a host pointer at launch, so no kernel ever runs against planes
    too small for the declared shape, and no illegal access is left sticky in
    a CUDA context that the rest of the session would inherit.

    ``x`` overrides the activation, always as a vector; the prefill GEMM
    takes it as the one row of a batch, which is the shape *its* guard reads.
    ``rate`` and ``memory`` reach whichever wrappers declare them -- which is
    how ``MEMORY`` and ``POINT_HALVES`` below can be read off the signatures
    instead of listed.
    """
    x = torch.zeros(cols) if x is None else x
    assert not x.is_cuda
    if name == "tessera_gemv_sliced":
        return kernel.tessera_gemv_sliced(
            x, _u8(), _u8(), _f32(), _u8(), 1.0, rows, cols, rate=rate,
            memory=memory, half=HALF)
    if name == "nvfp4_gemv_sliced":
        return kernel.nvfp4_gemv_sliced(x, _u8(), _u8(), 1.0, rows, cols, half=HALF)
    if name == "tessera_gemv_wide":
        return kernel.tessera_gemv_wide(
            x, _u8(), _u8(), _f32(), _u8(), 1.0, rows, cols, rate=rate,
            memory=memory, half=HALF)
    if name == "tessera_gemv_tuple":
        return kernel.tessera_gemv_tuple(
            x, _u8(), _u8(), _u8(), _f32(), _u8(), 1.0, rows, cols, rate, 1,
            memory=memory, half=HALF)
    if name == "tessera_gemv_tuple_span2":
        return kernel.tessera_gemv_tuple_span2(
            x, _u8(), _u8(), _u8(), _u8(), _f32(16), _u8(), _f32(), 1.0,
            rows, cols, rate, 1, memory=memory, half=HALF)
    if name == "tessera_gemv_window":
        return kernel.tessera_gemv_window(
            x, _u8(), torch.zeros(cols, dtype=torch.int64),
            torch.full((cols,), 4, dtype=torch.int32), _f32(1 << 8), _f32(256),
            _u8(), None, 1.0, rows, cols, 8, 1, half=HALF, max_rate=4)
    if name == "tessera_gemm":
        return kernel.tessera_gemm(
            x.reshape(1, -1), _u8(), _u8(), _f32(), _u8(), 1.0, rows, cols,
            rate=rate, memory=memory, half=HALF)
    raise AssertionError(name)


#: Every wrapper whose kernel loops ``for g in range(pid_k, cols // half, ...)``
#: or indexes a ``[cols // half, rows]`` scale plane by ``k // half``.  The
#: audit named five; ``nvfp4_gemv_sliced`` is a sixth it and the verification
#: both missed, and it is the *comparator* arm -- a silently dropped column
#: there does not corrupt a weight, it corrupts a measurement.
GROUPED = [
    "tessera_gemv_sliced",
    "nvfp4_gemv_sliced",
    "tessera_gemv_wide",
    "tessera_gemv_tuple",
    "tessera_gemv_tuple_span2",
    "tessera_gemv_window",
    "tessera_gemm",
]


def _params(name):
    return inspect.signature(getattr(kernel, name)).parameters


#: A wrapper that *exposes* ``memory`` has to *bound* it: the history window
#: comes out of the select plane's ``SELECT_PAD`` lead bits, and a deeper one
#: reads the previous column's last rows as this column's initial state.
#: Read off the signatures rather than listed, so a wrapper joins this guard
#: by declaring the parameter.
MEMORY = [n for n in GROUPED if "memory" in _params(n)]

#: The wrappers that take a scalar ``rate`` *and* an ``arity`` are the k-tuple
#: pair, and they are the two whose point plane is read as two int32 halves.
POINT_HALVES = [n for n in GROUPED if {"rate", "arity"} <= set(_params(n))]

#: The two wrappers whose constant-shift derivation needs a byte-aligned
#: column start.  ``tessera_gemm`` already checks and is the model.
BYTE_ALIGNED = ["tessera_gemv_sliced", "tessera_gemv_wide", "tessera_gemm"]


@pytest.mark.parametrize("name", GROUPED)
def test_a_partial_column_group_is_refused(name):
    """``cols % half`` drops columns or reads past the scale plane."""
    with pytest.raises(GrammarError, match=str(BAD_COLS)):
        _call(name, GOOD_ROWS, BAD_COLS)


@pytest.mark.parametrize("name", BYTE_ALIGNED)
def test_rows_that_do_not_byte_align_a_column_are_refused(name):
    """``rows % 8`` breaks the constant sub-byte shifts the planes assume."""
    with pytest.raises(GrammarError, match=str(BAD_ROWS)):
        _call(name, BAD_ROWS, GOOD_COLS)


#: An activation that is not the reduction's length, and *is* a whole number
#: of column groups, so nothing but the activation check can be what refuses
#: it.
SHORT_COLS = GOOD_COLS - HALF


@pytest.mark.parametrize("name", GROUPED)
def test_an_activation_of_the_wrong_length_is_refused(name):
    """``cols`` is the reduction; the activation has to be that long.

    Every GEMV here loads ``x_ptr + k`` **unmasked** in k -- the mask is on
    the weight tile, not on the activation -- so a shorter vector is a read
    past its own storage, not a shorter dot product.  The prefill GEMM masks
    its k, and refuses the same length through its own ``[M, cols]`` guard;
    both are named refusals quoting the length that came in.
    """
    with pytest.raises(GrammarError, match=str(SHORT_COLS)):
        _call(name, GOOD_ROWS, GOOD_COLS, x=torch.zeros(SHORT_COLS))


@pytest.mark.parametrize("name", MEMORY)
def test_a_history_deeper_than_the_select_pad_is_refused(name):
    """``memory`` is exposed by these wrappers and was bounded by two of them.

    Every one of these kernels reads a column's history as a fixed window
    ending at the current row and beginning ``memory`` bits earlier, out of
    the ``SELECT_PAD`` zero bits the packer writes ahead of each column.  A
    deeper code reaches past the pad into the previous column, and the
    scalar kernels' 16-bit read cannot hold the window either.  Both bounds
    are ``SELECT_PAD``, which is where the number comes from -- not from a
    list of the memories anyone has encoded.
    """
    deep = kernel.SELECT_PAD + 1
    with pytest.raises(GrammarError, match=str(deep)):
        _call(name, GOOD_ROWS, GOOD_COLS, memory=deep)


@pytest.mark.parametrize("name", POINT_HALVES)
def test_a_point_window_wider_than_its_int32_half_is_refused(name):
    """These two read a lane's point bits as two int32 halves.

    A half holds ``vec // 2`` codes of ``rate - 1`` bits and is accumulated a
    byte at a time into an int32, so the widest rate is the one whose half is
    32 bits -- 9 at the pinned ``vec = 8``.  The next odd rate up, 11, is the
    cap of ``tuple_grid(lloyd_max_grid(64), 2)``, a grid the packers and the
    launch guards both accepted: its halves are 40 bits and the first eight
    were shifted out before anything read them.  Both numbers here are
    computed from the extraction, not quoted from that grid.
    """
    vec = 8                          # the width both kernels' shifts cover
    widest = 32 // (vec // 2) + 1    # (vec/2) * (rate-1) <= 32, rate odd
    too_wide = widest + 2
    with pytest.raises(GrammarError, match=str(too_wide)):
        _call(name, GOOD_ROWS, GOOD_COLS, rate=too_wide)
    try:                             # and the widest that fits is not refused
        _call(name, GOOD_ROWS, GOOD_COLS, rate=widest)
    except GrammarError as exc:                # pragma: no cover - the failure
        raise AssertionError(f"rate {widest} was refused: {exc}") from None
    except Exception:
        pass                                   # not a shape refusal; not ours


@pytest.mark.parametrize("name", GROUPED)
def test_a_legal_shape_is_not_refused(name):
    """The guards are not over-broad: a legal shape gets past them.

    What the launch then does is not this test's business -- ``_call``'s
    dummies are host tensors, so the launch never happens on any box -- so
    the assertion is only that a ``GrammarError`` is not what comes back.
    """
    try:
        _call(name, GOOD_ROWS, GOOD_COLS)
    except GrammarError as exc:                # pragma: no cover - the failure
        raise AssertionError(f"a legal shape was refused: {exc}") from None
    except Exception:
        pass                                   # not a shape refusal; not ours


# ---------------------------------------------------------------------------
# The one guard this lane deliberately does NOT have, and the premise it rests on
# ---------------------------------------------------------------------------

def _modules_reaching(target, root=ROOT):
    """Every Python file under ``root`` that imports, launches or loads ``target``, transitively.

    ``tools/bazel/evidence.py`` reads every import, launch and path load in
    the tree so that Bazel gives each test its inputs; the same evidence
    answers who reaches ``tessera.kernel``.  Reading it from there rather
    than restating a list of the module's importers is the point: a list is
    right on the day it is written and silent the day a route grows an import.
    Every Python file counts here, ``tools/bazel/`` included, and so does
    every Python file a module loads by a resolved path, whatever the loader
    is called.
    """
    name = "_kernel_shape_guards_evidence"          # never "evidence": the widened copy must not be importable
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "bazel" / "evidence.py")
    evidence = sys.modules[name] = importlib.util.module_from_spec(spec)  # its dataclasses look the module up here
    try:
        spec.loader.exec_module(evidence)
    finally:
        del sys.modules[name]
    evidence.is_module = lambda path: path.endswith(".py")
    files = []
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if not name.startswith((".", "bazel-", "__pycache__"))]
        files += [os.path.relpath(os.path.join(directory, name), root) for name in names]
    found = evidence.Evidence(root, sorted(files))
    assert target in found.modules, target
    importers = defaultdict(set)
    for module in found.modules:
        loaded = {path for path in found.facts[module].paths if path.endswith(".py")}
        for imported in found.edges(module) | found.programs(module) | loaded:
            importers[imported].add(module)
    seen, pending = {target}, [target]
    while pending:
        for importer in importers[pending.pop()] - seen:
            seen.add(importer)
            pending.append(importer)
    return seen - {target}


def test_the_reach_walk_sees_tools_bazel_and_an_aliased_path_load(tmp_path):
    """The two routes the evidence alone misses: a module under tools/bazel/,
    and a path load through a renamed loader."""
    files = {
        "pyproject.toml": "",
        "src/tessera/__init__.py": "",
        "src/tessera/kernel.py": "",
        "tools/bazel/route.py": "import tessera.kernel\n",
        "tools/loader.py": ("from importlib.util import spec_from_file_location as load_spec\n"
                            "from pathlib import Path\n"
                            "KERNEL = Path(__file__).resolve().parents[1] / 'src' / 'tessera' / 'kernel.py'\n"
                            "load_spec('kernel', KERNEL)\n"),
    }
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    reaching = _modules_reaching("src/tessera/kernel.py", tmp_path)
    assert {"tools/bazel/route.py", "tools/loader.py"} <= reaching, reaching


@pytest.fixture
def bazel_evidence_path(monkeypatch):
    """``tools/bazel`` on ``sys.path`` and ``sys.modules['evidence']`` restored on exit."""
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "bazel"))
    prior = sys.modules.pop("evidence", None)
    yield
    sys.modules.pop("evidence", None)
    if prior is not None:
        sys.modules["evidence"] = prior


@pytest.mark.parametrize("already_imported", [False, True])
def test_the_reach_walk_leaves_the_evidence_module_alone(tmp_path, bazel_evidence_path, already_imported):
    """The walk widens ``is_module`` on its own copy of ``tools/bazel/evidence.py``.

    The copy must never become ``sys.modules['evidence']``: the next test in
    the same worker that imports ``evidence`` would get the widened
    ``is_module`` and the Bazel package map would lose ``tools/bazel`` (#2643).
    """
    if already_imported:
        import evidence as before
        narrow = before.is_module
    (tmp_path / "pyproject.toml").write_text("")
    for path in ("src/tessera/__init__.py", "src/tessera/kernel.py", "tools/bazel/route.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("import tessera.kernel\n" if path.endswith("route.py") else "")
    assert "tools/bazel/route.py" in _modules_reaching("src/tessera/kernel.py", tmp_path)
    import evidence
    if already_imported:
        assert evidence is before and evidence.is_module is narrow
    assert evidence.is_module("tools/bazel/route.py") is False


def test_the_prefill_gemm_copies_a_strided_activation_and_is_off_the_served_path():
    """``tessera_gemm`` *copies* a non-contiguous ``x`` rather than refusing it.

    A silent copy is a hidden allocation -- memory and bandwidth the pricing
    never sees -- which is exactly why the SERVED lanes may not hide one from
    the caller and why the choice was flagged when #238 introduced it.  The
    copy is kept because this wrapper is not on that path: ``tessera.kernel``
    is the oracle side of the NVFP4 port (``serving/ext.py``: "no
    tile-language kernel appears on the serving path ... nothing here imports
    it"), its callers are the prefill benchmark and these tests, and every
    one of them hands it a fresh contiguous batch, so the copy costs nobody
    anything and a refusal would only move the same ``contiguous()`` into the
    caller.  Three things make that a decision rather than an accident:

    * the premise is pinned from the repository's own import graph -- no
      module under ``src/`` or ``tools/`` reaches ``tessera.kernel``, so the
      day a route or the encoder does, this test names it and the copy has to
      become a refusal (or the caller has to pass contiguous tensors);
    * a strided batch of the right shape is *not* refused by name -- it gets
      past the guards to the launch, the same way ``test_a_legal_shape_is_not_
      refused`` reads the other guards' "not over-broad" half (the launch's
      own answer is ``tests/test_kernel.py``'s, on a device);
    * the wrapper says so where a caller reads it, in its docstring.
    """
    on_a_lane = sorted(path for path in _modules_reaching("src/tessera/kernel.py")
                       if path.startswith(("src/", "tools/")))
    assert not on_a_lane, (
        f"{on_a_lane} reach tessera.kernel from the library or its tools: the "
        "prefill GEMM's silent contiguous() copy of a strided activation was "
        "accepted because nothing priced or served calls it. Now something does, "
        "so refuse the stride by name at the wrapper or make that caller pass a "
        "contiguous activation -- a hidden copy on a served path is a cost the "
        "pricing does not see")

    backing = torch.zeros(3, 2 * GOOD_COLS)
    strided = backing[:, ::2]
    assert tuple(strided.shape) == (3, GOOD_COLS) and not strided.is_contiguous()
    try:
        kernel.tessera_gemm(strided, _u8(), _u8(), _f32(), _u8(), 1.0,
                            GOOD_ROWS, GOOD_COLS, half=HALF)
    except GrammarError as exc:                # pragma: no cover - the failure
        raise AssertionError(f"a strided activation was refused: {exc}") from None
    except Exception:
        pass                                   # the launch, on a host tensor; not ours

    doc = inspect.getdoc(kernel.tessera_gemm) or ""
    assert "contiguous" in doc and "cop" in doc, (
        "the copy is a documented convenience or it is a hidden one; "
        "tessera_gemm's docstring must say a non-contiguous x is copied")


LAST_BYTE_READERS = ("dequant", "sliced", "wide", "gemm")


@pytest.fixture(scope="module")
def last_byte_failures():
    import json
    import subprocess

    # Interpreter mode affects the Triton module for the lifetime of the process,
    # so one interpreted process checks every reader and reports each one.
    out = subprocess.run([sys.executable, "-c",
                          "import json, runpy, sys; print(json.dumps("
                          "runpy.run_path(sys.argv[1])['_check_last_bytes'](sys.argv[2:])))",
                          __file__, *LAST_BYTE_READERS], env={**os.environ, "TRITON_INTERPRET": "1"},
                         check=True, stdout=subprocess.PIPE, text=True).stdout
    return json.loads(out.splitlines()[-1])


@pytest.mark.parametrize("reader", LAST_BYTE_READERS)
def test_packed_fields_at_the_last_byte(reader, last_byte_failures):
    assert last_byte_failures[reader] is None, last_byte_failures[reader]


def _check_last_bytes(readers):
    """``reader -> None`` or its failure; each reader runs on the unwrapped load."""
    from triton.runtime.interpreter import _interpreter

    failures, load = {}, _interpreter.load
    for reader in readers:
        try:
            _check_last_byte(reader)
            failures[reader] = None
        except Exception as exc:
            failures[reader] = f"{type(exc).__name__}: {exc}"
        finally:
            _interpreter.load = load
    return failures


def _check_last_byte(reader):
    from triton.runtime.interpreter import _interpreter

    load = _interpreter.load
    guard_bytes = set()
    overreads = set()

    def checked_load(address, mask, other, dtype):
        for byte in guard_bytes:
            if ((address == byte) & mask).any():
                overreads.add(byte)
                mask = mask & (address != byte)
        return load(address, mask, other, dtype)

    _interpreter.load = checked_load
    rows = cols = 16
    x = torch.eye(cols)[-1]
    scale = torch.full((rows,), 0x38, dtype=torch.uint8)
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    values = torch.cat((levels, -levels))
    for rate in (4, 1, 2, 3):
        symbols = (torch.arange(rows)[:, None] + torch.arange(cols)) % (1 << rate)
        body = kernel._pack_columns(symbols, rate)
        select, point = kernel.pack_kernel_planes(symbols, rate)
        # Keep guard bytes in allocated storage so a failing reader stays safe.
        def guarded(tensor):
            backing = torch.cat((tensor, torch.zeros(2, dtype=torch.uint8)))
            view = backing[:tensor.numel()]
            end = view.data_ptr() + view.numel()
            guard_bytes.update((end, end + 1))
            return view

        guard_bytes.clear()
        body, select, point = map(guarded, (body, select, point))
        # History parity gives both history bit orders the same lookup value.
        codes = torch.tensor([(i % (1 << rate)) ^ (8 * ((i >> rate).bit_count() & 1))
                              for i in range(1 << (6 + rate))], dtype=torch.uint8)
        lut = values[codes.long()]
        last = symbols[:, -1]
        select_bits = last >> (rate - 1)
        parity = torch.tensor([int(select_bits[max(0, n - 6):n].sum()) % 2 for n in range(rows)])
        if reader == "dequant":
            got = kernel.tessera_dequant(body, codes, scale, 1., rows, cols, rate)[:, -1]
        elif reader == "sliced":
            got = kernel.tessera_gemv_sliced(x, select, point, codes, scale, 1., rows, cols,
                                             rate, block_n=32, split_k=1)
        elif reader == "wide":
            got = kernel.tessera_gemv_wide(x, select, point, lut, scale, 1., rows, cols,
                                           rate, lanes=4, split_k=1)
        else:
            got = kernel.tessera_gemm(x[None], select, point, lut, scale, 1., rows, cols,
                                      rate, block_m=16, block_n=16, block_k=16)[0]
        assert torch.equal(got, values[last ^ (8 * parity)]), f"{reader}: wrong R{rate} field"
        assert not overreads, f"{reader}: read past the R{rate} plane"


def test_wide_reader_refuses_points_larger_than_one_word(monkeypatch):
    class Launch:
        def __getitem__(self, grid):
            pytest.fail("accepted 40 point bits in a 32-bit word")

    monkeypatch.setattr(kernel, "_wide_gemv_kernel", Launch())
    with pytest.raises(GrammarError, match="40.*32"):
        _call("tessera_gemv_wide", GOOD_ROWS, GOOD_COLS, rate=6)


def _lower_kernel_ttir(fn, types, const):
    """Lower a Triton kernel in tessera.kernel to public-function TTIR on CPU."""
    import re
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend

    target = GPUTarget("cuda", 120, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    pointers = iter(types.split())
    signature = {k: "constexpr" if k in const else next(pointers, "i32") for k in fn.arg_names}
    source = ASTSource(fn, signature, const)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), context)
    assert module.verify()
    text = str(module).split("tt.func private", 1)[0]
    args = re.findall(r"(%[\w.-]+): ", text.split("tt.func public", 1)[1].split("\n", 1)[0])
    names = dict(zip((k for k in signature if k not in const), args, strict=True))
    return text, names


def _check_direct_pointer_products(text, names, pointers):
    import re

    products = dict(re.findall(r"(%[\w.-]+) = arith\.muli .*? : (\S+)", text))
    splats = dict(re.findall(r"(%[\w.-]+) = tt\.splat (%[\w.-]+) :", text))
    additions = re.findall(r"tt\.addptr (%[\w.-]+), (%[\w.-]+) :", text)
    for pointer in pointers:
        operands = [products.get(offset) for base, offset in additions if splats.get(base, base) == names[pointer]]
        assert operands and all(t and t.rstrip(">").endswith("i64") for t in operands), (pointer, operands)


@pytest.mark.parametrize("wide", [False, True])
def test_gemm_kernel_pointer_products_use_int64(wide):
    """_gemm_kernel widens activation, output, and scale stride products to int64."""
    types = "*fp32 *u8 *u8 *fp32 *u8 *fp32 fp32"
    const = dict(
        memory=6, rate=3, half=16, pad=8,
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=64,
        BF16=False, GROUP_M=8, WIDE=wide,
    )
    text, names = _lower_kernel_ttir(kernel._gemm_kernel, types, const)
    _check_direct_pointer_products(text, names, ("x_ptr", "out_ptr", "scale_ptr"))


@pytest.mark.parametrize("name,fn,types,const", [
    ("sliced", kernel._sliced_gemv_kernel, "*fp32 *u8 *u8 *u8 *u8 *fp32 *fp32 fp32",
     dict(memory=6, rate=3, half=16, pad=8, BLOCK_N=128, SPLIT_K=8)),
    ("nvfp4_sliced", kernel._nvfp4_sliced_gemv_kernel, "*fp32 *u8 *u8 *fp32 *fp32 fp32",
     dict(half=16, BLOCK_N=256, SPLIT_K=32)),
    ("wide", kernel._wide_gemv_kernel, "*fp32 *u8 *u8 *fp32 *u8 *fp32 fp32",
     dict(memory=6, rate=3, half=16, pad=8, LANES=64, VEC=8, SPLIT_K=32)),
    ("tuple", kernel._tuple_gemv_kernel, "*fp32 *u8 *u8 *i16 *fp32 *u8 *fp32 fp32",
     dict(memory=6, rate=7, arity=2, half=16, pad=8, LANES=64, VEC=8, SPLIT_K=32)),
])
def test_legacy_gemv_scale_pointer_products_use_int64(name, fn, types, const):
    """Legacy GEMV kernels widen g * rows scale-plane offsets to int64."""
    text, names = _lower_kernel_ttir(fn, types, const)
    _check_direct_pointer_products(text, names, ("scale_ptr",))


def test_nvfp4_passes_the_logical_bytes_to_triton(monkeypatch):
    packed = torch.tensor([0x22, 0] * 16, dtype=torch.uint8)[::2]
    scales = torch.tensor([0x38, 0, 0x40, 0], dtype=torch.uint8)[::2]

    class Launch:
        def __getitem__(self, grid):
            def read(x, codes, scale, *args, **kwargs):
                assert codes.is_contiguous() and scale.is_contiguous()
                assert torch.equal(codes, packed) and torch.equal(scale, scales)
            return read

    monkeypatch.setattr(kernel, "_nvfp4_gemv_kernel", Launch())
    kernel.nvfp4_gemv(torch.ones(16), packed, scales, 1.0, 2, 16, split_k=1)
