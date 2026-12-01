"""The window body's GEMV: the ~4 bits/weight wire read directly, in CUDA.

The decode-phase question is whether a GEMV that reads Tessera's E4M3 wire
(window body, CHANNEL plane, ~4.07 bpp) beats the resident per-channel FP8
tensor's ``torch._scaled_mm`` at M=1 -- the wire is half the bytes, so the
bound is ~2x.  ``kernel_window.py`` (the Triton lane on the previous branch)
reads the wire bit-exactly but at 20% of memory bandwidth: 160 registers,
0.6 waves per SM, and a per-code gather through L1.  This module is the same
contract on a layout and a kernel built for bandwidth:

* **A load-time repack** (:func:`repack_window_body`) -- a bijection of the
  BODY plane's bits, done once per unit when the plugin streams it, the
  on-disk wire unchanged: rows padded to a 512-row tile with zero codes
  (appending a zero code never changes an earlier state), columns stably
  sorted by rate so every rate is one contiguous run, and each tile holding
  every column's 512 codes as one contiguous MSB-first chunk in little-endian
  u32 words.  The L-bit zero pad that opens a wire column is not stored --
  it is ``state_{-1} = 0`` by definition and the kernel supplies it.
* **One warp per column chunk**: lane ``l`` owns 16 rows (8 bytes at R=4,
  one ``uint2``), the warp's read is one contiguous 256-byte line pair, and
  the history a lane's first window needs comes from its neighbour by
  shuffle.  A state is a funnel shift by an immediate and a mask; the value
  is one shared-memory lookup (the 2^14 table as bf16, 32 KB, exact for
  E4M3 and for the bf16 value family alike); the product is one FMA per
  batch row.  Warps split an item's columns, reduce through shared memory,
  and retire one coalesced ``atomicAdd`` per output.
* **Blocks loop over items**, so the table is staged once per resident
  block, not once per tile.

The kernel is ``src/tessera/serving/csrc/window_gemv.cu`` -- the file the
serving contract publishes as the extension's ``source``, resolved through
``tessera.serving.ext.native_source_path`` so the two cannot differ -- JIT-built
through ``torch.utils.cpp_extension.load`` on first use (``ninja`` + ``nvcc``; build
directory ``$TORCH_EXTENSIONS_DIR`` or ``~/tmp/torch-ext-gemv`` -- never
``/tmp``).  Bit-exactness against ``materialize_fp8`` is proven by
:func:`decode_codes` (the same state extraction, writing the grid code) in
``tests/test_kernel_window_gemv.py``.

Scope, stated: window body at L=14, CHANNEL plane, scalar 256-code grid with a
``native`` map, no RELEASE plane, no diagonals, no rotation, **no shard start
state** (the kernel supplies ``state_{-1} = 0``, so a tensor-parallel row
shard is refused with the two lanes that do serve it named), the rates the
kernel declares (:data:`SUPPORTED_RATES`, read off ``window_gemv.cu``: R=3
would need 6-byte lanes and is refused with the fallback named), M <= 8.  The activation contract is W4A16: ``x`` is bf16, accumulation fp32.
The scope is PUBLISHED -- ``runtime_contract.json``
``native_extensions[tessera_window_gemv].lane.requires``, contract v20 --
and :func:`prepare_from_parsed` refuses through the same decision every
gate reads (:func:`lane_refusal_for_parsed` ->
``scheme.decide_lane_requirements``), so preflight and loader agree on the
same bytes by construction (#264); only the 256-code ``native`` table-build
clause is this entry point's own, because :func:`prepare_value_unit` reads
the same wire under the BF16 alphabet without it.

**Under a compiled forward.**  Every route in ``tessera.serving`` is served
eager and compiled, and this lane has been broken by exactly the shape the
first version of :func:`window_gemv` had: a Python branch on the token
dimension (``_m_tile``), a pad and a slice arithmetic on it, an
``lru_cache``d JIT build on the call path and a direct pybind call
(``vllm-compiled-forward-breaks-lane-hot-paths``; RobTand/tessera#52).  So
the GEMV is a functional ``torch.library.custom_op``
(``tessera_window_gemv::gemv``): the M tile, the refusals, the pad and the
slice all happen INSIDE the op, where ``x.shape[0]`` is a concrete integer,
the fake impl reports ``[M, rows]`` without reading it, and the op owns the
output it returns.  The extension is resolved by ``prepare_*`` at load, so
the first call -- which under vLLM's compiled forward is the trace -- never
builds.  The item tables for every M tile a unit can serve are planned at
preparation, not on first use, because planning reads the run table back to
Python and a compiled forward cannot.  ``tests/test_kernel_window_gemv.py``
carries the compiled arm: one graph, the token dim marked dynamic, M = 1..8
without a recompile.
"""
from __future__ import annotations

import dataclasses
import functools
import os

import torch

from . import window_geometry
from .alphabet import require_hardware_byte_grid
from .errors import GrammarError
from .kernel_roster import SUPPORTED_RATES, WINDOW_BITS_SUPPORTED, WINDOW_GEMV_SOURCE

__all__ = [
    "WINDOW_GEMV_SOURCE",
    "SUPPORTED_RATES",
    "WINDOW_BITS_SUPPORTED",
    "GEMV_MAX_M",
    "Plan",
    "Repacked",
    "max_item_cols",
    "RED_STRIDE",
    "plan_smem_bytes",
    "device_shared_mem_per_block",
    "item_cols_for_budget",
    "M_TILES",
    "tile_for_budget",
    "items_for",
    "default_plan",
    "WindowGemvUnit",
    "repack_window_body",
    "unpack_tile_words",
    "plan_items",
    "lane_refusal_for_parsed",
    "prepare_from_parsed",
    "prepare_value_unit",
    "window_gemv",
    "decode_codes",
    "decode_values",
    "decode_fp8",
    "window_linear",
    "reference_states",
]

# SUPPORTED_RATES and WINDOW_BITS_SUPPORTED are IMPORTED (above), not declared
# here: tessera.kernel_roster reads them off serving/csrc/window_gemv.cu -- the very
# file _ext() compiles -- so the set this module refuses a unit against is the
# set the kernel instantiates.  Declaring them beside the kernel instead of
# inside it is the drift issue #145 filed: a rate could be added to the .cu and
# stay unreachable here, or dropped from it and stay advertised, with nothing
# failing.
GEMV_MAX_M = 8

#: The M tiles ``window_gemv.cu`` is instantiated for, ascending.  One home for
#: the ladder: ``_m_tile`` reads it upwards (the tile an M asks for) and
#: :func:`tile_for_budget` reads it downwards (the tile a budget admits), so a
#: rung cannot be added to one and missed by the other.
M_TILES = (1, 2, 4, 8)


def max_item_cols(mt: int) -> int:
    """Columns a block reduces at once: 1024 at M<=2, 256 above (the x tile in
    shared memory is ``cols * MT`` fp32, double-buffered)."""
    return 1024 if mt <= 2 else 256


# --------------------------------------------------------------------------
# shared memory: the budget the launch has to fit in
# --------------------------------------------------------------------------

#: The reduction rows' padded stride, mirrored from ``window_gemv.cu``'s
#: ``constexpr int RED_STRIDE = 33``.  Mirrored, like :func:`max_item_cols`
#: above it, because the plan has to price a launch without compiling one;
#: ``tests/test_kernel_window_gemv.py`` reads both constants back off the
#: kernel source so a change there fails a test here (the drift issue #145
#: filed for the rate roster, in the one place a roster cannot cover).
RED_STRIDE = 33


def plan_smem_bytes(mt: int, *, table_dtype: torch.dtype = torch.bfloat16,
                    window_bits: "int | None" = None,
                    item_cols: "int | None" = None) -> int:
    """Bytes of dynamic shared memory a launch at this M tile asks for.

    The mirror of ``window_gemv.cu``'s one expression::

        smem = tbl_bytes + mt * 16 * RED_STRIDE * 4 + 2 * max_item_cols(mt) * mt * 4

    -- a ``2^window_bits`` table, ``[MT][16*33]`` fp32 reduction rows, and the
    double-buffered x tile.

    ``item_cols`` is the x tile's width.  It defaults to
    :func:`max_item_cols`, which is what the kernel uses **today**: the tile
    is laid out from a ``constexpr int MAX_COLS = max_item_cols(MT)`` and the
    second buffer starts at ``xs0 + MAX_COLS * MT``, so a narrower item does
    not make the launch ask for less.  Passing ``item_cols`` prices the tile a
    kernel that sized it from the item cap would ask for -- the 128-column
    M=8 plan below is exactly that, and the gap between the two numbers is
    what a ``.cu`` change has to close before the plan can be launched
    (RobTand/tessera#453 owns that file; #454 records the arithmetic).
    """
    if window_bits is None:
        window_bits = WINDOW_BITS_SUPPORTED[0]
    tbl_bytes = (1 << int(window_bits)) * torch.empty(0, dtype=table_dtype).element_size()
    cols = max_item_cols(mt) if item_cols is None else int(item_cols)
    return tbl_bytes + mt * 16 * RED_STRIDE * 4 + 2 * cols * mt * 4


def device_shared_mem_per_block(device: "int | None" = None) -> "int | None":
    """The shared memory a block may be **granted** on this device, or ``None``
    when no ceiling binds the plan.

    Two platforms, two answers, and the difference is the whole of #454:

    * **CUDA** publishes a small static per-block limit (49,152 B on sm_121)
      and an opt-in ceiling above it (``sharedMemPerBlockOptin``, 101,376 B on
      sm_121, per-SM 102,400 B -- ``experiments/results/kernel-window/trace_kernel_window.json``).
      ``launch_typed`` climbs that ladder with ``cudaFuncSetAttribute`` before
      every launch that needs it, and the ceiling holds every plan this module
      produces, so no ceiling binds: this returns ``None`` and the plan is the
      one the 2026-09-02 sweep measured.  Reading the *static* limit here
      instead would not refuse anything -- it would quietly halve the grid at
      M=2 and M=8 and price an x tile the kernel does not allocate, on a device
      that serves both today.
    * **ROCm/HIP** has no ladder at all: ``shared_memory_per_block_optin`` is
      not even an attribute of ``get_device_properties`` on torch 2.11+rocm7.2
      (receipt: ``t454-lds-plan/receipts/01_gfx1201_device_properties.txt``),
      ``shared_memory_per_block`` is 65,536 B, and ``hipFuncSetAttribute``
      cannot raise it.  So the device limit **is** the budget and it binds.

    The discriminator is therefore the presence of a ladder, read off the
    properties object, never a backend name: a platform that grows one gets
    the CUDA answer without a new branch here.
    """
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0 if device is None else device)
    per_block = getattr(props, "shared_memory_per_block", None)
    if per_block is None:
        return None
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None and optin > per_block:
        return None        # a ladder the launch climbs; the static limit is not a budget
    return int(per_block)


def item_cols_for_budget(mt: int, budget: int, *, table_dtype: torch.dtype = torch.bfloat16,
                         window_bits: "int | None" = None) -> int:
    """The widest x tile an ``mt`` launch can hold in ``budget`` bytes.

    Solved, not chosen: the table and the reduction rows are fixed costs, so
    the columns left over are ``(budget - fixed) // (2 * mt * 4)``.  The answer
    is then rounded down to the kernel's own ladder of tile widths, which is a
    power of two (``max_item_cols`` returns 1024 or 256): the plan proposes a
    rung of that ladder rather than inventing a width the ``constexpr`` menu
    has no case for.  On a 65,536 B device with the bf16 table that is 1024 at
    M<=2, 256 at M=4 (neither binds -- both are already the kernel's cap) and
    **128 at M=8**, where the raw bound is 248.

    Refuses, naming the budget, when not even one column fits -- which is the
    fp32 table on any 64 KiB device: its 65,536 B of table is the whole budget
    before a single reduction row is counted.
    """
    floor_bytes = plan_smem_bytes(mt, table_dtype=table_dtype, window_bits=window_bits,
                                  item_cols=1)
    if floor_bytes > budget:
        fixed = plan_smem_bytes(mt, table_dtype=table_dtype, window_bits=window_bits,
                                item_cols=0)
        raise GrammarError(
            f"a {table_dtype} table needs {floor_bytes} B of shared memory per block at "
            f"M={mt} -- {fixed} B before the x tile holds a single column -- and this device "
            f"grants {budget} B per block with no opt-in ladder to raise it; the bf16 table "
            f"needs {plan_smem_bytes(mt, table_dtype=torch.bfloat16, window_bits=window_bits)} B "
            f"at the same M tile, and the materialised path serves what neither can"
        )
    fixed = plan_smem_bytes(mt, table_dtype=table_dtype, window_bits=window_bits, item_cols=0)
    raw = (budget - fixed) // (2 * mt * 4)
    rung = 1 << (int(raw).bit_length() - 1)          # the ladder rung at or below the bound
    return min(rung, max_item_cols(mt))


def tile_for_budget(mt: int, budget: "int | None", *, table_dtype: torch.dtype = torch.bfloat16,
                    window_bits: "int | None" = None) -> int:
    """The M tile a launch asked for at ``mt`` can actually run on, in ``budget``.

    ``budget`` is what :func:`device_shared_mem_per_block` reads off the device.
    ``None`` -- every CUDA part, where ``launch_typed`` climbs the opt-in ladder
    -- returns ``mt`` unchanged, so this function moves no CUDA launch by a byte.

    Where a budget does bind it is read against **what the launch asks for**,
    not what the plan was designed for: ``window_gemv.cu`` lays its x tile out
    from ``constexpr MAX_COLS = max_item_cols(MT)``, so an MT=8 launch asks
    66,048 B whatever the plan's item width, and 66,048 B does not fit a 64 KiB
    workgroup (RobTand/tessera#468; the 128-column 57,856 B plan is the number
    a ``.cu`` change would earn, priced by :func:`plan_smem_bytes` on purpose).
    The ladder is therefore walked **downwards** from ``mt`` and each rung is
    priced, because the cost is not monotone in the tile -- MT=2 asks 53,376 B
    where MT=4 asks 49,408 -- so "the largest tile that fits" is arithmetic,
    never an assumption.

    This is the dispatch's half of the budget and it routes; the table dtype is
    a fixed cost the CALLER chose, and when no rung holds it there is nothing
    to route to and this refuses, naming the budget.  That is §4.2 of the
    RDNA3.5 design read straight: "M in 5..8 takes the MT=4 plan twice or the
    materialised path -- the plan decides, priced by the bytes it moves, not by
    a ban", and "the fp32-table variant is unreachable on any 64 KB device and
    is refused by the plan with a message naming the budget, never attempted".
    """
    if budget is None:
        return mt
    for rung in sorted(M_TILES, reverse=True):
        if rung <= mt and plan_smem_bytes(rung, table_dtype=table_dtype,
                                          window_bits=window_bits) <= budget:
            return rung
    smallest = min(M_TILES)
    raise GrammarError(
        f"a window-GEMV launch at M={mt} asks "
        f"{plan_smem_bytes(mt, table_dtype=table_dtype, window_bits=window_bits)} B of shared "
        f"memory per block with a {table_dtype} table, and no smaller M tile fits either "
        f"({plan_smem_bytes(smallest, table_dtype=table_dtype, window_bits=window_bits)} B at "
        f"M={smallest}); this device grants {budget} B per block with no opt-in ladder to "
        f"raise it. A bf16 table asks "
        f"{plan_smem_bytes(smallest, table_dtype=torch.bfloat16, window_bits=window_bits)} B at "
        f"the same tile, and the materialised path serves what neither can"
    )


# --------------------------------------------------------------------------
# extension
# --------------------------------------------------------------------------

def _ensure_toolchain_on_path() -> None:
    """``cpp_extension.load`` shells out to ninja and a compiler; a venv keeps
    ninja in its bin and the toolkit may be under a versioned root -- put both
    on PATH.

    The toolkit root is resolved UNCONDITIONALLY, because the resolver is not
    only a PATH lookup: it ADOPTS what it finds -- ``os.environ["CUDA_HOME"]``
    and ``cpp_extension.CUDA_HOME``, the module global ``load()`` actually
    builds its nvcc path from.  An nvcc already on PATH says nothing about
    that global: torch resolves ``CUDA_HOME`` to ``/usr/local/cuda`` whenever
    the path merely exists, so an alternatives symlink to a toolkit WITHOUT a
    compiler fails the build while a complete one answers ``which nvcc``
    (issue #243).  PATH presence decides only whether PATH itself needs the
    root's ``bin`` prepended.  An explicit ``CUDA_HOME``/``CUDA_PATH`` in the
    environment still wins: the resolver adopts it into that same global --
    whether or not it holds a compiler -- and returns it, or refuses it
    (issue #298); it never falls back to the toolkit the operator displaced.

    On a ROCm torch the same reasoning names ``ROCM_HOME``/``ROCM_PATH`` and
    ``hipcc``.  The whole of it lives in
    :func:`tessera.serving.backend.ensure_toolchain_on_path`, which this is
    now the one-line spelling of, so the two loaders cannot drift.
    """
    from .serving.backend import ensure_toolchain_on_path

    ensure_toolchain_on_path(torch)


def _window_gemv_cflags(backend: str, token: str, pf: int, verbose: bool) -> list:
    """The compile flags for one platform, in the order nvcc has always seen.

    ``-lineinfo`` and ``-Xptxas`` are nvcc's alone -- hipcc rejects the first
    and has no ptxas -- so they are the CUDA branch, and the CUDA list is
    byte-for-byte what it was before this function existed
    (``tests/test_serving_backend.py`` pins it).  HIP's verbose twin is
    ``-Rpass-analysis=kernel-resource-usage``, which is where its register and
    spill counts come from.
    """
    from .serving.backend import offload_flags

    cuda = backend == "cuda"
    return [
        "-O3", *(["-lineinfo"] if cuda else []), "-std=c++17",
        *(["-Xptxas", "-v"] if cuda and verbose else []),
        *(["-Rpass-analysis=kernel-resource-usage"] if not cuda and verbose else []),
        f"-DWINDOW_GEMV_PF={pf}",
        *offload_flags(token),
    ]


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    from tessera.serving import ext as serving_ext
    from tessera.serving.backend import (
        PLATFORM_TOKEN_ENV,
        PlatformMismatchError,
        backend as detect_backend,
        pin_build_arch,
        platform_token,
        probed_platform_token,
        retained_flags_match,
    )

    from .jit_build_lock import GUARDED_BUILD_SUFFIX, jit_build_lock
    from .load_built import load_built
    if (retained := load_built("tessera_window_gemv", torch=torch, platform_token=platform_token,
                               probed_platform_token=probed_platform_token,
                               retained_flags_match=retained_flags_match)) is not None:
        return retained

    _ensure_toolchain_on_path()
    # The one source, resolved from the contract's native-extension table: the
    # path the contract publishes IS the file compiled here (#134).
    src = serving_ext.native_source_path(serving_ext.WINDOW_GEMV_MODULE_NAME)
    # The roster and the build read one file: a published source that is not
    # the roster's file would price a lane the build did not instantiate.
    if not os.path.samefile(src, WINDOW_GEMV_SOURCE):
        raise GrammarError(
            f"the contract publishes {src} as the window GEMV source but the "
            f"kernel roster reads {WINDOW_GEMV_SOURCE}; one file, one path")
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.expanduser("~/tmp/torch-ext-gemv")
    pf = int(os.environ.get("TESSERA_WINDOW_GEMV_PF", "1"))   # column chunks in flight per warp (1 or 2)
    backend = detect_backend(torch)
    # The platform the build TARGETS, which is the probed device unless
    # TESSERA_PLATFORM_TOKEN names another -- and the build directory carries
    # it, so a gfx1151 build and a gfx1201 build never share a ninja
    # workspace, and neither shares one with sm_121.  (gfx1201 and sm_120
    # report the same compute capability, so the capability was never a key
    # that could tell them apart.)
    token = platform_token(torch=torch)
    build = os.path.join(root, f"tessera_window_gemv_{token}")
    if pf != 1:
        build = build + f"_pf{pf}"
    # A pre-upgrade FileBaton builder may still be alive in the legacy path.
    # Only this fresh namespace is exclusively owned by jit_build_lock.
    build += GUARDED_BUILD_SUFFIX
    os.makedirs(build, exist_ok=True)
    pin_build_arch(token, torch)   # torch writes its own --offload-arch; one token, not two
    verbose = bool(os.environ.get("TESSERA_WINDOW_GEMV_VERBOSE"))
    try:
        # A killed guarded builder leaves only a baton we may safely clear;
        # the legacy build directory and any live pre-upgrade owner are untouched.
        with jit_build_lock(build):
            module = load(
                name="tessera_window_gemv",  # literal: the contract reader reads it statically
                sources=[WINDOW_GEMV_SOURCE],  # the same file, by the check above; the roster test reads this line
                build_directory=build,
                extra_cuda_cflags=_window_gemv_cflags(backend, token, pf, verbose),
                verbose=verbose,
                # On HIP torch hipifies the source before compiling it and writes
                # the .hip beside the .cu; asking it not to keep the intermediate
                # removes that file from the checkout after the build.  (The
                # .gitignore entry is the belt: a build killed mid-flight leaves
                # one behind.)  Nothing is generated on the CUDA path, where the
                # flag would be a no-op.
                **({"keep_intermediates": False} if backend == "hip" else {}),
            )
    except Exception as exc:
        probed = _probed_or_none(probed_platform_token)
        if token == probed or not _built_library(build):
            raise
        raise PlatformMismatchError(
            f"the window GEMV extension compiled for {token} ({PLATFORM_TOKEN_ENV}) into "
            f"{build}, and this process's device is {probed}: the library cannot be loaded "
            f"here ({type(exc).__name__}: {exc}). A build for an absent device is a compile "
            "gate, never a serving path.") from exc
    probed = _probed_or_none(probed_platform_token)
    if token != probed:
        raise PlatformMismatchError(
            f"the window GEMV extension was built for {token} ({PLATFORM_TOKEN_ENV}) and this "
            f"process's device is {probed}; the library under {build} is a compile-gate "
            "artifact and is refused as a serving path.")
    return module


def _probed_or_none(probe):
    """The device's own token, or ``None`` when no device answers.

    A refusal must be able to name what it refused even on a box whose only
    fact is that it has no GPU.
    """
    try:
        return probe(torch=torch)
    except Exception:  # noqa: BLE001 -- the refusal is the message, not this probe
        return None


def _built_library(build: str) -> "str | None":
    """The shared object ninja actually produced in ``build``, if any.

    torch renames a rebuilt module ``<name>_v<n>``, so the check is a glob and
    not a fixed path.  It is what separates "compiled, and refused for this
    device" from "did not compile", which must never read the same.
    """
    import glob

    found = sorted(glob.glob(os.path.join(build, "tessera_window_gemv*.so")))
    return found[0] if found else None


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------

#: Physical word order of a repacked BODY plane.  ``legacy`` is
#: ``[tile][column][64-row chunk]`` -- a column's 8 64-row pieces are
#: contiguous.  ``piece_major`` regroups each tile to
#: ``[tile][64-row piece][column]`` so a warp reading piece ``t64`` of a
#: 32-column block reads contiguous words.  The two are the same bytes
#: re-laid, so resident bytes are unchanged; a reader that knows only one
#: order must refuse the other rather than re-stride it.
WORD_LAYOUT_LEGACY = "legacy"
WORD_LAYOUT_PIECE_MAJOR = "piece_major"
WORD_LAYOUTS = (WORD_LAYOUT_LEGACY, WORD_LAYOUT_PIECE_MAJOR)

#: The 64-row piece count inside a 512-row tile, fixed by the format.
PIECES_PER_TILE = window_geometry.TILE_ROWS // 64


def piece_major_eligible(rep: "Repacked") -> bool:
    """Whether a repack may be re-laid piece-major.

    Only the single-rate body the piece-major reader addresses is eligible:
    one run (a uniform ``rates``) whose every column is rate 4, so the tile's
    64-row pieces are exactly ``2 * 4`` words each and the fused R4 reader
    computes one address form.  Anything else keeps the legacy words.
    """
    rates = {int(r) for r in rep.rates}
    return len(rates) == 1 and rates == {4}


def require_legacy_word_layout(word_layout: str, reader: str) -> None:
    """Refuse a re-laid body in a reader that reads the legacy order only.

    A legacy stride over already-reordered words reads the wrong words, so a
    reader that does not know the order must refuse before it launches, never
    re-stride.  Every reader that has not learned ``WORD_LAYOUT_PIECE_MAJOR``
    calls this with its own name.
    """
    if str(word_layout) != WORD_LAYOUT_LEGACY:
        raise GrammarError(
            f"{reader} reads the legacy [column][chunk] word order; this stack is "
            f"{word_layout!r}. It is served only by a reader that knows the order.")


@dataclasses.dataclass
class Repacked:
    """The BODY plane in tile order (see the module docstring)."""

    words: torch.Tensor        # int32 [n_tiles * tile_words] on the device
    tile_words: int
    n_tiles: int
    rows: int
    cols: int
    rows_p: int
    perm: torch.Tensor         # int32 [cols]: permuted column -> original column
    runs: torch.Tensor         # int32 [n_runs, 4]: (rate, col0, ncols, word0), permuted columns
    rates: "tuple[int, ...]"
    #: The physical word order of ``words`` (see WORD_LAYOUT_*).  Decided once,
    #: before the resident stack write; every later reader reads this tag.
    word_layout: str = WORD_LAYOUT_LEGACY

    @property
    def nbytes(self) -> int:
        return self.words.numel() * 4

    @property
    def layout(self) -> "tuple[tuple[str, object], ...]":
        """What an item table is a function of, and nothing else.

        ``plan_items`` reads the run table (rate, first permuted column, column
        count, first word -- every descriptor's word offsets come from here),
        the tile count (one descriptor per tile per segment) and the words'
        device (the table is allocated there); ``serveable_keys`` reads which
        rates are present, which the runs state.  Two repacks with equal
        layouts plan identical tables that address identical word ranges, so a
        table planned for one is correct for the other -- that is the whole
        licence ``WindowGemvUnit.with_plan(share_from=)`` has to reuse one.
        The codes, the column permutation (items address permuted columns;
        ``perm`` is applied to ``x``) and the row count within the last tile are
        deliberately absent: they change no descriptor.  The word layout IS
        present: two repacks with different physical word order address
        different words for the same descriptor, so they must not share a
        table.  Named components, so a mismatch can be refused by name.
        """
        return (
            ("tiles", int(self.n_tiles)),
            ("columns", int(self.cols)),
            ("runs", tuple(tuple(int(v) for v in run) for run in self.runs.tolist())),
            ("word_layout", str(self.word_layout)),
            ("device", str(self.words.device)),
        )

    def with_word_layout(self, word_layout: str) -> "Repacked":
        """This plane re-laid in ``word_layout`` (same bytes, same counts).

        ``legacy`` is returned unchanged.  ``piece_major`` regroups each
        512-row tile from ``[column][8 pieces]`` to ``[8 pieces][column]``;
        only a single-rate body is eligible (``piece_major_eligible``), and a
        body that is already piece-major is returned as is.  ``tile_words``,
        ``n_tiles``, ``perm``, ``runs``, ``rates`` and every count are
        unchanged -- this is a bijection of ``words`` alone.
        """
        if word_layout not in WORD_LAYOUTS:
            raise GrammarError(f"unknown word layout {word_layout!r}; expected one of {WORD_LAYOUTS}")
        if word_layout == self.word_layout:
            return self
        if self.word_layout != WORD_LAYOUT_LEGACY:
            raise GrammarError(
                f"cannot re-lay a {self.word_layout!r} body to {word_layout!r}; "
                "a body is re-laid once, from legacy")
        if word_layout == WORD_LAYOUT_LEGACY:
            return self
        if not piece_major_eligible(self):
            raise GrammarError(
                f"piece-major needs one run at rate 4; this body has rates {tuple(self.rates)}")
        rate = 4
        per_piece = 2 * rate                       # words in a 64-row piece
        per_col = 16 * rate                        # words in a 512-row column chunk
        cols, n_tiles = int(self.cols), int(self.n_tiles)
        if per_col * cols * n_tiles != int(self.words.numel()):
            raise GrammarError(
                f"word count {int(self.words.numel())} is not {n_tiles} tiles x {cols} columns "
                f"x {per_col} words")
        tiled = self.words.reshape(n_tiles, cols, PIECES_PER_TILE, per_piece)
        relaid = tiled.permute(0, 2, 1, 3).reshape(-1).contiguous()
        return dataclasses.replace(self, words=relaid, word_layout=WORD_LAYOUT_PIECE_MAJOR)


def repack_window_body(body_bits: torch.Tensor, rates: "tuple[int, ...]") -> Repacked:
    """Wire BODY (``[rows, cols]`` codes of ``rates[c]`` bits) -> tile order.

    A bijection of the plane's bits: the same codes, MSB-first in the same
    per-column stream order, regrouped so that a warp reading rows
    ``[512g, 512g+512)`` of one column reads one contiguous run.  The only
    additions are zero codes past the last row (which change no state that
    exists) and the bookkeeping (``perm``, ``runs``) that says where each
    column went.
    """
    if body_bits.dim() != 2:
        raise GrammarError(f"body_bits must be [rows, cols], got {tuple(body_bits.shape)}")
    rows, cols = body_bits.shape
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} columns")
    bad = sorted({int(r) for r in rates} - set(SUPPORTED_RATES))
    if bad:
        raise GrammarError(
            f"rates {bad} have no lane here (supported {SUPPORTED_RATES}); "
            "the materialised FP8 path serves this unit"
        )
    device = body_bits.device
    rows_p = -(-rows // window_geometry.TILE_ROWS) * window_geometry.TILE_ROWS
    n_tiles = rows_p // window_geometry.TILE_ROWS
    body = body_bits.to(torch.int32)
    if rows_p != rows:
        body = torch.cat([body, torch.zeros(rows_p - rows, cols, dtype=torch.int32, device=device)], 0)
    order = sorted(range(cols), key=lambda c: (int(rates[c]), c))   # stable by rate
    perm = torch.tensor(order, dtype=torch.int32, device=device)
    per_tile = []
    runs = []
    word0 = 0
    col0 = 0
    for present in sorted({int(r) for r in rates}):
        which = [c for c in order if int(rates[c]) == present]
        n = len(which)
        idx = torch.tensor(which, dtype=torch.long, device=device)
        codes = body[:, idx]                                          # [rows_p, n]
        if codes.numel() and int(codes.max()) >= (1 << present):
            raise GrammarError(f"a code exceeds {present} bits")
        cpb = 8 // present                                            # codes per byte
        grouped = codes.view(rows_p // cpb, cpb, n)
        byte = torch.zeros(rows_p // cpb, n, dtype=torch.int32, device=device)
        for i in range(cpb):
            byte |= grouped[:, i, :] << (present * (cpb - 1 - i))
        byte = byte.to(torch.uint8)                                   # stream bytes, in order
        chunk_bytes = 64 * present                                    # 512 rows * R bits / 8
        tiles = byte.view(n_tiles, window_geometry.TILE_ROWS // cpb, n).permute(0, 2, 1)   # [G, n, chunk_bytes]
        tiles = tiles.reshape(n_tiles, n, chunk_bytes // 4, 4).flip(-1)     # LE words, MSB-first
        per_tile.append(tiles.reshape(n_tiles, n * chunk_bytes))
        runs.append((present, col0, n, word0))
        word0 += n * 16 * present
        col0 += n
    flat = torch.cat(per_tile, 1).contiguous()                        # [G, tile_bytes]
    words = flat.reshape(-1).view(torch.int32).contiguous()
    return Repacked(
        words=words, tile_words=word0, n_tiles=n_tiles, rows=rows, cols=cols, rows_p=rows_p,
        perm=perm, runs=torch.tensor(runs, dtype=torch.int32, device=device).reshape(-1, 4),
        rates=tuple(int(r) for r in rates),
    )


def unpack_tile_words(rep: Repacked) -> torch.Tensor:
    """The inverse of the tile-order repack: int32 codes ``[rows, cols]`` in original column order.

    Reads the layout itself, for every rate a 14-bit window holds: in each 512-row tile, the
    columns of one rate run are contiguous, and a column's chunk is ``16 * R`` words of its
    MSB-first stream (first bit = bit 31 of the first word).  A piece-major body is first
    regrouped back to column-major.  It runs on the words' device.
    """
    words = rep.words
    cols, n_tiles = int(rep.cols), int(rep.n_tiles)
    if rep.word_layout == WORD_LAYOUT_PIECE_MAJOR:
        words = words.reshape(n_tiles, PIECES_PER_TILE, cols, -1).permute(0, 2, 1, 3).reshape(-1)
    elif rep.word_layout != WORD_LAYOUT_LEGACY:
        raise GrammarError(f"unknown word layout {rep.word_layout!r}")
    tiles = words.reshape(n_tiles, int(rep.tile_words)).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(31, -1, -1, device=words.device)
    permuted = torch.empty(n_tiles * window_geometry.TILE_ROWS, cols, dtype=torch.int32, device=words.device)
    for rate, col0, n, word0 in rep.runs.reshape(-1, 4).tolist():
        seg = tiles[:, word0:word0 + n * 16 * rate].reshape(n_tiles, n, 16 * rate)
        bits = ((seg.unsqueeze(-1) >> shifts) & 1).reshape(n_tiles, n, window_geometry.TILE_ROWS, rate)
        weight = 1 << torch.arange(rate - 1, -1, -1, device=words.device)
        codes = (bits * weight).sum(-1).to(torch.int32)                       # [tiles, n, 512]
        permuted[:, col0:col0 + n] = codes.permute(0, 2, 1).reshape(n_tiles * window_geometry.TILE_ROWS, n)
    out = torch.empty_like(permuted)
    out[:, rep.perm.long()] = permuted                                         # perm: permuted -> original
    return out[: int(rep.rows)].contiguous()


@dataclasses.dataclass(frozen=True)
class Plan:
    """Launch shape.  ``rpl`` rows per lane (16 for M<=2, 8 above), ``warps``
    per block (8..16), ``blocks`` resident (the grid; blocks loop over items),
    ``cols_per_item`` the most columns a block reduces at once (capped by
    :func:`max_item_cols`), ``item_cost`` the per-item overhead in column
    equivalents the balanced planner charges, ``balanced`` whether items are
    sized so every block gets the same work (else fixed ``cols_per_item``)."""

    rpl: int = 16
    warps: int = 16
    blocks: int = 96
    cols_per_item: int = 1024
    table_dtype: torch.dtype = torch.bfloat16
    item_cost: int = 24
    balanced: bool = True


def default_plan(rows: int, cols: int, M: int = 1, *, sm_count: "int | None" = None,
                 table_dtype: torch.dtype = torch.bfloat16, warps: int = 16,
                 shared_mem_per_block: "int | None" = None,
                 window_bits: "int | None" = None) -> Plan:
    """The launch shape for this unit and M, inside the device's LDS budget.

    ``shared_mem_per_block`` is the shared memory a block may be granted.
    ``None`` asks the device through :func:`device_shared_mem_per_block`,
    which answers ``None`` again wherever no ceiling binds -- every CUDA
    device, because ``launch_typed`` climbs the opt-in ladder.  There the plan
    below is byte-identical to the one the 2026-09-02 sweep measured, and
    ``tests/test_kernel_window_gemv.py`` pins it.

    A budget that **does** bind is a 64 KiB AMD workgroup (gfx1150/gfx1151/
    gfx1201; measured 65,536 B, and 65,537 B refused by the compiler on all
    three -- ``rdna35-port-spike/receipts/14_lds_ceiling_probe.txt``).  With
    the bf16 table it changes two things and refuses one:

    * ``cols_per_item`` is capped by :func:`item_cols_for_budget`.  M <= 4 is
      untouched (43,072 / 53,376 / 49,408 B all fit); **M in 5..8 is capped to
      128 columns**, 57,856 B against 66,048 B at the kernel's 256.
    * ``per_sm`` -- the resident blocks the grid is sized for -- is
      ``budget // smem`` rather than the table dtype's 2, because at 43-58 KiB
      per block only one workgroup fits a 64 KiB CU.  (``__launch_bounds__(512, 2)``
      asks for the same two and means *min waves per EU* on HIP, which cannot
      be honoured at this LDS size either; recorded, not changed.)
    * The **fp32 table is refused** on any 64 KiB device, naming the budget:
      its table alone is the whole 65,536 B.

    The 65,536 B is a ceiling and not a rung of a ladder, measured rather than
    read off a spec: ``hipFuncSetAttribute(MaxDynamicSharedMemorySize, n)``
    returns ``hipSuccess`` for n up to and including 65,536 and
    ``hipErrorInvalidValue`` at 65,537 and above, and a launch asking 66,048 B
    fails the same way -- so a HIP launch cannot climb past it the way
    ``cudaFuncSetAttribute`` climbs sm_121's 49,152 -> 101,376 opt-in ladder
    (receipt ``t454-lds-plan/receipts/06_gfx1201_hip_attribute_ceiling.txt``;
    scope: gfx1201 under WSL2).

    **The 128-column M=8 plan is admitted after a gfx1201 launch receipt** --
    and that receipt needs a kernel change first, because ``window_gemv.cu``
    sizes its x tile from ``constexpr MAX_COLS = max_item_cols(MT)``, not from
    the item cap, so a launch under this plan still asks for 66,048 B.
    Measured on gfx1201, not predicted: M = 1, 2 and 4 launch and land inside
    the fp32 accumulation bound at 43,072 / 53,376 / 49,408 B, and M = 8 is
    refused with ``hipErrorInvalidValue`` at 66,048 B under a 128-column plan
    and a 256-column one alike -- the plan's item width does not change what
    the launch asks for, which is the whole of it (receipts
    ``t454-lds-plan/receipts/02_gfx1201_lds_plan_launch.txt`` and
    ``03_gfx1201_m8_refusal.txt``; scope: gfx1201 under WSL2, code path, no
    performance claim).  :func:`plan_smem_bytes` prices both numbers on
    purpose.  Until the ``.cu`` sizes the tile from the cap and a gfx1201
    launch confirms it, M in 5..8 on a 64 KiB device belongs to the M=4 plan
    run twice -- and **that is now where it goes**: ``_gemv_concrete`` puts the
    tile ``_m_tile`` asks for through :func:`tile_for_budget` and runs the
    largest one the device grants as many times as the rows need
    (RobTand/tessera#468).  What this function decides is still the plan's
    ``cols_per_item`` and ``blocks``; which tile a launch runs on is the
    dispatch's, and the two read one budget.

    ``sm_count`` is ``multi_processor_count``.  On ROCm that counts **WGPs,
    not CUs**: torch reports 32 for the RX 9070 XT whose ``rocminfo`` reports
    64 compute units (receipts ``01_gfx1201_device_properties.txt`` and
    ``rdna35-port-spike/receipts/20_rocminfo.txt``).  It is not a torch
    artifact: HIP itself reports ``hipDeviceProp_t.multiProcessorCount = 32``
    on the same part (receipt ``06_gfx1201_hip_attribute_ceiling.txt``) -- an RDNA workgroup
    processor is two CUs, and a 512-thread workgroup is placed on one of them.
    ``blocks = sm_count * per_sm`` is therefore 32 grid slots per resident
    wave on that part, not 64.  How many workgroups a *WGP* holds at this LDS
    size is a separate question this does not answer: ``per_sm`` here is the
    per-block ceiling's answer, and WGP-level residency is a receipt not taken.
    """
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 48
    if shared_mem_per_block is None:
        shared_mem_per_block = device_shared_mem_per_block()
    rpl = 16 if M <= 2 else 8
    mt = _m_tile(M)
    # 256-column items measured 3-5% faster than 1024-column ones on the
    # 9728-row/col shapes and level elsewhere (plan sweep 2026-09-02): two
    # items per block let the second item's setup overlap the first's tail.
    cols_per_item = min(256, max_item_cols(mt))
    per_sm = 2 if table_dtype == torch.bfloat16 else 1
    if shared_mem_per_block is not None:
        cap = item_cols_for_budget(mt, int(shared_mem_per_block), table_dtype=table_dtype,
                                   window_bits=window_bits)   # refuses the fp32 table here
        cols_per_item = min(cols_per_item, cap)
        smem = plan_smem_bytes(mt, table_dtype=table_dtype, window_bits=window_bits,
                               item_cols=min(cap, max_item_cols(mt)))
        per_sm = max(1, int(shared_mem_per_block) // smem)
    return Plan(rpl=rpl, warps=warps, blocks=sm_count * per_sm, cols_per_item=cols_per_item,
                table_dtype=table_dtype)


def plan_items(rep: Repacked, cols_per_item: int, *, grid: "int | None" = None,
               item_cost: int = 24, max_cols: "int | None" = None) -> torch.Tensor:
    """int32 ``[n_items, 8]``: (tile, rate, col0, ncols, word0, 0, 0, 0), tile-major.

    With ``grid`` given, the run's columns are cut into ``S`` equal segments
    per tile, ``S`` chosen to minimise ``ceil(items / grid) * (cols_per_segment
    + item_cost)`` -- the time a round-robin persistent grid takes when every
    item costs its columns plus a fixed overhead -- subject to the segment
    fitting the shared-memory x tile.  Without ``grid``, fixed-width items.
    """
    cap = max_cols if max_cols is not None else cols_per_item
    if not 1 <= cols_per_item <= cap:
        raise GrammarError(f"cols_per_item {cols_per_item} outside 1..{cap}")
    runs = rep.runs.tolist()
    items = []
    for rate, col0, n, word0 in runs:
        if grid is None:
            width = cols_per_item
        else:
            best = None
            for S in range(-(-n // cols_per_item), n + 1):
                per_block = -(-(rep.n_tiles * S) // grid)
                cost = per_block * (-(-n // S) + item_cost)
                if best is None or cost < best[0]:
                    best = (cost, S)
                if per_block == 1 and S >= grid:
                    break
            width = -(-n // best[1])
        for g in range(rep.n_tiles):
            for c in range(0, n, width):
                k = min(width, n - c)
                items.append((g, rate, col0 + c, k, word0 + c * 16 * rate, 0, 0, 0))
    # tile-major order so blocks working at the same time read the same region
    items.sort(key=lambda t: (t[0], t[2]))
    return torch.tensor(items, dtype=torch.int32, device=rep.words.device).reshape(-1, 8)


def items_for(rep: Repacked, plan: Plan, mt: int) -> torch.Tensor:
    cap = min(plan.cols_per_item, max_item_cols(mt))
    return plan_items(rep, cap, grid=plan.blocks if plan.balanced else None,
                      item_cost=plan.item_cost, max_cols=max_item_cols(mt))


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------

@dataclasses.dataclass
class WindowGemvUnit:
    rep: Repacked
    table: torch.Tensor            # [2^L] bf16 or fp32 values (what a state decodes to)
    scale: torch.Tensor            # [rows] fp32 (ones for the value family)
    window_bits: int
    plan: Plan
    codes_of_state: "torch.Tensor | None" = None   # [2^L] u8 grid codes (E4M3 family)
    native: "torch.Tensor | None" = None           # [256] u8 (E4M3 family)
    family: str = "e4m3"
    items_by_mt: dict = dataclasses.field(default_factory=dict)   # items key -> (items, max_cols)
    #: The window state immediately before THIS unit's local row 0, one int32
    #: per column in ORIGINAL column order (``rep.cols`` long; a consumer
    #: indexes it through ``rep.perm``).  The compact loader
    #: (``tessera.compact_prep.prepare_window_compact``) always emits one --
    #: zeros for a whole unit or rank 0, the inherited/derived register for a
    #: row cut -- so a kernel can merge history for the first rows whose local
    #: bit count is below ``L`` without a missing-history branch.  ``None`` is
    #: the legacy prepared-unit spelling and is only legal at ``row_offset``
    #: 0, where the merge is the pinned zero start.
    initial_state: "torch.Tensor | None" = None
    #: This unit's local row 0 as an offset into the parent unit's rows.  A
    #: nonzero offset without ``initial_state`` would decode the cut from the
    #: wrong register, so ``__post_init__`` refuses it.
    row_offset: int = 0

    def __post_init__(self):
        # The start-state contract, checked where the unit is built: a
        # row-offset unit must carry its incoming history, and any state must
        # be the int32[cols] original-order tensor the compact loader emits.
        # Both refusals name the field and the fix; neither is reachable from
        # ``prepare_from_parsed``/``prepare_value_unit`` (which pass neither,
        # or refuse a start state outright -- the old GEMV lane reads no
        # history).
        if self.initial_state is not None:
            state = self.initial_state
            if state.dtype is not torch.int32:
                raise GrammarError(
                    f"a window unit's start state is int32[cols] in original "
                    f"column order; this one is {state.dtype}")
            if state.numel() != self.rep.cols:
                raise GrammarError(
                    f"a window unit's start state holds one register per "
                    f"column in original order ({self.rep.cols}); this one has "
                    f"{state.numel()} entries")
            if state.device != self.rep.words.device:
                raise GrammarError(
                    f"a window unit's start state must live beside its repacked "
                    f"body ({self.rep.words.device}); this one is on {state.device}")
        elif self.row_offset:
            raise GrammarError(
                f"this window unit is local rows [{self.row_offset}, "
                f"{self.row_offset + self.rep.rows}) of its parent -- a row "
                "cut below row 0 -- and carries no start state. Serving it "
                "from the pinned zero would decode its first ceil(L/R) rows "
                "to plausible wrong weights; a cut unit must carry the window "
                "state immediately before its local row 0 "
                "(initial_state int32[cols], original column order)")
        # Plan every M tile this unit can serve NOW.  ``plan_items`` reads the
        # run table back to Python (``rep.runs.tolist()``) and ``max_cols`` is
        # a device ``max``; neither can run inside a compiled forward, and a
        # first-call plan is exactly that (the first call is the trace).  A
        # dict handed in by ``with_plan(share_from=...)`` is already full and
        # is left alone.
        for key in self.serveable_keys():
            if key not in self.items_by_mt:
                items = items_for(self.rep, self.plan, key)
                self.items_by_mt[key] = (items, int(items[:, 3].max()) if items.numel() else 0)

    @property
    def rows(self) -> int:
        return self.rep.rows

    @property
    def cols(self) -> int:
        return self.rep.cols

    def permuted_start_state(self) -> "torch.Tensor | None":
        """The start state in the repack's column order, or ``None``.

        Entry ``j`` is column ``rep.perm[j]``'s register, which is the order a
        kernel walking the repacked runs reads its columns in: ``rep.perm``
        maps a repacked column back to the original one, so the state a run
        segment needs is ``permuted_start_state()[run_col]``.  A kernel merges
        it for the first rows whose local bit count is below the window width
        (``tessera.compact_prep`` documents the derivation).  The state is kept
        in original order on the unit -- that is what a channel-scale-style
        consumer expects, and what the artifact's INITIAL_STATE plane holds --
        and this is the one place the permutation is applied.
        """
        if self.initial_state is None:
            return None
        return self.initial_state.index_select(0, self.rep.perm.long())

    @property
    def items(self) -> torch.Tensor:
        return self.items_for(1)[0]

    @property
    def uniform(self) -> bool:
        return len(set(self.rep.rates)) == 1

    @staticmethod
    def items_key(mt: int) -> int:
        """The item table an M tile runs on.  ``items_for`` depends on ``mt``
        only through :func:`max_item_cols` (1024 at M <= 2, 256 above), so
        there are two tables, keyed 1 and 4; M = 8 runs the 4-key table."""
        return 1 if mt <= 2 else 4

    def serveable_keys(self) -> "tuple[int, ...]":
        """The item keys this unit can run: the 4-key table needs 8 rows per
        lane, which a rate-1 column does not have (``window_gemv`` refuses it)."""
        return (1,) if 1 in self.rep.rates else (1, 4)

    def items_for(self, mt: int) -> "tuple[torch.Tensor, int]":
        """``(items, max_cols)`` for an M tile, planned at preparation and kept."""
        return self.items_by_mt[self.items_key(mt)]

    def with_plan(self, plan: Plan, *, share_from: "WindowGemvUnit | None" = None) -> "WindowGemvUnit":
        """The same unit under another launch shape.

        ``share_from``: a replica -- a unit of the same repack layout -- under
        ``plan`` whose item tables this one reuses instead of planning its own.
        An item table is word offsets into the unit's own repacked words, so
        the licence to borrow one is ``Repacked.layout`` equality (the run
        table, the tile count, the device: exactly what ``plan_items`` reads),
        not the rows-by-columns shape and not the plan.  A same-shape donor at
        another rate used to pass on plan equality alone and installed
        descriptors past this unit's body (issue #297); it is refused here by
        the component that differs, before any launch.  A donor under a
        different plan is simply not shared from, as before: the unit then
        plans itself, correctly, and the caller merely saved nothing.
        """
        table = self.table
        if plan.table_dtype != table.dtype:
            table = self.table.float().to(plan.table_dtype)
        shared: dict = {}
        if share_from is not None and share_from.plan == plan:
            for (name, theirs), (_n, ours) in zip(share_from.rep.layout, self.rep.layout):
                if theirs != ours:
                    raise GrammarError(
                        "share_from: the donor's item tables describe a different repack -- "
                        f"{name}: donor {theirs}, this unit {ours}. An item table is word "
                        "offsets into the unit's own body, so tables are shared only between "
                        "repacks of one layout (replicas: equal run table, tile count and "
                        "device); plan this unit itself"
                    )
            shared = share_from.items_by_mt
        return dataclasses.replace(self, plan=plan, table=table.contiguous(), items_by_mt=shared)


#: What ``prepare_value_unit`` says when handed a start state.  The RULE --
#: the lane reads no shard start state -- has ONE home, the published
#: predicate (``ext.WINDOW_GEMV_LANE["requires"]["start_state"]``) decided by
#: ``scheme.decide_lane_requirements``, which ``prepare_from_parsed`` runs;
#: this text is the raw-bits entry point's spelling of the same class,
#: because that entry point takes body bits rather than a unit and has no
#: wire facts to hand the core.
_NO_START_STATE = (
    "this unit carries a shard start state (INITIAL_STATE, slicing.slice_unit), "
    "and the window GEMV does not take a start state: serving/csrc/window_gemv.cu "
    "supplies state_{-1} = 0 itself -- the L-bit pad that opens a wire column "
    "is not stored, and lane 0 of tile 0 reads its history from that zero pad. "
    "Taking one is a kernel change, not a packing change. Serve this shard "
    "through tessera.kernel_window (the Triton lane, which threads the state) "
    "or through the materialised FP8 path"
)


def _refuse_start_state(initial_state) -> None:
    """Fail closed on a TP shard rather than decode it from zero.

    The same answer ``lane_planes.pack_unit_for_kernel`` already gives a
    span-2 TCQ shard, and for the same reason: a shard packed against the
    pinned start decodes its first ``ceil(L/R)`` rows to plausible wrong
    weights, and a wrong weight raises nothing.
    """
    if initial_state is not None:
        raise GrammarError(_NO_START_STATE)


def lane_refusal_for_parsed(parsed) -> "str | None":
    """WHY this lane's published predicate refuses a unit, or ``None``.

    The loader's spelling of the ONE decision (#264): the facts come off the
    parsed object (``scheme.wire_facts_of_parsed``, the same reader the
    byte-time preflight uses) and the requirements are the build's own copy
    of the published block (``ext.WINDOW_GEMV_LANE`` -- the contract
    validator pins the packaged JSON equal to it), decided by
    ``scheme.decide_lane_requirements`` -- the same core the plan-time and
    byte-time gates run.  So what preflight calls READABLE, this loader
    loads, by construction; before this, the contract published four
    conditions while ``prepare_from_parsed`` refused nine, and a TP row
    shard read READABLE at preflight then fell back module by module.

    Takes a ``ParsedUnit`` or anything duck-shaped like one (the bf16 route
    hands its roles' parses through here).  A bare unit with no grid is
    refused by name rather than passed: absent evidence is not a pass.
    """
    from .serving.ext import WINDOW_GEMV_LANE, WINDOW_GEMV_MODULE_NAME
    from .metadata import decide_lane_requirements
    from .serving.scheme import wire_facts_of_parsed

    refusals = decide_lane_requirements(
        WINDOW_GEMV_MODULE_NAME, WINDOW_GEMV_LANE["requires"],
        wire_facts_of_parsed(parsed))
    if not refusals:
        return None
    return "; ".join(refusals) + " -- this lane does not read the unit and the route's materialised path serves it"


def _check_window_bits(window_bits: int) -> None:
    if int(window_bits) not in WINDOW_BITS_SUPPORTED:
        raise GrammarError(
            f"window_bits {window_bits}: this build instantiates {WINDOW_BITS_SUPPORTED}"
        )


def prepare_from_parsed(parsed, *, plan: "Plan | None" = None, M: int = 1,
                        table_dtype: torch.dtype = torch.bfloat16) -> WindowGemvUnit:
    """A parsed E4M3 window unit over a CHANNEL plane -> the GEMV's unit.

    Refuses, naming why, everything the PUBLISHED lane predicate refuses --
    :func:`lane_refusal_for_parsed`, the one decision every gate shares
    (#264), covering the body, the plane, RELEASE overrides, diagonals,
    rotation, a shard start state, the grid's arity, the rates and the
    window width -- plus this entry point's own table-build clause: the
    E4M3 value table is ``native[window_codes]``, so the grid must be a
    256-code hardware grid with ``native`` bytes.  That clause is not part
    of the lane predicate on purpose (the same kernel reads BF16 window
    wire through :func:`prepare_value_unit`, whose scalar grid has 65536
    codes and whose table is the values themselves), and no wire the
    predicate admits on the FP8 route can violate it -- it catches a
    mis-routed parse, not a wire.  Excluded from the contract is not
    homeless: the clause is
    :func:`tessera.alphabet.require_hardware_byte_grid`, which is where all
    three of its legs live (tessera#277).
    """
    unit, grid = parsed.unit, parsed.grid
    refusal = lane_refusal_for_parsed(parsed)
    if refusal is not None:
        raise GrammarError(refusal)
    require_hardware_byte_grid(grid, purpose="the window GEMV")
    if unit.window_codes is None:
        raise GrammarError("a window body needs the unit's table")
    _check_window_bits(unit.window_bits)
    if unit.scale_rows is None:
        raise GrammarError("a CHANNEL plane needs scale_rows")
    device = unit.body_bits.device
    if device.type != "cuda":
        device = torch.device("cuda")
    codes_of_state = unit.window_codes.to(device=device, dtype=torch.uint8).contiguous()
    if codes_of_state.numel() != 1 << unit.window_bits:
        raise GrammarError(
            f"the window table holds {codes_of_state.numel()} entries, window_bits "
            f"{unit.window_bits} needs {1 << unit.window_bits}"
        )
    native = torch.tensor(grid.native, dtype=torch.uint8, device=device)
    value_of_code = native.view(torch.float8_e4m3fn).float()         # [256]
    table = value_of_code[codes_of_state.long()].to(table_dtype).contiguous()
    scale = (unit.scale_rows.to(device).float() * float(unit.scale_global)).reshape(-1).contiguous()
    rep = repack_window_body(unit.body_bits.to(device), tuple(unit.rates))
    if scale.numel() != rep.rows:
        raise GrammarError(f"{scale.numel()} row scales for {rep.rows} rows")
    if plan is None:
        plan = default_plan(rep.rows, rep.cols, M, table_dtype=table_dtype,
                            window_bits=int(unit.window_bits))
    _ext()   # built (or found) at load, never on the first call -- see the module docstring
    return WindowGemvUnit(
        rep=rep, table=table, scale=scale, window_bits=int(unit.window_bits), plan=plan,
        codes_of_state=codes_of_state, native=native, family="e4m3",
    )


def prepare_value_unit(body_bits: torch.Tensor, rates: "tuple[int, ...]", window_bits: int,
                       values: torch.Tensor, *, scale: "torch.Tensor | None" = None,
                       plan: "Plan | None" = None, M: int = 1,
                       initial_state: "torch.Tensor | None" = None,
                       table_dtype: torch.dtype = torch.bfloat16) -> WindowGemvUnit:
    """The value family: a window body whose table holds values (bf16) rather
    than grid codes.  Same kernel; the optional per-row fp32 ``scale`` is
    applied once on the accumulated output (never folded into the table or a
    bf16 tile -- see :func:`decode_values`); ``None`` means ones.

    ``initial_state`` exists only to be refused.  This entry point takes raw
    bits rather than a unit, so a caller holding a ``slicing.SlicedUnit`` would
    otherwise pass ``unit.body_bits`` and drop the shard's start state with
    nowhere for the lane to say so; the keyword is the place it says so.
    """
    _refuse_start_state(initial_state)
    _check_window_bits(window_bits)
    if values.numel() != 1 << window_bits:
        raise GrammarError(f"{values.numel()} table values for window_bits {window_bits}")
    device = body_bits.device if body_bits.is_cuda else torch.device("cuda")
    rep = repack_window_body(body_bits.to(device), tuple(rates))
    table = values.to(device=device, dtype=torch.float32).to(table_dtype).contiguous()
    if scale is None:
        scale = torch.ones(rep.rows, dtype=torch.float32, device=device)
    scale = scale.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
    if plan is None:
        plan = default_plan(rep.rows, rep.cols, M, table_dtype=table_dtype,
                            window_bits=int(window_bits))
    _ext()   # at load, as prepare_from_parsed
    return WindowGemvUnit(
        rep=rep, table=table, scale=scale, window_bits=int(window_bits), plan=plan, family="value",
    )


# --------------------------------------------------------------------------
# ops
# --------------------------------------------------------------------------

def _m_tile(M: int) -> int:
    """The M tile this batch asks for: the smallest rung of :data:`M_TILES`
    that holds it.  What it GETS is :func:`tile_for_budget`'s answer, which is
    the same rung wherever no shared-memory ceiling binds."""
    for tile in M_TILES:
        if M <= tile:
            return tile
    raise GrammarError(f"M={M} exceeds the GEMV's {GEMV_MAX_M}; the materialised path serves prefill")


def _gemv_concrete(x: torch.Tensor, words: torch.Tensor, items_1: torch.Tensor, items_4: torch.Tensor,
                   perm: torch.Tensor, table: torch.Tensor, scale: torch.Tensor,
                   tile_words: int, rows: int, window_bits: int, rpl: int, warps: int, blocks: int,
                   max_cols_1: int, max_cols_4: int, rate_one: bool, uniform: bool, ablation: int,
                   out: "torch.Tensor | None" = None) -> torch.Tensor:
    """The GEMV from a CONCRETE ``[M, K]``: the one launch site.

    Everything that reads ``M`` lives here -- the tile, the rate-1 refusal, the
    pad, the ``[:M]`` slice -- and here it is a Python integer: the custom op
    below runs this at call time, outside the trace, and the ``out=``
    instrument path calls it eagerly.

    The tile is also the only place the device's shared-memory ceiling can be
    honoured, because this is the only place a launch happens
    (RobTand/tessera#468).  ``_m_tile`` says which tile the batch asks for;
    :func:`tile_for_budget` says which one the device will grant, reading the
    budget :func:`device_shared_mem_per_block` probes.  Where no ceiling binds
    -- every CUDA part -- the two are the same rung and this is the pre-#468
    dispatch, launch for launch.  Where one does, a smaller tile is run as many
    times as it takes to cover the rows: on a 64 KiB workgroup the MT=8 launch
    asks 66,048 B and is not granted, so M in 5..8 runs the MT=4 launch twice,
    which is §4.2 of the RDNA3.5 design.  The rows are split, never dropped:
    ``x`` is padded to a whole number of tiles once and each launch reads its
    own slice of it into the matching slice of one output.

    The budget is probed per call rather than cached.  Both halves of the probe
    (``torch.cuda.is_available``, ``get_device_properties``) are already cached
    inside torch, and a cache here would have to be invalidated -- and would
    read a device that is no longer the one in front of it.
    """
    M, K = x.shape
    mt = tile_for_budget(_m_tile(M), device_shared_mem_per_block(x.device.index),
                         table_dtype=table.dtype, window_bits=window_bits)
    if mt <= 2:
        items, max_cols = items_1, max_cols_1
    else:
        items, max_cols, rpl = items_4, max_cols_4, 8
    if rate_one and rpl != 16:
        # One gate for BOTH ways an 8-row launch reaches a rate-1 column:
        # M > 2 forces rpl=8, and at M <= 2 the plan's own rpl survives --
        # where ``run_item_if_lane<RPL=8, R=1>`` is compiled out and would
        # accumulate NOTHING, silently (issue #240).  The gate reads the
        # resolved rpl, so a supplied Plan(rpl=8) -- or default_plan(M=4)'s --
        # is refused by name at M=1/2 instead of dropping the columns.
        why = (f"M={M} runs 8 rows per lane" if mt >= 4
               else f"the plan's rpl={rpl} runs {rpl} rows per lane at M={M}")
        raise GrammarError(
            f"{why}, and a rate-1 column has no {rpl}-row lane (a byte of "
            "history is too short for L=14); serve rate-1 columns on a 16-row "
            "plan (rpl=16) or through the materialised path"
        )
    launches = -(-M // mt)                 # tiles it takes to cover the rows
    padded = launches * mt                 # <= _m_tile(M), so a caller's out= still holds it
    if padded != M:
        x = torch.cat([x, torch.zeros(padded - M, K, dtype=x.dtype, device=x.device)], 0)
    x = x.contiguous()
    if out is None:
        out = torch.zeros(padded, rows, dtype=torch.float32, device=x.device)
    ext = _ext()
    for first in range(0, padded, mt):
        ext.window_gemv(
            words, items, int(tile_words), perm if not uniform else perm[:0],   # identity: no gather
            table, scale, x[first:first + mt], out[first:first + mt],
            int(window_bits), int(rpl), int(warps),
            int(blocks), int(max_cols), int(ablation),
        )
    return out if padded == M else out[:M]


# The serving shape (``serving/ops.py`` and ``kernel_window.py`` say why at
# length): a functional custom op, ``mutates_args=()``, that owns the tensor
# it returns.  Dynamo traces it as one opaque node -- no branch on the token
# dim, no pybind symbol, no ``lru_cache`` wrapper, no build lock -- and the
# fake impl below shapes the output from ``x.shape[0]`` symbolically.
@torch.library.custom_op("tessera_window_gemv::gemv", mutates_args=())
def _gemv_op(x: torch.Tensor, words: torch.Tensor, items_1: torch.Tensor, items_4: torch.Tensor,
             perm: torch.Tensor, table: torch.Tensor, scale: torch.Tensor,
             tile_words: int, rows: int, window_bits: int, rpl: int, warps: int, blocks: int,
             max_cols_1: int, max_cols_4: int, rate_one: bool, uniform: bool, ablation: int,
             ) -> torch.Tensor:
    return _gemv_concrete(x, words, items_1, items_4, perm, table, scale, tile_words, rows,
                          window_bits, rpl, warps, blocks, max_cols_1, max_cols_4, rate_one,
                          uniform, ablation)


@_gemv_op.register_fake
def _gemv_op_fake(x, words, items_1, items_4, perm, table, scale, tile_words, rows, window_bits,
                  rpl, warps, blocks, max_cols_1, max_cols_4, rate_one, uniform, ablation):
    return x.new_empty((x.shape[0], rows), dtype=torch.float32)


def _op_args(unit: WindowGemvUnit) -> tuple:
    """The unit as the op's arguments: tensors and Python scalars, nothing
    the trace has to look inside."""
    # Serving holders also use this boundary directly, bypassing window_gemv.
    # Refuse before the tag is erased into the legacy custom-op arguments.
    require_legacy_word_layout(unit.rep.word_layout, "the window GEMV argument boundary")
    items_1, max_cols_1 = unit.items_for(1)
    if 4 in unit.items_by_mt:
        items_4, max_cols_4 = unit.items_for(4)
    else:
        items_4, max_cols_4 = items_1[:0], 0     # refused before it is read
    plan = unit.plan
    return (
        unit.rep.words, items_1, items_4, unit.rep.perm, unit.table, unit.scale,
        int(unit.rep.tile_words), int(unit.rows), int(unit.window_bits), int(plan.rpl),
        int(plan.warps), int(plan.blocks), int(max_cols_1), int(max_cols_4),
        1 in unit.rep.rates, unit.uniform,
    )


def window_gemv(unit: WindowGemvUnit, x: torch.Tensor, *, out: "torch.Tensor | None" = None,
                ablation: int = 0) -> torch.Tensor:
    """``x [M, K] bf16 -> [M, rows] fp32``: the wire read directly.

    Without ``out`` this is the functional custom op ``tessera_window_gemv::gemv``
    -- the shape a compiled forward traces (module docstring).  ``out`` is the
    bench's instrument: a caller-owned zeroed fp32 ``[M_tile, rows]`` buffer
    the launch accumulates into with atomics, run eagerly through the same
    concrete launch; never a serving path, and not traceable.
    ``ablation``: 0 the kernel; 1 no table gather; 2 no wire read; 3 no FMA;
    4 neither read -- the instruments behind the receipt, never a result.
    """
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise GrammarError("x must be a CUDA bf16 [M, K] tensor")
    if x.shape[1] != unit.cols:
        raise GrammarError(f"x has {x.shape[1]} features, the unit {unit.cols} columns")
    require_legacy_word_layout(getattr(unit.rep, "word_layout", WORD_LAYOUT_LEGACY),
                               "the window_gemv lane")
    if out is None:
        return _gemv_op(x, *_op_args(unit), int(ablation))
    return _gemv_concrete(x, *_op_args(unit), int(ablation), out=out)


def window_linear(unit: WindowGemvUnit, x: torch.Tensor) -> torch.Tensor:
    """The module seam: ``x [..., K] bf16 -> [..., rows] bf16``."""
    lead = x.shape[:-1]
    y = window_gemv(unit, x.reshape(-1, x.shape[-1]).to(torch.bfloat16))
    return y.to(torch.bfloat16).reshape(*lead, unit.rows)


def decode_codes(unit: WindowGemvUnit) -> torch.Tensor:
    """Debug: the grid code at every position, ``uint8 [rows, cols]``, from the
    repacked words through the kernel's own state extraction."""
    if unit.codes_of_state is None:
        raise GrammarError("the value family has no grid codes to decode")
    require_legacy_word_layout(getattr(unit.rep, "word_layout", WORD_LAYOUT_LEGACY),
                               "window_decode")
    out = torch.empty(unit.rows, unit.cols, dtype=torch.uint8, device=unit.rep.words.device)
    _ext().window_decode(
        unit.rep.words, int(unit.rep.tile_words), int(unit.rep.n_tiles), unit.rep.runs,
        unit.rep.perm, unit.codes_of_state, int(unit.window_bits), out,
    )
    return out


def decode_values(unit: WindowGemvUnit) -> torch.Tensor:
    """The value family's prefill tile: the **raw** table value at every
    position, ``bf16 [rows, cols]``, the row scale NOT folded in.

    Folding ``s_i`` into a bf16 tile adds one rate-independent bf16 rounding
    (0.0011-0.0022 absolute measured on GLM experts).  Its share of the error
    grows as the coding error shrinks underneath it, but a share composes in
    quadrature -- the 15.4% share at R = 7 is a 1.2% error gap and a 2.4%
    squared-error gap -- and served at R = 7 the twin's KL is 1.0011x the
    route's on ``all`` and 0.9961x on ``confident``, i.e. below what the
    corpus resolves, so no fold win is claimed
    (``tessera-bf16-route-served-2026-09-02.md`` §3, #45).  The contract is
    unchanged: the tile is the table's values, and the per-row fp32
    ``unit.scale`` goes to the GEMM epilogue
    (``y_i = s_i * sum_k t_ik x_k``), exactly as the fused GEMV applies it
    once on the accumulated fp32 output.
    """
    if unit.family != "value":
        raise GrammarError("decode_values is the value family's tile; use decode_fp8 for E4M3")
    require_legacy_word_layout(getattr(unit.rep, "word_layout", WORD_LAYOUT_LEGACY),
                               "window_decode")
    table = unit.table if unit.table.dtype == torch.bfloat16 else unit.table.to(torch.bfloat16)
    out = torch.empty(unit.rows, unit.cols, dtype=torch.bfloat16, device=unit.rep.words.device)
    _ext().window_decode(
        unit.rep.words, int(unit.rep.tile_words), int(unit.rep.n_tiles), unit.rep.runs,
        unit.rep.perm, table.contiguous(), int(unit.window_bits), out,
    )
    return out


def decode_fp8(unit: WindowGemvUnit) -> "tuple[torch.Tensor, torch.Tensor]":
    """Debug: ``(bytes uint8 [rows, cols], scale fp32 [rows])`` -- what
    ``materialize_fp8`` returns, from the kernel's decode."""
    if unit.native is None:
        raise GrammarError("the value family has no native bytes")
    return unit.native[decode_codes(unit).long()], unit.scale


def reference_states(body_bits: torch.Tensor, rates: "tuple[int, ...]", window_bits: int) -> torch.Tensor:
    """The definition, one step at a time: ``state_t = ((state_{t-1} << R) | bits_t) mod 2^L``
    from ``state_{-1} = 0`` down every column.  int64 ``[rows, cols]``.  Slow; for tests."""
    rows, cols = body_bits.shape
    mask = (1 << window_bits) - 1
    rate = torch.tensor(rates, dtype=torch.int64, device=body_bits.device)
    bits = body_bits.to(torch.int64)
    states = torch.empty(rows, cols, dtype=torch.int64, device=body_bits.device)
    state = torch.zeros(cols, dtype=torch.int64, device=body_bits.device)
    for t in range(rows):
        state = ((state << rate) | bits[t]) & mask
        states[t] = state
    return states
