"""MSL 4.1 kernels for the Tessera window wire on Apple Silicon (unattested, tessera#2567).

Imports the standard library and ``mlx.core`` only, and refuses an MLX below ``MLX_MIN`` at
import.  The wire's geometry (window bits, tile code arity, the widest rate) comes from ``metal_ops``, which reads it from the planes.
Every kernel is generated as a Python string and compiled by ``mx.fast.metal_kernel``.

Wire facts the kernels use (``metal_reference`` is the oracle):

* A column chunk of tile ``t`` is ``hr / 32 * rate`` words at ``t * tile_words + base * hr / 512``,
  where tile ``t`` holds ``hr = min(512, rows_p - 512 t)`` code rows: every tile is whole but
  the last, which ``rows_p`` may cut (tessera#2695).  A code row's ``rate`` bits are MSB first
  and never leave the chunk.
* The state of code row ``i`` is the last ``WB`` bits of ``prefix || chunk[0 : (i + 1) * rate)``.
  ``prefix`` is the cut's ``initial_state`` in tile 0 and the previous tile's chunk otherwise.
* Table values: BF16 is bf16 bits; E4M3 is the byte widened to exact ``half`` bits (the NaN
  codes ``0x7F`` and ``0xFF`` stay NaN); E2M1 is a byte of two nibbles, the high nibble for the
  even weight row.

Numerics.  The GEMV (dense and routed) accumulates ``ceil(K / (32 S))`` products per lane with
``fma``.  A xor 16, 8, 4, 2, 1 butterfly reduces the 32 lanes: each accumulator gets the xor
tree's sum, bit for bit.  The ``S`` K-splits merge in fixed order, then one FP32 epilogue runs.
BF16 and E4M3 accumulate the table value and multiply by ``row_scale`` after the dot.  That is
one rounding more than the oracle's weight ``fl32(value * row_scale)``.  E2M1 forms the oracle's
weight ``e2m1 * fl32(e4m3(scale) * global_scale)`` and has no epilogue.  The NAX paths multiply
exact operands and accumulate in FP32, in an order the hardware sets.  SwiGLU uses
``precise::exp`` and ``precise::divide``.  The GPU flushes FP32 subnormals to zero; the NumPy
oracle keeps them.
"""
from __future__ import annotations

import dataclasses
import functools
import re

import mlx.core as mx

#: the first MLX release that puts each input's dtype and passing mode (``constant`` below 8 elements, else
#: ``device``) in the name of a ``metal_kernel``.  An older MLX keys its library on ``name`` alone, so it compiles a
#: kernel again each time an input changes dtype or crosses 8 elements (tessera#3022)
MLX_MIN = (0, 32, 0)
#: a three-integer release, then the PEP 440 segments in their normalized spelling: pre, post, dev, local
_MLX_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)((?:a|b|rc)\d+)?(?:\.post\d+)?(\.dev\d+)?(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?",
                          re.ASCII)


def _require_mlx(version) -> None:
    """Refuse, by name, an MLX below ``MLX_MIN``, a pre-release of it, or a version that does not parse."""
    m = _MLX_VERSION.fullmatch(version) if isinstance(version, str) else None
    release = tuple(map(int, m.groups()[:3])) if m else ()
    # at the floor a pre-release or a ``.dev`` build is refused: it can be older than the fix
    if release < MLX_MIN or (release == MLX_MIN and (m[4] or m[5])):
        floor = ".".join(map(str, MLX_MIN))
        raise RuntimeError(
            f"the Tessera Metal kernels need mlx >= {floor}, but mlx.core.__version__ is {version!r}: an older MLX "
            f"compiles a kernel again each time an input changes dtype or size; run `pip install 'mlx>={floor}'`")


_require_mlx(getattr(mx, "__version__", None))

FAM_BF16, FAM_E4M3, FAM_E2M1 = 0, 1, 2
FAM_NAME = ("bf16", "e4m3", "e2m1")
#: ``maxThreadgroupMemoryLength`` of the M5 Pro (``MTLDevice``, ``probes/mtl_caps.out``)
TG_BYTES = 32768
#: zero words after a unit's last chunk: a body reads at most one word past it (the realign word or
#: the second word of a two-word read); four keep the next buffer 16-byte aligned
PAD_WORDS = 4
#: ``cmeta.x`` packs ``(base << RATE_BITS) | rate``
RATE_BITS = 4
_RATE_MASK = (1 << RATE_BITS) - 1
#: the NAX K step: permuted columns decoded into threadgroup memory per step
KT = 32
ACT = {mx.float16: "half", mx.bfloat16: "bfloat", mx.float32: "float"}
_CT_BYTES = {"float": 4, "uint": 4, "int": 4, "atomic_uint": 4, "half": 2, "bfloat": 2, "ushort": 2,
             "uchar": 1}
#: the kernels' integer scalars, read from one ``int32`` array (Metal binds at most 31 buffers)
DIMS = ("n_experts", "k_slots", "M", "K", "rows", "code_rows", "rows_p", "n_rb",
        "g_tstride", "u_tstride", "tstride", "g_splane_n", "u_splane_n", "splane_n", "g_hc", "u_hc", "hc")

_BASE = "#include <metal_stdlib>\nusing namespace metal;\n"
_NAX_BASE = ("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
             "using namespace mpp::tensor_ops;\n")
#: helper -> (names that mean a kernel reads it, source); a kernel gets only what it reads (-Wall clean)
_HELPERS = (
    (("tk_bits", "tk_window"), r"""
// bits [s, s + n) of the chunk at word w0, MSB first; 1 <= n <= 14, so the shift is in 19..63.
template <typename WP>
static inline uint tk_bits(WP words, ulong w0, uint s, uint n) {
    const ulong w = w0 + ulong(s >> 5);
    const ulong pair = (ulong(words[w]) << 32) | ulong(words[w + 1]);
    return uint(pair >> (64u - (s & 31u) - n)) & ((1u << n) - 1u);
}
"""),
    (("tk_window",), r"""
// The window after the first e bits of tile t's chunk (cw: its first word, cp: the whole chunk of
// tile t - 1, p: the permuted column).
template <int WB, int TR, typename WP, typename IP>
static inline uint tk_window(WP words, ulong cw, ulong cp, uint t, uint r, uint e, IP init, uint p) {
    if (e >= uint(WB)) return tk_bits(words, cw, e - uint(WB), uint(WB));
    const uint prev = t == 0u ? uint(init[p]) : tk_bits(words, cp, uint(TR) * r - uint(WB), uint(WB));
    return e == 0u ? prev : (((prev << e) | tk_bits(words, cw, 0u, e)) & ((1u << WB) - 1u));
}
"""),
    (("tk_e2m1",), r"""
// An E2M1 nibble as float, exactly: its bits placed in a half are the value * 2^-14.
static inline float tk_e2m1(uint n) {
    return float(as_type<half>(ushort(((n & 8u) << 12) | ((n & 7u) << 9)))) * 16384.0f;
}
"""),
    (("tk_silu_mul",), r"""
static inline float tk_silu_mul(float g, float u) { return precise::divide(g, 1.0f + precise::exp(-g)) * u; }
"""),
)


def header(src: str, nax: bool = False) -> str:
    """The includes and only the helpers ``src`` reads."""
    used = [body for names, body in _HELPERS if any(re.search(rf"\b{n}\b", src) for n in names)]
    return _BASE + (_NAX_BASE if nax else "") + "".join(used)


def threadgroup_bytes(src: str) -> int:
    """Bytes of every ``threadgroup T name[N];`` array the source declares (any other form or unknown type is refused)."""
    decls = re.findall(r"(?<![<(])\bthreadgroup\b", src)
    matches = re.findall(r"threadgroup\s+(\w+)\s+(\w+)\[(\d+)\];", src)
    if len(matches) != len(decls):
        raise ValueError(
            f"threadgroup: found {len(decls)} declaration(s) but only {len(matches)} matched 'threadgroup T name[N];'")
    total = 0
    for ctype, name, count in matches:
        if ctype not in _CT_BYTES:
            raise ValueError(f"threadgroup array {name}: element type {ctype!r} has no known size")
        total += _CT_BYTES[ctype] * int(count)
    return total


@dataclasses.dataclass(frozen=True, eq=False)
class Kernel:
    """A compiled kernel, the inputs it reads (bound by name) and its source."""

    name: str
    source: str
    inputs: "tuple[str, ...]"
    nax: bool
    fn: object

    def __call__(self, bound: dict, **launch):
        return self.fn(inputs=[bound[n] for n in self.inputs], **launch)


def _kernel(name: str, src: str, inputs, outputs=("out",), nax: bool = False) -> Kernel:
    """Compile ``src``; refuse it by name first when its threadgroup arrays exceed ``TG_BYTES``."""
    tg = threadgroup_bytes(src)
    if tg > TG_BYTES:
        raise ValueError(f"{name}: {tg} B of threadgroup memory exceed the {TG_BYTES} B limit")
    used = tuple(n for n in inputs if re.search(rf"\b{n}\b", src))
    fn = mx.fast.metal_kernel(name=name, input_names=list(used), output_names=list(outputs), source=src,
                              header=header(src, nax), ensure_row_contiguous=False)
    return Kernel(name, src, used, nax, fn)


def _dims(src: str) -> str:
    """``const int name = dims[i];`` for each scalar ``src`` reads."""
    return "\n    ".join(f"const int {n} = dims[{i}];" for i, n in enumerate(DIMS) if re.search(rf"\b{n}\b", src))


def b_type(fams, a_ct: str) -> str:
    """The NAX B operand type that holds every decoded weight of ``fams`` exactly against A of ``a_ct``.

    E2M1 x E4M3 scale products have at most 6 significant bits in [2^-10, 2688], so half holds them;
    ``float x fp8`` and ``bfloat x fp8`` do not compile (``probe_nax_types.json``).
    """
    if FAM_E2M1 in fams:
        return "half"
    if all(f == FAM_E4M3 for f in fams):
        return "fp8" if a_ct == "half" else "half"
    return "bfloat"


# ---------------------------------------------------------------------------
# shared bodies: window states, one rate's block, the per-family weight
# ---------------------------------------------------------------------------


def _window_expr(P: str, end: int, wb: int) -> str:
    """The state whose window ends at bit ``end`` of the block (words P##w0.., P##st0 before it)."""
    mask = (1 << wb) - 1
    if end < wb:
        return f"((({P}st0 << {end}u) | ({P}w0 >> {32 - end}u)) & {mask}u)"
    k, o = (end - wb) >> 5, (end - wb) & 31
    if o + wb <= 32:
        return f"(({P}w{k} >> {32 - o - wb}u) & {mask}u)"
    return f"((({P}w{k} << {o + wb - 32}u) | ({P}w{k + 1} >> {64 - o - wb}u)) & {mask}u)"


def _rate_body(P: str, r: int, rb: int, wb: int, aligned: bool, step) -> str:
    """Load the block's words, then ``step(j)`` with ``st`` the state of code row j, for j < rb.

    An aligned block starts on a word (``rb * r`` a multiple of 32); otherwise the words are
    realigned by the run-time bit phase ``ph`` (no shift by 32: guarded by ``ph != 0``).
    """
    nw = -(-rb * r // 32)
    if aligned:
        loads = " ".join(f"const uint {P}w{k} = {P}words[{P}wi + {k}u];" for k in range(nw))
        realign = ""
    else:
        loads = " ".join(f"uint {P}w{k} = {P}words[{P}wi + {k}u];" for k in range(nw + 1))
        realign = (f"if ({P}ph != 0u) {{ "
                   + " ".join(f"{P}w{k} = ({P}w{k} << {P}ph) | ({P}w{k + 1} >> (32u - {P}ph));" for k in range(nw))
                   + " }")
    rows = "".join(f"\n            st = {_window_expr(P, (j + 1) * r, wb)};" + step(j) for j in range(rb))
    return f"{{ {loads} {realign}\n            uint st;{rows} }}"


def _chunk(P: str, wbase: str, tr: int) -> str:
    """``{P}cw``, the column's chunk in tile ``t`` (``hr`` code rows), and ``{P}cp``, its whole chunk in tile ``t - 1``."""
    return f"""
        const uint {P}cb = cmv.x >> {RATE_BITS}u;
        const ulong {P}tb = {wbase}ulong(t) * {P}tw;
        const ulong {P}cp = {P}tb - {P}tw + ulong({P}cb);
        const ulong {P}cw = {P}tb + ulong(({P}cb >> 4u) * (min({tr}u, uint(rows_p) - t * {tr}u) >> 5u));"""


def _setup(P: str, fam: int, wb: int, tr: int, aligned: bool) -> str:
    """Per column: chunk word, block word, the state before the block, the E2M1 scale row."""
    mask = (1 << wb) - 1
    if aligned:
        st0 = (f"const uint {P}raw0 = {P}words[e0 != 0u ? {P}wi - 1u : (t != 0u ? {P}cp + {tr // 32}u * r - 1u : {P}cw)];\n"
               f"        const uint {P}st0 = (e0 == 0u && t == 0u ? uint({P}pi[p]) : {P}raw0) & {mask}u;")
    else:
        st0 = (f"const uint {P}st0 = tk_window<{wb}, {tr}>({P}words, {P}cw, {P}cp, t, r, e0, {P}pi, p);\n"
               f"        const uint {P}ph = e0 & 31u;")
    scale = (f"\n        const auto {P}sp = {P}spl + ulong(col / uint({P}hc)) * ulong(code_rows) + ulong(i0);"
             if fam == FAM_E2M1 else "")
    return _chunk(P, f"{P}wbase + ", tr) + f"""
        const ulong {P}wi = {P}cw + ulong(e0 >> 5);
        {st0}{scale}"""


def _value(P: str, fam: int) -> str:
    """The table value of state ``st`` as float (BF16 bits, or E4M3 widened to half bits)."""
    if fam == FAM_BF16:
        return f"as_type<float>(uint({P}lt[st]) << 16)"
    return f"float(as_type<half>({P}lt[st]))"


def _proj_pointers(P: str, fam: int, own_cm: bool = True, lut: str = "lut", rse: bool = True) -> str:
    """Expert ``e``'s planes of projection ``P`` (every expert shares rows, cols and code_rows)."""
    cm = (f"\n        const device uint2* {P}cm = (const device uint2*)({P}cmeta) + ulong(e) * ulong(K);"
          if own_cm else "")
    s = f"""
        const ulong {P}wbase = {P}emeta[2u * e];
        const ulong {P}tw = {P}emeta[2u * e + 1u];{cm}
        const auto {P}pi = {P}pinit + ulong(e) * ulong(K);
        const auto {P}lt = {P}{lut} + ulong(e) * ulong({P}tstride);"""
    if fam == FAM_E2M1:
        return s + f"\n        const auto {P}spl = {P}splane + ulong(e) * ulong({P}splane_n);"
    return s + (f"\n        const auto {P}rse = {P}rs + ulong(e) * ulong(rows);" if rse else "")


def _drop_unused(body: str, decl: str, name: str) -> str:
    """``body`` without ``decl`` when nothing else reads ``name`` (keeps -Wall quiet)."""
    return body if len(re.findall(rf"\b{name}\b", body)) > 1 else body.replace(decl, "")


def _proj_inputs(P: str, fam: int, lut: str = "lut") -> list:
    common = [f"{P}words", f"{P}emeta", f"{P}cmeta", f"{P}pinit", f"{P}{lut}"]
    return common + ([f"{P}splane", f"{P}s16g", f"{P}s16r", f"{P}gsc"] if fam == FAM_E2M1 else [f"{P}rs"])


def _e2m1_tables(prefixes, src: str, threads: int) -> "tuple[str, str]":
    """The 16 E2M1 values and each E2M1 projection's 16 block scales of expert ``e`` in threadgroup memory
    (16 entries in 16 banks: no conflict).  ``src`` s16g gives the oracle's weights ``fl32(e2m1 * scale)``;
    s16r the exact ``e2m1 * e4m3`` products (the global scale follows the dot)."""
    if not prefixes:
        return "", ""
    decl = "\n    threadgroup float tk_e2v[16];" + "".join(f"\n    threadgroup float {P}s16[16];" for P in prefixes)
    loads = " ".join(f"{P}s16[tid] = {P}{src}[16u * e + tid];" for P in prefixes)
    return decl, f"""
    if (tid < 16u) {{ tk_e2v[tid] = tk_e2m1(tid); {loads} }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""


def _e2m1_pair(P: str) -> "tuple[str, str]":
    """The even and odd row's weight of code byte ``pb`` and scale byte ``sb`` (high nibbles: the even row)."""
    return f"tk_e2v[pb >> 4] * {P}s16[sb >> 4]", f"tk_e2v[pb & 15u] * {P}s16[sb & 15u]"


# ---------------------------------------------------------------------------
# gather_rows: one thread per (token, permuted column); float32 is bit-exact with the oracle
# ---------------------------------------------------------------------------

_GATHER_VALUE = {
    FAM_BF16: "const float w = as_type<float>(uint(lut[st]) << 16) * rs[id];",
    FAM_E4M3: "const float w = float(as_type<half>(lut[st])) * rs[id];",
    FAM_E2M1: """const uint pb = lut[st];
    const ulong si = ulong(col / uint(hc)) * ulong(rows) + ulong(id);
    const uint sb = splane[si >> 1];
    const float w = tk_e2m1((id & 1) ? (pb & 15u) : (pb >> 4)) * s16g[(si & 1ul) ? (sb & 15u) : (sb >> 4)];""",
}


@functools.lru_cache(maxsize=None)
def gather_kernel(fam: int, wb: int, tr: int, ar: int) -> Kernel:
    """``out[b, c] = W[ids[b], c]``.  Ids are read at their own integer dtype and compared as 64-bit values,
    so an id outside ``0..rows-1`` (of any dtype) gives a NaN row and reads no plane."""
    body = f"""
    const uint p = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    if (p >= uint(K)) return;
    const uint2 cmv = ((const device uint2*)cmeta)[p];
    const uint col = cmv.y;
    const ulong o = ulong(b) * ulong(K) + ulong(col);
    const long id = long(ids[b]);
    if (id < 0 || id >= long(rows)) {{ out[o] = OT(NAN); return; }}
    const uint i = uint(id) / {ar}u;
    const uint t = i / {tr}u, loc = i % {tr}u;
    const uint r = cmv.x & {_RATE_MASK}u;
    const ulong tw = emeta[1];{_chunk('', '', tr)}
    const uint st = tk_window<{wb}, {tr}>(words, cw, cp, t, r, (loc + 1u) * r, pinit, p);
    {_GATHER_VALUE[fam]}
    out[o] = OT(w);
    """
    src = f"\n    {_dims(body)}{body}"
    return _kernel(f"tk_gather_{FAM_NAME[fam]}_wb{wb}_ar{ar}", src, ["ids", *_proj_inputs("", fam), "dims"])


# ---------------------------------------------------------------------------
# the GEMV: dense (item = activation rows) and routed (item = one expert and its pairs)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DecodeCfg:
    """One GEMV schedule: ``rb`` code rows per lane, ``mt`` activation rows (pairs) per work item,
    ``s`` K-split simdgroups and ``g`` row-block simdgroups per threadgroup."""

    rb: int
    mt: int = 1
    s: int = 2
    g: int = 2

    def __post_init__(self):
        if self.rb < 4 or self.rb & (self.rb - 1) or self.mt < 1 or self.mt & (self.mt - 1):
            raise ValueError(f"DecodeCfg: rb {self.rb} must be a power of two >= 4 and mt {self.mt} a power of two")
        if not 32 <= self.threads <= 1024:
            raise ValueError(f"DecodeCfg: {self.threads} threads per threadgroup is outside 32..1024")

    @property
    def threads(self) -> int:
        return 32 * self.s * self.g

    def tag(self) -> str:
        return f"rb{self.rb}_mt{self.mt}_s{self.s}_g{self.g}"


def _item(item: str, mt: int) -> str:
    """The work item's expert ``e`` (``e_ok``) and its ``mt`` pairs (-1 for none).

    dense: rows ``w * mt ..`` of x.  direct: router slot ``w`` (one pair) and its expert.  sorted:
    the pairs the route kernel bucketed by expert; bucket ``n_experts`` holds ids out of range.
    """
    if item == "dense":
        return f"""
        const bool e_ok = true;
        const uint e = 0u;
        int pair[{mt}];
        for (int m = 0; m < {mt}; ++m) pair[m] = int(w) * {mt} + m < M ? int(w) * {mt} + m : -1;"""
    if item == "direct":
        return """
        const long e_raw = long(inds[w]);
        const bool e_ok = e_raw >= 0 && e_raw < long(n_experts);
        const uint e = e_ok ? uint(e_raw) : 0u;
        int pair[1];
        pair[0] = int(w);"""
    return f"""
        if (w >= uint(tile_off[n_experts + 1])) return;
        uint lo = 0u, hi = uint(n_experts) + 1u;
        while (hi - lo > 1u) {{ const uint mid = (lo + hi) >> 1; if (uint(tile_off[mid]) <= w) lo = mid; else hi = mid; }}
        const bool e_ok = lo < uint(n_experts);
        const uint e = e_ok ? lo : 0u;
        const int start = seg_off[lo] + int(w - uint(tile_off[lo])) * {mt};
        const int stop = seg_off[lo + 1u];
        int pair[{mt}];
        for (int m = 0; m < {mt}; ++m) pair[m] = start + m < stop ? order[start + m] : -1;"""


_ITEM_INPUTS = {"dense": [], "direct": ["inds"], "sorted": ["tile_off", "seg_off", "order"]}


def _accumulate(P: str, fam: int, acc: str, j: int, mt: int) -> str:
    if fam == FAM_E2M1:
        we, wo = _e2m1_pair(P)
        return f"""
            {{ const uint pb = {P}lt[st]; const uint sb = {P}sp[{j}];
               const float we = {we}, wo = {wo};
               for (int m = 0; m < {mt}; ++m) {{
                   {acc}[{2 * j * mt} + m] = fma(we, xv[m], {acc}[{2 * j * mt} + m]);
                   {acc}[{(2 * j + 1) * mt} + m] = fma(wo, xv[m], {acc}[{(2 * j + 1) * mt} + m]); }} }}"""
    return f"""
            {{ const float w = {_value(P, fam)};
               for (int m = 0; m < {mt}; ++m) {acc}[{j * mt} + m] = fma(w, xv[m], {acc}[{j * mt} + m]); }}"""


def _column_loop(projs, cfg: DecodeCfg, wb: int, tr: int, rmax: int) -> str:
    """Accumulate this lane's permuted columns.  ``projs``: [(P, fam, acc)] decoded in one pass on P0's cmeta."""
    P0 = projs[0][0]
    aligned = cfg.rb % 32 == 0
    setups = "".join(_setup(P, fam, wb, tr, aligned) for P, fam, _ in projs)
    cases = "".join(
        f"\n          case {r}: "
        + " ".join(_rate_body(P, r, cfg.rb, wb, aligned, lambda j, P=P, fam=fam, acc=acc: _accumulate(P, fam, acc, j, cfg.mt))
                   for P, fam, acc in projs)
        + " break;"
        for r in range(1, rmax + 1))
    return f"""
    if (live) {{
      for (uint p = lam; p < uint(K); p += {32 * cfg.s}u) {{
        const uint2 cmv = {P0}cm[p];
        const uint r = cmv.x & {_RATE_MASK}u;
        const uint col = cmv.y;
        const uint e0 = loc0 * r;
        float xv[{cfg.mt}];
        for (int m = 0; m < {cfg.mt}; ++m) xv[m] = xoff[m] < 0 ? 0.0f : float(x[ulong(xoff[m]) + ulong(col)]);
        {setups}
        switch (r) {{{cases}
          default: break;
        }}
      }}
    }}"""


def _butterfly(acc: str, na: int) -> str:
    """The xor 16, 8, 4, 2, 1 butterfly over ``acc[na]``: lane l then holds accumulators ``(l * na >> 5) + i``.

    Lanes exchange different accumulators, so it costs about ``na`` shuffles, not ``5 na``.
    """
    out, n = [], na
    for d in (16, 8, 4, 2, 1):
        if n >= 2:
            h = n // 2
            out.append(f"    {{ const bool up_ = (lane & {d}u) != 0u;")
            out.extend(f"      {{ const float k_ = up_ ? {acc}[{i + h}] : {acc}[{i}]; "
                       f"const float s_ = up_ ? {acc}[{i}] : {acc}[{i + h}]; "
                       f"{acc}[{i}] = k_ + simd_shuffle_xor(s_, ushort({d})); }}" for i in range(h))
            out.append("    }")
            n = h
        else:
            out.append(f"    {acc}[0] += simd_shuffle_xor({acc}[0], ushort({d}));")
    return "\n".join(out)


def _epilogue(P: str, fam: int, tot: str, row: str) -> str:
    """BF16 / E4M3: the row scale after the dot.  E2M1 accumulated the oracle's weights: none."""
    return tot if fam == FAM_E2M1 else f"({tot} * {P}rse[{row}])"


@functools.lru_cache(maxsize=None)
def decode_kernel(kind: str, item: str, fams: tuple, cfg: DecodeCfg, wb: int, tr: int, ar: int, rmax: int,
                  lockstep: bool) -> Kernel:
    """The GEMV.  ``kind`` linear: ``out[pair, rows] = OT(x[pair] @ W_e.T)``.  ``kind`` gate_up:
    ``out[pair, I] = silu(gate_e(x[token])) * up_e(x[token])`` in FP32 (``token = pair / k_slots``).

    Grid ``(n_rb * n_items * threads)``: threadgroup = (row block, work item).  A work item whose
    expert is out of range reads no plane and writes NaN rows.
    """
    if tr % cfg.rb:
        raise ValueError(f"decode {cfg.tag()}: rb must divide the {tr}-row tile")
    na = cfg.rb * ar * cfg.mt
    gate_up = kind == "gate_up"
    prefixes, accs = (["g_", "u_"], ["acc_g", "acc_u"]) if gate_up else ([""], ["acc"])
    nq = len(prefixes)
    if gate_up and lockstep:
        loops = _column_loop([("g_", fams[0], "acc_g"), ("u_", fams[1], "acc_u")], cfg, wb, tr, rmax)
    else:
        loops = "".join(_column_loop([(P, f, a)], cfg, wb, tr, rmax) for P, f, a in zip(prefixes, fams, accs))
    pointers = "".join(_proj_pointers(P, f, own_cm=not (lockstep and P == "u_")) for P, f in zip(prefixes, fams))
    xoff = ("pair[m] < 0 ? -1 : long(pair[m] / k_slots) * long(K)" if gate_up
            else "pair[m] < 0 ? -1 : long(pair[m]) * long(K)")
    tots = ("tg_", "tu_") if gate_up else ("tt_",)
    if gate_up:
        value = (f"const float gv = {_epilogue('g_', fams[0], 'tg_', 'row')};\n"
                 f"            const float uv = {_epilogue('u_', fams[1], 'tu_', 'row')};\n"
                 f"            out[ulong(pair[m]) * ulong(rows) + row] = e_ok ? tk_silu_mul(gv, uv) : NAN;")
    else:
        value = (f"out[ulong(pair[m]) * ulong(rows) + row] = e_ok ? OT({_epilogue('', fams[0], 'tt_', 'row')}) "
                 f": OT(NAN);")
    per_lane = max(1, na // 32)
    if cfg.s == 1:
        holders = "" if na >= 32 else f" && (lane & {32 // na - 1}u) == 0u"
        writes = []
        for i in range(per_lane):
            loads = " ".join(f"const float {t} = {a}[{i}];" for t, a in zip(tots, accs))
            writes.append(f"""
        {{ const uint a = ((lane * {na}u) >> 5) + {i}u;
          const uint m = a % {cfg.mt}u, row = i0 * {ar}u + a / {cfg.mt}u;
          if (live_rows{holders} && pair[m] >= 0 && row < uint(rows)) {{
            {loads}
            {value}
          }} }}""")
        tail, part_decl = "".join(writes), ""
    else:
        holders = "true" if na >= 32 else f"(lane & {32 // na - 1}u) == 0u"
        stores = " ".join(f"part[((g * {cfg.s}u + s) * {nq}u + {q}u) * {na}u + ((lane * {na}u) >> 5) + {i}u] = {a}[{i}];"
                          for q, a in enumerate(accs) for i in range(per_lane))
        merges = "".join(f"""
            float {t} = part[((gg * {cfg.s}u) * {nq}u + {q}u) * {na}u + a];
            for (uint ss = 1u; ss < {cfg.s}u; ++ss) {t} += part[((gg * {cfg.s}u + ss) * {nq}u + {q}u) * {na}u + a];"""
                         for q, t in enumerate(tots))
        tail = f"""
        if ({holders}) {{ {stores} }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qd = tid; qd < {cfg.g * na}u; qd += {cfg.threads}u) {{
            const uint gg = qd / {na}u, a = qd % {na}u;
            const uint m = a % {cfg.mt}u, row = ((rbk * {cfg.g}u + gg) * {cfg.rb}u) * {ar}u + a / {cfg.mt}u;
            if (pair[m] < 0 || row >= uint(rows)) continue;{merges}
            {value}
        }}"""
        part_decl = f"\n    threadgroup float part[{cfg.g * cfg.s * nq * na}];"
    small_decl, small_stage = _e2m1_tables([P for P, f in zip(prefixes, fams) if f == FAM_E2M1], "s16g", cfg.threads)
    acc_decl = " ".join(f"float {a}[{na}];" for a in accs)
    acc_zero = " ".join(f"{a}[i] = 0.0f;" for a in accs)
    body = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint s = sg % {cfg.s}u, g = sg / {cfg.s}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lam = s * 32u + lane;{part_decl}{small_decl}
    const uint rbk = threadgroup_position_in_grid.x % uint(n_rb);
    const uint w = threadgroup_position_in_grid.x / uint(n_rb);
    {_item(item, cfg.mt)}
    {pointers}{small_stage}
    const uint i0 = (rbk * {cfg.g}u + g) * {cfg.rb}u;
    const bool live_rows = i0 < uint(code_rows);
    const bool live = e_ok && live_rows;
    const uint t = i0 / {tr}u, loc0 = i0 % {tr}u;
    long xoff[{cfg.mt}];
    for (int m = 0; m < {cfg.mt}; ++m) xoff[m] = {xoff};
    {acc_decl}
    for (int i = 0; i < {na}; ++i) {{ {acc_zero} }}
    {loops}
{chr(10).join(_butterfly(a, na) for a in accs)}
    {tail}
    """
    body = _drop_unused(body, "\n    const uint tid = thread_index_in_threadgroup;", "tid")
    src = f"\n    {_dims(body)}{body}"
    inputs = ["x", *_ITEM_INPUTS[item], *sum((_proj_inputs(P, f) for P, f in zip(prefixes, fams)), []), "dims"]
    name = (f"tk_{kind}_{item}_{'_'.join(FAM_NAME[f] for f in fams)}_{cfg.tag()}_wb{wb}_ar{ar}_r{rmax}"
            f"_ls{int(lockstep)}")
    return _kernel(name, src, inputs)


# ---------------------------------------------------------------------------
# routing: one threadgroup buckets the (token, slot) pairs by expert, on the GPU
# ---------------------------------------------------------------------------

ROUTE_TG = 1024


@functools.lru_cache(maxsize=None)
def route_kernel(n_experts: int, mts: "tuple[int, ...]") -> Kernel:
    """``seg_off`` (CSR of the pairs by expert), one ``tile_off`` per ``mt`` (work items) and ``order``.

    Ids outside ``0..E-1`` go to bucket ``E``.  The order inside a bucket comes from atomics, so it is
    not fixed; each pair's arithmetic does not depend on where it sits.
    """
    ne1 = n_experts + 1
    tiles = "".join(f"\n            tile_off{i}[i] = ts{i}; ts{i} += (c + {mt}u - 1u) / {mt}u;" for i, mt in enumerate(mts))
    tiles_end = "".join(f" tile_off{i}[{ne1}] = ts{i};" for i in range(len(mts)))
    decl = "".join(f" uint ts{i} = 0u;" for i in range(len(mts)))
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    threadgroup atomic_uint cnt[{ne1}];
    for (uint i = tid; i < {ne1}u; i += {ROUTE_TG}u) atomic_store_explicit(&cnt[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_pairs = uint(inds_shape[0]);
    for (uint p = tid; p < n_pairs; p += {ROUTE_TG}u) {{
        const long e = long(inds[p]);
        atomic_fetch_add_explicit(&cnt[(e >= 0 && e < {n_experts}) ? uint(e) : {n_experts}u], 1u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        uint s = 0u;{decl}
        for (uint i = 0u; i < {ne1}u; ++i) {{
            const uint c = atomic_load_explicit(&cnt[i], memory_order_relaxed);
            seg_off[i] = s;{tiles}
            atomic_store_explicit(&cnt[i], s, memory_order_relaxed);
            s += c;
        }}
        seg_off[{ne1}] = s;{tiles_end}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < n_pairs; p += {ROUTE_TG}u) {{
        const long e = long(inds[p]);
        order[atomic_fetch_add_explicit(&cnt[(e >= 0 && e < {n_experts}) ? uint(e) : {n_experts}u], 1u, memory_order_relaxed)] = int(p);
    }}
    """
    outs = ["seg_off", *(f"tile_off{i}" for i in range(len(mts))), "order"]
    return _kernel(f"tk_route_e{n_experts}_" + "_".join(map(str, mts)), src, ["inds"], outs)


# ---------------------------------------------------------------------------
# NAX (grouped prefill): per K step decode B and gather A into threadgroup memory, then matmul2d
# ---------------------------------------------------------------------------


def _b_store(P: str, fam: int, bt: str, dst: str, j: int) -> str:
    """Code row ``j``'s weight(s) into B row ``o``, exactly (``bt`` from ``b_type``)."""
    if fam == FAM_E2M1:
        we, wo = _e2m1_pair(P)
        return f"""
            {{ const uint pb = {P}lt[st]; const uint sb = {P}sp[{j}];
               {dst}[o + {2 * j}u] = half({we});
               {dst}[o + {2 * j + 1}u] = half({wo}); }}"""
    if bt == "fp8":
        return f"\n            {dst}[o + {j}u] = {P}lt[st];"
    if fam == FAM_BF16:
        return f"\n            {dst}[o + {j}u] = as_type<bfloat>({P}lt[st]);"
    return f"\n            {dst}[o + {j}u] = as_type<half>({P}lt[st]);"


def _b_scale(fam: int, P: str) -> str:
    """The NAX epilogue: the row scale, or (E2M1, B = e2m1 * e4m3(scale)) the global scale."""
    return f"{P}gsc[e]" if fam == FAM_E2M1 else f"{P}rs[ulong(e) * ulong(rows) + row]"


@functools.lru_cache(maxsize=None)
def nax_kernel(kind: str, fams: tuple, a_ct: str, tm: int, tn: int, wb: int, tr: int, ar: int,
               rmax: int, lockstep: bool) -> Kernel:
    """One (work item = M tile of an expert's pairs, N tile of ``tn`` weight rows) per threadgroup of 4 simdgroups.

    Grid ``(ceil(rows / tn) * 128, n_items)``.  The work items are the route kernel's buckets (sorted);
    bucket ``n_experts`` (ids out of range) writes NaN rows and reads nothing.
    """
    tn_code = tn // ar
    rbd = tn_code // 4
    if tn % ar or tn_code % 4 or tr % rbd or rbd < 4 or rbd & (rbd - 1):
        raise ValueError(f"NAX tn {tn}: tn / (4 arity) must be a power of two >= 4 dividing the {tr}-row tile")
    aligned = rbd % 32 == 0
    bt = b_type(fams, a_ct)
    b_store = "uchar" if bt == "fp8" else bt
    b_tensor = "metal::metal_fp8_e4m3_format" if bt == "fp8" else bt
    gate_up = kind == "gate_up"
    prefixes, bufs = (["g_", "u_"], ["Bg", "Bu"]) if gate_up else ([""], ["B"])
    shared_a = not gate_up or lockstep
    a_bufs = ["Ag"] if shared_a else ["Ag", "Au"]
    lut_name = "lutb" if bt == "fp8" else "lut"
    pointers = "".join(_proj_pointers(P, f, own_cm=not (gate_up and lockstep and P == "u_"), lut=lut_name, rse=False)
                       for P, f in zip(prefixes, fams))
    small_decl, small_stage = _e2m1_tables([P for P, f in zip(prefixes, fams) if f == FAM_E2M1], "s16r", 128)
    decodes = []
    for P, f, B in zip(prefixes, fams, bufs):
        cases = "".join(f"\n          case {r}: " + _rate_body(P, r, rbd, wb, aligned,
                                                               lambda j, P=P, f=f, B=B: _b_store(P, f, bt, B, j))
                        + " break;" for r in range(1, rmax + 1))
        cm = prefixes[0] if (gate_up and lockstep) else P
        colbuf = "colu" if P == "u_" and not shared_a else "colg"
        decodes.append(f"""
      {{
        const uint2 cmv = {cm}cm[p];
        const uint r = cmv.x & {_RATE_MASK}u;
        const uint col = cmv.y;
        const uint e0 = loc0 * r;
        if (blk == 0u) {colbuf}[cc] = col;
        {_setup(P, f, wb, tr, aligned)}
        const ulong o = ulong(cc) * {tn}u + ulong(blk) * {rbd * ar}u;
        switch (r) {{{cases}
          default: break;
        }}
      }}""")
    tok = "pr / k_slots" if gate_up else "pr"
    gathers = [f"Ag[i] = pr < 0 ? {a_ct}(0) : {a_ct}(x[ulong({tok}) * ulong(K) + colg[c]]);"]
    if not shared_a:
        gathers.append(f"Au[i] = pr < 0 ? {a_ct}(0) : {a_ct}(x[ulong({tok}) * ulong(K) + colu[c]]);")
    a_decl = "".join(f"\n    threadgroup {a_ct} {a}[{tm * KT}];" for a in a_bufs)
    b_decl = "".join(f"\n    threadgroup {b_store} {b}[{KT * tn}];" for b in bufs)
    tensors = "".join(f"""
    tensor<threadgroup {a_ct}, dextents<int32_t, 2>, tensor_inline> t{a}((threadgroup {a_ct}*){a}, dextents<int32_t, 2>({KT}, {tm}));"""
                      for a in a_bufs)
    tensors += "".join(f"""
    tensor<threadgroup {b_tensor}, dextents<int32_t, 2>, tensor_inline> t{b}((threadgroup {b_store}*){b}, dextents<int32_t, 2>({tn}, {KT}));"""
                       for b in bufs)
    if gate_up:
        runs = f"op.run(tAg, tBg, cg); op.run({'tAg' if shared_a else 'tAu'}, tBu, cu);"
        ctypes = """
    auto cg = op.get_destination_cooperative_tensor<decltype(tAg), decltype(tBg), float>();
    auto cu = op.get_destination_cooperative_tensor<decltype(tAg), decltype(tBu), float>();
    for (uint16_t i = 0; i < cg.get_capacity(); ++i) if (cg.is_valid_element(i)) { cg[i] = 0; cu[i] = 0; }"""
        epi = f"""
        const float gv = cg[i] * {_b_scale(fams[0], 'g_')};
        const float uv = cu[i] * {_b_scale(fams[1], 'u_')};
        out[ulong(pr) * ulong(rows) + row] = tk_silu_mul(gv, uv);"""
    else:
        runs = "op.run(tAg, tB, cg);"
        ctypes = """
    auto cg = op.get_destination_cooperative_tensor<decltype(tAg), decltype(tB), float>();
    for (uint16_t i = 0; i < cg.get_capacity(); ++i) if (cg.is_valid_element(i)) cg[i] = 0;"""
        epi = f"\n        out[ulong(pr) * ulong(rows) + row] = OT(cg[i] * {_b_scale(fams[0], '')});"
    head = f"""
    const uint w = threadgroup_position_in_grid.y;
    if (w >= uint(tile_off[n_experts + 1])) return;
    uint lo = 0u, hi = uint(n_experts) + 1u;
    while (hi - lo > 1u) {{ const uint mid = (lo + hi) >> 1; if (uint(tile_off[mid]) <= w) lo = mid; else hi = mid; }}
    const int start = seg_off[lo] + int(w - uint(tile_off[lo])) * {tm};
    const int stop = seg_off[lo + 1u];
    if (lo >= uint(n_experts)) {{
        for (uint i = tid; i < {tm * tn}u; i += 128u) {{
            const int mm = int(i / {tn}u);
            const uint row = tx * {tn}u + i % {tn}u;
            if (start + mm < stop && row < uint(rows)) out[ulong(order[start + mm]) * ulong(rows) + row] = {"NAN" if gate_up else "OT(NAN)"};
        }}
        return;
    }}
    const uint e = lo;"""
    pair_of = "order[start + int(i)]"
    body = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint tx = threadgroup_position_in_grid.x;{head}
    threadgroup int prs[{tm}];
    threadgroup uint colg[{KT}];{"" if shared_a else f'''
    threadgroup uint colu[{KT}];'''}{a_decl}{b_decl}{small_decl}
    for (uint i = tid; i < {tm}u; i += 128u) prs[i] = start + int(i) < stop ? {pair_of} : -1;
    {pointers}{small_stage}
    const uint cc = tid / 4u, blk = tid % 4u;
    const uint i0 = tx * {tn_code}u + blk * {rbd}u;
    const uint t = i0 / {tr}u, loc0 = i0 % {tr}u;
    {tensors}
    constexpr auto desc = matmul2d_descriptor({tm}, {tn}, {KT}, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;{ctypes}
    for (int k0 = 0; k0 < K; k0 += {KT}) {{
      const uint p = uint(k0) + cc;{''.join(decodes)}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < {tm * KT}u; i += 128u) {{
        const uint c = i % {KT}u;
        const int pr = prs[i / {KT}u];
        {' '.join(gathers)}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {runs}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    for (uint16_t i = 0; i < cg.get_capacity(); ++i) {{
        if (!cg.is_valid_element(i)) continue;
        const auto idx = cg.get_multidimensional_index(i);
        const uint row = tx * {tn}u + uint(idx[0]);
        const int pr = prs[idx[1]];
        if (pr < 0 || row >= uint(rows)) continue;{epi}
    }}
    """
    src = f"\n    {_dims(body)}{body}"
    inputs = ["x", *_ITEM_INPUTS["sorted"]]
    for P, f in zip(prefixes, fams):
        inputs += _proj_inputs(P, f, lut_name)
    name = (f"tk_nax_{kind}_sorted_{'_'.join(FAM_NAME[f] for f in fams)}_{a_ct}_tm{tm}_tn{tn}_wb{wb}_ar{ar}"
            f"_r{rmax}_ls{int(lockstep)}")
    return _kernel(name, src, inputs + ["dims"], nax=True)


# ---------------------------------------------------------------------------
# P1 (dense prefill): decode whole tiles into a device chunk, then matmul2d from device memory
# ---------------------------------------------------------------------------

CHUNK_RB, CHUNK_KS = 8, 8


@functools.lru_cache(maxsize=None)
def chunk_decode_kernel(fam: int, bt: str, wb: int, tr: int, ar: int, rmax: int) -> Kernel:
    """``Bc[K, n_rows] = W[row0 : row0 + n_rows, perm].T`` for the tiles from code row ``code0``.

    A simdgroup is one permuted column and a lane ``CHUNK_RB`` code rows; a lane past the chunk's
    ``n_rows`` (a cut last tile) decodes nothing.  Grid
    ``(ceil(n_code / (32 CHUNK_RB)) * 32 CHUNK_KS, ceil(K / CHUNK_KS))``.
    """
    rb = CHUNK_RB
    cases = "".join(f"\n          case {r}: " + _rate_body("", r, rb, wb, False, lambda j: _b_store("", fam, bt, "Bc", j))
                    + " break;" for r in range(1, rmax + 1))
    small_decl, small_stage = _e2m1_tables([""] if fam == FAM_E2M1 else [], "s16r", 32 * CHUNK_KS)
    lut = "lutb" if bt == "fp8" else "lut"
    body = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint e = 0u;{small_decl}{small_stage}
    const uint p = threadgroup_position_in_grid.y * {CHUNK_KS}u + simdgroup_index_in_threadgroup;
    if (p >= uint(K)) return;
    {_proj_pointers("", fam, lut=lut, rse=False)}
    const uint il = (threadgroup_position_in_grid.x * 32u + lane) * {rb}u;
    if (il * {ar}u >= uint(n_rows)) return;
    const uint i0 = uint(code0) + il;
    const uint t = i0 / {tr}u, loc0 = i0 % {tr}u;
    const uint2 cmv = cm[p];
    const uint r = cmv.x & {_RATE_MASK}u;
    const uint col = cmv.y;
    const uint e0 = loc0 * r;
    {_setup("", fam, wb, tr, False)}
    const ulong o = ulong(p) * ulong(n_rows) + ulong(il) * {ar}u;
    switch (r) {{{cases}
      default: break;
    }}
    """
    for decl, name in (("\n    const uint tid = thread_index_in_threadgroup;", "tid"), ("\n    const uint col = cmv.y;", "col")):
        body = _drop_unused(body, decl, name)
    src = f"\n    {_dims(body)}{body}"
    inputs = [*_proj_inputs("", fam, lut), "code0", "n_rows", "dims"]
    return _kernel(f"tk_chunk_{FAM_NAME[fam]}_{bt}_wb{wb}_ar{ar}_r{rmax}", src, inputs, ["Bc"])


@functools.lru_cache(maxsize=None)
def chunk_nax_kernel(fam: int, a_ct: str, bt: str, tm: int, tn: int) -> Kernel:
    """``y[M, n_out] = epilogue(xp @ Bc)``: xp = x[:, perm] padded to ``[Mp, K]``, Bc ``[K, n_rows]``.

    One matmul2d per (tm x tn) tile over the full K on 4 simdgroups, FP32 accumulation, the
    family's epilogue, a bounds-checked store.  Grid ``(ceil(n_out / tn) * 128, ceil(M / tm))``.
    """
    b_tensor = "metal::metal_fp8_e4m3_format" if bt == "fp8" else bt
    b_store = "uchar" if bt == "fp8" else bt
    scale = "gsc[0]" if fam == FAM_E2M1 else "rs[row0 + nl]"
    src = f"""
    tensor<device {a_ct}, dextents<int32_t, 2>, tensor_inline> tA((device {a_ct}*)xp, dextents<int32_t, 2>(K, Mp));
    tensor<device {b_tensor}, dextents<int32_t, 2>, tensor_inline> tB((device {b_store}*)Bc, dextents<int32_t, 2>(n_rows, K));
    constexpr auto d = matmul2d_descriptor({tm}, {tn}, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<4>> op;
    const int tx = threadgroup_position_in_grid.x, ty = threadgroup_position_in_grid.y;
    auto a = tA.slice(0, ty * {tm});
    auto b = tB.slice(tx * {tn}, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, cT);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (!cT.is_valid_element(i)) continue;
        const auto idx = cT.get_multidimensional_index(i);
        const int nl = tx * {tn} + int(idx[0]), m = ty * {tm} + int(idx[1]);
        if (nl >= n_out || m >= M) continue;
        y[ulong(m) * ulong(n_out) + ulong(nl)] = OT(cT[i] * {scale});
    }}
    """
    inputs = ["xp", "Bc", "gsc" if fam == FAM_E2M1 else "rs", "M", "Mp", "K", "n_rows", "row0", "n_out"]
    return _kernel(f"tk_chunk_nax_{FAM_NAME[fam]}_{a_ct}_{bt}_tm{tm}_tn{tn}", src, inputs, ["y"], nax=True)
