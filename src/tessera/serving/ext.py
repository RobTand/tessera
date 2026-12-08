"""Toolchain resolution, JIT output leases and the published extension table.

The registries name the libraries that decode Tessera wires or replace stock
operations. Native loaders use the entries to resolve their packaged CUDA
sources. This module also locates nvcc, ninja and CUDA include directories.

The span-2 NVFP4 decoder and its loader (``tessera_nvfp4.cu``,
``get_tessera_ext``) were RETIRED with the A4 whole-weight expansion: the A4
lanes now decode the compact loader's packed planes in-kernel
(``tessera.kernel_a4``), and the independent correctness oracle --
``tessera.stock.materialize_stock`` on a parsed unit -- lives in the tests, not
in a serving path.  Historical receipts that name ``native_span2`` remain
history; nothing here publishes that decoder as loadable.

TOOLCHAIN.  Finding ``nvcc``/``ninja`` is not always the operator's job: torch
freezes ``cpp_extension.CUDA_HOME`` at import and resolves it to
``/usr/local/cuda`` whenever that path merely EXISTS, so a box whose
``update-alternatives`` link points at a PARTIAL install fails every build with
``nvcc: not found`` while a complete toolkit sits one directory away.
:func:`_resolve_cuda_home` finishes the search torch starts, prefers the
toolkit whose version matches the one torch was built against, and ADOPTS what
it selects into the frozen global (an operator's own
``CUDA_HOME``/``CUDA_PATH`` always wins).  ``_resolve_ninja`` looks beside
``sys.executable`` when ``PATH`` does not carry one, because a venv invoked by
absolute path (every non-login ssh) has its own ``bin`` off ``PATH``.
:func:`toolchain_report` is the public probe: a test that skips on a missing
toolchain has to tell "no compiler on this box" from "the compiler is here and
the build broke".
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
from io import FileIO
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import mkdtemp
from threading import Lock

from ..rdna_regdirect_launch import (
    RDNA_QUANT_MODULE_PREFIX,
    RDNA_REGDIRECT_A4_MODULE_PREFIX,
    RDNA_REGDIRECT_BF16_MODULE_PREFIX,
    RDNA_REGDIRECT_E4M3_MODULE_PREFIX,
    RDNA_ROUTED_A4_PAIR,
    RDNA_ROUTED_BF16_PAIR,
    RDNA_ROUTED_FP8_PAIR,
)
from .. import native_wire
from ..regdirect_launch import REGDIRECT_T2_PAIR
from ..fragment_rates import FRAGMENT_RATES, FRAGMENT_WINDOW
from ..kernel_roster import SUPPORTED_RATES, WINDOW_BITS_SUPPORTED

__all__ = [
    "LOAD_BUILT_ENV",
    "refuse_build",
    "GUARD_NAME",
    "GUARDED_BUILD_SUFFIX",
    "abi_tag",
    "guarded_build_name",
    "TORCH_BATON_NAME",
    "clear_stale_baton",
    "jit_build_directory",
    "jit_build_lock",
    "NATIVE_EXTENSIONS", "NATIVE_LIBRARIES", "NATIVE_LIBRARY_FIELDS", "STOCK_ACTIVATION_OVERRIDES",
    "RDNA_QUANT_MODULE_PREFIX",
    "RDNA_REGDIRECT_E4M3_MODULE_PREFIX",
    "RDNA_REGDIRECT_BF16_MODULE_PREFIX",
    "RDNA_REGDIRECT_A4_MODULE_PREFIX",
    "RDNA_REGDIRECT_CHANNEL_LANE_REQUIRES",
    "RDNA_REGDIRECT_E2M1_LANE_REQUIRES",
    "ROUTED_FUSED_E4M3_MODULE_NAME",
    "ROUTED_FUSED_E2M1_MODULE_NAME",
    "ROUTED_FUSED_E2M1_LANE_REQUIRES",
    "ROUTED_FUSED_MMA_E4M3_LANE_REQUIRES",
    "ROUTED_FUSED_VALUE_LANE_REQUIRES",
    "ROUTED_FUSED_MMA_E4M3_MODULE_NAME",
    "ROUTED_FUSED_LANE_REQUIRES",
    "ROUTED_FUSED_SOURCE",
    "ROUTED_FUSED_VALUE_MODULE_NAME",
    "WINDOW_GEMV_MODULE_NAME",
    "WINDOW_GEMV_SOURCE",
    "FALLBACK_REFUSED",
    "FALLBACK_STATUSES",
    "FALLBACK_SUBSTITUTED",
    "MATCH_BASENAME_FNMATCH",
    "IDENTITY_BITWISE_VS_STOCK",
    "OVERRIDE_DEFAULT_OFF",
    "STOCK_KERNEL_EVIDENCE_FIELDS",
    "STOCK_KERNEL_LIBRARY_FIELDS",
    "STOCK_KERNEL_OVERRIDES",
    "STOCK_KERNEL_OVERRIDE_FIELDS",
    "STOCK_KERNEL_OVERRIDE_KINDS",
    "LANE_FIELDS",
    "LANE_REQUIREMENT_FIELDS",
    "WINDOW_GEMV_LANE",
    "NativeKernelUnavailableError",
    "IncompleteInstallError",
    "csrc_dir",
    "native_source_path",
    "substitutes_when_unavailable",
    "toolchain_report",
]

#: The window-body GEMV's JIT module name, asked for by
#: ``tessera.kernel_window_gemv`` (``load(name="tessera_window_gemv", ...)``).
#: A full NAME, not a prefix: that load path carries no build-identity hash,
#: so the library on disk is ``tessera_window_gemv.so`` exactly.  One constant
#: for the contract table and for ``fp8_gemv``'s reachability test, so a rename
#: on either side is a test failure rather than a quietly short table.
WINDOW_GEMV_MODULE_NAME = "tessera_window_gemv"

#: The source, relative to this package -- the form the contract publishes, so
#: a consumer resolves it the same way ``csrc_dir`` does.  It is the ONE
#: file of that name in the package: the loader that JIT-builds it resolves
#: the same entry through :func:`native_source_path`, so the published path
#: and the built path are one inode, not two copies kept equal by a test
#: (#134: the window GEMV was built from ``tessera/csrc/`` and published from
#: ``tessera/serving/csrc/``).
WINDOW_GEMV_SOURCE = "csrc/window_gemv.cu"

#: How a consumer turns ``filename_glob`` into a decision: ``fnmatch`` it
#: against the BASENAME of a mapped ``.so``.  A value, not prose, because the
#: whole point of publishing the name is that a fingerprint can match it
#: without knowing whether the string is a stem, a prefix or a pattern.
MATCH_BASENAME_FNMATCH = "basename_fnmatch"

#: What a serve does when a native extension cannot build.  ``substituted``
#: means a named substitute decoder ran and the serve is a DIFFERENT numeric
#: object than the native one; ``refused`` means no serve exists at all, so an
#: absent ``.so`` and a route record in that mode is an impossible pair.
FALLBACK_SUBSTITUTED = "substituted"
FALLBACK_REFUSED = "refused"
FALLBACK_STATUSES = (FALLBACK_SUBSTITUTED, FALLBACK_REFUSED)

#: The fields of a ``lane`` block: the decoder a serve on this extension's own
#: lane stamps, and (optionally) what a unit's WIRE must be before the lane can
#: read it at all.
LANE_FIELDS = ("decoder", "requires")
#: The wire predicates a ``lane.requires`` block may state.  The first four
#: are functions of a ``(grid, q256)`` pair; the rest are the DECORATION
#: classes a unit can carry beyond its rung -- RELEASE overrides, diagonals,
#: rotation, a TP shard's start state, the grid's arity -- which the loader
#: refuses by name and the published predicate therefore states too (#264):
#: a predicate narrower than the loader made the byte-time preflight publish
#: READABLE, exit 0, for wire every module refuses at load.  The plan-time
#: gate decides them from the plan's own statement (the exporter writes
#: whole, undecorated units; a caller planning otherwise says so); the
#: byte-time gate reads them off the wire, which is where a start state --
#: a property of a LATER slice, ``slicing.slice_unit`` -- is caught.
LANE_REQUIREMENT_FIELDS = ("column_rates", "window_bits", "body", "plane",
                           "release_overrides", "diagonals", "rotation",
                           "start_state", "grid_arities", "column_rates_routed_moe")

#: The window GEMV's lane, and the reason this block exists.
#:
#: ``kernel_window_gemv`` repacks each column's code stream at that column's
#: OWN rate, and the kernel has a lane only where 16 rows of R-bit codes are
#: one 64-, 32- or 16-bit chunk (``chunk_width_supported`` in the ``.cu``) --
#: R = 3 would need 6-byte lanes.  So a unit is readable by this lane only
#: when EVERY column rate is in ``kernel_roster.SUPPORTED_RATES`` and its
#: window is in ``WINDOW_BITS_SUPPORTED``; the enforcement point is
#: ``kernel_window_gemv.lane_refusal_for_parsed``, which decides THIS block
#: through ``scheme.decide_lane_requirements`` (``repack_window_body`` keeps
#: the rate check as the packing backstop).
#:
#: Published because the constraint is a PRODUCER's problem.  A rung is a root
#: rate, and ``grammar.bresenham_rate_schedule`` mixes the two rates
#: bracketing it -- so q256 1006 (root 3.93) is columns at rate 3 and 4, and
#: EVERY unit of such a checkpoint refuses this lane at load, silently, module
#: by module, while the census that was meant to measure the lane records a
#: full house of ``torch_window`` and an empty problem list (issue #104: all
#: six allocated checkpoints carried a rate outside the set, so no evidence we
#: held could exercise the lane at all).  With the predicate in the contract a
#: producer refuses the plan instead (``scheme.refuse_unreachable_lane``).
#:
#: The two numeric values are READ OFF THE KERNEL (``tessera.kernel_roster``
#: parses ``csrc/window_gemv.cu``'s own ``TESSERA_GEMV_RATES`` /
#: ``TESSERA_GEMV_WINDOW_BITS`` declaration, which is what the file's dispatch
#: is generated from).  They used to be literals, on the ground that this
#: module is read by a producer with no torch and so cannot import
#: ``kernel_window_gemv`` -- true, and it made this block a restatement tied to
#: another restatement by a test, with the kernel tied to neither (issue #145).
#: ``kernel_roster`` is torch-free precisely so that this module can derive
#: them: a lane predicate published here now cannot outlive the rates the
#: kernel instantiates.
#:
#: THE BLOCK IS THE LANE'S WHOLE PREDICATE (#264).  Four conditions here
#: against nine the loader refuses was the defect: ``prepare_from_parsed``
#: also refuses, by name, RELEASE overrides, diagonals, rotation, a TP
#: shard's start state (``slicing.slice_unit`` stamps ``initial_state``; the
#: kernel supplies ``state_{-1} = 0`` itself) and a grid of the wrong arity
#: -- and none of that was published, so the plan-time and byte-time gates,
#: which read THIS block, declared READABLE wire the loader refuses module
#: by module.  The five decoration classes are published as what the lane
#: does not read (``false`` / ``["none"]`` / ``[1]``), and every gate --
#: ``scheme.refuse_unreachable_lane``, ``scheme.lane_wire_report``, the
#: loader itself and ``bf16_route.gemv_refusal_for_unit`` -- decides them
#: through one function, ``scheme.decide_lane_requirements``, over this
#: block, so the predicate and the loader cannot drift.
#:
#: ONE loader clause is deliberately NOT here: ``prepare_from_parsed``'s
#: scalar-256-``native`` grid check.  That is an entry-point fact of the
#: E4M3 table build, not a lane fact -- the SAME extension reads BF16 window
#: wire through ``prepare_value_unit``, whose grid is scalar with 65536
#: codes -- so publishing size/native would declare wire unreadable
#: that the lane serves.  ``grid_arities`` is the lane-wide part: the kernel
#: decodes one code per position, whatever the alphabet.
WINDOW_GEMV_LANE = {
    "decoder": "window_gemv",
    "requires": {
        "column_rates": list(SUPPORTED_RATES),
        "window_bits": list(WINDOW_BITS_SUPPORTED),
        "body": "window",
        "plane": "channel",
        "release_overrides": False,
        "diagonals": False,
        "rotation": ["none"],
        "start_state": False,
        "grid_arities": [1],
    },
}

#: The fused routed window MoE lane's two libraries (tessera#640).  One
#: source, ``tessera.routed_fused`` builds it once per window family
#: (``-DTESSERA_ROUTED_FUSED_FP8=1`` for E4M3, ``0`` for the value family),
#: and each library is its own entry because ``lane.decoder`` is one string
#: and the two families stamp two decoders.  The names are the literals the
#: loader's two ``load(name=...)`` sites spell; the scanner test reads both.
#:
#: Since contract v43 each library also carries the kernel's DENSE identity
#: (``routed_fused.dense_forward``, the E = 1 identity-routed instantiation
#: with its split-K reduce), which ``native_window.prepare_dense_native_module``
#: takes for a dense module whose wire the SAME predicate below admits and
#: whose rows are a multiple of the kernel's N tile; it stamps
#: ``tessera::fused_window_dense`` under ``native_fused_window_dense`` /
#: ``native_fused_window_dense_bf16``.  ``lane.decoder`` stays the routed
#: decoder -- the field is one string by schema -- and the dense decoders are
#: published on the dense routes' launch rows (``scheme.ROUTE_LAUNCHES``),
#: which is where a cell's ``executes`` is derived from.  ``loaded_by`` stays
#: ``moe_route``: that is the loader whose absence makes the library absent;
#: the dense routes reach it through ``native_window`` after the same build.
ROUTED_FUSED_E4M3_MODULE_NAME = "tessera_routed_fused_e4m3"
ROUTED_FUSED_VALUE_MODULE_NAME = "tessera_routed_fused_value"
#: The third library of the same source: the E4M3 family on its own
#: tensor-core instruction (``-DTESSERA_ROUTED_FUSED_MMA8=1``,
#: ``mma.sync.m16n8k32.e4m3.e4m3.f32``; 8-bit tables and tiles), the E4M3
#: family's default on sm_89 and later. Ampere uses the 16-bit library.
#: Named so that no other entry's glob matches its file
#: (``tessera_routed_fused_e4m3*`` would).
ROUTED_FUSED_MMA_E4M3_MODULE_NAME = "tessera_routed_fused_mma_e4m3"
ROUTED_FUSED_E2M1_MODULE_NAME = "tessera_routed_fused_e2m1"
ROUTED_FUSED_SOURCE = "csrc/routed_fused_window.cu"

#: What a routed stack's wire must be for the fused lane to read it.  Since
#: contract v45 (tessera#694) the kernel reads the wire's run table itself:
#: every column rate of the window grammar, 1..8, one or two runs per unit --
#: the two rates bracketing a stack's root, so the mixed-rate q256 rungs
#: (896, 928, 1088, ...) run fused beside q256=1024 -- window bits 14 (its
#: lookup table is 2^14 entries per expert), the channel plane of the window
#: body, no decoration.  (v42-v44 read one shape, every column at rate 4, and
#: the mixed-rate rungs kept the compact adapter.)  The predicate is
#: published, as the GEMV lane's is, for a producer to read before it
#: encodes.  ``start_state`` is deliberately ABSENT, not false: the kernel
#: reads a TP shard's start state (``has_init``) and a whole unit alike, so it
#: carries no predicate on it.  ``routed_fused.fused_routed_window_supported``
#: is the load-time decision over the prepared bundles;
#: ``tests/test_routed_fused_window.py`` ties the two.
ROUTED_FUSED_LANE_REQUIRES = {
    "column_rates": [1, 2, 3, 4, 5, 6, 7, 8],
    # The rates the ROUTED-EXPERT (gate/up) launch reaches on the target:
    # every rate -- its two 32 KB tables and three word stages of the 16-word
    # slot of rates 7 and 8 would exceed sm_121's 101,376 B per-block opt-in
    # shared memory, so that slot runs at two word stages (1..6 through
    # contract v47).  The one-table down/dense launch reads every rate.
    # Derived in routed_fused.ROUTED_LANE_RATES from the kernel's own layout
    # and pinned equal here by tests/test_routed_fused_window.py.
    "column_rates_routed_moe": [1, 2, 3, 4, 5, 6, 7, 8],
    "window_bits": [14],
    "body": "window",
    "plane": "channel",
    "release_overrides": False,
    "diagonals": False,
    "rotation": ["none"],
    "grid_arities": [1],
}
#: The same predicate on the E4M3 instruction's library: its 16 KB byte
#: tables leave the gate/up launch room for three word stages of the rate-8
#: slot, so the routed-expert launch reads every rate
#: (``routed_fused.routed_lane_rates``), as the 16-bit libraries' does at two.
ROUTED_FUSED_MMA_E4M3_LANE_REQUIRES = {
    **ROUTED_FUSED_LANE_REQUIRES,
    "column_rates_routed_moe": [1, 2, 3, 4, 5, 6, 7, 8],
}
#: The value family's library (tessera#750 item 4): its one-table DENSE
#: launch decodes every rate a 14-bit window holds, 1..14
#: (``routed_fused.DENSE_RATE_MAX["value"]``), so ``column_rates`` -- the
#: rates a dense module's wire may carry and still take the lane -- is 1..14.
#: The routed launches stay at 1..8 (``ROUTED_RATE_MAX``): the two-table
#: gate/up launch at rate 9 needs 101,840 B at two word stages, above sm_121's
#: 101,376 B opt-in block, and the routed down launch is not built above 8, so
#: ``column_rates_routed_moe`` keeps a routed stack at 9..14 on the compact
#: adapter.  Rates 15 and 16 are excluded by geometry: a 15- or 16-bit window
#: needs a 64 or 128 KB table, which leaves one word stage or none.
ROUTED_FUSED_VALUE_LANE_REQUIRES = {
    **ROUTED_FUSED_LANE_REQUIRES,
    "column_rates": list(range(1, 15)),
    "column_rates_routed_moe": [1, 2, 3, 4, 5, 6, 7, 8],
}

#: The native block-scaled FP4 library reads paired WINDOW LUT16, L14.
#: Both paths read rates 1..8, a shard's start state via has_init and a whole unit alike.
ROUTED_FUSED_E2M1_LANE_REQUIRES = {
    **ROUTED_FUSED_LANE_REQUIRES,
    "plane": "lut16",
    "grid_arities": [2],
}

#: The native code this package can load INTO A SERVING PROCESS, as the
#: runtime contract publishes it.
#:
#: WHY IT IS PUBLISHED.  ``runtime_contract.json`` says what the plugin
#: EXECUTES; this says what it LOADS.  A consumer that keys reproducibility on
#: extension residency (PrismaQuant's serve fingerprint, its architecture
#: doc's section 7.4: KL is bit-identical inside one container session and
#: drifts across them, keyed on whether a lane's ``.so`` was resident) had to
#: mirror the name in its own repository, which is principle 14 read backwards
#: -- a claim about THIS runtime, maintained in another one.
#:
#: WHY NOT ``optional``.  "This build may not have compiled it" and "the route
#: runs correctly without it" are two facts, and the second one differs by
#: RESIDENCY: a lane that prepares at load may substitute its named torch
#: decoder, while a lane that decodes inside a traced forward refuses.  A
#: fingerprint whose job is to tell a native serve from a fallback serve needs
#: the substitute's NAME -- the value the route stamps in ``telemetry``'s
#: ``decoder`` field -- not a boolean that says only "absence is survivable
#: somewhere".
#:
#: WHAT BELONGS HERE.  An entry iff the ``.so`` can be resident in a SERVING
#: process, i.e. some module reachable from ``tessera.serving`` loads it.
#: ``tessera.kernel_window_gemv`` builds ``tessera_window_gemv`` and the
#: streamed window lanes reach it (issue #10).
#: ``tests/test_serving_native_extensions.py`` decides that by walking the
#: import graph, so the day a route loads another one the table goes red
#: rather than staying quietly short.  The span-2 NVFP4 decoder's entry was
#: removed at retirement: nothing under ``tessera.serving`` loads that ``.so``
#: any more, and a table that kept it would publish a library no serve can
#: map.
#:
#: THE GEMV ENTRY'S FALLBACK.  Both modes
#: substitute the torch window decode (``torch_window``) without the library:
#: streamed serves the same bytes through decode + ``_scaled_mm`` (slower, the
#: bytes the load-time cross-check verified), and resident never needed the
#: library at all (it decodes once at load through the same torch decoder).
#: "Substituted" is therefore the honest status in both modes even though the
#: resident serve is numerically untouched by the absence -- "refused" would
#: claim no serve exists, which is false.  The fallback is VISIBLE anyway: a
#: GEMV serve stamps ``window_gemv`` on its route record (``fp8_gemv``), so a
#: census histogram tells a substituted serve from a native one without the
#: decoder field having to.
_NATIVE_EXTENSIONS_V74 = [
    {
        # The window GEMV's module name is EXACT (no identity hash), so the
        # glob is the name with a ``*`` the validator's meaning-check
        # requires, matching the one file the load path writes.
        "module_name_prefix": WINDOW_GEMV_MODULE_NAME,
        "filename_glob": WINDOW_GEMV_MODULE_NAME + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": WINDOW_GEMV_SOURCE,
        "loaded_by": "tessera.serving.fp8_gemv",
        # BOTH window routes.  ``bf16_route.prepare_bf16_gemv`` repacks through
        # ``kernel_window_gemv.prepare_value_unit`` exactly as ``fp8_gemv`` does
        # and branches its ``apply`` on the same ``layer.tessera_gemv``, so the
        # 16-bit route's streamed dispatch turns on whether this extension
        # mapped.  Publishing one route said the other's serve is unaffected by
        # it, which is the claim a consumer keys a fingerprint on.
        # ``loaded_by`` still names ``fp8_gemv`` alone: the field is one string
        # by schema, and widening it is a second contract shape change.
        "routes": ["TESSERA_FP8", "TESSERA_BF16"],
        "lane": WINDOW_GEMV_LANE,
        "when_unavailable": {
            "resident": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "torch_window"},
            "streamed": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "torch_window"},
        },
    },
    # THE FUSED ROUTED WINDOW LANE (tessera#640): one source, two libraries,
    # one per window family, because ``lane.decoder`` is one string by schema
    # and the two families stamp two decoders (one epilogue per family).
    # ``tessera.routed_fused`` builds each with
    # ``-DTESSERA_ROUTED_FUSED_FP8={1,0}``; ``moe_route``'s
    # ``process_weights_after_loading`` reaches it through
    # ``native_window_moe.PackedWindowMoeBundles.adapter``.  Without the
    # library a stack keeps the compact Triton adapter in either residency
    # (expert stacks are resident-only; the streamed answer is the same
    # substitute, stated so a reader has an answer per mode), and the
    # substitute is VISIBLE: it stamps the compact pair's decoder.
    {
        "module_name_prefix": ROUTED_FUSED_E4M3_MODULE_NAME,
        "filename_glob": ROUTED_FUSED_E4M3_MODULE_NAME + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": ROUTED_FUSED_SOURCE,
        "loaded_by": "tessera.serving.moe_route",
        "routes": ["TESSERA_FP8"],
        "lane": {"decoder": "native_routed_fused_window",
                 "requires": ROUTED_FUSED_LANE_REQUIRES},
        "when_unavailable": {
            "resident": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact"},
            "streamed": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact"},
        },
    },
    {
        "module_name_prefix": ROUTED_FUSED_MMA_E4M3_MODULE_NAME,
        "filename_glob": ROUTED_FUSED_MMA_E4M3_MODULE_NAME + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": ROUTED_FUSED_SOURCE,
        "loaded_by": "tessera.serving.moe_route",
        "routes": ["TESSERA_FP8"],
        "lane": {"decoder": "native_routed_fused_window_e4m3mma",
                 "requires": ROUTED_FUSED_MMA_E4M3_LANE_REQUIRES},
        "when_unavailable": {
            "resident": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact"},
            "streamed": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact"},
        },
    },
    {
        "module_name_prefix": ROUTED_FUSED_VALUE_MODULE_NAME,
        "filename_glob": ROUTED_FUSED_VALUE_MODULE_NAME + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": ROUTED_FUSED_SOURCE,
        "loaded_by": "tessera.serving.moe_route",
        "routes": ["TESSERA_BF16"],
        "lane": {"decoder": "native_routed_fused_window_bf16",
                 "requires": ROUTED_FUSED_VALUE_LANE_REQUIRES},
        "when_unavailable": {
            "resident": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact_bf16"},
            "streamed": {"status": FALLBACK_SUBSTITUTED,
                         "decoder": "native_window_moe_compact_bf16"},
        },
    },
    {
        "module_name_prefix": ROUTED_FUSED_E2M1_MODULE_NAME,
        "filename_glob": ROUTED_FUSED_E2M1_MODULE_NAME + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": ROUTED_FUSED_SOURCE,
        "loaded_by": "tessera.serving.nvfp4_moe_route",
        "routes": ["TESSERA_NVFP4"],
        "lane": {"decoder": "native_routed_fused_window_e2m1",
                 "requires": ROUTED_FUSED_E2M1_LANE_REQUIRES},
        "when_unavailable": {
            "resident": {"status": FALLBACK_REFUSED, "decoder": None},
            "streamed": {"status": FALLBACK_REFUSED, "decoder": None},
        },
    },
]


#: RDNA register-direct HIP lanes (gfx1151/gfx1201, contract v79): rates 1..8
#: grouped per 16 columns, window bits 10..14, reading whole units and TP row cuts alike.
RDNA_REGDIRECT_CHANNEL_LANE_REQUIRES = {
    "column_rates": [1, 2, 3, 4, 5, 6, 7, 8],
    "column_rates_routed_moe": [1, 2, 3, 4, 5, 6, 7, 8],
    "window_bits": [10, 11, 12, 13, 14],
    "body": "window",
    "plane": "channel",
    "release_overrides": False,
    "diagonals": False,
    "rotation": ["none"],
    "grid_arities": [1],
}
RDNA_REGDIRECT_E2M1_LANE_REQUIRES = {
    **RDNA_REGDIRECT_CHANNEL_LANE_REQUIRES,
    "plane": "lut16",
    "grid_arities": [2],
}

_NATIVE_EXTENSIONS_V76 = _NATIVE_EXTENSIONS_V74 + [
    {
        "module_name_prefix": "tessera_" + source,
        "filename_glob": "tessera_" + source + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": f"csrc/{source}.cu",
        "loaded_by": "tessera.serving.moe_route",
        "routes": ["TESSERA_FP8"],
        "lane": {"decoder": REGDIRECT_T2_PAIR[1], **predicate},
        "when_unavailable": {mode: {"status": FALLBACK_REFUSED, "decoder": None}
                             for mode in ("resident", "streamed")},
    }
    for source, predicate in (
        ("regdirect_routed", {"requires": {"column_rates": list(FRAGMENT_RATES),
                                          "window_bits": [FRAGMENT_WINDOW], "body": "window", "plane": "channel"}}),
        ("two_term_fp8_quant", {}),
    )
]

NATIVE_EXTENSIONS = _NATIVE_EXTENSIONS_V76 + [
    {
        "module_name_prefix": prefix,
        "filename_glob": prefix + "*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": source,
        "loaded_by": loader,
        "routes": routes,
        "lane": lane,
        "when_unavailable": {mode: {"status": FALLBACK_REFUSED, "decoder": None}
                             for mode in ("resident", "streamed")},
    }
    for prefix, source, loader, routes, lane in (
        (RDNA_QUANT_MODULE_PREFIX, "csrc/rdna_quant.cu", "tessera.serving.rdna_window_dispatch",
         ["TESSERA_FP8", "TESSERA_NVFP4"], {"decoder": RDNA_ROUTED_FP8_PAIR[1]}),
        (RDNA_REGDIRECT_E4M3_MODULE_PREFIX, "csrc/rdna_regdirect.cu", "tessera.serving.rdna_window_dispatch",
         ["TESSERA_FP8"], {"decoder": RDNA_ROUTED_FP8_PAIR[1], "requires": RDNA_REGDIRECT_CHANNEL_LANE_REQUIRES}),
        (RDNA_REGDIRECT_BF16_MODULE_PREFIX, "csrc/rdna_regdirect_bf16.cu", "tessera.serving.rdna_window_dispatch",
         ["TESSERA_BF16"], {"decoder": RDNA_ROUTED_BF16_PAIR[1], "requires": RDNA_REGDIRECT_CHANNEL_LANE_REQUIRES}),
        (RDNA_REGDIRECT_A4_MODULE_PREFIX, "csrc/rdna_regdirect_a4.cu", "tessera.serving.rdna_a4_dispatch",
         ["TESSERA_NVFP4"], {"decoder": RDNA_ROUTED_A4_PAIR[1], "requires": RDNA_REGDIRECT_E2M1_LANE_REQUIRES}),
    )
]


#: The fields of one ``native_libraries`` entry (contract v84+).
NATIVE_LIBRARY_FIELDS = ("name", "filename_glob", "match", "source", "loaded_by", "abi_version",
                         "sha256", "when_unavailable")
#: The pinned native libraries a serving process can map (contract v84+).  They are
#: not JIT extensions: no lane and no route, one entry per loader, with the ABI it
#: speaks and the SHA-256 each machine loads by default.  Every value is the
#: loader's own constant, so the published library is the loaded one by
#: construction.  A serve that cannot load it runs the Python reference, which is
#: bit-identical (``tests/test_wire_rs_engines.py``) and slower.
NATIVE_LIBRARIES = [
    {
        "name": native_wire.MEMFD_NAME,
        # ``/proc/self/maps`` names the mapping ``/memfd:<name> (deleted)``.
        "filename_glob": f"memfd:{native_wire.MEMFD_NAME}*",
        "match": MATCH_BASENAME_FNMATCH,
        "source": "rust/crates/tessera-wire-rs",
        # The module path, spelled out like every other row: a vendored copy of the package
        # (the standalone serving-parts tool) has another ``__name__`` and loads the same thing.
        "loaded_by": "tessera.native_wire",
        "abi_version": native_wire.ABI_VERSION,
        "sha256": {machine: pin for machine, (_path, pin) in sorted(native_wire.PINNED.items())},
        "when_unavailable": {"status": FALLBACK_SUBSTITUTED, "decoder": "python_reference"},
    },
]


def native_libraries_for_version(version):
    """The ``native_libraries`` block version ``version`` publishes; ``None`` before v84."""
    return NATIVE_LIBRARIES if version >= 84 else None


def native_extensions_for_version(version):
    if version >= 79:
        return NATIVE_EXTENSIONS
    if version >= 76:
        return _NATIVE_EXTENSIONS_V76
    return _NATIVE_EXTENSIONS_V74


def substitutes_when_unavailable(mode: str, module_name_prefix: str) -> bool:
    """May a serve in residency ``mode`` decode without this extension?

    The routes gate on this rather than on a mode comparison of their own, so
    the published ``when_unavailable`` block IS what the serve does -- the same
    shape as ``sharding.ROUTE_TP_AXES`` behind ``loader_axes``.  A table that
    said a mode substitutes where the route refuses would be a claim about a
    runtime that does not exist.
    """
    for entry in NATIVE_EXTENSIONS:
        if entry["module_name_prefix"] != module_name_prefix:
            continue
        behaviour = entry["when_unavailable"].get(mode)
        if behaviour is None:
            raise ValueError(
                f"{module_name_prefix!r} publishes no behaviour for residency {mode!r}; "
                f"it declares {sorted(entry['when_unavailable'])}")
        return behaviour["status"] == FALLBACK_SUBSTITUTED
    raise ValueError(f"no native extension is declared with prefix {module_name_prefix!r}")


#: THE STOCK-KERNEL OVERRIDES (contract v54).  ``NATIVE_EXTENSIONS`` publishes
#: the libraries a Tessera ROUTE decodes its wire through.  This table
#: publishes the other thing the plugin can do to a serving process: replace,
#: behind an opt-in flag, a kernel of the STOCK runtime -- an attention
#: backend's prefill call, a stock unquantized linear -- with its own.  Such a
#: replacement reads no Tessera wire and belongs to no route, and its claim is
#: of another kind: not "this decoder reads these bytes" but "this kernel
#: computes the stock kernel's output, bit for bit".  The block exists so a
#: consumer can tell a serve that ran one from a serve that did not, and so the
#: install path is held to what was published: an override installs only when
#: the packaged contract carries its entry and the entry names exactly what the
#: install is about to replace (``contract.stock_kernel_override_refusal``).
#:
#: ``kind`` -> the fields of the entry's ``overrides`` object, which name the
#: stock object replaced.  Each kind's fields are closed and validated on their
#: own, because what identifies a stock object depends on what it is: an
#: attention backend is named by its vLLM ``AttentionBackendEnum`` member and
#: the stock kernel whose call it intercepts.
STOCK_KERNEL_OVERRIDE_KINDS = {
    "attention_backend": ("backend", "kernel"),
    # A stock model method rebound by dotted path, and the stock kernels whose
    # sequence the replacement computes ('+'-joined, in launch order).
    "model_method": ("method", "kernels"),
}
#: The fields of an entry.  ``library`` is the native library the override
#: maps into the process, with a ``NATIVE_EXTENSIONS`` entry's legibility rules
#: (prefix, glob, match rule, packaged source), or ``null`` for an override
#: that maps none -- so the scanner that keeps that table from going short
#: reads this one too.
STOCK_KERNEL_OVERRIDE_FIELDS = ("kind", "overrides", "enabled_by", "default", "loaded_by",
                                "library", "required_identity", "evidence")
STOCK_KERNEL_LIBRARY_FIELDS = ("module_name_prefix", "filename_glob", "match", "source")
#: The one identity an override may claim: on every input it intercepts, the
#: output bytes equal the stock kernel's.  An override that is merely close is
#: a different numeric object and does not belong behind a stock name.
IDENTITY_BITWISE_VS_STOCK = "bitwise_vs_stock"
#: The one default: an unset flag installs nothing, so a serve that did not
#: ask for an override is the stock serve.
OVERRIDE_DEFAULT_OFF = "off"
#: Each entry's ``evidence`` lists the gates its identity has passed,
#: ``{gate, receipt}``; it is ``[]`` until one has.
STOCK_KERNEL_EVIDENCE_FIELDS = ("gate", "receipt")

STOCK_ACTIVATION_OVERRIDE_FIELDS = ("stock_quant_method", "activation_operator", "qualified_runtime",
                                    "overrides", "loaded_by", "evidence")
STOCK_NVFP4_T2 = {
    "stock_quant_method": "compressed-tensors",
    "activation_operator": "e2m1_group16_ue4m3_dynamic_t2",
    "qualified_runtime": {
        "platform": "sm_121",
        "runtime_image": "localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a",
        "source_digests": {
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4": "d8338a897c8665824e025a27598a75db0b05087b3bf43d666ab667a0ff74019f",
            "vllm.model_executor.layers.fused_moe.runner.moe_runner": "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5",
            "vllm.model_executor.layers.fused_moe.fused_moe_method_base": "f8defdd0f8aa1f7a4cb68aca64f9d8e737eb9c65f00fa2d66571704aa1532916",
            "vllm.model_executor.layers.mamba.short_conv": "228494efab185ee17374f762874f4c8b9a26aac9decfa8c906ce38446e0de51a"
        }
    },
    "overrides": {
        "method": "CompressedTensorsW4A4Nvfp4MoEMethod"
    },
    "loaded_by": "tessera.serving.stock_nvfp4_t2",
    "evidence": [
        {
            "gate": "LFM eager and CUDA graph executed routes",
            "receipt": "docs/measurements/2026-12-02-stock-nvfp4-t2-promotion.md"
        },
        {
            "gate": "Wave 6 hook, BF16 teacher top-20 KL lower bound: 0.079714 vs stock 0.209933 nats/position",
            "receipt": "docs/measurements/2026-12-02-nvfp4-wave7-prefill-gb10.md#live-graph-serving"
        },
        {
            "gate": "Legacy hook and installed T2 forward: bitwise BF16 outputs and both projection counters",
            "receipt": "docs/measurements/2026-12-02-stock-nvfp4-t2-promotion.md#hook-and-plugin-parity"
        }
    ],
    "library": {
        "module_name_prefix": "tessera_multi_term_nvfp4",
        "filename_glob": "tessera_multi_term_nvfp4*.so",
        "match": MATCH_BASENAME_FNMATCH,
        "source": "csrc/multi_term_nvfp4.cu",
        "source_sha256": "3c345d38703fd8965d8bb98dd63dd1944c71307c26fe2856de831de319e38292"
    }
}
STOCK_ACTIVATION_OVERRIDES = (STOCK_NVFP4_T2,)
STOCK_NVFP4_MODULE_NAME = STOCK_NVFP4_T2["library"]["module_name_prefix"]
STOCK_NVFP4_T2_OP = "tessera::stock_nvfp4_routed_moe_t2"

STOCK_KERNEL_OVERRIDES: list[dict] = [{
    "kind": "attention_backend",
    "overrides": {"backend": "FLASHINFER_MLA_SPARSE_SM120", "kernel": "sparse_mla_prefill_mg_kernel"},
    "enabled_by": "TESSERA_RESEARCH_MLA_MASK_SKIP",
    "default": OVERRIDE_DEFAULT_OFF,
    "loaded_by": "tessera.serving.mla_sparse_sm120",
    "library": {"module_name_prefix": "tessera_mla_prefill_", "filename_glob": "tessera_mla_prefill_*.so",
                "match": MATCH_BASENAME_FNMATCH, "source": "csrc/mla_prefill_mg.cu"},
    "required_identity": IDENTITY_BITWISE_VS_STOCK,
    "evidence": [],
}, {
    "kind": "model_method",
    "overrides": {"method": "vllm.models.glm5next.common.model.Glm5NextDecoderLayer.hc_fused_post_pre",
                  "kernels": "mhc_post_tilelang_kernel+sm120_tf32_hc_prenorm_gemm_impl+"
                             "mhc_pre_big_fuse_with_norm_tilelang_kernel"},
    "enabled_by": "TESSERA_GLM53_MHC_FUSED",
    "default": OVERRIDE_DEFAULT_OFF,
    "loaded_by": "tessera.serving.mhc_fusion",
    "library": {"module_name_prefix": "tessera_mhc_fused_", "filename_glob": "tessera_mhc_fused_*.so",
                "match": MATCH_BASENAME_FNMATCH, "source": "csrc/mhc_fused.cu"},
    "required_identity": IDENTITY_BITWISE_VS_STOCK,
    "evidence": [],
}]


def _nvcc_root(nvcc: str) -> str:
    """The toolkit root holding ``bin/nvcc``."""
    return os.path.dirname(os.path.dirname(os.path.abspath(nvcc)))


def _has_nvcc(root: str | None) -> bool:
    return bool(root) and os.access(os.path.join(root, "bin", "nvcc"), os.X_OK)


def _resolve_cuda_home(torch) -> str | None:
    """Point ``CUDA_HOME`` at a toolkit that actually contains ``nvcc``.

    Returns the root in use, or ``None`` when no complete toolkit was found.
    This COMPLETES torch's search rather than replacing it -- the candidates
    are torch's own answer first, then the ``which nvcc`` fallback torch would
    have reached had ``/usr/local/cuda`` not existed, then the versioned roots.
    Nothing here is a threshold or a preference: the test is whether a path
    holds an executable ``bin/nvcc``.

    Whatever it answers, the root the build compiles under when this returns
    is the root this function last adopted -- returning one while
    ``cpp_extension.CUDA_HOME`` names another is the defect in issue #298, and
    ``_nvcc_for_build()`` is the reading that has to agree.
    """
    explicit = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if explicit:
        # The choice is ADOPTED, not merely reported.  A selection made after
        # torch's import reaches the build only through
        # ``cpp_extension.CUDA_HOME`` (issue #298), and it is adopted whether
        # or not the root holds a compiler: a refused selection that left the
        # displaced toolkit in that global would build with a compiler nobody
        # named.  Only the RETURN value is gated on completeness, so an
        # incomplete explicit root still reports "no toolkit" -- and the build
        # that then fails, fails under the root the operator named.
        displaced = _torch_cuda_home()
        _adopt_cuda_home(explicit)
        if _has_nvcc(explicit):
            return explicit
        if displaced and displaced != explicit and _has_nvcc(displaced):
            print(f"[tessera-serving] ERROR: the toolkit named by CUDA_HOME/CUDA_PATH "
                  f"({explicit}) holds no bin/nvcc, so no native build is selected; "
                  f"{displaced} was already loaded by torch and is NOT used in its "
                  f"place. Name a complete toolkit, or unset both variables to let "
                  f"the resolver search.", file=sys.stderr, flush=True)
        return None

    candidates: list[str] = []
    TORCH_CUDA_HOME = _torch_cuda_home()
    if TORCH_CUDA_HOME:
        candidates.append(TORCH_CUDA_HOME)
    found = shutil.which("nvcc")
    if found:
        candidates.append(_nvcc_root(found))
    # The toolkit torch was built against is the RIGHT one when several are
    # installed, so it is tried before the merely-newest.
    version = getattr(getattr(torch, "version", None), "cuda", None)
    if version:
        candidates.append(f"/usr/local/cuda-{version}")
    import glob as _glob
    candidates.extend(sorted(_glob.glob("/usr/local/cuda-*"), reverse=True))

    for root in candidates:
        if _has_nvcc(root):
            _adopt_cuda_home(root)
            return root
    return None


def _torch_cuda_home() -> str | None:
    """The toolkit root ``cpp_extension.load`` builds with RIGHT NOW.

    One reader for one fact, because three spellings of "ask torch which
    toolkit it froze at import" is three answers waiting to disagree: the
    search's first candidate, the root an explicit selection displaces and
    :func:`_nvcc_for_build`'s compiler are all this value.
    """
    try:
        from torch.utils import cpp_extension
    except Exception:  # noqa: BLE001 -- no torch, no build, nothing to name
        return None
    return getattr(cpp_extension, "CUDA_HOME", None)


def _adopt_cuda_home(root: str) -> None:
    """Make ``root`` the toolkit this process builds with.

    Both halves are needed and neither is redundant: ``load()`` builds its
    nvcc path from ``torch.utils.cpp_extension.CUDA_HOME``, a module global
    frozen at IMPORT time, so the environment variable alone arrives too late
    for a torch that is already imported; and the environment variable is what
    the compiler's own subprocesses and any later import will read.

    The module global is assigned unconditionally.  It used to be left alone
    whenever it already named a root holding an ``nvcc``, which is a no-op on
    the search path -- that root is the search's own first candidate, so the
    two agree whenever it is complete -- and wrong on the explicit path, where
    it left an operator's named toolkit reported as selected while the
    previous one did the compiling (issue #298).
    """
    os.environ["CUDA_HOME"] = root
    try:
        from torch.utils import cpp_extension
    except Exception:  # noqa: BLE001 -- nothing to correct without torch
        return
    cpp_extension.CUDA_HOME = root


#: Headers ``ATen/cuda/CUDAContextLight.h`` includes unconditionally.  If the
#: toolkit's own include tree is missing one of these, no torch CUDA extension
#: can compile against it, whatever else is installed.
_ATEN_CUDA_HEADERS = ("cusparse.h", "cublas_v2.h", "cusolverDn.h")


def _vendored_cuda_includes() -> list[str]:
    """Include dirs from the pip CUDA packages installed BESIDE this torch.

    The wheels (``nvidia-cu13`` and friends) ship the headers under
    ``<site-packages>/nvidia/*/include``, and they are installed as torch's own
    dependency, so they match the CUDA torch was built against by
    construction -- which is exactly the property that makes them safe to
    compile ATen's headers with.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return []
    site = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    import glob as _glob
    return sorted(d for d in _glob.glob(os.path.join(site, "nvidia", "*", "include"))
                  if os.path.isdir(d))


def _include_shim_root() -> str:
    """A writable directory to hang the header shim off, beside the builds."""
    root = (os.environ.get("TESSERA_EXT_DIR")
            or os.environ.get("TORCH_EXTENSIONS_DIR")
            or os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions"))
    return os.path.join(root, "tessera_include_shim")


def _repair_include_path(cuda_home: str | None) -> list[str]:
    """One include dir holding ONLY the headers the toolkit is missing.

    The shim holds exactly the headers the toolkit LACKS, which makes
    shadowing impossible by construction rather than by care.  That is the
    whole design: ``load`` places user includes BEFORE its system includes, so
    adding ``nvidia/cu13/include`` wholesale does not "add cusparse.h" -- it
    shadows the toolkit's entire runtime header tree with the pip one, and the
    build fails further in, on ``__cudaLaunch`` (measured, not feared).  Nor
    is a hand-listed set enough: ``cusolverDn.h`` includes
    ``cusolver_common.h``, so the gap has to be closed by the rule "absent
    from the toolkit", not by naming headers.  Everything the toolkit does
    have still resolves from the toolkit.

    Gated on the fact that provokes it: a header ATen includes is genuinely
    absent from ``$CUDA_HOME/include``.  A complete toolkit gets an empty list
    and compiles exactly as it did before.

    Measured cause: the pinned GLM serving image (``glm53-mia-sm121``) ships
    ``nvcc`` and ``ninja`` but no ``cusparse.h`` under ``/usr/local/cuda``,
    while a matching one sits in ``nvidia/cu13/include`` -- so the streamed
    JIT lanes could not build on the very image that serves them.
    """
    if not cuda_home:
        return []
    include = os.path.join(cuda_home, "include")
    missing = [h for h in _ATEN_CUDA_HEADERS if not os.path.isfile(os.path.join(include, h))]
    if not missing:
        return []
    # Every header the pip packages have and the toolkit does not.  Scoped to
    # the top level of each include dir: a vendored SUBDIRECTORY would shadow
    # a toolkit subdirectory of the same name, which is the failure above.
    sources: dict[str, str] = {}
    for directory in _vendored_cuda_includes():
        try:
            entries = sorted(os.listdir(directory))
        except OSError:
            continue
        for header in entries:
            if not header.endswith((".h", ".hpp", ".inl")):
                continue
            if header in sources or os.path.exists(os.path.join(include, header)):
                continue
            candidate = os.path.join(directory, header)
            if os.path.isfile(candidate):
                sources[header] = candidate
    if not any(h in sources for h in missing):
        return []
    shim = _include_shim_root()
    try:
        os.makedirs(shim, exist_ok=True)
        for header, src in sources.items():
            link = os.path.join(shim, header)
            if os.path.realpath(link) != os.path.realpath(src):
                if os.path.lexists(link):
                    os.unlink(link)
                os.symlink(src, link)
    except OSError as exc:
        print(f"[tessera-serving] WARNING: cannot build a header shim at {shim} ({exc}); "
              f"{include} is missing {missing}", file=sys.stderr, flush=True)
        return []
    print(f"[tessera-serving] {include} is missing {missing}; filling {len(sources)} absent "
          f"headers from the pip CUDA packages beside torch, via {shim}",
          file=sys.stderr, flush=True)
    return [shim]


def _nvcc_for_build() -> "str | None":
    """The CUDA compiler command torch's JIT loader will actually invoke.

    Resolved by the loader's own rule (``torch/utils/cpp_extension``,
    ``_write_ninja_file``): ``PYTORCH_NVCC`` when set, else
    ``CUDA_HOME/bin/nvcc`` from the ``cpp_extension.CUDA_HOME`` module global
    that ``load()`` reads.  NEVER ``$NVCC`` or a bare ``nvcc`` from PATH --
    the loader consults neither, so hashing them named a compiler the build
    did not run and missed the one it did (issue #242).  ``_resolve_cuda_home``
    ADOPTS the toolkit it selects into that same frozen global, which is what
    makes this answer and the build's compiler one thing.
    """
    if "PYTORCH_NVCC" in os.environ:
        return os.environ.get("PYTORCH_NVCC")
    home = _torch_cuda_home()
    return os.path.join(home, "bin", "nvcc") if home else None


def _resolve_ninja() -> str | None:
    """``ninja`` on PATH, or the one beside this interpreter (put on PATH)."""
    found = shutil.which("ninja")
    if found:
        return found
    beside = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "ninja")
    if os.access(beside, os.X_OK):
        os.environ["PATH"] = os.path.dirname(beside) + os.pathsep + os.environ.get("PATH", "")
        return beside
    return None


def toolchain_report(torch=None) -> dict[str, object]:
    """What the build would find right now: ``{"nvcc":…, "ninja":…, "cuda_home":…}``.

    Public because a test that SKIPS on a missing toolchain has to be able to
    tell "no compiler on this box" from "the compiler is here and the build
    broke".  Only the first is a skip; the second is a failure.

    NOT a pure probe, despite the name: asking the question is how the answer
    becomes true.  It ADOPTS what it finds -- ``os.environ["CUDA_HOME"]``,
    ``cpp_extension.CUDA_HOME`` and ``PATH`` -- because a report that a
    compiler exists somewhere the build will not look is worth nothing.  Call
    it before a JIT lane prepares, which is where that matters.
    """
    if torch is None:
        try:
            import torch  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            torch = None
    cuda_home = _resolve_cuda_home(torch) if torch is not None else None
    ninja = _resolve_ninja()
    return {
        "cuda_home": cuda_home,
        "nvcc": os.path.join(cuda_home, "bin", "nvcc") if cuda_home else None,
        "ninja": ninja,
        "extra_includes": _repair_include_path(cuda_home),
        "complete": bool(cuda_home and ninja),
    }

class IncompleteInstallError(FileNotFoundError):
    """The package is installed without its CUDA sources (a packaging defect)."""


class NativeKernelUnavailableError(RuntimeError):
    """The native operator is unavailable and no substitute may be selected."""


def csrc_dir() -> str:
    """The packaged CUDA sources, resolved relative to THIS module.

    Never repo-root arithmetic: under a non-editable install only the package
    lands in site-packages, so a repo-relative path does not exist and every
    build fails.
    """
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")


def native_source_path(module_name_prefix: str) -> str:
    """The absolute path of the ``.cu`` the contract publishes for an extension.

    Resolved from the wire and stock registries by ``module_name_prefix`` and refused (``IncompleteInstallError``) if
    the file is not in this install. Every contract-published JIT loader takes
    its source from here, so what the contract says is built is what is built.
    """
    libraries = [*NATIVE_EXTENSIONS,
                 *(entry["library"] for entry in STOCK_KERNEL_OVERRIDES if entry["library"]),
                 *(entry["library"] for entry in STOCK_ACTIVATION_OVERRIDES if entry.get("library"))]
    for entry in libraries:
        if entry["module_name_prefix"] == module_name_prefix:
            source = entry["source"]
            break
    else:
        raise KeyError(f"no native extension publishes module prefix {module_name_prefix!r}")
    head, _, rel = source.partition("/")
    if head != "csrc" or not rel or "/" in rel:
        raise ValueError(f"native extension source {source!r} is not a file under csrc/")
    return os.path.join(_require_csrc(rel), rel)


def _require_csrc(*names: str) -> str:
    d = csrc_dir()
    missing = [n for n in names if not os.path.isfile(os.path.join(d, n))]
    if missing:
        raise IncompleteInstallError(
            f"tessera is installed without its CUDA sources: {missing} not found under {d}. "
            "This is a packaging defect, not a missing CUDA toolchain -- reinstall tessera or "
            "install from a checkout.")
    return d


LOAD_BUILT_ENV = "TESSERA_LOAD_BUILT"


def refuse_build(module: str) -> None:
    if LOAD_BUILT_ENV in os.environ:
        raise RuntimeError(f"{module}: TESSERA_LOAD_BUILT has no retained loader for this library")


#: The file this module flocks; distinct from torch's own ``lock``.
GUARD_NAME = "tessera.build.flock"
# A pre-#600 builder never uses this build directory. Do not reuse the legacy
# name: its live FileBaton owner cannot be detected by flock.
GUARDED_BUILD_SUFFIX = "_tessera_guarded_v1"


def abi_tag() -> str:
    """The torch version and Python major.minor a JIT build is made under (tessera#2590).

    torch adds its own ``py{major}{minor}_cu{XY}`` to a build root only when
    ``TORCH_EXTENSIONS_DIR`` is unset, and Flux sets it. Each serving-lane build
    directory carries this tag, so installs with another ABI never share one.
    """
    import torch

    return re.sub(r"[^0-9A-Za-z.]+", "_", f"torch{torch.__version__}_py{sys.version_info[0]}{sys.version_info[1]}")


def guarded_build_name(name: str) -> str:
    """The one name of a serving-lane JIT build directory: ``name``, the ABI, the guard."""
    return f"{name}_{abi_tag()}{GUARDED_BUILD_SUFFIX}"


#: The file ``torch.utils.cpp_extension`` serializes a build with.
TORCH_BATON_NAME = "lock"
_BUILDING = "tessera.building"
_LOCK_CONFLICTS = (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)

# Keep the descriptor registry and workspace choices across module reloads.
if "_TRANSIENT_FILES" not in globals():
    _TRANSIENT_FILES: set[FileIO] = set()
    _FD_LOCK = Lock()
    _FORK_REGISTERED = False
    _FORK_GENERATION = 0
    _WORKSPACES: dict[tuple[Path, int], Path] = {}


def _release_after_fork():
    global _FORK_GENERATION
    _FORK_GENERATION += 1
    _FD_LOCK.release()


def _close_inherited_guards():
    for handle in _TRANSIENT_FILES:
        handle.close()
    _TRANSIENT_FILES.clear()
    _release_after_fork()


if not _FORK_REGISTERED and hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_FD_LOCK.acquire, after_in_parent=_release_after_fork,
                        after_in_child=_close_inherited_guards)
    _FORK_REGISTERED = True


def _close_transient_file(handle: FileIO):
    interrupt = None
    while True:
        try:
            with _FD_LOCK:
                handle.close()
                _TRANSIENT_FILES.discard(handle)
            break
        except KeyboardInterrupt as error:
            # FileIO.close is idempotent, even if the fd was reused.
            interrupt = error
    if interrupt is not None:
        raise interrupt


@contextmanager
def _transient_file(path: Path, mode: str):
    while True:
        generation, handle = _FORK_GENERATION, None
        try:
            handle = FileIO(path, mode)
            with _FD_LOCK:
                # A fork during open may inherit this handle before registration.
                if generation != _FORK_GENERATION:
                    continue
                _TRANSIENT_FILES.add(handle)
            yield handle
            return
        finally:
            if handle is not None:
                _close_transient_file(handle)


def clear_stale_baton(build_directory) -> bool:
    """Remove torch's ``lock`` only in our guarded build namespace.

    Call only while holding :func:`jit_build_lock` for ``build_directory``:
    that is what makes a ``FileBaton`` found here a dead builder's. Returns
    True when a file was removed.
    """
    directory = Path(build_directory)
    if not directory.name.endswith(GUARDED_BUILD_SUFFIX):
        raise ValueError(f"refusing to clear a legacy JIT build directory: {directory}")
    try:
        path = directory / TORCH_BATON_NAME
        with _transient_file(path, "r+") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in _LOCK_CONFLICTS:
                    return False
                raise
            path.unlink(missing_ok=True)
            return True
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.EACCES):
            return False
        raise


@contextmanager
def jit_build_lock(build_directory):
    """Hold the build directory's kernel-released lock; clear a dead baton.

    Yields whether a stale ``lock`` file was removed.
    """
    directory = Path(build_directory)
    if not directory.name.endswith(GUARDED_BUILD_SUFFIX):
        raise ValueError(f"refusing to guard a legacy JIT build directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    with _transient_file(directory / GUARD_NAME, "a+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        removed = clear_stale_baton(directory)
        if removed:
            print(f"[jit-build-lock] removed a stale torch build lock left by a "
                  f"killed builder: {directory / TORCH_BATON_NAME}", flush=True)
        yield removed


def _reserve_reusable_directory(directory: Path) -> Path | None:
    stem = directory.name.removesuffix(GUARDED_BUILD_SUFFIX)
    reusable = directory.with_name(f"{stem}_leased{GUARDED_BUILD_SUFFIX}")
    reusable.mkdir(exist_ok=True)
    # A failed build can leave a compiler running in this directory.
    if (reusable / _BUILDING).exists():
        return None
    lease = os.open(reusable / "tessera.library.flock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as error:
        os.close(lease)
        if not isinstance(error, OSError) or error.errno not in _LOCK_CONFLICTS:
            raise
        return None
    # The kernel closes this lease when the last holder exits or calls exec.
    return reusable


@contextmanager
def jit_build_directory(build_directory):
    """Hold the shared guard and yield a build directory owned by this process."""
    directory = Path(build_directory).resolve()
    pid = os.getpid()
    key = directory, pid
    with jit_build_lock(directory):
        workspace = _WORKSPACES.get(key) or _reserve_reusable_directory(directory)
        stem = directory.name.removesuffix(GUARDED_BUILD_SUFFIX)
        while True:
            if workspace is None or (workspace / _BUILDING).exists():
                workspace = Path(mkdtemp(prefix=f"{stem}_worker-{pid}-",
                                         suffix=GUARDED_BUILD_SUFFIX, dir=directory.parent))
            with jit_build_lock(workspace):
                if not (workspace / TORCH_BATON_NAME).exists():
                    _WORKSPACES[key] = workspace
                    marker = workspace / _BUILDING
                    marker.touch(exist_ok=False)
                    yield str(workspace)
                    if os.getpid() == pid:
                        marker.unlink()
                    return
            workspace = None
