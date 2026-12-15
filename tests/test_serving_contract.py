"""The runtime contract this plugin packages, and what it may not be made to say.

Runtime attestation: a claim about what a serving runtime DOES is derived from a
machine-readable table the runtime publishes.  This package IS that runtime for
Tessera bytes, so the table travels inside it and a producer reads it through
``importlib.resources``.  Two layers of test, because one alone is not enough:

* the packaged VALIDATOR refuses cells that are structurally wrong -- a rung the
  family does not publish, an activation contract that is not the route's, a
  cell with no serve flag, a cell that forgets it is plugin-gated, a structure
  the dispatch refuses;
* a LAWS TABLE below pins the historical cells field for field, because no generic
  rule knows which rungs a receipt covered.  ``rungs_q256: [512]`` is a
  perfectly well-formed cell and a false claim.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import pytest

from glm_nightly_cells import NIGHTLY_RUNGS, NIGHTLY_RUNTIME, nightly_id
from withdrawn_cells import withdrawn_cells, withdrawn_v38_cells, withdrawn_v39_cells

from tessera.serving import contract as owner
from tessera.serving.contract import (
    CENSUS_PHASE_REGIMES,
    CONTRACT_SCHEMA,
    LANE_ELIGIBILITY_SCHEMA,
    REQUIRES_PLUGIN,
    _SCOPED_EXECUTION_RECEIPTS,
    contract_path,
    load_serving_contract,
    validate_serving_contract,
)

ROOT = Path(__file__).resolve().parents[1]


#: Placeholder the LAWS table carries for the dense image; the pinning test
#: resolves it through :func:`_dense_runtime_image` at test time, so a
#: checkout without ``docs/`` fails one test instead of collection.
_DENSE_IMAGE_FROM_RECEIPT = "<the image the migration receipt records>"


def _dense_runtime_image() -> str:
    """The vanilla vLLM image the eight dense cells were measured on, read
    from the receipt that records it rather than copied here: the pin lives
    in ``runtime_contract.json`` and ``tests/test_runtime_image_pin.py``
    refuses a second copy of its digest under ``tests/``.  The migration
    receipt is exempt (it records), so the LAWS table reads it from there."""
    receipt = ROOT / "docs/measurements/runtime-scope-migration-2026-09-04.md"
    found = sorted(set(re.findall(r"vllm/vllm-openai@sha256:[0-9a-f]{64}", receipt.read_text())))
    assert len(found) == 1, found
    return found[0]


def _resolved(laws: dict[str, object]) -> dict[str, object]:
    runtime = laws["runtime"]
    if runtime is GFX1201_RUNTIME:
        return laws
    if runtime["image"] is _DENSE_IMAGE_FROM_RECEIPT:
        laws = {**laws, "runtime": {**runtime, "image": _dense_runtime_image()}}
    runtime = laws["runtime"]
    return {**laws, "runtime": {**runtime,
        "kernel_build": f"legacy-toolchain/{runtime['vllm']}/{runtime['torch']}"}}


#: The toolchain the dense receipts record, verbatim:
#: ``tessera-window-gemv-served-2026-09-03.md`` :75 and
#: ``tessera-bf16-route-served-2026-09-02.md`` :39 (vLLM 0.28.0, torch
#: 2.13.0+cu130).  The v5 global block wrote ``2.13.0`` without the suffix.
_DENSE_RUNTIME = {"image": _DENSE_IMAGE_FROM_RECEIPT, "execution_modes": ["eager", "compiled"],
                  "vllm": "0.28.0", "torch": "2.13.0+cu130"}

#: The pinned field-for-field laws of every shipped cell, filled below by
#: receipt.  The E4M3 and BF16 dense cells that stood here until contract v31
#: are listed in ``_WITHDRAWN_CELL_IDS`` with the reason, and the E2M1 dense
#: pair on the serve-image pin -- ``torch._scaled_mm``/``native_span2``, a launch
#: ``nvfp4_route.apply`` no longer makes -- in ``_WITHDRAWN_V39_CELL_IDS``.
_CELL_LAWS: dict[str, dict[str, object]] = {}

#: The rungs each family ATTESTS -- rungs a container receipt covers.  Each
#: family's reader takes a far wider range (below); attestation is the narrower
#: claim and the only one a cell may make.  ``TESSERA_BF16_K1`` attested none
#: until 2026-09-02, when four route censuses and a served KL against the
#: exporter's plain-BF16 twin covered q256 = 1792
#: (``docs/measurements/tessera-bf16-route-served-2026-09-02.md``); an empty
#: list here remains the honest state for a family without a receipt, and is
#: deliberately not the same thing as an absent family.
#: Contract v38 (tessera#604) adds the rungs the GLM-image census carried:
#: E4M3 832/896/1088 and BF16 832/1024/1088
#: (``docs/measurements/tessera-glm-x-census-2026-09-26.md``).  Contract v39
#: withdraws E2M1 128..768 with the routed cells that named the materialising
#: launch, and adds the rungs the eight u1 stub censuses carried
#: (``docs/measurements/tessera-glm-u1-census-2026-09-26.md``).  Contract v52
#: adds the BF16 dense rungs the two T-16 census stubs carried, one of every
#: run table [1]..[14] and the pairs between them
#: (``docs/measurements/2026-09-30-t16-dense-census.md``).  Contract v53
#: adds the E4M3 dense rungs the T-8 census stub carried, one of every run
#: table [1]..[8] and the pairs between them
#: (``docs/measurements/2026-10-01-t8-dense-census.md``).
_T8_RUNGS = sorted({256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792,
                    1920, 2048})
_V68_BF16_DENSE_RUNGS = [832, 880, 960, 1024, 1088]
_FAMILY_RUNGS = {"TESSERA_E2M1_K2": list(range(128, 1025, 64)),
                 "TESSERA_E4M3_K1": sorted({832, 864, 896, 928, 944, 960, 1024, 1088}
                                           | set(_T8_RUNGS)),
                 "TESSERA_BF16_K1": sorted(set(_V68_BF16_DENSE_RUNGS)
                                           | set(range(256, 3585, 128)))}

#: MINTED at contract v38 (tessera#604): eight cells on the GLM serving image,
#: from one TP1 eager route census of a GLM-5.3-Flash stub whose nine Tessera
#: modules all served in both regimes
#: (``docs/measurements/tessera-glm-x-census-2026-09-26.md``; the receipt is
#: committed as ``experiments/results/glm53_x_stub_tp1_eager_census.json`` and
#: ``tests/test_glm_x_census_cells.py`` replays it against the table).  Each
#: cell covers exactly the rungs the stub carried for its family and structure.
#: The routed E4M3 ids reuse the scope the withdrawn LFM cells held
#: (``_WITHDRAWN_V38_CELL_IDS``), on another image and rung, and the dense E4M3
#: ids reuse two v31 ids (``_REEARNED``).
GLM_X_RECEIPT = "docs/measurements/tessera-glm-x-census-2026-09-26.md"
_GLM_X_RUNTIME = {
    "image": "localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5",
    "execution_modes": ["eager"],
    "vllm": "0.28.1rc1.dev397+gfd4a15126.d20260904", "torch": "2.13.0+cu130"}
GLM_U1_RECEIPT = "docs/measurements/tessera-glm-u1-census-2026-09-26.md"
#: Contract v39 (tessera#604, second half) widens the six cells to the rungs the
#: eight u1 stub censuses carried and mints the four E2M1 cells on the two
#: native A4 launches (``GLM_U1_RECEIPT``; ``tests/test_glm_u1_census_cells.py``
#: replays every receipt against the table).
#: Contract v42 (tessera#640): the four window routed cells name a SECOND
#: launch beside the compact adapter's -- the fused warp-specialised routed
#: window lane, which the dispatch takes by default for every rate-4 window-14
#: stack.  ``_validate_cell_executes`` derives it only at the q256=1024 rung
#: (the extension's own ``lane.requires``), and a served census of the rate-4
#: u1 stub B recorded it in both regimes
#: (``docs/measurements/2026-09-28-routed-fused-640.md``).
_COMPACT_MOE = "tessera.native_window_moe.NativeWindowMoE.__call__"
_FUSED_MOE = "tessera.routed_fused.FusedRoutedWindowMoE.__call__"
_GLM_X_CELLS = (
    # Contract v43: the dense cells name the fused window kernel's dense
    # identity beside the Triton GEMM, on a second census of stub B whose
    # q256 1024 shared-expert modules took the lane
    # (``tests/test_glm_u1_census_cells.py``).
    # Contract v47: the E4M3 cells name the E4M3 instruction's pair too, on a
    # census of stub B with that library as the dispatch.  Contract v53: the
    # E4M3 dense cells carry the T-8 census stub's rungs.
    ("TESSERA_E4M3_K1", "dense", sorted({832, 864, 896, 928, 960, 1024, 1088} | set(_T8_RUNGS)),
     "fp8_per_token_dynamic", (("tessera::window_gemm_dense", "native_window_gemm"),
                               ("tessera::fused_window_dense", "native_fused_window_dense"),
                               ("tessera::fused_window_dense",
                                "native_fused_window_dense_e4m3mma"))),
    ("TESSERA_E4M3_K1", "routed_moe", [832, 864, 896, 928, 944, 960, 1024, 1088],
     "fp8_per_token_dynamic",
     ((_COMPACT_MOE, "native_window_moe_compact"), (_FUSED_MOE, "native_routed_fused_window"),
      (_FUSED_MOE, "native_routed_fused_window_e4m3mma"))),

)
for _family, _structure, _rungs, _contract, _launches in _GLM_X_CELLS:
    for _regime in ("decode", "batch"):
        _CELL_LAWS[f"{_family.lower()}_{_structure}_sm121_{_regime}_resident"] = {
            "platform": "sm_121", "family": _family, "structure": _structure,
            "regime": _regime, "rungs_q256": _rungs, "activation_contract": _contract,
            "executes": [{"symbol": _s, "decoder": _d} for _s, _d in _launches],
            "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
            "requires_plugin": "tessera", "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
            "predicates": [], "runtime": _GLM_X_RUNTIME}

# Contract v66 qualifies the base-image class decoder only at R768.
for _regime in ("decode", "batch"):
    _law = _CELL_LAWS[f"tessera_e4m3_k1_routed_moe_sm121_{_regime}_resident"]
    _old_rungs = _law["rungs_q256"]
    _law["rungs_q256"] = [768, *_old_rungs]
    _law["executes"] = [
        {**launch, "rungs_q256": _old_rungs} for launch in _law["executes"]
    ] + [{"symbol": _FUSED_MOE, "decoder": "native_routed_window_classes_e4m3mma",
          "rungs_q256": [768]}]

#: MINTED at contract v48 (tessera#702): the four E4M3/BF16 dense and routed
#: GLM-image scopes again, on the vLLM NIGHTLY image the GLM-5.3 release
#: serves on (eugr 155ce16b with the nccl230 layer), from one TP1 eager route
#: census of u1 stub B on that image with the GLM53 NoPE plugin off and the
#: image's own attention (``GLM_NIGHTLY_RECEIPT``; the receipt is committed as
#: ``experiments/results/glm53_u1_stub_b_nightly_tp1_eager_census.json`` and
#: ``tests/test_glm_nightly_census_cells.py`` replays it against the table).
#: Each cell covers exactly the rungs stub B carried for its family and
#: structure, and names the launches its f8dbe1a0 twin names.  Eager only: a
#: FULL_DECODE_ONLY graph serve on this image is not eager's computation
#: (the measurement doc), so no compiled scope is claimed.  The ids carry the
#: derived runtime suffix because the f8dbe1a0 cells hold the bare scope ids.
GLM_NIGHTLY_RECEIPT = "docs/measurements/2026-09-30-glm-nightly-cells-and-graph-equivalence.md"
for _family, _structure, _rungs, _contract, _launches in _GLM_X_CELLS:
    if (_family, _structure) not in NIGHTLY_RUNGS:
        continue
    for _regime in ("decode", "batch"):
        _CELL_LAWS[nightly_id(_family, _structure, _regime)] = {
            "platform": "sm_121", "family": _family, "structure": _structure,
            "regime": _regime, "rungs_q256": NIGHTLY_RUNGS[(_family, _structure)],
            "activation_contract": _contract,
            "executes": [{"symbol": _s, "decoder": _d} for _s, _d in _launches],
            "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
            "requires_plugin": "tessera", "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
            "predicates": [], "runtime": NIGHTLY_RUNTIME}

# V70 scopes the IMG-N routed cells to the current class launch.
for _regime in ("decode", "batch"):
    _law = _CELL_LAWS[nightly_id("TESSERA_E4M3_K1", "routed_moe", _regime)]
    _law["executes"] = [{"symbol": _FUSED_MOE,
                         "decoder": "native_routed_window_classes_e4m3mma",
                         "rungs_q256": [896, 928, 1024, 1088]}]

# v68 re-mints scope IDs from new receipts, not the withdrawn launches.
_V68_LAWS = {}
for _family, _runtime, _activation, _dense, _routed in (
    ("TESSERA_E2M1_K2", _GLM_X_RUNTIME, "e2m1_group16_ue4m3_static",
     ("tessera.routed_fused_e2m1.dense_forward_quantized", "native_fused_window_dense_e2m1"),
     ("tessera.routed_fused_e2m1.FusedRoutedE2M1MoE.__call__", "native_routed_fused_window_e2m1")),
    ("TESSERA_BF16_K1", NIGHTLY_RUNTIME, "bf16_unquantized",
     ("tessera::fused_window_dense", "native_fused_window_dense_bf16"),
     (_FUSED_MOE, "native_routed_window_classes_bf16")),
):
    for _structure, _pair in (("dense", _dense), ("routed_moe", _routed)):
        for _regime in ("decode", "batch"):
            _id = (nightly_id(_family, _structure, _regime) if _family == "TESSERA_BF16_K1"
                   else f"{_family.lower()}_{_structure}_sm121_{_regime}_resident")
            _law = {**_CELL_LAWS[f"tessera_e4m3_k1_dense_sm121_{_regime}_resident"],
                    "family": _family, "structure": _structure,
                    "activation_contract": _activation,
                    "rungs_q256": ([1024] if _structure == "routed_moe" else _V68_BF16_DENSE_RUNGS)
                                  if _family == "TESSERA_BF16_K1" else [896],
                    "executes": [{"symbol": _pair[0], "decoder": _pair[1]}],
                    "runtime": _runtime}
            if _family == "TESSERA_BF16_K1":
                _law["run_tables"] = [[4]] if _structure == "routed_moe" else [[3, 4], [4], [4, 5]]
            _V68_LAWS[_id] = _law
_CELL_LAWS.update(_V68_LAWS)

#: RE-EARNED at contract v34 (tessera#545): the dense native window GEMM, the
#: one launch ``fp8_route.apply`` and ``bf16_route.apply`` have made since
#: ``1b767a207``.  Four route censuses on the ``sm_121`` platform's own
#: ``serve_image`` put all 112 declared modules on
#: ``tessera::window_gemm_dense``/``native_window_gemm`` in BOTH regimes and
#: both residencies, for ``TESSERA_E4M3_K1`` at q256 1024 and
#: ``TESSERA_BF16_K1`` at q256 1792
#: (``docs/measurements/tessera-window-gemm-census-2026-09-21.md``).
#:
#: The BF16 pair of the four was WITHDRAWN at contract v37 (tessera#614): the
#: BF16 route moved to the folded arithmetic and its own decoder, which the v34
#: receipt never measured (``_WITHDRAWN_V37_CELL_IDS`` below).  Only the E4M3
#: pair still stands on it.
#:
#: EAGER ONLY, and that is the receipt's own limit rather than a narrowing:
#: ``tools/tessera_route_census.py`` does not support compiled dense launch
#: agreement -- a compiled trace combines launches as ``a+b`` for a graph
#: serving every M -- so a compiled arm could not have joined a dense cell.
#: The v5-era dense cells published ``["eager", "compiled"]``; that scope is
#: not re-asserted here, which is why these four carry their own runtime
#: rather than ``_DENSE_RUNTIME``.
WINDOW_GEMM_RECEIPT = "docs/measurements/tessera-window-gemm-census-2026-09-21.md"
_WINDOW_GEMM_RUNTIME = {"image": _DENSE_IMAGE_FROM_RECEIPT, "execution_modes": ["eager"],
                        "vllm": "0.28.0", "torch": "2.13.0+cu130"}
for _family, _contract, _rung in (("TESSERA_E4M3_K1", "fp8_per_token_dynamic", 1024),):
    for _regime in ("decode", "batch"):
        _CELL_LAWS[f"{_family.lower()}_dense_sm121_{_regime}"] = {
            "platform": "sm_121", "family": _family, "structure": "dense",
            "regime": _regime, "rungs_q256": [_rung],
            "activation_contract": _contract,
            # Contract v43: the fused window kernel's dense identity, earned on
            # a second census of the same artifact on this image, in both
            # residencies (tests/test_dense_fused_census_cells.py).
            # Contract v47: the E4M3 instruction's dense pair, on a third
            # census of the same artifact on this image, in both residencies.
            "executes": [{"symbol": "tessera::window_gemm_dense",
                          "decoder": "native_window_gemm"},
                         {"symbol": "tessera::fused_window_dense",
                          "decoder": "native_fused_window_dense"},
                         {"symbol": "tessera::fused_window_dense",
                          "decoder": "native_fused_window_dense_e4m3mma"}],
            "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
            "requires_plugin": "tessera",
            "requires_serve_flags": ["TESSERA_SERVE_MODE=resident|streamed"],
            "predicates": [], "runtime": _WINDOW_GEMM_RUNTIME}

#: MINTED at contract v82 (tessera#2422): the gfx1201 RDNA register-direct cells, one
#: eager LFM2.5-8B-A1B route census per activation arm on the pinned ROCm image
#: (tests/test_gfx1201_v82_census.py replays them). At v83 (#2426 Part 2), the eight
#: batch cells promote to kl_full_vocab; the eight decode cells stay route_only.
GFX1201_RUNTIME = {
    "image": ("192.168.1.107:5000/prismaquant/vllm-rocm@sha256:"
              "0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000"),
    "execution_modes": ["eager"], "vllm": "0.30.0.dev0", "torch": "2.11.0+rocm7.2.4.git5fbd98f3"}
for _family, _contract, _rung, _table, _identity, _suffix, _decoders in (
    ("TESSERA_BF16_K1", "bf16_unquantized", 1024, [4], "gfx1201.wmma.rne.v1:bf16", "", "bf16"),
    ("TESSERA_E4M3_K1", "fp8_per_token_dynamic", 1024, [4], "gfx1201.wmma.rne.v1:fp8_fp8", "", "e4m3"),
    ("TESSERA_E4M3_K1", "e4m3_per_row_unfloored_t2", 1024, [4], "gfx1201.wmma.rne.v1:fp8_fp8",
     "_e4m3_per_row_unfloored_t2", "e4m3_t2"),
    ("TESSERA_E2M1_K2", "e2m1_group16_ue4m3_static", 896, [7], "gfx1201.wmma.rne.v1:folded_f16", "", "e2m1"),
):
    for _structure, _kind in (("dense", "dense"), ("routed_moe", "routed")):
        for _regime in ("decode", "batch"):
            _CELL_LAWS[f"{_family.lower()}_{_structure}_gfx1201_{_regime}_resident{_suffix}"] = {
                "platform": "gfx1201", "family": _family, "structure": _structure,
                "regime": _regime, "rungs_q256": [_rung], "run_tables": [_table],
                "activation_contract": _contract, "arithmetic_identity": _identity,
                "executes": [{"symbol": f"tessera::rdna_regdirect_{_kind}_{_decoders}",
                              "decoder": f"native_rdna_regdirect_{_kind}_{_decoders}"}],
                "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
                "requires_plugin": "tessera", "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
                "predicates": [], "runtime": GFX1201_RUNTIME}

#: WITHDRAWN at contract v31 (tessera#538).  These eight cells attested the
#: dense window-GEMV lane: ``torch._scaled_mm``/``torch_window``,
#: ``tessera_window_gemv::gemv``/``window_gemv`` and ``torch.mm``/``torch_window``.
#: ``1b767a207`` left ``fp8_route.apply`` and ``bf16_route.apply`` making one
#: launch each -- ``tessera::window_gemm_dense``/``native_window_gemm``, raising
#: rather than falling back -- so from that commit the build could not make the
#: arithmetic they published, and their own receipts (2026-09-02, -09-03,
#: -09-13) were all taken before it.  Retagging them would claim a measurement
#: that never ran, so they are removed rather than re-pointed.  The ids are kept
#: here, not only in the changelog, because a test reads them: a withdrawal must
#: be a deliberate, named act, and a cell that quietly comes back under one of
#: these ids has to face this list.
_WITHDRAWN_CELL_IDS = frozenset({
    "tessera_e4m3_k1_dense_sm121_decode_resident",
    "tessera_e4m3_k1_dense_sm121_decode_streamed",
    "tessera_e4m3_k1_dense_sm121_batch_resident",
    "tessera_e4m3_k1_dense_sm121_batch_streamed",
    "tessera_bf16_k1_dense_sm121_decode",
    "tessera_bf16_k1_dense_sm121_batch",
    "tessera_bf16_k1_dense_gfx1201_decode",
    "tessera_bf16_k1_dense_gfx1201_batch",
})

#: RE-EARNED ids, each with the receipt it came back on and the launches it
#: may name.  At contract v34 (tessera#545) the ``sm_121`` BF16 dense pair came
#: back on ``WINDOW_GEMM_RECEIPT`` and was WITHDRAWN AGAIN at v37
#: (``_WITHDRAWN_V37_CELL_IDS``).  At contract v38 (tessera#604) four ids come
#: back on ``GLM_X_RECEIPT``: the resident E4M3 dense pair v31 withdrew, and the
#: routed E4M3 pair v38 itself withdraws -- the same scope, on another image
#: and rung.  At contract v42 (tessera#640) the routed pair names a second
#: launch, the fused routed window lane's, on ``ROUTED_FUSED_RECEIPT``; at
#: v43 the dense pair names a second launch too, the fused window kernel's
#: dense identity, on ``DENSE_FUSED_RECEIPT``; at v47 the E4M3 cells name the
#: E4M3 instruction's pair beside them, on ``E4M3MMA_RECEIPT``.  A re-earned cell must execute
#: its launches here, never a claim ``_WITHDRAWN_CLAIMS`` records for its id.
ROUTED_FUSED_RECEIPT = "docs/measurements/2026-09-28-routed-fused-640.md"
DENSE_FUSED_RECEIPT = "docs/measurements/2026-09-28-dense-fused-window.md"
E4M3MMA_RECEIPT = "docs/measurements/2026-09-30-e4m3-cells-census-matrix.md"
_REEARNED = {
    **{f"tessera_e4m3_k1_dense_sm121_{_regime}_resident":
       (GLM_X_RECEIPT, {("tessera::window_gemm_dense", "native_window_gemm"),
                        ("tessera::fused_window_dense", "native_fused_window_dense"),
                        ("tessera::fused_window_dense", "native_fused_window_dense_e4m3mma")})
       for _regime in ("decode", "batch")},
    **{f"tessera_e4m3_k1_routed_moe_sm121_{_regime}_resident":
       (GLM_X_RECEIPT, {(_COMPACT_MOE, "native_window_moe_compact"),
                        (_FUSED_MOE, "native_routed_fused_window"),
                        (_FUSED_MOE, "native_routed_fused_window_e4m3mma")})
       for _regime in ("decode", "batch")},
}
_REEARNED.update({cid: ("experiments/results/glm53_requal_v68_bf16_census.json"
                        if law["family"] == "TESSERA_BF16_K1"
                        else "experiments/results/glm53_requal_v68_e2m1_census.json",
                        {(e["symbol"], e["decoder"]) for e in law["executes"]})
                  for cid, law in _V68_LAWS.items()})
_REEARNED_CELL_IDS = frozenset(_REEARNED)

#: Contract v37 withdrew the two earlier BF16 epilogue cells. Contract v59
#: returns to epilogue math under new decoder identities. Neither historical
#: epilogue receipts nor folded receipts attest this source.
_WITHDRAWN_V37_CELL_IDS = frozenset({
    "tessera_bf16_k1_dense_sm121_decode",
    "tessera_bf16_k1_dense_sm121_batch",
})

#: WITHDRAWN at contract v38 (tessera#604).  These two named
#: ``(vllm.fused_moe.modular_kernel, torch_materialize_stock)`` for
#: ``TESSERA_E4M3_K1`` experts at q256 1024 on ``eugr/spark-vllm@0afec8d4``,
#: from the LFM receipts.  This build cannot make that launch for an FP8 stack:
#: ``moe_route.compact_window_lane`` answers True for FP8 whenever
#: ``scheme.parse_compact_tessera_expert_blob`` exists, and it does.  Their
#: KL bound and smoke record were measured on the materialised arithmetic, so
#: none of it moves to the v38 cells that reuse the ids.
_WITHDRAWN_V38_CELL_IDS = frozenset({
    "tessera_e4m3_k1_routed_moe_sm121_decode_resident",
    "tessera_e4m3_k1_routed_moe_sm121_batch_resident",
})

#: WITHDRAWN at contract v39 (tessera#604, second half).  The routed pair named
#: ``(vllm.fused_moe.modular_kernel, torch_materialize_stock)`` for
#: ``TESSERA_E2M1_K2`` at q256 128..896 on image ``a5424378``; this build's
#: routed NVFP4 owner runs the grouped native A4 GEMM instead, so the pair
#: comes back on ``GLM_U1_RECEIPT`` (``_REEARNED``) at the one rung the stub
#: carried.  The dense pair on the serve-image pin named
#: ``(torch._scaled_mm, native_span2)``; ``nvfp4_route.apply`` runs
#: ``a4_span2_gemm`` on every call, and no census of that launch exists on the
#: pin image, so those two ids stay withdrawn.
_WITHDRAWN_V39_CELL_IDS = frozenset({
    "tessera_e2m1_k2_routed_moe_sm121_decode_resident",
    "tessera_e2m1_k2_routed_moe_sm121_batch_resident",
    "tessera_e2m1_k2_dense_sm121_decode",
    "tessera_e2m1_k2_dense_sm121_batch",
})

# Minted at 5d1ea571; v62 (76a9f568) withdrew the nightly folded claims.
_WITHDRAWN_V62 = {
    nightly_id("TESSERA_BF16_K1", structure, regime): pairs
    for structure, pairs in (
        ("dense", {("tessera::window_gemm_dense", "native_window_gemm_folded"),
                   ("tessera::fused_window_dense", "native_fused_window_dense_folded")}),
        ("routed_moe", {(_COMPACT_MOE, "native_window_moe_compact_folded"),
                        (_FUSED_MOE, "native_routed_fused_window_folded")}),
    ) for regime in ("decode", "batch")
}
# Minted at aa36680f; v64 (cba87087) withdrew the dense A4 span2 claims.
_WITHDRAWN_V64 = {
    f"tessera_e2m1_k2_dense_sm121_{regime}_resident":
        {("tessera.kernel_a4.a4_span2_gemm", "native_span2_gemm")}
    for regime in ("decode", "batch")
}

#: What each withdrawal took away, by id: the launch pairs a returning cell
#: under that id must never name again.
#: The v31 claims are read from the fixture that quotes the withdrawn cells,
#: never restated.
_WITHDRAWN_CLAIMS: dict[str, set] = {}
for _cell in withdrawn_cells():
    _WITHDRAWN_CLAIMS.setdefault(_cell["id"], set()).update(
        (e["symbol"], e["decoder"]) for e in _cell["executes"])
for _cid in _WITHDRAWN_V37_CELL_IDS:
    _WITHDRAWN_CLAIMS.setdefault(_cid, set()).add(
        ("tessera::window_gemm_dense", "native_window_gemm"))
for _cid in _WITHDRAWN_V38_CELL_IDS:
    _WITHDRAWN_CLAIMS.setdefault(_cid, set()).add(
        ("vllm.fused_moe.modular_kernel", "torch_materialize_stock"))
for _cid in _WITHDRAWN_V39_CELL_IDS:
    _WITHDRAWN_CLAIMS.setdefault(_cid, set()).add(
        ("vllm.fused_moe.modular_kernel", "torch_materialize_stock")
        if "routed_moe" in _cid else ("torch._scaled_mm", "native_span2"))

_WITHDRAWN_CLAIMS.update(_WITHDRAWN_V62)
_WITHDRAWN_CLAIMS.update(_WITHDRAWN_V64)


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def _cells(contract):
    return {cell["id"]: cell for cell in contract["lane_eligibility"]["cells"]}


# --- what the packaged table says --------------------------------------------

def test_the_packaged_contract_loads_and_validates(contract):
    assert contract["schema"] == CONTRACT_SCHEMA
    assert contract["lane_eligibility"]["schema"] == LANE_ELIGIBILITY_SCHEMA
    assert contract["quant_method"]["canonical"] == REQUIRES_PLUGIN
    assert contract["quant_method"]["accepted"] == contract["supported_quant_methods"]


def test_v74_requires_the_fused_activation_field(contract):
    doc = copy.deepcopy(contract)
    del doc["fused_module"]["fields"]["activation_contract"]
    doc["contract_version"] = 73
    from tessera.serving.ext import native_extensions_for_version
    doc["native_extensions"] = native_extensions_for_version(doc["contract_version"])
    doc.pop("native_libraries")  # first published in v84
    validate_serving_contract(doc)
    doc["contract_version"] = 74
    with pytest.raises(ValueError, match=r"fused_module\.fields.*activation_contract"):
        validate_serving_contract(doc)


def test_the_file_is_reachable_through_importlib_resources():
    """A producer resolves it by package, never by repo-root arithmetic --
    and without importing torch (``contract.py`` imports only ``json``; the
    import graph itself is pinned in ``test_no_gridbook_import``)."""
    path = contract_path()
    assert path.is_file()
    assert path.name == "runtime_contract.json"


def test_three_families_and_what_each_one_attests(contract):
    from tessera.serving.scheme import MODES

    formats = {entry["family"]: entry for entry in contract["formats"]}
    assert sorted(formats) == ["TESSERA_BF16_K1", "TESSERA_E2M1_K2", "TESSERA_E4M3_K1"]
    for family, rungs in _FAMILY_RUNGS.items():
        assert formats[family]["attested_rungs_q256"] == rungs
        # Derived from the tuple the serve gates on, not restated: a row may
        # claim a subset (a family served in one residency only), never
        # anything outside it -- and the validator enforces exactly that.
        assert sorted(formats[family]["residency_modes"]) == sorted(MODES)


def test_a_cell_exists_exactly_where_a_receipt_does(contract):
    """Both directions of principle 14, on the shipped file.

    Until 2026-09-02 this test asserted only one of them -- that
    ``TESSERA_BF16_K1``, then receiptless, published no cell.  That was true
    only while its receipt was missing and went vacuous the moment one
    existed.  The pair below does not: a family that attests rungs MUST carry a
    cell (or the receipt bought nothing), and a family that attests none MUST
    NOT (or a route status nobody observed is published).  The second branch is
    the old test, now reached exactly when a family is unattested -- which is
    where it belongs, because it is the failure a route module is most tempting
    to commit the day it is written.
    """
    from tessera.serving.contract import _FAMILY_TO_ROUTE
    from tessera.serving.scheme import STRUCTURES, launch_pairs

    for family, rungs in _FAMILY_RUNGS.items():
        cells = [c for c in contract["lane_eligibility"]["cells"] if c["family"] == family]
        # THE THIRD CASE, added with contract v31 (tessera#538).  A rung is
        # attested by a container receipt -- the wire loads and reads back --
        # while a CELL states what the runtime executes on it.  The two came
        # apart when the dense window-GEMV dispatch was retired: the BF16
        # family's 2026-09-02 receipt still covers q256 1792, and there is no
        # attested launch left for a dense cell to name.  So "attests a rung"
        # buys a cell only where the route makes an attested launch, and where
        # it makes none a cell is not merely unnecessary, it is refused by
        # ``_validate_cell_executes``.
        route = _FAMILY_TO_ROUTE[family]
        launchable = (any(launch_pairs(route, structure=structure) for structure in STRUCTURES)
                      or any(row["family"] == family for row in _SCOPED_EXECUTION_RECEIPTS))
        if rungs and launchable:
            assert cells, f"{family} attests {rungs} but publishes no lane_eligibility cell"
        elif not rungs:
            assert not cells, (
                f"{family} publishes a lane_eligibility cell but attests no rung; absence "
                "resolves unattested and is never invented into a cell")
        elif not cells:
            # The state the withdrawal left BF16 in: an attested wire, no
            # attested dispatch, and therefore no cell.  Asserted rather than
            # passed over, so the day a launch returns this branch stops being
            # the one that runs.
            assert not any(launch_pairs(route, structure=structure)
                           for structure in STRUCTURES), family


def test_a_cell_cannot_attest_a_rung_the_family_does_not_publish(contract):
    """The mechanism, not the state: ``attested_rungs_q256`` bounds every cell.

    A rung must not be able to acquire a route status by being written into a
    cell, so ``validate_serving_contract`` refuses a cell naming anything the
    family does not publish.  This exercises that refusal on every family that
    has a cell to mutate; it passes on any tree where the mechanism is intact
    (``contract.py``'s ``unknown_rungs`` check), which is the point.
    """
    seen = 0
    for family, rungs in _FAMILY_RUNGS.items():
        if not any(c["family"] == family for c in contract["lane_eligibility"]["cells"]):
            continue
        seen += 1
        broken = copy.deepcopy(contract)
        target = next(c for c in broken["lane_eligibility"]["cells"] if c["family"] == family)
        invented = max(rungs) + 1
        assert invented not in set(rungs)
        target["rungs_q256"] = [invented]
        with pytest.raises(ValueError, match="the family does not publish"):
            validate_serving_contract(broken)
    assert seen, "no family publishes a cell; the mutation above never ran"


def test_every_cell_names_a_rung_its_family_attests(contract):
    """The same bound, read off the shipped file rather than a mutation."""
    formats = {entry["family"]: entry for entry in contract["formats"]}
    for cell in contract["lane_eligibility"]["cells"]:
        attested = set(formats[cell["family"]]["attested_rungs_q256"])
        assert set(cell["rungs_q256"]) <= attested, (
            f"{cell['id']} attests {sorted(set(cell['rungs_q256']) - attested)}, "
            f"which {cell['family']} does not publish")


#: MEASURED, not chosen: each rate was encoded and taken through the route's own
#: load path (``parse_tessera_blob_for_scheme`` then ``prepare_*``), and this is
#: the accepted set.  Two mechanisms bound it -- the trellis grammar's shaped
#: domain at both ends on E4M3, and on E2M1x2 the grammar above plus the native
#: decoder's span-2-TCQ-only support below.
_READER_RATES = {
    # Native paired WINDOW L14 support, distinct from current attestation.
    "TESSERA_E2M1_K2": ("E2M1x2", [128, 1024], 1),
    "TESSERA_E4M3_K1": ("E4M3", [256, 2048], 1),
    # ``experiments/bf16_reader_rate_range.py``: 25 rungs, every integer rate
    # 1..16 plus nine of the non-integer rungs a Bresenham schedule makes, each
    # encoded and taken through the route's load path.  The one candidate that
    # refused (777 over 128 columns) refused on GEOMETRY -- "it needs 9/2
    # columns at rate 4" -- and loads at 512 columns, so it bounds nothing.
    "TESSERA_BF16_K1": ("BF16", [256, 4096], 1),
}


def test_the_reader_range_is_what_the_decoder_takes(contract):
    formats = {entry["family"]: entry for entry in contract["formats"]}
    for family, (grid, span, step) in _READER_RATES.items():
        entry = formats[family]
        assert entry["grid"] == grid, family
        assert entry["reader_rate_range_q256"] == span, (
            f"{family}: the published reader range is not the measured one")
        assert entry["reader_rate_step_q256"] == step, family
        assert entry["reader_rate_bound"], f"{family}: no mechanism named for the bound"




def test_an_attested_rung_outside_the_reader_range_is_refused(contract):
    """An attested rung is one that WAS served; it cannot be unreadable."""
    broken = copy.deepcopy(contract)
    unreadable = [broken["formats"][0]["reader_rate_range_q256"][1] + 1]
    broken["formats"][0]["attested_rungs_q256"] = unreadable
    # the alias moves with it, or the alias check fires first and this stops
    # testing the range at all
    broken["formats"][0]["candidate_rungs_q256"] = list(unreadable)
    with pytest.raises(ValueError, match="not one the reader accepts"):
        validate_serving_contract(broken)


def test_an_empty_or_stepless_reader_range_is_refused(contract):
    for field, value, message in (("reader_rate_range_q256", [2048, 256], "which is empty"),
                                  ("reader_rate_step_q256", 0, "must be >= 1")):
        broken = copy.deepcopy(contract)
        broken["formats"][1][field] = value
        with pytest.raises(ValueError, match=message):
            validate_serving_contract(broken)


def test_the_reader_grid_resolves_by_route_AND_grid(contract):
    """``TESSERA_NVFP4`` holds two grids and the contract describes one.

    Resolving by route alone would hand an ``E2M1`` checkpoint the ``E2M1x2``
    numbers, which is exactly the kind of near-miss this contract exists to
    stop.
    """
    from tessera.serving.contract import reader_accepts, reader_rate_grid

    assert reader_rate_grid("TESSERA_FP8", "E4M3", contract) == (
        "TESSERA_E4M3_K1", 256, 2048, 1)
    assert reader_rate_grid("TESSERA_NVFP4", "E2M1x2", contract) == (
        "TESSERA_E2M1_K2", 128, 1024, 1)
    assert reader_rate_grid("TESSERA_NVFP4", "E2M1", contract) is None, (
        "the arity-1 E2M1 grid has no published range and must not borrow one")
    assert reader_rate_grid("TESSERA_FP8", "E2M1x2", contract) is None

    assert reader_accepts(256, 256, 2048, 1) and reader_accepts(2048, 256, 2048, 1)
    assert not reader_accepts(255, 256, 2048, 1)
    assert not reader_accepts(2049, 256, 2048, 1)
    assert reader_accepts(1024, 256, 2048, 128)
    assert not reader_accepts(1025, 256, 2048, 128), "the step is part of the set"


def test_the_historical_cells_are_pinned_field_for_field(contract):
    cells = _cells(contract)
    assert _CELL_LAWS.keys() <= cells.keys()
    for cell_id, laws in _CELL_LAWS.items():
        got = cells[cell_id]
        for field, value in _resolved(laws).items():
            assert got[field] == value, f"{cell_id}.{field}"


def test_historical_tcq_receipts_do_not_attest_current_window_bytes(contract):
    receipt = json.loads((ROOT / "experiments/results/glm53_u1_stub_d_tp1_eager_census.json")
                         .read_text(encoding="utf-8"))
    assert receipt["records"]
    from tessera.serving.contract import cell_executes

    # v68 re-mints IDs from WINDOW receipts; the old TCQ launch pairs stay withdrawn.
    old = {(r["symbol"], r["decoder"]) for records in receipt["records"].values()
           for r in records.values() if r["policy"].startswith("TESSERA_NVFP4:")}
    assert old
    assert all(old.isdisjoint(cell_executes(c)) for c in contract["lane_eligibility"]["cells"]
               if c["family"] == "TESSERA_E2M1_K2")


def test_every_cell_is_backed_with_a_serve_flag_and_plugin_gated(contract):
    """Every route is plugin-gated and reached through a NAMED residency.

    The flag was pinned to the literal ``resident|streamed`` until #111.  That
    read as a formatting rule and was really a claim -- that both residencies
    execute the same thing -- which is false on the E4M3 wire.  The rule is
    that a cell names residencies from ``scheme.MODES``, parsed rather than
    matched; which ones it names is the LAWS table's business.
    """
    from tessera.serving.contract import cell_residency_modes
    from tessera.serving.scheme import MODES

    for cell in contract["lane_eligibility"]["cells"]:
        assert cell["route_status"] == "backed_with_serve_flag"
        assert cell["qualification"] == "device_qualified"
        assert cell["requires_plugin"] == "tessera"
        modes = cell_residency_modes(cell)
        assert modes and set(modes) <= set(MODES)


def test_measured_moe_scopes_are_eager_resident_and_without_expert_parallelism(contract):
    block = contract["lane_eligibility"]
    assert block["structures"] == ["dense", "routed_moe"]
    moe = [cell for cell in block["cells"] if cell["structure"] == "routed_moe"]
    by_family: dict = {}
    for cell in moe:
        by_family.setdefault((cell["family"], tuple(cell["rungs_q256"]),
                              cell["runtime"]["image"]), set()).add(cell["regime"])
        assert cell["requires_serve_flags"] == ["TESSERA_SERVE_MODE=resident"]
        assert cell["runtime"]["execution_modes"] == ["eager"]
    measured_images = {_GLM_X_RUNTIME["image"], NIGHTLY_RUNTIME["image"], GFX1201_RUNTIME["image"]}
    assert sorted(key for key in by_family if key[2] in measured_images) == sorted([
        ("TESSERA_E4M3_K1", (768, 832, 864, 896, 928, 944, 960, 1024, 1088),
         _GLM_X_RUNTIME["image"]),
        ("TESSERA_E4M3_K1", (896, 928, 1024, 1088), NIGHTLY_RUNTIME["image"]),
        ("TESSERA_E2M1_K2", (896,), _GLM_X_RUNTIME["image"]),
        ("TESSERA_BF16_K1", (1024,), NIGHTLY_RUNTIME["image"]),
        # Contract v82: the gfx1201 routed scopes, one per census row.
        *{(row["family"], row["rungs_q256"], row["image"]) for row in _SCOPED_EXECUTION_RECEIPTS
          if row["platform"] == "gfx1201" and row["structure"] == "routed_moe"}])
    scope = json.loads((ROOT / "experiments/results/glm53_requal_v68_scope.json").read_text())
    for row in scope["receipts"].values():
        receipt = json.loads((ROOT / row["receipt"]).read_text())
        assert receipt["verdict"] == "served" and receipt["problems"] == []
        assert receipt["runtime"]["image"] in {image for _, _, image in by_family}
    assert all(regimes == {"decode", "batch"} for regimes in by_family.values())
    assert contract["expert_parallel"]["units"] == []


def test_each_format_defaults_to_the_contract_its_route_module_exposes(contract):
    """The format's default activation contract is the route's own constant.

    Imported lazily: the route modules import torch, and the contract half of
    this file must stay readable where it is not installed.
    """
    pytest.importorskip("torch")
    from tessera.serving import bf16_route, fp8_route, nvfp4_route

    by_family = {
        "TESSERA_E2M1_K2": nvfp4_route.ACTIVATION_CONTRACT,
        "TESSERA_E4M3_K1": fp8_route.ACTIVATION_CONTRACT,
        "TESSERA_BF16_K1": bf16_route.ACTIVATION_CONTRACT,
    }
    from tessera.serving.contract import _FAMILY_TO_ROUTE
    from tessera.serving.scheme import ROUTES

    assert by_family == {family: ROUTES[route]["activation_contract"] for family, route in _FAMILY_TO_ROUTE.items()}
    for entry in contract["formats"]:
        assert entry["activation_contract"] == by_family[entry["family"]]
    for cell in contract["lane_eligibility"]["cells"]:
        _check_cell_launch_operator(cell)


def _check_cell_launch_operator(cell):
    from tessera.serving.contract import _FAMILY_TO_ROUTE
    from tessera.serving.dispatch_spec import HISTORICAL_QUALIFIED_LAUNCHES, ROUTES, ROUTE_LAUNCHES

    route = _FAMILY_TO_ROUTE[cell["family"]]
    launches = (*ROUTE_LAUNCHES[route], *HISTORICAL_QUALIFIED_LAUNCHES.get(route, ()))
    allowed = {(row["symbol"], row["decoder"]) for row in launches
               if row.get("activation_contract", ROUTES[route]["activation_contract"]) == cell["activation_contract"]}
    assert all((entry["symbol"], entry["decoder"]) in allowed for entry in cell["executes"]), cell["id"]


def test_family_default_cell_refuses_a_two_term_launch(contract):
    cells = contract["lane_eligibility"]["cells"]
    t2 = next(c for c in cells if c["platform"] == "gfx1201" and c["activation_contract"] == "e4m3_per_row_unfloored_t2")
    t1 = next(c for c in cells if c["platform"] == t2["platform"] and c["family"] == t2["family"]
              and c["structure"] == t2["structure"] and c["activation_contract"] == "fp8_per_token_dynamic")
    _check_cell_launch_operator(t1)
    with pytest.raises(AssertionError, match=t1["id"]):
        _check_cell_launch_operator(dict(t1, executes=t2["executes"]))


def test_the_launch_table_is_spelled_in_the_vocabulary_the_serve_stamps():
    """``ROUTE_LAUNCHES`` is a table about telemetry, so it uses telemetry's words.

    It lives in ``scheme`` (torch-free, because the contract validator reads it
    on a producer box) and ``telemetry`` imports torch, so the decoder strings
    are literals there.  That is exactly the drift ``loader_axes`` vs
    ``ROUTE_TP_AXES`` is tied against, and this is the same tie.
    """
    pytest.importorskip("torch")
    from tessera.serving import telemetry
    from tessera.serving.scheme import LAUNCH_FIELDS, ROUTE_LAUNCHES, ROUTES

    for route, launches in ROUTE_LAUNCHES.items():
        assert route in ROUTES
        assert launches, f"{route} launches nothing"
        for launch in launches:
            assert set(launch) == set(LAUNCH_FIELDS), launch
            assert launch["decoder"] in telemetry.DECODERS
            assert set(launch["regimes"]) <= set(CENSUS_PHASE_REGIMES.values())


def test_the_launch_tables_lane_is_the_published_extension():
    """Each declared lane must name a published reader for that route."""
    from tessera.serving import ext
    from tessera.serving.scheme import ROUTE_LAUNCHES

    published = {e["module_name_prefix"] for e in ext.NATIVE_EXTENSIONS if e.get("lane")}
    for route, launches in ROUTE_LAUNCHES.items():
        for launch in launches:
            if launch["lane"] is not None:
                assert launch["lane"] in published, launch
                # And the extension must say it serves that route.  The
                # window GEMV published TESSERA_FP8 alone while
                # ``bf16_route`` loads and dispatches on it too, so a BF16
                # serve with the extension and one without fingerprinted
                # alike -- and no BF16 cell could ever derive a GEMV launch.
                assert route in next(
                    e["routes"] for e in ext.NATIVE_EXTENSIONS
                    if e["module_name_prefix"] == launch["lane"]), (route, launch["lane"])

    assert published, "ext still publishes lane-bearing extensions; only the LAUNCH went"


def test_the_dense_launch_table_is_the_launch_apply_makes(monkeypatch):
    """THE DEFECT tessera#538 IS ABOUT, and the check that catches it.

    ``scheme.ROUTE_LAUNCHES`` is hand-written and the dispatch does not read
    it, so the only thing that ever tied the two together was a second table.
    Until this test that second table was ``fp8_gemv.census_expected`` and
    ``decode_is_gemv`` -- and ``fp8_route`` does not import ``fp8_gemv``, so
    when ``1b767a207`` retired the decode-to-global branches and left ``apply``
    making one launch, the check compared a table against a table in a module
    the dispatch no longer runs.  It agreed.  The published ``lane_eligibility``
    cells derived from that table went on naming
    ``torch._scaled_mm``/``torch_window`` and
    ``tessera_window_gemv::gemv``/``window_gemv``, arithmetic the build cannot
    launch, and nothing refused them.

    The tie is now to the LIVE route module: each of ``fp8_route`` and
    ``bf16_route`` owns ``DENSE_LAUNCHES`` -- the Triton pair ``DENSE_LAUNCH``
    and, since contract v43, the fused window kernel's dense identity
    ``DENSE_FUSED_LAUNCH`` -- and its ``process_weights_after_loading``
    refuses a prepared module whose ``launch_pair`` is outside it before
    ``apply`` stamps that pair at its one ``emit_route`` call, so a route
    cannot stamp a launch the constant does not name, and this asserts the
    table's dense entry IS that set -- equality, so a launch the dispatch
    cannot make fails as loudly as a missing one.

    ON ``origin/master`` THIS FAILS: the table carried the retired lane's three
    dense launches beside the native GEMM while ``apply`` made only the GEMM.
    """
    pytest.importorskip("torch")
    from tessera.serving import bf16_route, dispatch_spec, fp8_route, scheme, telemetry
    from tessera.serving.scheme import (FUSED_WINDOW_DENSE_SYMBOL, STRUCTURE_DENSE,
                                        TESSERA_BF16, TESSERA_FP8, WINDOW_GEMM_SYMBOL,
                                        launch_pairs)

    # The decoder identifies each family on both dense native paths.
    for module, route, decoder, fused_decoder in (
            (fp8_route, TESSERA_FP8, telemetry.DECODER_NATIVE_WINDOW_GEMM,
             telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE),
            (bf16_route, TESSERA_BF16, telemetry.DECODER_NATIVE_WINDOW_GEMM_BF16,
             telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16)):
        assert module.DENSE_LAUNCH == (WINDOW_GEMM_SYMBOL, decoder)
        assert module.DENSE_FUSED_LAUNCH == (FUSED_WINDOW_DENSE_SYMBOL, fused_decoder)
        # the E4M3 family's dense identity on its own instruction is a third
        # launch the FP8 route makes (attested since contract v47)
        # ...and, on the FP8 route, the decode-once prefill lane (contract
        # v56, tessera#931): default-off, resident only, experimental.
        extra = ((module.DENSE_FUSED_MMA_E4M3_LAUNCH, module.DENSE_DECODE_ONCE_LAUNCH,
                  module.DENSE_FUSED_T2_LAUNCH, module.DENSE_FUSED_MMA_E4M3_T2_LAUNCH,
                  scheme.DENSE_WINDOW_FP8_F16, module.DENSE_RDNA_LAUNCH, module.DENSE_RDNA_T2_LAUNCH)
                 if module is fp8_route else (module.DENSE_RDNA_LAUNCH,))
        resident_only = set()
        if module is fp8_route:
            assert module.DENSE_FUSED_MMA_E4M3_LAUNCH == (
                FUSED_WINDOW_DENSE_SYMBOL, telemetry.DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA)
            assert module.DENSE_FUSED_MMA_E4M3_LAUNCH not in scheme.EXPERIMENTAL_LAUNCHES
            assert module.DENSE_DECODE_ONCE_LAUNCH == (
                scheme.DECODE_ONCE_DENSE_SYMBOL, telemetry.DECODER_NATIVE_WINDOW_DECODE_ONCE_E4M3)
            assert module.DENSE_DECODE_ONCE_LAUNCH in scheme.EXPERIMENTAL_LAUNCHES
            resident_only = {module.DENSE_DECODE_ONCE_LAUNCH, module.DENSE_FUSED_T2_LAUNCH,
                             module.DENSE_FUSED_MMA_E4M3_T2_LAUNCH, module.DENSE_RDNA_T2_LAUNCH}
            assert resident_only - {module.DENSE_RDNA_T2_LAUNCH} <= scheme.EXPERIMENTAL_LAUNCHES
        # The RDNA pairs left at contract v82, when the gfx1201 cells named them.
        assert {module.DENSE_RDNA_LAUNCH, getattr(module, "DENSE_RDNA_T2_LAUNCH", None)
                } & scheme.EXPERIMENTAL_LAUNCHES == set()
        assert module.DENSE_LAUNCHES == (module.DENSE_LAUNCH, module.DENSE_FUSED_LAUNCH, *extra)
        assert launch_pairs(route, structure=STRUCTURE_DENSE,
                            include_experimental=True) == set(module.DENSE_LAUNCHES), route
        for regime in ("decode", "batch"):
            for mode in ("resident", "streamed"):
                expected = set(module.DENSE_LAUNCHES)
                if mode == "streamed":
                    expected -= resident_only
                elif regime == "decode" and module is fp8_route:
                    expected.remove(module.DENSE_DECODE_ONCE_LAUNCH)
                assert launch_pairs(route, structure=STRUCTURE_DENSE, regime=regime,
                                    mode=mode, include_experimental=True) == expected, (route, regime, mode)

    # ...and it BITES.  Put back a launch no ``apply`` makes -- the shape the
    # table was in before this commit -- and the check fails.  The DRIVER is
    # mutated; nothing about ``DENSE_LAUNCH`` or the assertion above moves.
    revived = dict(dispatch_spec.ROUTE_LAUNCHES)
    revived[TESSERA_FP8] = dispatch_spec.ROUTE_LAUNCHES[TESSERA_FP8] + (
        {"symbol": "torch._scaled_mm", "decoder": "torch_window",
         "activation_contract": scheme.FP8_ACTIVATION_CONTRACT,
         "regimes": ("batch", "decode"), "modes": ("resident", "streamed"),
         "lane": None, "structures": (STRUCTURE_DENSE,), "when_lane_absent": True},)
    monkeypatch.setattr(dispatch_spec, "ROUTE_LAUNCHES", revived)
    assert launch_pairs(TESSERA_FP8, structure=STRUCTURE_DENSE,
                        include_experimental=True) != set(fp8_route.DENSE_LAUNCHES)


def test_a_cell_naming_a_launch_the_build_cannot_make_is_refused(contract):
    """The document half of the same rule, on the packaged file.

    A cell's ``executes`` is derived from the launch table, so once the table
    stops carrying the retired lane the validator refuses any cell that still
    names it -- which is what makes the v31 withdrawal fail closed rather than
    linger.  Driving it with the exact pair the withdrawn E4M3 cells published
    shows the refusal is about the LAUNCH and not about a well-formedness rule
    the mutation happens to trip.
    """
    revived = copy.deepcopy(contract)
    cell = next(c for c in revived["lane_eligibility"]["cells"]
                if c["id"] == "tessera_e4m3_k1_dense_sm121_decode_resident")
    cell["executes"] = [{"symbol": "torch._scaled_mm", "decoder": "torch_window"}]
    with pytest.raises(ValueError):
        validate_serving_contract(revived)


def test_no_published_dense_cell_names_a_launch_the_build_cannot_make(contract):
    """The published cells read against the DISPATCH, not against the table.

    Historical receipts use the qualification table. This dense check also reads the
    actual dispatch; #538 is the case where both tables drifted together, so a
    second reference is needed.  This one is the literal pair ``apply`` emits.
    It names nothing this branch introduced, so it runs to this assertion on
    ``master`` too -- where it fails, listing the eight stale cells.
    """
    pytest.importorskip("torch")
    from tessera.metadata import FP8_T2
    from tessera.serving.fp8_route import DENSE_FUSED_MMA_E4M3_T2_LAUNCH
    from tessera.serving.scheme import FUSED_WINDOW_DENSE_SYMBOL, WINDOW_GEMM_SYMBOL
    from tessera.serving.telemetry import (DECODER_NATIVE_FUSED_WINDOW_DENSE,
                                           DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA,
                                           DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16,
                                           DECODER_NATIVE_WINDOW_GEMM,
                                           DECODER_NATIVE_WINDOW_GEMM_BF16)

    # Each family has a distinct native decoder. Folded receipts cannot
    # qualify the BF16 epilogue decoder.
    # Since contract v43 a dense route makes one of two launches per module,
    # the Triton window GEMM or the fused window kernel's dense identity.
    made_by_family = {
        # Contract v46/v47: the E4M3 family's dense identity on its own
        # instruction is a third launch (fp8_route.DENSE_FUSED_MMA_E4M3_LAUNCH).
        "TESSERA_E4M3_K1": {(WINDOW_GEMM_SYMBOL, DECODER_NATIVE_WINDOW_GEMM),
                            (FUSED_WINDOW_DENSE_SYMBOL, DECODER_NATIVE_FUSED_WINDOW_DENSE),
                            (FUSED_WINDOW_DENSE_SYMBOL,
                             DECODER_NATIVE_FUSED_WINDOW_DENSE_E4M3MMA)},
        "TESSERA_BF16_K1": {(WINDOW_GEMM_SYMBOL, DECODER_NATIVE_WINDOW_GEMM_BF16),
                            (FUSED_WINDOW_DENSE_SYMBOL,
                             DECODER_NATIVE_FUSED_WINDOW_DENSE_BF16)},
    }
    # Contract v82: the RDNA register-direct dense launches each route emits on gfx1201.
    from tessera.serving import bf16_route, fp8_route
    rdna_dense = {"TESSERA_E4M3_K1": fp8_route.DENSE_RDNA_LAUNCH,
                  "TESSERA_BF16_K1": bf16_route.DENSE_RDNA_LAUNCH}
    stale = {}
    for cell in contract["lane_eligibility"]["cells"]:
        if cell["structure"] != "dense" or cell["family"] not in made_by_family:
            continue
        two_term = cell["activation_contract"] == FP8_T2
        if cell["platform"] == "gfx1201":
            made = {fp8_route.DENSE_RDNA_T2_LAUNCH if two_term else rdna_dense[cell["family"]]}
        else:
            made = {DENSE_FUSED_MMA_E4M3_T2_LAUNCH} if two_term else made_by_family[cell["family"]]
        pairs = {(e["symbol"], e["decoder"]) for e in cell["executes"]}
        if pairs - made:
            stale[cell["id"]] = sorted(pairs - made)
    assert not stale, stale


def test_no_withdrawn_cell_has_come_back_with_its_withdrawn_claim(contract):
    """Re-minted IDs must name a new receipt and reject all withdrawn launch pairs."""
    present = {cell["id"] for cell in contract["lane_eligibility"]["cells"]}
    withdrawn = (_WITHDRAWN_CELL_IDS | _WITHDRAWN_V37_CELL_IDS | _WITHDRAWN_V38_CELL_IDS
                 | _WITHDRAWN_V39_CELL_IDS | set(_WITHDRAWN_V62) | set(_WITHDRAWN_V64))
    assert set(_WITHDRAWN_CLAIMS) == withdrawn
    assert not (present & (withdrawn - _REEARNED_CELL_IDS))
    assert not (set(_CELL_LAWS) & (withdrawn - _REEARNED_CELL_IDS))
    assert _REEARNED_CELL_IDS <= withdrawn
    assert _REEARNED_CELL_IDS <= present, "a re-earned id that is not shipped is a stale record"
    # The v37 withdrawal is still in force: the v38 BF16 dense cells are
    # residency-scoped ids, not the two bare ones v37 removed.
    assert not (present & _WITHDRAWN_V37_CELL_IDS)
    # The v31 fixture quotes the claims it withdrew; the table above must
    # hold every one of them for the ids the fixture carries.
    for cell in withdrawn_cells() + withdrawn_v39_cells():
        quoted = {(e["symbol"], e["decoder"]) for e in cell["executes"]}
        assert quoted <= _WITHDRAWN_CLAIMS[cell["id"]], cell["id"]
    # The v39 dense pin pair has no receipt of the launch the route makes now.
    assert not (present & {"tessera_e2m1_k2_dense_sm121_decode",
                           "tessera_e2m1_k2_dense_sm121_batch"})
    for cell in contract["lane_eligibility"]["cells"]:
        if cell["id"] not in _REEARNED_CELL_IDS:
            continue
        receipt, launch = _REEARNED[cell["id"]]
        assert (ROOT / receipt).is_file(), cell["id"]
        if cell["structure"] == "routed_moe":
            assert (ROOT / ROUTED_FUSED_RECEIPT).is_file(), cell["id"]
        if cell["structure"] == "dense" and cell["family"] == "TESSERA_E4M3_K1":
            assert (ROOT / DENSE_FUSED_RECEIPT).is_file(), cell["id"]
        if cell["family"] == "TESSERA_E4M3_K1":
            assert (ROOT / E4M3MMA_RECEIPT).is_file(), cell["id"]
        from tessera.serving.contract import cell_executes, format_entry
        rung = 1024 if cell["family"] == "TESSERA_BF16_K1" else 896
        pairs = cell_executes(cell, q256=rung, entry=format_entry(cell["family"], contract)) \
            if cell["structure"] == "routed_moe" else cell_executes(cell)
        assert pairs == launch, cell["id"]
        assert not (pairs & _WITHDRAWN_CLAIMS[cell["id"]]), cell["id"]


def test_a_reminted_cell_id_names_its_image_and_rung(contract):
    """A re-minted id is the same scope with a different claim (tessera#622).

    A cell id IS its scope: ``validate_serving_contract`` derives it from
    (family, structure, platform, regime) and refuses any other spelling.  So
    when contract v38 attested the routed E4M3 scope again, on the GLM census,
    it reused the two ids the withdrawn LFM cells held
    (``_WITHDRAWN_V38_CELL_IDS``).  The id cannot tell the two attestations
    apart -- it names the scope, not the receipt -- so the cell must: the
    shipped cell carries the image and rungs the GLM receipt measured, and
    neither is the withdrawn cell's.  If a shipped cell ever came to agree with
    the withdrawn one on image or rungs, the withdrawn claim would be back
    under a live id and nothing but this test would notice.

    Every withdrawn v38 id must be checked, so the test cannot pass by the
    fixture and the table drifting apart.
    """
    shipped = _cells(contract)
    receipt = (ROOT / GLM_X_RECEIPT).read_text(encoding="utf-8")
    checked = set()
    for withdrawn in withdrawn_v38_cells():
        if withdrawn["id"] not in shipped:
            continue
        cell = shipped[withdrawn["id"]]
        checked.add(cell["id"])
        assert cell["runtime"]["image"] != withdrawn["runtime"]["image"], cell["id"]
        assert sorted(cell["rungs_q256"]) != sorted(withdrawn["rungs_q256"]), cell["id"]
        # The image the live cell names is the one the GLM receipt records.
        _, digest = cell["runtime"]["image"].split("@", 1)
        assert digest.startswith("sha256:"), cell["id"]
        assert digest in receipt, (cell["id"], digest)
    assert checked == _WITHDRAWN_V38_CELL_IDS, checked


def test_every_cell_retains_its_attested_launch_identity(contract):
    """Historical receipts do not claim current class execution."""
    from tessera.serving.contract import cell_residency_modes
    from tessera.serving.scheme import launch_pairs, qualification_launch_pairs

    by_family = {"TESSERA_E2M1_K2": "TESSERA_NVFP4", "TESSERA_E4M3_K1": "TESSERA_FP8",
                 "TESSERA_BF16_K1": "TESSERA_BF16"}
    for cell in contract["lane_eligibility"]["cells"]:
        route = by_family[cell["family"]]
        admissible = set()
        for mode in cell_residency_modes(cell):
            scope = dict(structure=cell["structure"], regime=cell["regime"], mode=mode)
            if cell["runtime"].get("exact_image_only"):
                admissible |= launch_pairs(route, include_experimental=True, **scope)
            else:
                admissible |= qualification_launch_pairs(route, **scope)
        for launch in cell["executes"]:
            pair = (launch["symbol"], launch["decoder"])
            if pair not in admissible and cell["id"] in _V68_LAWS:
                law = _V68_LAWS[cell["id"]]
                assert launch in law["executes"]
                assert cell["rungs_q256"] == law["rungs_q256"]
                assert cell["runtime"] == _resolved(law)["runtime"]
            elif pair not in admissible:
                assert cell["id"] in {
                    nightly_id("TESSERA_E4M3_K1", "routed_moe", "decode"),
                    nightly_id("TESSERA_E4M3_K1", "routed_moe", "batch"),
                    "tessera_e4m3_k1_routed_moe_sm121_decode_resident",
                    "tessera_e4m3_k1_routed_moe_sm121_batch_resident"}
                assert pair == (_FUSED_MOE, "native_routed_window_classes_e4m3mma")
                assert launch["rungs_q256"] == ([896, 928, 1024, 1088]
                    if cell["runtime"]["image"] == NIGHTLY_RUNTIME["image"] else [768])





def test_launch_table_structures_follow_the_dispatch_builders():
    from tessera.serving.scheme import (
        MOE_BUILDERS, ROUTE_LAUNCHES, ROUTES, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE,
        STRUCTURES)

    actual = {(route, structure) for route, launches in ROUTE_LAUNCHES.items()
              for launch in launches for structure in launch["structures"]}
    expected = ({(route, STRUCTURE_DENSE) for route in ROUTES}
                | {(route, STRUCTURE_ROUTED_MOE) for route in MOE_BUILDERS})
    assert actual == expected
    for launches in ROUTE_LAUNCHES.values():
        for launch in launches:
            assert launch["structures"]
            assert set(launch["structures"]) <= set(STRUCTURES)


@pytest.mark.parametrize("regime", sorted(set(CENSUS_PHASE_REGIMES.values())))
def test_moe_launches_are_structure_specific_and_resident_only(regime):
    pytest.importorskip("torch")
    from tessera.serving import fp8_gemv, moe_route
    from tessera.serving.scheme import (
        MOE_BUILDERS, ROUTES, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE,
        TESSERA_BF16, TESSERA_FP8, launch_pairs)

    # A current census includes experimental operations without a qualification claim.
    dense = launch_pairs(TESSERA_FP8, regime=regime, include_experimental=True)
    assert dense == launch_pairs(TESSERA_FP8, structure=STRUCTURE_DENSE,
                                 regime=regime, include_experimental=True)
    assert dense == fp8_gemv.census_expected(compiled=False)[regime]
    non_experimental = launch_pairs(TESSERA_FP8, regime=regime)
    assert non_experimental <= dense
    assert not any(pair in non_experimental
                   for pair in dense - non_experimental), "experimental leaked"
    moe = launch_pairs(TESSERA_FP8, structure=STRUCTURE_ROUTED_MOE,
                       regime=regime, mode="resident", include_experimental=True)
    assert moe == moe_route.census_expected(compiled=False)[regime]
    # The lane-free class entry remains; the E4M3 instruction entry needs its extension.
    from tessera.serving.scheme import routed_class_launch_pair
    bare = launch_pairs(TESSERA_FP8, structure=STRUCTURE_ROUTED_MOE,
                        regime=regime, mode="resident", lanes=(), include_experimental=True)
    assert bare == {routed_class_launch_pair("e4m3", uniform=uniform) for uniform in (False, True)}
    assert bare < moe
    assert moe and moe.isdisjoint(dense)
    bf16_moe = launch_pairs(TESSERA_BF16, structure=STRUCTURE_ROUTED_MOE,
                            regime=regime, mode="resident", include_experimental=True)
    assert bf16_moe == moe_route.census_expected(compiled=False,
                                                 family=TESSERA_BF16)[regime]
    assert bf16_moe and bf16_moe.isdisjoint(moe), (
        "the BF16 launch must not use the FP8 stack pair")
    assert not launch_pairs(TESSERA_FP8, structure=STRUCTURE_ROUTED_MOE,
                            regime=regime, mode="streamed")
    for unsupported in set(ROUTES) - set(MOE_BUILDERS):
        assert not launch_pairs(unsupported, structure=STRUCTURE_ROUTED_MOE,
                                regime=regime, mode="resident")


def test_moe_census_expectation_is_derived_from_the_shared_launch_table(monkeypatch):
    pytest.importorskip("torch")
    from tessera.serving import moe_route, scheme

    # Perturb the shared value rather than restating its current symbol. A
    # route-owned duplicate would keep returning its private spelling.
    pair = ("test.changed_moe_launch", "torch_materialize_stock")
    regimes = tuple(CENSUS_PHASE_REGIMES.values())
    monkeypatch.setitem(scheme.ROUTE_LAUNCHES, scheme.TESSERA_FP8, (
        {"symbol": pair[0], "decoder": pair[1], "regimes": regimes,
         "activation_contract": scheme.FP8_ACTIVATION_CONTRACT,
         "modes": ("resident",), "lane": None, "when_lane_absent": True,
         "structures": (scheme.STRUCTURE_ROUTED_MOE,)},))
    for compiled in (False, True):
        assert moe_route.census_expected(compiled=compiled) == {
            regime: {pair} for regime in regimes}


@pytest.mark.parametrize("regime", sorted(set(CENSUS_PHASE_REGIMES.values())))
def test_cell_launch_derivation_uses_the_cells_structure(contract, regime):
    from tessera.serving.contract import _validate_cell_executes

    entry = next(row for row in contract["formats"]
                 if row["family"] == "TESSERA_E4M3_K1")
    compact = {"symbol": "tessera.native_window_moe.NativeWindowMoE.__call__",
               "decoder": "native_window_moe_compact"}
    fused = {"symbol": "tessera.routed_fused.FusedRoutedWindowMoE.__call__",
             "decoder": "native_routed_fused_window"}
    # Contract v47: the E4M3 instruction's library reads every rate 1..8 on
    # both launches, so it is in the derived set at every rung below.
    mma = {"symbol": "tessera.routed_fused.FusedRoutedWindowMoE.__call__",
           "decoder": "native_routed_fused_window_e4m3mma"}
    synthetic = {
        "structure": "routed_moe", "regime": regime, "rungs_q256": [1024],
        "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
        "executes": [compact, fused, mma]}
    # A synthetic execution claim checks the derivation without publishing
    # a receipt-bearing cell in the packaged contract.  At q256 1024 every
    # column is at rate 4, so the fused lane's own predicate admits the rung
    # and the build makes BOTH launches (contract v42, tessera#640); a claim
    # of the compact launch alone is refused there.
    _validate_cell_executes(synthetic, "TESSERA_FP8", entry, contract, "synthetic")
    synthetic["executes"] = [compact, fused]
    with pytest.raises(ValueError, match="executes"):
        _validate_cell_executes(synthetic, "TESSERA_FP8", entry, contract, "synthetic")
    # At q256 896 the rate set is {3, 4}.  Since contract v45 (tessera#694)
    # the lane reads every rate 1..8 -- the wire's own run table -- so the
    # mixed rung reaches it as q256 1024 does and both launches are the set;
    # a claim of the compact launch alone is refused there too.  (At v42-v44
    # the lane read rate-4 columns only and the compact launch was the whole
    # set at 896; the derivation followed lane.requires then as now.)
    mixed = dict(synthetic, rungs_q256=[896], executes=[compact, fused, mma])
    _validate_cell_executes(mixed, "TESSERA_FP8", entry, contract, "synthetic")
    mixed["executes"] = [compact, fused]
    with pytest.raises(ValueError, match="executes"):
        _validate_cell_executes(mixed, "TESSERA_FP8", entry, contract, "synthetic")
    # At q256 1792 (rate 7) every library's routed-expert launch reaches the
    # rung since contract v49 (the 16-bit libraries' two-table gate/up launch
    # runs rates 7 and 8 at two word stages), so an expert stack derives all
    # three launches and a claim without the 16-bit lane is refused.
    # (the format row stamps attested_wire per attested rung; 1792 is not one,
    # so the derivation is given a copy of the shipped stamp at that rung)
    import copy
    stamped = copy.deepcopy(entry)
    stamped["attested_wire"] = list(stamped["attested_wire"]) + [
        {**stamped["attested_wire"][0], "q256": 1792}]
    high = dict(synthetic, rungs_q256=[1792], executes=[compact, fused, mma])
    _validate_cell_executes(high, "TESSERA_FP8", stamped, contract, "synthetic")
    high["executes"] = [compact, mma]
    with pytest.raises(ValueError, match="executes"):
        _validate_cell_executes(high, "TESSERA_FP8", stamped, contract, "synthetic")
    # The decision reads the published lane.requires against the structure:
    # under v48's 16-bit column_rates_routed_moe (1..6) the same expert stack
    # derives the compact launch beside the E4M3 instruction's alone, while a
    # dense module at the rung derives the fused dense identity beside the
    # Triton GEMM (the one-table launch reads every rate) on either contract.
    v48 = copy.deepcopy(contract)
    for ext in v48["native_extensions"]:
        requires = ext.get("lane", {}).get("requires", {})
        if (ext.get("module_name_prefix") in ("tessera_routed_fused_e4m3", "tessera_routed_fused_value")
                and "column_rates_routed_moe" in requires):
            requires["column_rates_routed_moe"] = [1, 2, 3, 4, 5, 6]
    high["executes"] = [compact, mma]
    _validate_cell_executes(high, "TESSERA_FP8", stamped, v48, "synthetic")
    high["executes"] = [compact, fused, mma]
    with pytest.raises(ValueError, match="executes"):
        _validate_cell_executes(high, "TESSERA_FP8", stamped, v48, "synthetic")
    dense_high = {
        "structure": "dense", "regime": regime, "rungs_q256": [1792],
        "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
        "executes": [{"symbol": "tessera::window_gemm_dense", "decoder": "native_window_gemm"},
                     {"symbol": "tessera::fused_window_dense", "decoder": "native_fused_window_dense"},
                     {"symbol": "tessera::fused_window_dense",
                      "decoder": "native_fused_window_dense_e4m3mma"}]}
    for published in (contract, v48):
        _validate_cell_executes(dense_high, "TESSERA_FP8", stamped, published, "synthetic")
    synthetic["executes"] = [compact, fused]
    # The dense launch at the same family and rung is refused for an expert
    # stack, and so is the materialising launch v38 removed (tessera#604).
    for refused in ({"symbol": "torch._scaled_mm", "decoder": "torch_window"},
                    {"symbol": "tessera::window_gemm_dense", "decoder": "native_window_gemm"},
                    {"symbol": "vllm.fused_moe.modular_kernel",
                     "decoder": "torch_materialize_stock"}):
        synthetic["executes"] = [refused]
        with pytest.raises(ValueError, match="executes"):
            _validate_cell_executes(synthetic, "TESSERA_FP8", entry, contract, "synthetic")


def test_a_cell_that_names_a_launch_its_route_cannot_make_is_refused(contract):
    broken = copy.deepcopy(contract)
    broken["lane_eligibility"]["cells"][0]["executes"] = [
        {"symbol": "torch.mm", "decoder": "window_gemv"}]
    with pytest.raises(ValueError, match="executes"):
        validate_serving_contract(broken)


def test_a_cell_with_no_launch_is_refused(contract):
    broken = copy.deepcopy(contract)
    broken["lane_eligibility"]["cells"][0]["executes"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        validate_serving_contract(broken)


def test_a_cell_id_may_not_name_a_launch(contract):
    """The id is the SCOPE.  ``..._decode_scaled_mm_w8a8`` is the defect (#111)."""
    broken = copy.deepcopy(contract)
    cell = broken["lane_eligibility"]["cells"][0]
    cell["id"] = cell["id"] + "_scaled_mm_w4a4"
    with pytest.raises(ValueError, match="a cell id is its SCOPE"):
        validate_serving_contract(broken)


def test_a_world_size_above_one_is_attested_by_a_receipt(contract):
    """``max_world_size`` is an ATTESTATION, and above 1 it names its receipt.

    It is not a statement about whether the bytes can shard -- they can, and
    the loader cuts a unit at load -- but about which world a served receipt
    covers.  A unit at 1 names nothing.  A unit above 1 names a
    ``tensor_parallel.world_size_receipts`` entry at exactly its world whose
    route traces executed it, carrying a two-rank serve record and a KL
    against the single-rank arm.  The packaged contract validates with the
    receipts in place, and every raised unit is refused, by name, once its
    receipt is removed.
    """
    units = contract["tensor_parallel"]["units"]
    assert units, "the contract makes a tensor-parallel claim"
    assert {u["unit"] for u in units} == set(_FAMILY_RUNGS)
    receipts = {r["id"]: r for r in contract["tensor_parallel"].get("world_size_receipts", [])}
    raised = [i for i, unit in enumerate(units) if unit["max_world_size"] > 1]
    for unit in units:
        if unit["max_world_size"] == 1:
            assert "world_size_receipt" not in unit, unit["unit"]
            continue
        receipt = receipts[unit["world_size_receipt"]]
        assert receipt["world_size"] == unit["max_world_size"], unit["unit"]
        assert unit["unit"] in receipt["executed_units"], unit["unit"]
        assert receipt["single_rank_kl"]["arms"], unit["unit"]
        assert all(len(serve["route_traces"]) == receipt["world_size"]
                   for serve in receipt["serves"]), unit["unit"]
        assert receipt["grade"] == "route_only", unit["unit"]

    validate_serving_contract(copy.deepcopy(contract))
    for i in raised:
        bad = _mutated(contract,
                       lambda c, i=i: c["tensor_parallel"]["units"][i].pop("world_size_receipt"))
        with pytest.raises(ValueError, match="names no world_size_receipt") as excinfo:
            validate_serving_contract(bad)
        assert units[i]["unit"] in str(excinfo.value)


# --- KV-head replication: the silence #330 gated, and v29's exit from it ------
#
# Until v29 ``tensor_parallel`` published ``max_world_size`` and ``loader_axes``
# and said NOTHING about KV-head replication, although the loader enforces
# vLLM's rule (``sharding.layer_replicas`` reads ``KV_REPLICAS_ATTRIBUTE`` off
# the layer and the plan hands rank ``tp_rank`` the shard at
# ``tp_rank // replicas``).  That was deliberate: at ``max_world_size == 1`` a
# published replication rule would have been a claim a consumer PINS on the
# strength of no served evidence.  The silence was only honest while the world
# was one, so it was GATED rather than commented -- and v29, which attests a
# world of two on a receipt, takes the gate's publish exit.  The gate below is
# unchanged; the tests read the other way.

def _packaged_tensor_parallel() -> dict:
    """The shipped ``tensor_parallel`` block, read WITHOUT the validator.

    Since v29 the validator refuses a raised world with no published rule
    itself (``_validate_tensor_parallel``), so on a tree that drops the rule the
    ``contract`` fixture raises before the gate can speak.  Reading the
    packaged bytes through the contract module's own ``contract_path`` keeps
    this test-side gate an independent second reading of the same bytes.
    """
    return json.loads(contract_path().read_text(encoding="utf-8"))["tensor_parallel"]


def _unpublished_replication_above_one(tensor_parallel: dict) -> str | None:
    """What #330 decided, as a gate.  Both sides derived, neither typed.

    The attested world is the contract's own ``max_world_size``; "says nothing
    about replication" is the absence of ``sharding.KV_REPLICAS_ATTRIBUTE`` --
    the loader's own constant, the one name vLLM publishes the rule under --
    anywhere in the published block.  Returns the reader's instructions, or
    ``None`` when there is nothing to answer for.
    """
    from tessera.serving.sharding import KV_REPLICAS_ATTRIBUTE

    attested = max(int(unit["max_world_size"]) for unit in tensor_parallel["units"])
    if attested <= 1:
        return None
    if KV_REPLICAS_ATTRIBUTE in json.dumps(tensor_parallel, sort_keys=True):
        return None
    return (
        f"runtime_contract.json attests tensor_parallel max_world_size {attested}, and its "
        f"tensor_parallel block still says nothing about KV-head replication: the name "
        f"{KV_REPLICAS_ATTRIBUTE!r} (tessera.serving.sharding.KV_REPLICAS_ATTRIBUTE) appears "
        f"nowhere in it. Above one rank that rule DECIDES which rows of a GQA/MQA layer each "
        f"rank loads -- sharding.layer_replicas reads it off the layer and the plan gives rank "
        f"tp_rank the shard at index tp_rank // {KV_REPLICAS_ATTRIBUTE} -- so a consumer that "
        f"pins this contract can no longer be left to infer it. The silence was a DECISION "
        f"(tessera#330, docs/ARCHITECTURE.md 3.8) and it was conditioned on this number being "
        f"1: while no multi-rank serve is attested, publishing the rule would assert a contract "
        f"on the strength of no served evidence. Do one of two things, and not this third: "
        f"PUBLISH the rule in tensor_parallel, derived from "
        f"tessera.serving.sharding.KV_REPLICAS_ATTRIBUTE rather than typed, with the loader's "
        f"index arithmetic beside it; or PUT THE ATTESTATION BACK to 1, because a world size "
        f"above 1 needs a two-rank serve with a per-rank census and a KL against the "
        f"single-rank arm anyway.")


def test_the_contract_publishes_the_replication_rule_its_attested_world_owes():
    """The #330 gate on the SHIPPED bytes, inverted: the world is above one,
    so the rule is published, and it is the loader's own.

    It passes because v29 took the publish exit, not because the world is 1:
    the first assertion is what would fail if a later version put every unit
    back to 1 without also withdrawing the rule, which the validator refuses
    separately (``test_a_replication_rule_at_a_world_of_one_is_refused``).
    """
    from tessera.serving.sharding import KV_REPLICAS_ATTRIBUTE

    tensor_parallel = _packaged_tensor_parallel()
    assert max(int(unit["max_world_size"]) for unit in tensor_parallel["units"]) > 1
    problem = _unpublished_replication_above_one(tensor_parallel)
    assert problem is None, problem
    rule = tensor_parallel["kv_head_replication"]
    assert rule["attribute"] == KV_REPLICAS_ATTRIBUTE
    assert rule["shard_index"] == f"tp_rank // {KV_REPLICAS_ATTRIBUTE}"
    assert rule["exercised_by_receipt"] is False


@pytest.mark.parametrize("raised", [2, 8])
def test_withdrawing_the_rule_above_one_is_refused_twice(contract, raised):
    """The gate still has teeth: drop the rule in a copy, not in the file.

    The test-side gate names both exits, and the validator -- which now owns
    the rule -- refuses the same copy on its own reading.
    """
    from tessera.serving.sharding import KV_REPLICAS_ATTRIBUTE

    tensor_parallel = _packaged_tensor_parallel()
    tensor_parallel["units"][0]["max_world_size"] = raised
    del tensor_parallel["kv_head_replication"]

    problem = _unpublished_replication_above_one(tensor_parallel)
    assert problem is not None, "a world above one with no replication rule must be refused"
    assert str(raised) in problem
    assert KV_REPLICAS_ATTRIBUTE in problem
    assert "#330" in problem
    assert "PUBLISH" in problem and "PUT THE ATTESTATION BACK" in problem

    bad = _mutated(contract, lambda c: c["tensor_parallel"].pop("kv_head_replication"))
    with pytest.raises(ValueError, match="publishes no kv_head_replication"):
        validate_serving_contract(bad)


def test_publishing_the_rule_is_the_exit_the_shipped_block_took():
    """Not a tripwire that only ever says "go back": the packaged rule clears
    the gate, removing it trips the gate, and restoring it clears it again."""
    tensor_parallel = _packaged_tensor_parallel()
    rule = tensor_parallel.pop("kv_head_replication")
    assert _unpublished_replication_above_one(tensor_parallel) is not None
    tensor_parallel["kv_head_replication"] = rule
    assert _unpublished_replication_above_one(tensor_parallel) is None


def test_a_replication_rule_that_is_not_the_loaders_is_refused(contract):
    """``attribute`` and ``shard_index`` are compared with the constant the
    loader reads, as ``loader_axes`` is compared with ``ROUTE_TP_AXES``."""
    renamed = _mutated(contract, lambda c: c["tensor_parallel"]["kv_head_replication"]
                       .__setitem__("attribute", "num_kv_heads"))
    with pytest.raises(ValueError, match="KV_REPLICAS_ATTRIBUTE"):
        validate_serving_contract(renamed)
    reindexed = _mutated(contract, lambda c: c["tensor_parallel"]["kv_head_replication"]
                         .__setitem__("shard_index", "tp_rank"))
    with pytest.raises(ValueError, match="index arithmetic"):
        validate_serving_contract(reindexed)


def test_a_replication_rule_at_a_world_of_one_is_refused(contract):
    """At one rank the rule describes no served path: #330's silence holds."""
    def back_to_one(c):
        tp = c["tensor_parallel"]
        for unit in tp["units"]:
            unit["max_world_size"] = 1
            unit.pop("world_size_receipt", None)
        tp.pop("world_size_receipts")

    bad = _mutated(contract, back_to_one)
    with pytest.raises(ValueError, match="while every unit is at 1"):
        validate_serving_contract(bad)
    bad["tensor_parallel"].pop("kv_head_replication")
    validate_serving_contract(bad)


def test_loader_axes_is_the_table_the_routes_gate_on(contract):
    """The published per-axis answer IS ``sharding.ROUTE_TP_AXES``.

    Two documents about one runtime is how the plugin came to ship a refusal
    saying the unit slicer was absent from a build that had it.  This is the
    same check ``activation_contract`` gets: the value a gate reads is compared
    against the constant the code itself uses, not against prose.
    """
    from tessera.serving.contract import _FAMILY_TO_ROUTE
    from tessera.serving.sharding import AXES, ROUTE_TP_AXES

    for unit in contract["tensor_parallel"]["units"]:
        axes = unit["loader_axes"]
        route = _FAMILY_TO_ROUTE[unit["unit"]]
        assert sorted(axes) == sorted(AXES)
        for axis in AXES:
            assert axes[axis]["status"] == ROUTE_TP_AXES[route][axis]


def test_the_published_axes_are_the_ones_the_seam_can_serve(contract):
    """Named, not merely derived: every declared family cuts both axes.

    The row axis is the body's answer, not the tile's -- the window body's
    L-bit pad IS ``state_{-1}``, and since v26 (tessera#492) the span-2 TCQ
    packer threads a shard's register into its decoders' select pad
    (``tests/test_span2_start_state.py``) -- so this is the assertion that
    would fail if a future edit quietly narrowed the NVFP4 route's claim back,
    or widened a new family's without teaching its packer a start state.
    """
    axes = {u["unit"]: {a: v["status"] for a, v in u["loader_axes"].items()}
            for u in contract["tensor_parallel"]["units"]}
    both = {"row": "sharded", "column": "sharded"}
    assert axes["TESSERA_E4M3_K1"] == both
    assert axes["TESSERA_E2M1_K2"] == both
    assert axes["TESSERA_BF16_K1"] == both
    for u in contract["tensor_parallel"]["units"]:
        assert all(v["reason"] is None for v in u["loader_axes"].values()), u["unit"]


# --- what the validator refuses ----------------------------------------------

def _mutated(contract, mutate):
    copy_ = copy.deepcopy(contract)
    mutate(copy_)
    return copy_


def _remove_cells_for_a_declared_structure(c):
    """A declared structure without any receipt-bearing cell is not attested."""
    structure = c["lane_eligibility"]["structures"][-1]
    c["lane_eligibility"]["cells"] = [cell for cell in c["lane_eligibility"]["cells"]
                                    if cell["structure"] != structure]


def _empty_serve_flags(c):
    c["lane_eligibility"]["cells"][0]["requires_serve_flags"] = []


def _wrong_activation_contract(c):
    cell = c["lane_eligibility"]["cells"][0]
    cell["activation_contract"] = ("bf16_unquantized"
                                   if cell["activation_contract"] != "bf16_unquantized"
                                   else "fp8_per_token_dynamic")


def _drop_requires_plugin(c):
    del c["lane_eligibility"]["cells"][0]["requires_plugin"]


def _foreign_requires_plugin(c):
    c["lane_eligibility"]["cells"][0]["requires_plugin"] = "gridbook"


def _unpublished_rung(c):
    c["lane_eligibility"]["cells"][0]["rungs_q256"] = [700]


@pytest.mark.parametrize("mutate, match", [
    (_remove_cells_for_a_declared_structure, "where served facts go"),
    (_empty_serve_flags, "declared residency"),
    (_wrong_activation_contract, "route executes"),
    (_drop_requires_plugin, r"missing \['requires_plugin'\]"),
    (_foreign_requires_plugin, "plugin-gated"),
    (_unpublished_rung, "the family does not publish"),
])
def test_the_validator_refuses_a_contract_this_package_would_not_honour(
        contract, mutate, match):
    bad = _mutated(contract, mutate)
    with pytest.raises(ValueError, match=match):
        validate_serving_contract(bad)


def test_a_cell_may_not_name_a_structure_absent_from_the_published_axis(contract):
    """A cell's structure must be present in the published projection."""
    bad = _mutated(contract,
                   lambda c: c["lane_eligibility"]["structures"].pop(0))
    with pytest.raises(ValueError, match="is not declared"):
        validate_serving_contract(bad)


def test_a_new_dispatch_structure_is_not_attested_without_a_served_cell(
        contract, monkeypatch):
    """Dispatch capability cannot mint an attestation by itself.

    A structure enters ``dispatch_spec.STRUCTURES`` when this build can execute it;
    it enters ``lane_eligibility.structures`` only when a published cell says
    which served receipt covers it.  Growing the former must therefore leave
    the latter fail-closed until that cell exists.
    """
    from tessera.serving import dispatch_spec

    future = "future_dispatch_structure"
    monkeypatch.setattr(dispatch_spec, "STRUCTURES", (*dispatch_spec.STRUCTURES, future))
    bad = _mutated(
        contract, lambda c: c["lane_eligibility"]["structures"].append(future))

    with pytest.raises(ValueError, match="no receipt-bearing cell"):
        validate_serving_contract(bad)


def test_the_attested_structure_axis_is_a_canonical_list(contract):
    """Set-equivalent spellings are not equivalent published contracts."""
    bad = _mutated(
        contract, lambda c: c["lane_eligibility"].__setitem__(
            "structures", ["dense", "dense"]))

    with pytest.raises(ValueError, match="non-empty list of distinct strings"):
        validate_serving_contract(bad)


def test_an_expert_parallel_claim_is_refused(contract):
    bad = _mutated(contract, lambda c: c["expert_parallel"]["units"].append(
        {"unit": "TESSERA_E2M1_K2", "kind": "tessera_wire_family", "max_world_size": 2}))
    with pytest.raises(ValueError, match="expert_parallel.units must be empty"):
        validate_serving_contract(bad)


def test_an_unmeasured_world_size_is_refused(contract):
    """A world wider than the named receipt covers is refused, and so is a
    raised unit that names no receipt -- with the reason being the missing
    measurement, never the old false one that a sharded form needs per-rank
    wires (the artifact is TP-agnostic and the rank cuts its shard at load).
    """
    wider = _mutated(contract,
                     lambda c: c["tensor_parallel"]["units"][1].__setitem__("max_world_size", 4))
    with pytest.raises(ValueError, match="covers a world of 2"):
        validate_serving_contract(wider)

    bare = _mutated(contract,
                    lambda c: c["tensor_parallel"]["units"][1].pop("world_size_receipt"))
    with pytest.raises(ValueError, match="ATTESTATION") as excinfo:
        validate_serving_contract(bare)
    assert "per-rank wires" not in str(excinfo.value)


# --- world-size receipts (v29, tessera#506, tessera#514) ----------------------
#
# ``max_world_size`` above 1 names an entry of ``tensor_parallel
# .world_size_receipts``. Check the retained traces and KL table separately
# from the grammar that the wheel validates.

_REPO = Path(__file__).resolve().parent.parent


def _world_size_receipts(contract) -> dict:
    return {r["id"]: r for r in contract["tensor_parallel"]["world_size_receipts"]}


def test_a_raised_unit_without_its_receipt_is_refused_by_name(contract):
    for index, unit in enumerate(contract["tensor_parallel"]["units"]):
        if unit["max_world_size"] <= 1:
            continue
        bad = _mutated(contract,
                       lambda c, index=index: c["tensor_parallel"]["units"][index].pop("world_size_receipt"))
        with pytest.raises(ValueError, match="names no world_size_receipt") as excinfo:
            validate_serving_contract(bad)
        assert unit["unit"] in str(excinfo.value)


def test_a_receipt_the_block_does_not_publish_is_refused(contract):
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["units"][1]
                   .__setitem__("world_size_receipt", "some_other_serve"))
    with pytest.raises(ValueError, match="some_other_serve"):
        validate_serving_contract(bad)


def test_a_receipt_whose_traces_did_not_execute_the_unit_is_refused(contract):
    family = contract["tensor_parallel"]["units"][1]["unit"]
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["world_size_receipts"][0]
                   ["executed_units"].remove(family))
    with pytest.raises(ValueError, match="not this unit") as excinfo:
        validate_serving_contract(bad)
    assert family in str(excinfo.value)


def test_a_serve_record_at_another_world_is_refused(contract):
    def one_rank(c):
        flags = c["tensor_parallel"]["world_size_receipts"][0]["serves"][0]["flags"]
        flags[flags.index("--tensor-parallel-size") + 1] = "1"

    with pytest.raises(ValueError, match="covers a world of 2"):
        validate_serving_contract(_mutated(contract, one_rank))


def test_a_serve_needs_one_route_trace_per_rank(contract):
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["world_size_receipts"][0]
                   ["serves"][1]["route_traces"].pop())
    with pytest.raises(ValueError, match=owner.TRACE_COUNT):
        validate_serving_contract(bad)


def test_a_typed_excess_that_the_arms_do_not_derive_is_refused(contract):
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["world_size_receipts"][0]
                   ["single_rank_kl"]["excess_over_control"].__setitem__("abs_dlogprob_p50", 1.0))
    with pytest.raises(ValueError, match="derive"):
        validate_serving_contract(bad)


def test_a_single_rank_kl_missing_an_arm_is_refused(contract):
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["world_size_receipts"][0]
                   ["single_rank_kl"]["arms"].pop("control"))
    with pytest.raises(ValueError, match="control"):
        validate_serving_contract(bad)


@pytest.mark.parametrize("grade", ["kl_lower_bound", "kl_full_vocab"])
def test_a_world_size_receipt_grades_route_only(contract, grade):
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["world_size_receipts"][0]
                   .__setitem__("grade", grade))
    with pytest.raises(ValueError, match="route_only"):
        validate_serving_contract(bad)


def test_a_receipt_no_unit_names_is_refused(contract):
    def orphan(c):
        extra = copy.deepcopy(c["tensor_parallel"]["world_size_receipts"][0])
        extra["id"] = "unnamed_serve"
        c["tensor_parallel"]["world_size_receipts"].append(extra)

    with pytest.raises(ValueError, match="unnamed_serve"):
        validate_serving_contract(_mutated(contract, orphan))


def test_executed_units_are_what_every_rank_of_every_serve_traced(contract):
    owner.verify_world_size_receipt_evidence(contract, _REPO)
    for name, receipt in _world_size_receipts(contract).items():
        raised = {u["unit"] for u in contract["tensor_parallel"]["units"]
                  if u.get("world_size_receipt") == name}
        # Historical TCQ evidence does not qualify current T4 launches.
        assert raised <= set(receipt["executed_units"])
        assert set(receipt["executed_units"]) - raised <= {"TESSERA_E2M1_K2", "TESSERA_BF16_K1"}


def test_packaged_world_size_grammar_needs_no_evidence(contract, tmp_path):
    doc = copy.deepcopy(contract)
    row = doc["tensor_parallel"]["world_size_receipts"][0]
    row["receipt"] = owner.EVIDENCE_RECEIPT_ROOT + "absent.md"
    validate_serving_contract(doc)
    file = tmp_path / "file"
    file.touch()
    for root in (tmp_path / "missing", file):
        with pytest.raises(ValueError, match="evidence_root"):
            owner.verify_world_size_receipt_evidence(doc, root)
    with pytest.raises(ValueError, match=re.escape(row["receipt"])):
        owner.verify_world_size_receipt_evidence(doc, tmp_path)


@pytest.fixture
def retained(contract, tmp_path):
    doc = copy.deepcopy(contract)
    row = doc["tensor_parallel"]["world_size_receipts"][0]
    root = tmp_path / "evidence"
    table = root / row["single_rank_kl"]["table"]
    table.parent.mkdir(parents=True)
    table.write_text("{}")
    note = root / row["receipt"]
    note.parent.mkdir(parents=True)
    entries = [{"policy": route + ":resident"} for route, unit in owner.PAYLOAD_FAMILY_BY_ROUTE.items()
               if unit in row["executed_units"]]
    bindings = {}
    for serve in row["serves"]:
        for path in serve["route_traces"]:
            raw = json.dumps({"schema": "tessera.route_trace/1", "pid": len(bindings), "entries": entries}).encode()
            (root / path).write_bytes(raw)
            bindings[path] = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    note.write_text("".join(f"- `{path}`, sha256 `{b['sha256']}`\n" for path, b in bindings.items()))
    return doc, row, root, bindings


@pytest.mark.parametrize("case", ["empty", "within", "across", "traversal", "missing", "directory",
                                  "escape", "receipt", "table", "digest", "unbound", "alias"])
def test_world_size_trace_evidence(retained, case):
    doc, row, root, _ = retained
    owner.verify_world_size_receipt_evidence(doc, root)
    first, second = (s["route_traces"] for s in row["serves"][:2])
    path = first[0]
    target = root / path
    if case == "empty":
        first.clear()
        path, reason = "route_traces", owner.TRACE_COUNT
    elif case in ("within", "across"):
        (first if case == "within" else second)[1] = path
        reason = owner.TRACE_DUPLICATE
    elif case == "traversal":
        first[0] = path = owner.WORLD_SIZE_DATA_ROOT + "../outside"
        reason = owner.WORLD_SIZE_DATA_ROOT
    elif case in ("missing", "directory"):
        target.unlink()
        if case == "directory":
            target.mkdir()
        reason = owner.TRACE_MISSING if case == "missing" else owner.TRACE_NOT_FILE
    elif case in ("escape", "receipt", "table"):
        path = {"receipt": row["receipt"], "table": row["single_rank_kl"]["table"]}.get(case, path)
        target = root / path
        target.symlink_to(target.rename(root.parent / "outside"))
        reason = owner.TRACE_ESCAPE
    elif case == "alias":
        path = second[0]
        (root / path).unlink()
        (root / path).hardlink_to(target)
        reason = owner.TRACE_DUPLICATE
    elif case == "digest":
        # The replacement hash still appears in the next bullet.
        target.write_bytes((root / first[1]).read_bytes())
        reason = owner.TRACE_DIGEST
    else:
        note = root / row["receipt"]
        note.write_text(note.read_text().replace(f"`{path}`", "`other.json`"))
        reason = owner.TRACE_BINDING
    with pytest.raises(ValueError, match=re.escape(reason)) as error:
        owner.verify_world_size_receipt_evidence(doc, root)
    assert path in str(error.value)


@pytest.mark.parametrize("case", ["size_bytes", "sha256", "path", "schema", "json", "executed_units"])
def test_structured_trace_bindings(retained, case):
    doc, row, root, bindings = retained
    row["route_trace_digests"] = bindings
    (root / row["receipt"]).write_text("See route_trace_digests.")
    owner.verify_world_size_receipt_evidence(doc, root)
    path = row["serves"][-1]["route_traces"][-1]
    binding = bindings[path]
    if case == "size_bytes":
        binding[case] += 1
        reason = owner.TRACE_SIZE
    elif case == "sha256":
        binding[case] = "0" * 64
        reason = owner.TRACE_DIGEST
    elif case == "path":
        del bindings[path]
        reason = "route_trace_digests"
    else:
        trace = json.loads((root / path).read_bytes())
        if case == "schema":
            trace["schema"] = "wrong"
        if case == "executed_units":
            trace["entries"].pop()
        raw = b"{" if case == "json" else json.dumps(trace).encode()
        (root / path).write_bytes(raw)
        binding.update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
        reason = "executed_units" if case == "executed_units" else owner.TRACE_INVALID
    with pytest.raises(ValueError, match=re.escape(reason)) as error:
        owner.verify_world_size_receipt_evidence(doc, root)
    assert path in str(error.value)


def test_the_single_rank_kl_block_is_the_committed_table(contract):
    for receipt in _world_size_receipts(contract).values():
        block = receipt["single_rank_kl"]
        table = json.loads((_REPO / block["table"]).read_text(encoding="utf-8"))
        assert table["issue"] == block["issue"]
        assert table["instrument"] == block["instrument"]
        assert table["read"] == block["read"]
        for role, arm in block["arms"].items():
            assert arm["metrics"] == table["arms"][arm["id"]]["metrics"], role
            assert arm["scope"] == table["arms"][arm["id"]]["scope"], role
        assert table["excess_over_control"]["quantized"] == block["arms"]["quantized"]["id"]
        assert table["excess_over_control"]["control"] == block["arms"]["control"]["id"]
        for metric, ratio in block["excess_over_control"].items():
            assert table["excess_over_control"][metric] == ratio
        assert receipt["grade"] == "route_only"
        text = (_REPO / receipt["receipt"]).read_text(encoding="utf-8")
        assert block["issue"] in text and "route_only" in text


def test_a_loader_axis_that_disagrees_with_the_code_is_refused(contract):
    """The document may neither widen nor narrow what the loader does: a row
    refusal the code no longer makes (units[0] is TESSERA_E2M1_K2, whose row
    cut the loader has taken since v26) is a claim about a runtime that does
    not exist."""
    assert contract["tensor_parallel"]["units"][0]["unit"] == "TESSERA_E2M1_K2"
    bad = _mutated(contract, lambda c: c["tensor_parallel"]["units"][0]["loader_axes"]["row"]
                   .update({"status": "refused", "reason": "a reason the code does not give"}))
    with pytest.raises(ValueError, match="ROUTE_TP_AXES"):
        validate_serving_contract(bad)


def test_a_refused_axis_must_carry_a_reason(contract, monkeypatch):
    """Provoked through the code table, since no shipping route refuses an
    axis today: with the loader refusing the NVFP4 row cut, a document that
    agrees but says nothing about why is a wall, not a contract."""
    from tessera.serving import sharding
    from tessera.serving.scheme import TESSERA_NVFP4

    monkeypatch.setitem(sharding.ROUTE_TP_AXES, TESSERA_NVFP4,
                        {sharding.AXIS_ROWS: sharding.TP_REFUSED,
                         sharding.AXIS_COLUMNS: sharding.TP_SHARDED})
    assert contract["tensor_parallel"]["units"][0]["unit"] == "TESSERA_E2M1_K2"
    bad = _mutated(contract,
                   lambda c: c["tensor_parallel"]["units"][0]["loader_axes"]["row"]
                   .update({"status": "refused", "reason": None}))
    with pytest.raises(ValueError, match="carries no reason"):
        validate_serving_contract(bad)
    # ... and the same refusal with its reason is the document the code asks for.
    good = _mutated(contract,
                    lambda c: c["tensor_parallel"]["units"][0]["loader_axes"]["row"]
                    .update({"status": "refused", "reason": "the pad cannot start it"}))
    validate_serving_contract(good)


def test_a_unit_without_loader_axes_is_refused(contract):
    bad = _mutated(contract,
                   lambda c: c["tensor_parallel"]["units"][0].pop("loader_axes"))
    with pytest.raises(ValueError, match=r"missing \['loader_axes'\]"):
        validate_serving_contract(bad)


def test_every_published_family_states_the_a_side_a_gate_can_read():
    """Each format states its default operator and the operators its cells can use."""
    from tessera.serving.contract import _FAMILY_TO_ROUTE, load_serving_contract
    from tessera.serving.scheme import ROUTES

    contract = load_serving_contract()
    rows = {row["family"]: row for row in contract["formats"]}
    assert rows, "the packaged contract publishes no formats[] rows"
    for family, row in rows.items():
        assert row["activation_contract"] == ROUTES[_FAMILY_TO_ROUTE[family]]["activation_contract"]
    # The one this test exists for: an A side published as a value, whatever the
    # attestation state beside it happens to be.
    assert rows["TESSERA_BF16_K1"]["activation_contract"] == "bf16_unquantized"
    for cell in contract["lane_eligibility"]["cells"]:
        assert cell["activation_contract"] in rows[cell["family"]]["activation_contracts"], cell["id"]


def test_a_row_whose_a_side_disagrees_with_its_route_is_refused():
    """The route is the authority.  A row that priced an A side the runtime does
    not execute is the currency error that moved an 87 GB allocation once."""
    import copy

    from tessera.serving.contract import load_serving_contract, validate_serving_contract

    contract = copy.deepcopy(load_serving_contract())
    contract["formats"][0]["activation_contract"] = "fp8_per_token_dynamic"
    with pytest.raises(ValueError, match="route executes"):
        validate_serving_contract(contract)


def test_a_route_status_nothing_defines_is_refused(contract):
    """The accepted vocabulary equals the published one: backed,
    backed_with_serve_flag, unbacked.  A fourth value no cell uses and no
    consumer defines was accepted by the validator and would have reached
    every reader's ``else`` branch."""
    import copy
    doc = copy.deepcopy(contract)
    doc["lane_eligibility"]["cells"][0]["route_status"] = "fallback"
    with pytest.raises(ValueError, match="route_status"):
        validate_serving_contract(doc)


# --- the cell predicate grammar (#134) ---------------------------------------
#
# ``predicates`` was a required cell key that no line of this package read: a
# cell could publish ``["anything"]`` and validate.  The grammar is the closed
# ``{fact, op, value}`` vocabulary the lane-eligibility receipt records and
# PrismaQuant's reader resolves; the publisher refuses what the reader could
# not read, so the first gate to consult the field never inherits a
# never-validated one.

def _with_predicates(contract, predicates):
    return _mutated(contract, lambda c: c["lane_eligibility"]["cells"][0].__setitem__(
        "predicates", predicates))


def test_every_published_cell_states_no_predicate(contract):
    """Every cell today is unconditional over its scope; a predicate appearing
    here is a narrowing no receipt has measured."""
    from tessera.serving.contract import cell_predicates
    for cell in _cells(contract).values():
        assert cell["predicates"] == []
        assert cell_predicates(cell, cell["id"]) == ()


def test_a_predicate_that_is_not_the_grammar_is_refused(contract):
    with pytest.raises(ValueError, match=r"predicates\[0\] must be a JSON object"):
        validate_serving_contract(_with_predicates(contract, ["anything"]))
    with pytest.raises(ValueError, match=r"predicates\[0\] is missing \['op', 'value'\]"):
        validate_serving_contract(_with_predicates(contract, [{"fact": "k"}]))
    with pytest.raises(ValueError, match="must be a JSON array"):
        validate_serving_contract(_with_predicates(contract, "k multiple_of 16"))


def test_a_well_formed_predicate_row_is_read_back(contract):
    from tessera.serving.contract import cell_predicates
    rows = [
        {"fact": "k", "op": "multiple_of", "value": 16},
        {"fact": "payload_family", "op": "in", "value": ["E4M3", "E2M1x2"]},
        {"fact": "in_features", "op": "at_least", "value": 1024},
        {"fact": "role_split", "op": "equals", "value": "column"},
    ]
    doc = _with_predicates(contract, rows)
    validate_serving_contract(doc)
    assert cell_predicates(doc["lane_eligibility"]["cells"][0]) == (
        ("k", "multiple_of", 16),
        ("payload_family", "in", ["E4M3", "E2M1x2"]),
        ("in_features", "at_least", 1024),
        ("role_split", "equals", "column"),
    )


@pytest.mark.parametrize("row, match", [
    ({"fact": "layer_index", "op": "equals", "value": 3}, "not a structural fact"),
    ({"fact": "k", "op": "greater_than", "value": 3}, r"op 'greater_than' is not one of"),
    ({"fact": "k", "op": "multiple_of", "value": 0}, "positive integer"),
    ({"fact": "k", "op": "multiple_of", "value": "16"}, "positive integer"),
    ({"fact": "k", "op": "at_least", "value": 3.5}, "takes an integer"),
    ({"fact": "k", "op": "at_most", "value": True}, "takes an integer"),
    ({"fact": "payload_family", "op": "in", "value": []}, "non-empty list"),
    ({"fact": "payload_family", "op": "in", "value": "E4M3"}, "non-empty list"),
    ({"fact": "payload_family", "op": "in", "value": [["E4M3"]]}, "non-empty list"),
    ({"fact": "role_split", "op": "equals", "value": ["column"]}, "takes a scalar"),
    ({"fact": "k", "op": "equals", "value": 16, "note": "x"}, r"unknown field\(s\) \['note'\]"),
], ids=lambda x: x if isinstance(x, str) else x.get("op") + ":" + repr(x.get("value")))
def test_a_predicate_outside_the_closed_grammar_is_refused(contract, row, match):
    with pytest.raises(ValueError, match=match):
        validate_serving_contract(_with_predicates(contract, [row]))


def test_one_bound_per_fact_and_op(contract):
    rows = [{"fact": "k", "op": "at_least", "value": 16},
            {"fact": "k", "op": "at_least", "value": 32}]
    with pytest.raises(ValueError, match="repeats"):
        validate_serving_contract(_with_predicates(contract, rows))


def test_a_cell_that_narrows_itself_is_refused_until_a_consumer_reads_it(contract):
    """The pre-fix failure this test was written for::

        Failed: DID NOT RAISE ValueError

    The grammar is published and validated; nothing EVALUATES it.
    ``scheme.attested_cells`` selects by family and structure, the census
    matcher by platform, structure, runtime scope, residency and rung, and a
    predicate is exactly the part of a cell no such key carries -- so the
    first cell to state a narrowing would have been read as unconditional by
    the export gate and by the census, which is the failure the closed
    grammar was written to prevent.  A narrowed cell is a legal DOCUMENT and
    a refused one for a consumer that cannot resolve it.
    """
    from tessera.serving.scheme import attested_cells

    doc = _with_predicates(contract, [{"fact": "k", "op": "multiple_of", "value": 16}])
    validate_serving_contract(doc)
    narrowed = doc["lane_eligibility"]["cells"][0]
    with pytest.raises(ValueError, match="no consumer in this build evaluates them"):
        attested_cells(narrowed["family"], narrowed["structure"], doc)
    # Every other pair still reads: the refusal is the cell's, not the table's.
    other = next(cell for cell in doc["lane_eligibility"]["cells"]
                 if (cell["family"], cell["structure"])
                 != (narrowed["family"], narrowed["structure"]))
    assert attested_cells(other["family"], other["structure"], doc)


def test_the_grammar_is_the_one_the_receipt_and_the_consumer_name(contract):
    """The closed sets are exported so a consumer can equate its own."""
    from tessera.serving.contract import CELL_PREDICATE_FACTS, CELL_PREDICATE_OPS
    assert CELL_PREDICATE_FACTS == ("payload_family", "k", "n_sub", "rate_q256",
                                    "role_split", "in_features", "out_features")
    assert CELL_PREDICATE_OPS == ("equals", "in", "multiple_of", "at_least", "at_most")


def test_format_structures_follow_the_dispatch_builders(contract):
    """v27 (tessera#492): each format row names the structures the plugin
    dispatches for its family, and the validator holds the row to
    ``scheme.MOE_BUILDERS`` -- a dispatch fact, distinct from the cells.
    v36 (tessera#609): BF16 has an expert builder, so its row names
    ``routed_moe`` too; every shipped family now dispatches both."""
    import copy

    from tessera.serving.contract import validate_serving_contract
    from tessera.serving.scheme import (
        MOE_BUILDERS, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE)

    by_family = {"TESSERA_E2M1_K2": "TESSERA_NVFP4", "TESSERA_E4M3_K1": "TESSERA_FP8",
                 "TESSERA_BF16_K1": "TESSERA_BF16"}
    for entry in contract["formats"]:
        route = by_family[entry["family"]]
        expected = [STRUCTURE_DENSE] + ([STRUCTURE_ROUTED_MOE] if route in MOE_BUILDERS else [])
        assert entry["structures"] == expected, entry["family"]
    assert {entry["family"] for entry in contract["formats"]
            if STRUCTURE_ROUTED_MOE in entry["structures"]} == {
                "TESSERA_E2M1_K2", "TESSERA_E4M3_K1", "TESSERA_BF16_K1"}
    # A row that offers a structure its route does not dispatch, or hides one
    # it does, is refused by the validator rather than read.
    for family, wrong in (("TESSERA_BF16_K1", [STRUCTURE_DENSE]),
                          ("TESSERA_E2M1_K2", [STRUCTURE_DENSE]),
                          ("TESSERA_E4M3_K1", [STRUCTURE_ROUTED_MOE, STRUCTURE_DENSE])):
        broken = copy.deepcopy(contract)
        for entry in broken["formats"]:
            if entry["family"] == family:
                entry["structures"] = wrong
        with pytest.raises(ValueError, match="structures"):
            validate_serving_contract(broken)
    # The field is optional: a v26 document without it still validates.
    older = copy.deepcopy(contract)
    for entry in older["formats"]:
        del entry["structures"]
    validate_serving_contract(older)


def test_routed_fp8_t2_inventory_and_launch(contract):
    from tessera.serving.dispatch_spec import experimental_launch_pairs

    assert contract["contract_version"] >= 76
    pair = ("tessera::routed_regdirect_classes", "native_routed_regdirect_e4m3_t2")
    assert pair in experimental_launch_pairs("TESSERA_FP8", structure="routed_moe", mode="resident")
    from tessera.serving.ext import native_extensions_for_version
    for version in (73, 74, 75, 76):
        historical = copy.deepcopy(contract)
        historical["contract_version"] = version
        historical["native_extensions"] = native_extensions_for_version(version)
        historical.pop("native_libraries")  # first published in v84
        if version == 73:
            del historical["fused_module"]["fields"]["activation_contract"]
        validate_serving_contract(historical)


def test_triton_e4m3_contract_inventory(contract):
    assert contract["contract_version"] >= 78
    assert all(not launch["decoder"].endswith("_f16") for cell in contract["lane_eligibility"]["cells"]
               for launch in cell["executes"])


def test_rdna_regdirect_v79_inventory_and_launch(contract):
    from tessera.rdna_regdirect_launch import (
        RDNA_DENSE_A4_PAIR, RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
        RDNA_ROUTED_A4_PAIR, RDNA_ROUTED_BF16_PAIR, RDNA_ROUTED_FP8_PAIR, RDNA_ROUTED_FP8_T2_PAIR,
    )
    from tessera.serving.dispatch_spec import experimental_launch_pairs, launch_pairs
    from tessera.serving.ext import native_extensions_for_version

    assert contract["contract_version"] >= 79
    for family, structure, mode, pair in (
        ("TESSERA_BF16", "dense", "resident", RDNA_DENSE_BF16_PAIR),
        ("TESSERA_BF16", "routed_moe", "resident", RDNA_ROUTED_BF16_PAIR),
        ("TESSERA_FP8", "dense", "resident", RDNA_DENSE_FP8_PAIR),
        ("TESSERA_FP8", "dense", "resident", RDNA_DENSE_FP8_T2_PAIR),
        ("TESSERA_FP8", "routed_moe", "resident", RDNA_ROUTED_FP8_PAIR),
        ("TESSERA_FP8", "routed_moe", "resident", RDNA_ROUTED_FP8_T2_PAIR),
        ("TESSERA_NVFP4", "dense", "resident", RDNA_DENSE_A4_PAIR),
        ("TESSERA_NVFP4", "routed_moe", "resident", RDNA_ROUTED_A4_PAIR),
    ):
        # v79 published the pairs as experimental; v82 qualified them on gfx1201.
        assert pair not in experimental_launch_pairs(family, structure=structure, mode=mode)
        assert pair in launch_pairs(family, structure=structure, mode=mode, platform="gfx1201")
    for version in (76, 77, 78):
        historical = copy.deepcopy(contract)
        historical["contract_version"] = version
        historical["native_extensions"] = native_extensions_for_version(version)
        historical.pop("native_libraries")  # first published in v84
        validate_serving_contract(historical)


def test_v79_to_v84_documents_keep_the_routed_rows_they_published(contract):
    """v85 corrects the three routed fused rows (tessera#1239); a v79-v84 document
    validates on the rows it published and refuses the corrected ones."""
    from tessera.serving.ext import NATIVE_EXTENSIONS, native_extensions_for_version

    for version in range(79, 85):
        historical = copy.deepcopy(contract)
        historical["contract_version"] = version
        historical["native_extensions"] = native_extensions_for_version(version)
        if version < 84:
            historical.pop("native_libraries")  # first published in v84
        validate_serving_contract(historical)
        historical["native_extensions"] = NATIVE_EXTENSIONS
        with pytest.raises(ValueError, match="is not what this build loads"):
            validate_serving_contract(historical)


def test_routed_refusal_keeps_the_dense_triton_launch(contract, monkeypatch):
    from tessera.serving import dispatch_spec as spec, ext

    doc = copy.deepcopy(contract)
    rows = {e["module_name_prefix"]: e for e in doc["native_extensions"]}
    assert set(ext._ROUTED_FUSED_LIBRARIES.values()) == set(ext.ROUTED_WINDOW_CLASS_DECODERS)
    monkeypatch.setattr(ext, "NATIVE_EXTENSIONS", doc["native_extensions"])
    for prefix, library in ext._ROUTED_FUSED_LIBRARIES.items():
        row = rows[prefix]
        launch = spec.WINDOW_CLASS_LAUNCHES[library]
        assert row["lane"]["decoder"] == launch["decoder"] == ext.ROUTED_WINDOW_CLASS_DECODERS[library]
        assert launch["structures"] == (spec.STRUCTURE_ROUTED_MOE,)
        assert row["when_unavailable"] == {
            mode: {"status": ext.FALLBACK_REFUSED, "decoder": None} for mode in spec.MODES}
        for route in row["routes"]:
            launches = spec.ROUTE_LAUNCHES[route]
            assert launch in launches
            dense = [item for item in launches if item["symbol"] == spec.WINDOW_GEMM_SYMBOL]
            assert dense and all(item["structures"] == (spec.STRUCTURE_DENSE,) and item["lane"] is None
                                 and item["when_lane_absent"] is False for item in dense)
            with monkeypatch.context() as patch:
                patch.setitem(row["when_unavailable"]["resident"], "decoder", dense[0]["decoder"])
                with pytest.raises(ValueError, match=launch["decoder"]):
                    validate_serving_contract(doc)


def test_a_scoped_routed_lane_check_finds_the_class_launch_it_names(contract):
    """v85 (tessera#1239): each routed fused lane's ``lane.decoder`` is its class
    launch's, so a producer's scoped lane check finds the launch that serves it.
    Through v84 the e4m3 and value class launches, which name no lane, matched no
    published decoder, and the check refused both lanes for routed stacks."""
    pytest.importorskip("torch")  # tessera.routed_fused owns the library -> lane map
    from tessera.routed_fused import LIBRARIES
    from tessera.serving.contract import require_lane_route
    from tessera.serving.dispatch_spec import STRUCTURE_ROUTED_MOE, WINDOW_CLASS_LAUNCHES

    rows = {e["module_name_prefix"]: e for e in contract["native_extensions"]}
    for library, launch in WINDOW_CLASS_LAUNCHES.items():
        lane = LIBRARIES[library][0]
        for family in rows[lane]["routes"]:
            require_lane_route(lane, family, STRUCTURE_ROUTED_MOE, library, contract,
                               activation_contract=launch["activation_contract"])


@pytest.mark.parametrize("platform,suffix", [("sm_86", "_f16"), ("sm_89", ""), ("sm_90", ""), ("sm_121", "")])
def test_triton_e4m3_qualification_platform(platform, suffix):
    from tessera.serving import scheme

    for structure, symbol in (("dense", scheme.WINDOW_GEMM_SYMBOL), ("routed_moe", scheme.WINDOW_MOE_COMPACT_SYMBOL)):
        pairs = scheme.qualification_launch_pairs(scheme.TESSERA_FP8, structure=structure, platform=platform)
        expected = {(symbol, "native_window_gemm" if structure == "dense" else "native_window_moe_compact")}
        assert {pair for pair in pairs if pair[0] == symbol} == (set() if suffix else expected)


def test_unattested_rdna_a4_bf16_pairs_are_experimental_and_refused(contract):
    from tessera.serving import dispatch_spec as spec

    w4a16 = {spec.RDNA_DENSE_A4_BF16_PAIR, spec.RDNA_ROUTED_A4_BF16_PAIR}
    assert w4a16 <= spec.EXPERIMENTAL_LAUNCHES
    for platform in ("gfx1201", "gfx1151"):
        for structure in (spec.STRUCTURE_DENSE, spec.STRUCTURE_ROUTED_MOE):
            assert not (spec.qualification_launch_pairs(
                spec.TESSERA_NVFP4, structure=structure, platform=platform) & w4a16)
    entry = owner.format_entry("TESSERA_E2M1_K2", contract)
    doc = copy.deepcopy(contract)
    unmeasured = "192.168.1.107:5000/prismaquant/vllm-rocm@sha256:" + "a" * 64
    mutated = 0
    for cell in doc["lane_eligibility"]["cells"]:
        if cell["platform"] == "gfx1201" and cell["family"] == "TESSERA_E2M1_K2":
            pair = (spec.RDNA_DENSE_A4_BF16_PAIR if cell["structure"] == spec.STRUCTURE_DENSE
                    else spec.RDNA_ROUTED_A4_BF16_PAIR)
            gfx1151_cell = {**cell, "platform": "gfx1151", "runtime": {**cell["runtime"], "image": unmeasured}}
            assert owner.derive_cell_executes(gfx1151_cell, spec.TESSERA_NVFP4, entry, contract) == set()
            cell["runtime"]["image"] = unmeasured
            cell["executes"] = [{"symbol": pair[0], "decoder": pair[1]}]
            mutated += 1
    assert mutated == 4
    with pytest.raises(ValueError, match="executes"):
        validate_serving_contract(doc)
