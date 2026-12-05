"""Freeze and verify the PQ2364 coverage plan from the existing D41 owners."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, suppress
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

from experiments.t4_code import bench_geometry_e2m1 as adapter
from experiments.t4_code import t4_fused_qualify as producer
from experiments.t4_code.bench_geometry_e2m1 import (
    ACTIVATION_CONTRACT, PAIRED_SEEDS, TIMING_STATISTIC, bounds, exact_bits,
    family_grids, owner_refusal, rational,
)
from experiments.t8r_speed.bench_t8r import EXPERTS, TOP_K
from experiments.t8r_speed.rung_allowability_table import DEFAULT_SHAPE_OWNER, MS, SHAPES, roster
from tessera.alphabet import grid_for_name
from tessera.export import served_recipe, wire_recipe
from tessera.manifest import body_rate_cap
from tessera.structure import STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE


# Digests from the independently reviewed retained plan at 0542de63bc.
RETAINED_AUXILIARY_SHA256 = {
    "d41-e2m1-geometry-20261006/data-manifest.json":
        "ce89ce8db96dd55f982527fba82d8786346b158c168be34f4117e96e59dc1b8b",
    "d41-e2m1-geometry-20261006/inputs/source-tiles.json":
        "db9fed0c55a2c240cfc92853206f69431d5d95d4db74ab7c5f7cb55b3110c17f",
    "d41-e2m1-geometry-20261006/native-failure-diagnosis.json":
        "9f2aa4cccea33136d957c2f4b12b50b0dad3d593227bc348f0b7fe7970923e6c",
    "d41-e2m1-geometry-20261006/quality.json":
        "9c5e92f09966d50bfb2e412d3667a72038ef9384a89b99f25de0ba6d5dcd9894",
    "d41-e2m1-native-995-20261006/fixed-build-geometry.json":
        "6483af12a5130db12da57ca4a0c70c530c081c1e9255015166c11227bef3bd6d",
    "d41-e2m1-native-995-20261006/gpu/q128/bench_geometry_routed.json":
        "ad5dc91a566e8c5e41525c9ae2fabc69d4d9a1eef48b127c0c7f58db3e9a2eb7",
    "d41-e2m1-native-995-20261006/gpu/q128/staged-reads.json":
        "4fd175d96f68bd8b3da50612107de5394a3f80c36898ab28eec4eee36f0725bf",
    "d41-e2m1-native-995-20261006/gpu/q256/bench_geometry_routed.json":
        "45b12c35fb91bd2fe4860e43ef9adb8fc09375a0625eb80cba70d6f623f3f981",
    "d41-e2m1-native-995-20261006/gpu/q256/staged-reads.json":
        "57ab813e43091348bca9976416d3ea6712d33fef8d894a3cdf7805e18e8369ee",
    "d41-e2m1-native-995-20261006/gpu/q384/bench_geometry_routed.json":
        "d3f8772193d90cf9045cd5529d2024b7cd7adc73c7ae0aea2853c7a029c2ef0b",
    "d41-e2m1-native-995-20261006/gpu/q384/staged-reads.json":
        "9e609796bf96302fe634f58c38cebadbf6b83a9015040802e8973ef030de290c",
    "d41-e2m1-native-995-20261006/gpu/q512/bench_geometry_routed.json":
        "1088b912084f5d748be148a79cfe4b442f9fe69adaa45d8b2953b4b6931051ae",
    "d41-e2m1-native-995-20261006/gpu/q512/staged-reads.json":
        "d6e9b34c515d20290857b2f8ae16a7076fd150c1dd6ce3493c97f6c429eebef0",
    "d41-e2m1-native-995-20261006/gpu/q640/bench_geometry_routed.json":
        "8b086beb3a7fcc9b5a41f66b4addb5d632c8e4048a8bb4c5bf4c6dbb15261246",
    "d41-e2m1-native-995-20261006/gpu/q640/staged-reads.json":
        "11903746f25301994069a81be18ef8fd7e1b82232b2dd5ea57448cef0e94d2f1",
    "d41-e2m1-native-995-20261006/gpu/q768/bench_geometry_routed.json":
        "ee589ce957a75f9637bb2f11578c1c9892ade032e10bb988e66f02c4720ad2d7",
    "d41-e2m1-native-995-20261006/gpu/q768/staged-reads.json":
        "95112d20a14d26520502d41882fbcea29fa00f666ff55dbd1483f177c6140d9f",
    "d41-e2m1-native-995-20261006/gpu/q896/bench_geometry_all.json":
        "435213e503ddfba7439fbf108cff8b31aec00539cccbd4e5fc7d9ffdc8c34e96",
    "d41-e2m1-native-995-20261006/gpu/q896/staged-reads.json":
        "3ee538388a5c1215668547f72bcb4de2ab7216cecc71b4c971abae958817b723",
    "d41-e2m1-native-995-20261006/remeasure-campaign.json":
        "82f6389b9b7861c780f85af6ab805352c524ba1bcebb9dd82346bd0ac1ea73e6",
    "d41-e2m1-quality-fullgrid-20261006/dense-scoped-quality.json":
        "422ad4a9a4dda1ee8fdfef92a825697216f59e81d3fbaf22a90f0b1fca32ec39",
    "d41-e2m1-quality-fullgrid-20261006/routed-scoped-quality.json":
        "dce27adc2005efe45bcbe7b8a06f0bc05b476752cf693b41f4c5ca092f94ef06",
    "d41-t4-quality-flash-20261007/quality-t4.json":
        "76ee67ba9ce0f9bb3c99dee967d17c74c29e01db3a670993a16bfb98e70c662d",
    "issue1018-publication-20261008/supplier-smoke-v1/original-receipts.json":
        "0b194e07ef657d24f97854af4b6198270b3e561bdb7315918c8e352b4c825faa",
    "t4-fused-lane-20261007/exclusive-timing-inventory.json":
        "23b003bbfb39fdd5f720298c8901e0dd6c9d27dc3d00f12486e3c890428f3df9",
}


def producer_timing(rungs):
    """Use the same argument validation and case keys as D38 and GPU timing."""
    tp_size = 2  # The D41 shape roster gives the extents of a TP2 rank.
    shapes = {name: (rows, cols) for _, name, rows, cols, _ in SHAPES}
    inter, hidden = shapes["gate_up"]
    dense = [f"{name}:{tp_size * rows}x{cols}" for kind, name, rows, cols, _ in SHAPES if kind == "dense"]
    argv = ["--mode", "timing", "--q256", *map(str, rungs), "--ms", *map(str, MS),
            "--hidden", str(hidden), "--inter", str(tp_size * inter), "--experts", str(EXPERTS),
            "--top-k", str(TOP_K), "--tp-cuts", "--dense-shard-axes", "row", "--dense-shapes", *dense]
    args = producer.build_parser().parse_args([*argv, "--out", "unused"])
    producer.validate_args(args)
    return {
        "owner": "experiments.t4_code.t4_fused_qualify",
        "argv": argv,
        "timing_defaults": {key: getattr(args, key) for key in ("seed", "warmup", "iters", "seconds")},
        "case_keys": producer.requested_keys(args),
        "residency": producer.QUALIFICATION_RESIDENCY,
        "routing": "seeded synthetic IDs and weights",
        "uncovered": {
            "historical_balanced_routing": {"status": "unsupported", "owner": "t4_measurement.routing",
                                            "reason": "The producer shuffles expert IDs and samples route weights."},
            "recorded_routing": {"status": "unsupported", "owner": "t4_fused_qualify.routed_cells",
                                 "reason": "The producer creates seeded routes in memory."},
            "streamed_dense": {"status": "unsupported", "owner": "t4_fused_qualify.load_dense_route",
                               "reason": "The producer loads resident weights."},
            "mixed_rungs": {"status": "unsupported", "owner": "t4_fused_qualify.validate_args",
                            "reason": "The producer requires pure paired rungs."},
            "distributed_tp": {"status": "pending", "owner": "t4_fused_qualify.run_gpu",
                               "reason": "The producer exercises rank-local cuts in one process."},
        },
        "t8_kill_gate": {
            "max_t4_over_t8": producer.T8_MAX_T4_OVER_T8,
            "executions": list(producer.T8_TIMING_EXECUTIONS),
            "equal_fields": {kind: list(producer.t8_equal_fields(kind)) for kind in ("dense", "routed")},
            "measured_row_match_fields": list(producer.T8_ROW_MATCH_FIELDS),
            "baseline_success_fields": list(producer.T8_SUCCESS_FIELDS),
            "baseline_option": "--compare-json",
            "applies_when": "A producer case has one equal-serialized-byte plan and one matching measured T8 row for its T4 target rung.",
            "sample_rule": "The T8 median must match the ordered finite nonnegative raw samples and be positive.",
            "evidence_status": "pending",
        },
    }


def coverage_manifest():
    """Freeze the PQ2364 axes without running a measurement or admitting a cell."""
    from tessera.export import TCQ_RECIPE
    from tessera.metadata import NVFP4_ACTIVATION_CONTRACT, TESSERA_NVFP4
    from tessera.routed_fused import RATES, WINDOW_BITS
    from tessera.rung_allowability import E2M1_K2_PERFORMANT_MENU, performant_rungs
    from tessera.serving.dispatch_spec import (
        A4_DENSE_GEMM_SYMBOL, A4_GROUPED_GEMM_SYMBOL,
        e2m1_shape_reason, regime_of_m, route_launches,
    )

    structures = {"dense": STRUCTURE_DENSE, "routed": STRUCTURE_ROUTED_MOE}
    projections = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
    if (adapter.MS, adapter.SHAPES) != (MS, SHAPES):
        raise ValueError("coverage geometry differs between the D41 adapter and publisher")
    shapes = {name: (rows, cols, mode) for _, name, rows, cols, mode in SHAPES}
    cells = []
    for key in roster():
        kind, name, m = (key[k] for k in ("kernel_kind", "shape_id", "M"))
        rows, cols, mode = shapes[name]
        structure = structures[kind]
        for role in projections.get(name, (None,)):
            reason = e2m1_shape_reason(rows, cols, structure=structure, projection=role)
            if reason:
                raise ValueError(f"coverage shape {name}: {reason}")
        regime = regime_of_m(m)
        # T4 serves on sm_121; another platform's launches are not this owner's.
        launch, = route_launches(TESSERA_NVFP4, structure=structure, regime=regime, platform="sm_121")
        cells.append({**key, "rows": rows, "columns": cols, "mode": mode, "regime": regime,
                      "routing": key.get("routing", "balanced" if kind == "routed" else "none"),
                      "tcq_symbol": A4_GROUPED_GEMM_SYMBOL if kind == "routed" else A4_DENSE_GEMM_SYMBOL,
                      "served_launch": {k: launch[k] for k in ("symbol", "decoder", "lane")},
                      "served_residencies": list(launch["modes"])})

    families = {}
    for grid in family_grids():
        lo, tcq_hi = bounds(grid)
        family = {"arity": grid.arity, "code_bits": grid.payload_bits, "lanes": {}}
        families[grid.name] = family
        if grid.arity != 2:
            family["wire_domain"] = [lo, tcq_hi]
            family["owner_refusal"] = owner_refusal(grid, lo, "dense")
            continue
        window = served_recipe(grid, lo, STRUCTURE_DENSE)
        if window != served_recipe(grid, lo, STRUCTURE_ROUTED_MOE):
            raise ValueError("coverage requires distinct lanes for unequal served recipes")
        if window.window_bits != WINDOW_BITS:
            raise ValueError("coverage served WINDOW width differs from the native owner")
        window_hi = body_rate_cap(window.body, grid) * lo
        research = wire_recipe(grid, lo)
        lanes = family["lanes"]
        specs = {
            "historical_tcq": (TCQ_RECIPE, tcq_hi, {"routed": [lo, tcq_hi], "dense": [tcq_hi, tcq_hi]}),
            "recorded_dense_window": (research, tcq_hi - 1, {"dense": [lo, tcq_hi - 1]}),
            "served_window": (window, window_hi, {kind: [lo, window_hi] for kind in structures}),
        }
        for lane, (recipe, hi, domains) in specs.items():
            lanes[lane] = {"recipe": recipe.to_config(), "body_cap": body_rate_cap(recipe.body, grid),
                           "q256_by_kind": domains, "D49": list(range(lo, hi + 1, lo))}
        lanes["served_window"]["D49"] = [q for q in lanes["served_window"]["D49"] if q // lo in RATES]
        lanes["served_window"]["native_column_rates"] = list(RATES)
        family["refusals"] = {
            "request_outside_wire_domain": {"q256_below": lo, "q256_above": window_hi,
                                            "owner": "tessera.manifest.body_rate_cap"},
            "historical_tcq_above_cap": {"q256": [tcq_hi + 1, window_hi], "owner": "tessera.manifest.body_rate_cap"},
            "historical_tcq_mixed": {"q256_not_multiple_of": lo, "owner": "tessera.compact_prep.prepare_span2_compact",
                                     "reason": "The span-2 planes take one forest per unit."},
            "recorded_dense_window": {"owner": "tessera.routed_fused_e2m1.dense_role_reason",
                                      "reason": "No matching production launch for the recorded WINDOW width."},
            "adapter_above_cap": {"q256": [tcq_hi + 1, window_hi], "owner": "bench_geometry_e2m1.bounds",
                                  "reason": "The D41 adapter uses the research TCQ envelope."},
        }

    policy = E2M1_K2_PERFORMANT_MENU
    return {"schema": "tessera.t4_coverage.v1", "scope": "PQ2364 before GPU measurement",
            "grid_step_q256": 1, "families": families, "cells": cells,
            "producer_timing": producer_timing(families["E2M1x2"]["lanes"]["served_window"]["D49"]),
            "shape_owner": DEFAULT_SHAPE_OWNER,
            "activation_contract": ACTIVATION_CONTRACT, "paired_seeds": PAIRED_SEEDS,
            "timing_statistic": TIMING_STATISTIC, "timer_arms": ["graph", "events"],
            "served_activation_contract": NVFP4_ACTIVATION_CONTRACT,
            "qualification_owners": {
                "source_and_byte_proof": 1372, "sampled_quality": 1373,
                "d41_geometry": 1374, "publication": 1375, "routed_window": 1326, "dense_window": 1327,
            },
            "packed_reader": {"symbol": "tessera.kernel_a4_wire.PreparedA4Wire",
                              "scope": "Diagnostic reader and arithmetic oracle."},
            "performance_policy": {"approval": policy["approval"], "table_sha256": policy["table_sha256"],
                                   "build_id": policy["kernel_build_id"], "cell_ids": list(policy["cell_ids"]),
                                   "recipe": policy["recipe"],
                                   "menu": {kind: list(performant_rungs("TESSERA_E2M1_K2", kind)) for kind in structures},
                                   "dominance_owner": "tessera.rung_allowability.validate_table",
                                   "dominance_rule": "Adjacent higher rung, comparable paired evidence, higher time <= lower time in every required cell.",
                                   "arithmetic_owner": "bench_geometry_e2m1.check_packed_fp4_arithmetic",
                                   "arithmetic_review": "https://github.com/RobTand/tessera/issues/1122#issuecomment-7358951222",
                                   "arithmetic_review_scope": "Finite stock reference only. Fused activation, reduction and TP2 need separate receipts.",
                                   "acceptance": ["Exact prepared code and scale bytes against stock.",
                                                  "Scoped independent arithmetic and native launch receipts.",
                                                  "Exact synthetic timing input and recorded routing identity.",
                                                  "Forward and reverse timing samples, native profiles and paired device power.",
                                                  "Recipe-specific actual-tile quality with its own action and population."]}}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def json_digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


@contextmanager
def directory_fd(path, *, create=False):
    """Open each directory component without following links."""
    path = Path(path).absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        try:
            fd = os.open(path.anchor, flags)
            stack.callback(os.close, fd)
            for name in path.parts[1:]:
                if create:
                    with suppress(FileExistsError):
                        os.mkdir(name, dir_fd=fd)
                fd = os.open(name, flags, dir_fd=fd)
                stack.callback(os.close, fd)
        except OSError as exc:
            raise ValueError(f"regular directory path required: {path}") from exc
        yield fd


def read_regular(path):
    path = Path(path)
    with directory_fd(path.parent) as parent:
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        except OSError as exc:
            raise ValueError(f"regular file required: {path}") from exc
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError(f"regular file required: {path}")
        with os.fdopen(fd, "rb") as stream:
            return stream.read()


def read_pinned(path, expected):
    raw = read_regular(path)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"retained evidence digest differs for {path}")
    return raw


def write_frozen(path, value):
    path = Path(path)
    data = json.dumps(value, indent=1, allow_nan=False)
    with directory_fd(path.parent, create=True) as parent:
        try:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"regular file required: {path}")
        temporary = f".{path.name}.{secrets.token_hex(8)}"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(data)
            os.replace(temporary, path.name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=parent)


def read_frozen_json(raw):
    def unique_pairs(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate field in frozen coverage evidence")
        return fields

    return json.loads(raw, object_pairs_hook=unique_pairs)


def validate_coverage_manifest(manifest):
    if canonical_json(manifest) != canonical_json(coverage_manifest()):
        raise ValueError("coverage manifest differs from its owners")


def retained_evidence_plan(root, manifest):
    """Join immutable D41 evidence on the exact historical measurement cell."""
    from tessera.export import WireRecipe
    from tessera.rung_allowability import admit_rung, scope_cell_ids, timing_evidence, validate_table

    validate_coverage_manifest(manifest)
    root = Path(root)
    mirror = Path("issue1018-publication-20261008/supplier-smoke-v1")
    corrected = Path("d41-e2m1-native-995-20261006")
    original = Path("d41-e2m1-geometry-20261006")
    quality_root = Path("d41-e2m1-quality-fullgrid-20261006")
    inputs = {}

    def read(path, expected=None):
        expected = expected or RETAINED_AUXILIARY_SHA256.get(str(path))
        if expected is None:
            raise ValueError(f"no trusted retained evidence digest for {path}")
        raw = read_pinned(root / path, expected)
        inputs[str(path)] = expected
        return read_frozen_json(raw)

    def require(condition, field):
        if not condition:
            raise ValueError(f"retained evidence mismatch: {field}")

    policy = manifest["performance_policy"]
    build_id = policy["build_id"]
    old_id = "native_span2-sm_121-92e1315ad1b173b0"
    tables = {}
    for name, digest in ((old_id, "bec7b337a607b67b78061b55f6cb9b556b345ab91c231f608671c50db7eca991"),
                         (build_id, policy["table_sha256"])):
        tables[name] = validate_table(read(mirror / name / "table.json", digest))
        require(tables[name]["kernel_build"]["id"] == name, "table build")
    table = tables[build_id]
    build = table["kernel_build"]
    old = tables[old_id]
    receipts = read(mirror / "original-receipts.json")
    primary = read(corrected / "fixed-build-geometry.json")
    failures = read(original / "native-failure-diagnosis.json")
    declared = read(original / "data-manifest.json")["entries"]
    readset_fields = ("path", "offset", "bytes", "sha256")
    declared_keys = {tuple(entry[k] for k in readset_fields) for entry in declared}
    requests = read(corrected / "remeasure-campaign.json")
    require(primary["build"]["commit"] == build["source_commit"], "source commit")
    require(failures["source_commit"] == old["kernel_build"]["source_commit"]
            and failures["failure_observed"] is True, "old reader failures")
    cells = {cell["cell_id"]: cell for cell in manifest["cells"]}
    for cell_id, cell in cells.items():
        scope = {k: cell[k] for k in ("kernel_kind", "rows", "columns", "M", "routing")}
        require(scope_cell_ids(table, **scope) == (cell_id,), f"table scope for {cell_id}")
    evidence = {}
    admitted = []
    timing_count = 0
    for row in table["rungs"]:
        q = row["rung"]
        if not row["measurements"]:
            continue
        path = corrected / "gpu" / f"q{q}"
        raw_name = Path(row["measurements"][0]["evidence"]["geometry_file"]).name
        raw = read(path / raw_name)
        meta = raw["meta"]
        readset = read(path / "staged-reads.json")
        actual_keys = {tuple(entry[k] for k in readset_fields) for entry in readset}
        require(actual_keys == declared_keys and len(readset) == len(declared_keys), f"q{q} declared inputs")
        request, = [entry for entry in requests if entry["argv"][entry["argv"].index("--cases") + 1] == str(q)]
        libraries = build["metadata"]["loaded_libraries"]
        library = meta["library_sha256"]
        action = meta["pb_action"]
        receipt = receipts[action]
        require(meta["tessera_head"] == build["source_commit"]
                and meta["kernel_sha"] == primary["build"]["kernel_a4_sha256"]
                and meta["image"] == primary["build"]["image"]
                and meta["architecture"] == build["architecture"]
                and library in libraries
                and library == hashlib.sha256(json.dumps(sorted(meta["compiled_binaries"])).encode()).hexdigest()
                and receipt["status"] == "verified" and receipt["receipt"]["action_key"] == action,
                f"q{q} loaded build, source or action")
        record = {"source_commit": meta["tessera_head"], "kernel_source_sha256": meta["kernel_sha"],
                  "loaded_binary_set_sha256": library, "image": meta["image"], "action": action,
                  "receipt_sha256": receipt["receipt"]["receipt_sha256"], "cells": {},
                  "elapsed_seconds": meta["end_unix"] - meta["start_unix"],
                  "request_argv": request["argv"],
                  "declared_inputs_sha256": json_digest(readset)}
        for measured in row["measurements"]:
            cell_id = measured["cell_id"]
            cell = cells[cell_id]
            kind, name, m = (cell[k] for k in ("kernel_kind", "shape_id", "M"))
            group_key = f"{kind}:{q}:{name}"
            group = raw["groups"][group_key]
            raw_key = f"{m}:{cell['routing']}" if kind == "routed" else str(m)
            observed = group["cells"][raw_key]
            planes = primary["rows"][str(q)]["groups"][group_key]
            notes = measured["evidence"]
            geometry = measured["geometry"]
            require(measured["measurement_status"] == "measured" and not row["anomaly_flags"]
                    and measured["measurement_build_id"] == build_id and notes["action_key"] == action
                    and notes["loaded_library_sha256"] == library and notes["kernel_source_sha256"] == meta["kernel_sha"]
                    and group["recipe"] == geometry["recipe"] == policy["recipe"]
                    and all(notes[k] == cell[k] for k in ("rows", "columns", "mode", "routing"))
                    and group["rows"] == cell["rows"] and group["cols"] == cell["columns"]
                    and group["mode"] == cell["mode"] and raw_key in planes["cells"]
                    and observed["kernel_path"] == measured["kernel_path"] == cell["tcq_symbol"]
                    and all(geometry["alignment"][k] == planes[k] == observed["normalized_geometry"]["alignment"][k]
                            for k in ("plane_shapes", "plane_bytes"))
                    and meta["activation_contract"] == notes["input_distribution"] == manifest["activation_contract"]
                    and meta["paired_seed_contract"] == notes["paired_seed_contract"] == manifest["paired_seeds"]
                    and meta["statistic"] == notes["timing_statistic"] == manifest["timing_statistic"]
                    and notes["timer"] in manifest["timer_arms"]
                    and all(observed[p] == notes[p] and observed[p]["timer"] == notes["timer"] for p in ("F", "R")),
                    f"q{q}/{cell_id} recipe, planes, input population or timing protocol")
            binary = geometry["raw"]["compiler_artifacts"]["cubin"]["sha256"]
            require(binary in meta["compiled_binaries"]
                    and observed["normalized_geometry"]["register_pressure"]["compiler_symbol"]
                    == meta["compiled_binaries"][binary]["symbol"],
                    f"q{q}/{cell_id} cubin")
            read_pinned(root / path / "compiler" / f"{binary}.cubin", binary)
            if cell["routing"] == "recorded":
                selected = meta["recorded"][str(m)]["path"].split("/staged-inputs", 1)[1]
                require(notes["recorded_routing"] == meta["recorded"][str(m)]
                        and any(entry["path"] == selected and entry["offset"] == 0 for entry in readset),
                        f"q{q}/{cell_id} recorded routing")
            timing = timing_evidence(measured)
            require(all(p["status"] == "measured" for p in timing["passes"].values()), f"q{q}/{cell_id} raw samples")
            record["cells"][cell_id] = {
                "cubin_sha256": binary, "timer": notes["timer"],
                "planes_sha256": json_digest(geometry["alignment"]),
                "timing_sha256": json_digest(measured),
                "recorded_routing_sha256": json_digest(notes["recorded_routing"]) if cell["routing"] == "recorded" else None,
            }
            timing_count += 1
        evidence[str(q)] = record
        selected = [cell_id for cell_id in record["cells"] if cell_id in policy["cell_ids"]]
        if selected and q in set().union(*policy["menu"].values()) and admit_rung(
            table, format=table["format"], kernel_build_id=build_id, rung=q,
            cell_ids=selected, recipe=policy["recipe"], activation_contract=manifest["activation_contract"],
        )["status"] == "allow":
            admitted.append({"q256": q, "cell_ids": sorted(selected)})

    samples = read(original / "inputs/source-tiles.json")
    population = {tile["tensor"]: tile["source_sha256"] for tile in samples.values()}
    (sample_rows, sample_cols), = {tuple(stop - start for start, stop in tile["slice"])
                                   for tile in samples.values()}
    quality = {}
    grid = grid_for_name("E2M1x2")
    for kind, file in (("dense", quality_root / "dense-scoped-quality.json"),
                       ("routed", quality_root / "routed-scoped-quality.json"),
                       ("original_uniform", original / "quality.json")):
        report = read(file)
        lanes = manifest["families"]["E2M1x2"]["lanes"]
        by_recipe = {}
        for q, row in report["rungs"].items():
            q = int(q)
            lane = next(name for name, spec in lanes.items() if canonical_json(spec["recipe"]) == canonical_json(row["recipe"]))
            bits = exact_bits(grid, q, sample_rows, sample_cols, WireRecipe.from_config(row["recipe"]))
            require(row["arity"] == report.get("arity", grid.arity) == grid.arity and row["device"] == "cpu"
                    and row["source_kind"] == "actual_sampled_expert_weights"
                    and row["measurement_status"] == "measured"
                    and len(row["samples"]) == len(population)
                    and {s["tensor"]: s["source_sha256"] for s in row["samples"]} == population
                    and all(s["exact_bytes"] * 8 == bits and s["accounted_bits"] == rational(bits)
                            for s in row["samples"]),
                    f"{kind} q{q} sampled quality")
            by_recipe.setdefault(lane, []).append(q)
        quality[kind] = {"input": str(file),
                         "rungs_by_lane": {lane: compress_rungs(qs) for lane, qs in by_recipe.items()},
                         "population_sha256": json_digest(population)}
    flash_quality = Path("d41-t4-quality-flash-20261007/quality-t4.json")
    flash = read(flash_quality)
    quality["window_legacy"] = {"input": str(flash_quality), "rungs": sorted(map(int, flash["rungs"])),
                                "status": "unscoped", "reason": "The receipt does not bind the producer and structure."}
    fused_inventory = Path("t4-fused-lane-20261007/exclusive-timing-inventory.json")
    fused = read(fused_inventory)
    legacy = {str(row["rung"]): sorted(m["cell_id"] for m in row["measurements"])
              for row in old["rungs"] if row["measurements"] and row["anomaly_flags"]}
    keys = manifest["producer_timing"]["case_keys"]
    cost_per_cell = max(r["elapsed_seconds"] / len(r["cells"]) for r in evidence.values())
    estimate = cost_per_cell * len(keys) / 60
    return {"schema": "tessera.t4_retained_evidence_plan.v1",
            "coverage_sha256": json_digest(manifest),
            "input_sha256": inputs, "corrected_build_id": build_id,
            "reusable_historical_timing": evidence, "historical_timing_count": timing_count,
            "published_performance_only": admitted,
            "anomalous_old_build_cells": legacy,
            "failed_old_build_actions": {str(f["q256"]): {"forward_only_cells": [
                f"routed:gate_up:M{cell.split(':')[0]}" for cell in f["timed_forward_cells"]],
                "status": "failed", "shape": f["shape"], "scope": "Reader boundary failure. No paired run completed."}
                for f in failures["failures"]},
            "historical_cpu_weight_sse": quality,
            "other_window_timing": {
                "input": str(fused_inventory), "rungs": sorted(a["q256"] for a in fused["actions"]),
                "status": "missing", "reason": fused["source_equivalence"],
                "scope": "Historical random routing and different dense projections. No common measured build.",
            },
            "defaults": {
                "out_of_lane_domain": "unsupported", "historical_tcq_mixed": "unsupported",
                "recorded_dense_window": "unsupported", "served_window": "missing",
                "unmatched_historical_tcq": "missing", "different_source_or_loaded_build": "missing",
            },
            "sweep": {"D49_gpu_minutes_proxy": estimate,
                      "missing_D49": {"lane": "served_window", "case_count": len(keys), "case_keys_sha256": json_digest(keys)},
                      "estimate_basis": "Slowest retained TCQ wall seconds per measured cell, multiplied by the producer timing case count.",
                      "estimate_limit": "The proxy covers the listed D49 keys only. Use a pilot to price L14 timing and separate qualification work.",
                      "timeout_seconds_per_job": 1800, "max_attempts": 1, "priority": 0,
                      "ceo_approval_above_gpu_minutes": 120,
                      "ready": False, "reason": "W2 must bind the production build, timing scope and pilot duration."}}


def compress_rungs(rungs):
    ranges = []
    for rung in sorted(rungs):
        if ranges and rung == ranges[-1][1] + 1:
            ranges[-1][1] = rung
        else:
            ranges.append([rung, rung])
    return ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-coverage", metavar="RETAINED_ROOT")
    mode.add_argument("--check-coverage", metavar="RETAINED_ROOT")
    args = parser.parse_args()
    manifest = coverage_manifest()
    plan = retained_evidence_plan(args.freeze_coverage or args.check_coverage, manifest)
    for name, artifact in (("coverage.json", manifest), ("reuse-plan.json", plan)):
        path = Path(args.out) / name
        if args.freeze_coverage:
            write_frozen(path, artifact)
        elif canonical_json(read_frozen_json(read_regular(path))) != canonical_json(artifact):
            raise ValueError(f"frozen coverage artifact differs: {name}")


if __name__ == "__main__":
    main()
