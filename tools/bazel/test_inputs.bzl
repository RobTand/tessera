"""Inputs a test reads that no static evidence names, each with its reason.

tools/bazel/build_files.py derives every other input from the source. A test
listed here reads files through a root or a table the path analysis can't
follow. The remote executor makes such a read fail rather than pass, which is
how an entry is found. Keep each entry to the files named, and the reason true.
Entries are keyed by the test file's target; its `.bytes` lane shares them.
`packages` names pip packages from tools/bazel/requirements.txt that only the
torch-lane target installs. `rust` names the rust/crates engines the test
loads: it gets //tools/bazel:rust_bins, and tools/bazel/runtime.py sets the
variables that select those engines.
"""

_CONSTRUCTION_T8 = "//:docs/measurements/construction/2026-10-07/glm53-flash-4layer-selected-t8.json"
_CONSTRUCTION_REASON = "experiments/t8r_speed/bench_dense_module.py reads this construction record through os.path.join over a root computed at run time."

_PRISMAQUANT = "it reads PrismaQuant, pinned in tools/ci/gate_prismaquant_requirements.txt; its own dependencies are heavy, so only the tests that read it carry it."

_RUST = "It loads the engine of this crate, which the gate builds from rust/crates."

_EVIDENCE_INPUT = "//src/tessera:_dev/source_dependencies"
_EVIDENCE_REASON = "The test runs tools/bazel/evidence.py, which imports tessera._dev.source_dependencies."

_QWEN4_V81_ROOT = "//:docs/measurements/census/qwen4-35b-a3b-v81"
_QWEN4_V81_FILES = ["census.json", "census-trace.json", "config.json", "smoke.json", "prefix-logits.json"]
_QWEN4_V83_ROOT = "//:docs/measurements/census/qwen4-35b-a3b-v83"
_QWEN4_LADDER_ARMS = ["bf16-ladder", "e4m3-t2-ladder", "e2m1-t2-ladder"]
_QWEN4_V83_HEAD_ARMS = ["bf16-lm-head", "e4m3-t2-lm-head", "e2m1-t2-lm-head"]

TEST_INPUTS = {
    "//tests:test_no_tautological_tests": struct(
        data = ["//tests:files", "//tests:BUILD.bazel"],
        reason = "The static guard uses the generated BUILD inventory to verify the Python files in runfiles.",
    ),
    "//tests:test_activation_attestation": struct(
        data = ["//experiments:attest_activation_quantizer.py"],
        reason = "The historical activation receipt supplies the generator path that the test checks.",
    ),
    "//tests:test_img_n_v70_census": struct(
        data = [
            "//experiments:results/glm53_img_n_v70_scope.json",
            "//experiments:results/glm53_img_n_v70_tp2_census.json",
            "//experiments:results/glm53_img_n_v70_config.json",
        ],
        reason = "The scope file binds the exact IMG-N census and config.",
    ),
    "//tests:test_glm_requalification_v68": struct(
        data = [
            "//experiments:results/glm53_requal_v68_scope.json",
            "//experiments:results/glm53_requal_v68_e2m1_census.json",
            "//experiments:results/glm53_requal_v68_e2m1_config.json",
            "//experiments:results/glm53_requal_v68_bf16_census.json",
            "//experiments:results/glm53_requal_v68_bf16_config.json",
        ],
        reason = "The scope manifest names the exact v68 receipts and configs at run time.",
    ),
    "//tests:test_qwen4_v81_replay": struct(
        data = [
            "%s/row-%d/%s" % (_QWEN4_V81_ROOT, row, file)
            for row in range(1, 8)
            for file in _QWEN4_V81_FILES
            if file != "prefix-logits.json" or row in (1, 2, 4)
        ],
        reason = "The test reads the files named by the seven measured rows in the scope manifest.",
    ),
    "//tests:test_qwen4_v83_replay": struct(
        data = [
            "%s/%s/%s" % (_QWEN4_V83_ROOT, arm, file)
            for arm in _QWEN4_LADDER_ARMS
            for file in ("census.json", "census-trace.json", "config.json")
        ] + [
            "%s/%s/%s" % (_QWEN4_V83_ROOT, arm, file)
            for arm in _QWEN4_V83_HEAD_ARMS
            for file in ("lm_head_receipt.json", "route-decode.json", "route-batch.json", "config.json")
        ],
        reason = "The test reads the v83 multi-rung census arms and ParallelLMHead receipts named by the v83 scope manifest.",
    ),
    "//tests:test_qwen4_v87_replay": struct(
        data = [
            "//:files/docs/measurements/census/qwen4-35b-a3b-v87",
            "//:docs/measurements/construction/qwen4-35b-a3b-a9f987fd.json",
            "//:docs/measurements/construction/qwen4-35b-a3b-mtp-a9f987fd.json",
        ],
        reason = "The scope names the ladder, ParallelLMHead, and construction receipt files at run time.",
    ),
    "//tests:test_qwen4_v88_replay": struct(
        data = [
            "//:files/docs/measurements/census/qwen4-35b-a3b-v88",
            "//:docs/measurements/construction/qwen4-35b-a3b-bb9a79c4.json",
            "//:docs/measurements/construction/qwen4-35b-a3b-mtp-bb9a79c4.json",
        ],
        reason = "The scope names the v88 ladder, ParallelLMHead, and construction receipt files at run time.",
    ),
    "//tests:test_qwen4_v89_replay": struct(
        data = [
            "//:files/docs/measurements/census/qwen4-35b-a3b-v89",
            "//:docs/measurements/construction/qwen4-35b-a3b-008bfe7b.json",
            "//:docs/measurements/construction/qwen4-35b-a3b-mtp-008bfe7b.json",
        ],
        reason = "The scope names the v89 ladder, ParallelLMHead, and construction receipt files at run time.",
    ),
    "//tests:test_qwen4_v91rc_replay": struct(
        data = [
            "//:docs/measurements/census/qwen4-35b-a3b-v91rc/scope.json",
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v91rc/%s/%s" % (arm, file)
            for arm in ("bf16-ladder", "e4m3-dense-ladder")
            for file in ("census-trace.json", "census.json", "config.json")
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v91rc/bf16-lm-head/%s" % file
            for file in ("config.json", "lm_head_receipt.json", "route-batch.json", "route-decode.json")
        ] + [
            "//:docs/measurements/construction/qwen4-35b-a3b-593d0337.json",
            "//:docs/measurements/construction/qwen4-35b-a3b-mtp-593d0337.json",
        ],
        reason = "The scope names the v91 staging RC ladder, ParallelLMHead, and construction receipt files at run time.",
    ),
    "//tests:test_route_census_module_space": struct(
        data = [
            "%s/row-%d/%s" % (_QWEN4_V81_ROOT, row, file)
            for row in range(1, 8)
            for file in ("census.json", "config.json")
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v%d/scope.json" % version
            for version in (83, 87, 88, 89)
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v%d/%s/%s" % (version, arm, file)
            for version in (83, 87, 88, 89)
            for arm in _QWEN4_LADDER_ARMS + (["e4m3-t1-ladder"] if version >= 88 else [])
            for file in ("census.json", "config.json")
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v91rc/scope.json",
        ] + [
            "//:docs/measurements/census/qwen4-35b-a3b-v91rc/%s/%s" % (arm, file)
            for arm in ("bf16-ladder", "e4m3-dense-ladder")
            for file in ("census.json", "config.json")
        ],
        reason = "Each Qwen4 scope names the rows or ladder arms whose census and config the test reads.",
    ),
    "//tests:test_projection": struct(
        data = ["//tests:data/legacy/bf16-1024-window-channel-256c.tessera"],
        reason = "the child decoder reads this fixture through its computed legacy directory.",
    ),
    "//tests:test_regdirect_run_sh": struct(
        data = ["//experiments:runtime_image.sh", "//tools:_flux_gpu_jobspec"],
        reason = "regdirect_stage1/run.sh sources runtime_image.sh and executes the GPU launcher through the checkout argument; the launcher library includes its Python dependencies.",
    ),
    "//tests:test_gpu_foreground_wrappers": struct(
        data = ["//experiments:routed_fused_tests.sh"],
        reason = "regdirect_stage1/run_pytest.sh launches routed_fused_tests.sh through the checkout argument passed by the test.",
    ),
    "//tests:test_gpu_podman_launcher": struct(
        data = ["//experiments:t4_code/fp4_arithmetic_attest.py"],
        reason = "run_in_image.sh checks the script named by the test's bare filename under the checkout argument; the controlled container does not execute it.",
    ),
    "//tests:test_bazel_full_shards": struct(
        data = ["//tests:BUILD.bazel"],
        reason = "The shard balance test reads test target declarations. The generator excludes BUILD files from inferred inputs.",
    ),
    "//tests:test_bazel_gate": struct(
        data = ["//tools/bazel:BUILD.bazel"],
        reason = "the pool contract reads the handwritten platform BUILD file; BUILD files are excluded from inferred source inputs.",
    ),
    "//tests:test_seeded_breaks": struct(
        data = ["//tests:BUILD.bazel"],
        reason = "the exact-label contract reads the generated test target declarations; BUILD files are excluded from inferred source inputs.",
    ),
    "//tests:test_bazel_build": struct(data = [_EVIDENCE_INPUT], reason = _EVIDENCE_REASON),
    "//tests:test_graph_impact": struct(data = [_EVIDENCE_INPUT], reason = _EVIDENCE_REASON),
    "//tests:test_graph_rs": struct(data = [_EVIDENCE_INPUT], rust = ["tessera-graph-rs"], reason = _EVIDENCE_REASON + " " + _RUST),
    "//tests:test_alphabet_rs_loader": struct(data = [], rust = ["tessera-alphabet-rs"], reason = _RUST),
    "//tests:test_alphabet_rs_parity": struct(data = [], rust = ["tessera-alphabet-rs"], reason = _RUST),
    "//tests:test_source_dependencies": struct(data = [], rust = ["tessera-srcdeps-rs"], reason = _RUST),
    "//tests:test_platform_wheel": struct(data = [], rust = ["tessera-wire-rs", "tessera-alphabet-rs"], reason = _RUST),
    "//tests:test_kernel_shape_guards": struct(data = [_EVIDENCE_INPUT], reason = _EVIDENCE_REASON),
    "//tests:test_standalone_boundary": struct(
        data = ["//src/tessera:files"],
        reason = "scan() reads every module under src/tessera through the root its caller passes (default the repository root).",
    ),
    "//tests:test_import_direction": struct(
        data = ["//src/tessera:files"],
        reason = "the Layer 1/Layer 2 boundary check scans every module under src/tessera through the root its caller passes (default the repository root).",
    ),
    "//tests:test_native_moe_glm_owner": struct(data = [], packages = ["prismaquant"], reason = _PRISMAQUANT),
    "//tests:test_ig790_verify": struct(data = [], packages = ["prismaquant"], reason = _PRISMAQUANT),
    "//tests:test_uniform_control": struct(data = [], packages = ["prismaquant"], reason = _PRISMAQUANT),
    "//tests:test_bench_kda_geometry": struct(data = [_CONSTRUCTION_T8], reason = _CONSTRUCTION_REASON),
    "//tests:test_bench_kda_timing_scope": struct(data = [_CONSTRUCTION_T8], reason = _CONSTRUCTION_REASON),
    "//tests:test_export_attention_owners": struct(data = [_CONSTRUCTION_T8], reason = _CONSTRUCTION_REASON),
    "//tests:test_serving_construction": struct(data = [_CONSTRUCTION_T8], reason = _CONSTRUCTION_REASON),
    "//tests:test_collection_probe": struct(
        data = ["//tests:test_hardware_byte_grid_lib"],
        reason = "it runs pytest on test_hardware_byte_grid.py by bare file name in a child process.",
    ),
    "//tests:test_contract_versions_block": struct(
        data = ["//src/tessera:runtime_contract_paths"],
        reason = "it checks that every repository path runtime_contract.json names, in prose too, exists.",
    ),
    "//tests:test_cell_evidence": struct(
        data = ["//src/tessera:runtime_contract_paths"],
        reason = "The test checks the evidence receipt paths in the runtime contract.",
    ),
    "//tests:test_serving_contract": struct(
        data = ["//src/tessera:runtime_contract_paths"],
        reason = "it checks that the receipts runtime_contract.json names exist.",
    ),
    "//tests:test_kda_bank_verifier": struct(
        data = ["//experiments:mhc/mhc_probe.py", "//experiments:kda/conv_progress.py"],
        reason = "experiments/kda/conv_gate.py digests SOURCE_OWNERS, paths relative to experiments/.",
    ),
    "//tests:test_kda_probe_gate": struct(
        data = ["//experiments:mhc/mhc_probe.py", "//experiments:kda/conv_progress.py"],
        reason = "experiments/kda/conv_gate.py digests SOURCE_OWNERS, paths relative to experiments/.",
    ),
    "//tests:test_native_operator_receipt": struct(
        data = ["//experiments:csrc/native_operator_resources.cpp"],
        reason = "it hashes the collector source through a root the fixture passes.",
    ),
    "//tests:test_native_operator_resources": struct(
        data = ["//tests:fixtures/native_operator_resource_qualification.json"],
        reason = "a helper receives the fixture path as an argument.",
    ),
    "//tests:test_rung_allowability_structure_spec": struct(
        data = [
            "//experiments:t8r_speed/structure_spec_glm53_tp2.json",
            "//tests:files/fixtures/d41_structure_spec_harvest",
            "//:docs/schema/allowable-rung-table.v2.schema.json",
            "//:docs/schema/index.v2.schema.json",
        ],
        reason = "it joins fixture and schema names onto directories computed with os.path.dirname chains, and the table tool globs the harvest root it is given.",
    ),
    "//tests:test_tp2_run_plan_bootstrap_env": struct(
        data = ["//experiments:resource_bootstrap/sitecustomize.py"],
        reason = "a child interpreter imports sitecustomize from the bootstrap directory the launcher puts on PYTHONPATH.",
    ),
    "//tests:test_doc_scope_69": struct(
        data = ["//src/tessera:%s.py" % name for name in (
            "compensate", "container", "decode", "encode", "export", "footprint",
            "kernel_window", "kernel_window_gemv", "wire",
        )],
        reason = "it checks that each file README's layout block names exists under src/tessera.",
    ),
    "//tests:test_serving_native_ops_presence": struct(
        data = ["//src/tessera:serving/fp8_route", "//src/tessera:serving/nvfp4_route"],
        reason = "_import_closure reads the source of each route it names by dotted name, and of every module those import; the libraries carry those files.",
    ),
    "//tests:test_vllm_stub_cohort_isolation": struct(
        data = ["//experiments:t8r_speed/bench_t8r", "//tests:serving_dispatch_support", "//tests:serving_moe_dispatch_support", "//tests:vllm_stub_support"],
        reason = "The child interpreter loads bench_t8r.py by path. The library supplies the script and its piece_major_protocol import. The child also loads the dispatch fixtures by name and uses vllm_stub_support to check the restored bindings.",
    ),
}
