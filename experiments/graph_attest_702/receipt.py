"""tessera#702: build a ``tessera.graph_equals_eager.v2`` receipt from equality arms.

  receipt.py RECEIPTS MANIFEST OUT --eager rE1,rE2 --graph rG1,rG3 [--commit SHA]

RECEIPTS holds one directory per arm. MANIFEST maps each arm to a flux_job_id.
Each graph arm also names the launch's dispatch_attempt in the manifest and
engine arguments. The launcher passes it to every worker as GA_DISPATCH_ATTEMPT.
The historical arm and submission drivers are archived under
archive/flux-migration/R-CONTESTED/experiments/graph_attest_702; the live
manifest producer is qwen4_arm_driver.py (Qwen4-35B-A3B, TP 1). Every graph arm is judged against
the eager pool named by --eager with the tessera#508 membership predicate
(``eq-member-508.py``'s ``members``); the long-context passes (<ARM>-long)
are judged the same way and recorded as a screen. The rule, the schema and
the verdict are ``tessera.graph_receipt``'s. Exit 0 iff ``equal``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import shlex
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tessera import graph_receipt, graph_equality  # noqa: E402
from tessera.serving.build_identity import read_serve_log  # noqa: E402

QUAL = ROOT / "experiments" / "glm53_508_graph_qual"
_spec = importlib.util.spec_from_file_location("eq_member", QUAL / "eq-member-508.py")
eq_member = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eq_member)

#: The glm53_graphs inspected interface every GLM-5.3 receipt so far ran on.
GLM_INTERFACE = "nightly-20260929"

#: The observer appends the PID to the arm's configured prefix.
_DISPATCH = r"{arm}(?:\.rank(?P<rank>[0-9]+))?\.dispatch\.(?P<pid>[0-9]+)\.json"
_LAUNCH_ARGV = re.compile(r"serve_(?:args|rank[0-9]+)")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def named(value) -> bool:
    """A provenance value names something: a string with a character that is not blank."""
    return isinstance(value, str) and bool(value.strip())


def engine_args(arm_dir: pathlib.Path, arm: str) -> dict[str, str]:
    out = {}
    for line in (arm_dir / f"engine-args-{arm}.txt").read_text().splitlines():
        key, sep, value = line.partition("=")
        if _LAUNCH_ARGV.fullmatch(key.strip()):
            key = key.strip()
            if not sep:
                raise SystemExit(f"{arm}: {key} launch record requires '='")
            if key in out:
                raise SystemExit(f"{arm}: duplicate {key} launch record")
        if sep:
            out[key] = value
    return out


def graph_record(arm_dir: pathlib.Path, arm: str, tensor_parallel_size: int, *,
                 dispatch_attempt: str | None) -> dict:
    """Read the rank and process provenance before passing owner evidence to the shared gate."""
    pattern = re.compile(_DISPATCH.format(arm=re.escape(arm)))
    paths = [(p, m) for p in sorted(arm_dir.iterdir()) if (m := pattern.fullmatch(p.name))]
    ranks = {m["rank"] for _, m in paths}
    want = {None} if tensor_parallel_size == 1 else {str(r) for r in range(tensor_parallel_size)}
    if tensor_parallel_size > 1 and None in ranks:
        raise SystemExit(f"{arm}: tensor parallel workers require distinct rank-tagged dispatch prefixes")
    if ranks != want:
        have = sorted("untagged" if r is None else f"rank{r}" for r in ranks)
        need = sorted("untagged" if r is None else f"rank{r}" for r in want)
        raise SystemExit(f"{arm}: dispatch logs from {have}, need {need}")
    processes = []
    for path, found in paths:
        try:
            record = graph_equality.load_json_object(path)
        except ValueError as exc:
            raise SystemExit(f"{arm}: unreadable dispatch history ({exc})") from exc
        rank = int(found["rank"] or "0")
        pid, emitter_rank = record.get("pid"), record.get("rank")
        attempt = record.get("attempt")
        if dispatch_attempt is not None:
            if attempt != dispatch_attempt:
                raise SystemExit(f"{path}: dispatch attempt does not match the current launch")
            if type(pid) is not int or str(pid) != found["pid"]:
                raise SystemExit(f"{path}: dispatch pid {pid!r} does not match the filename")
            if type(emitter_rank) is not int or emitter_rank != rank:
                raise SystemExit(f"{path}: dispatch rank {emitter_rank!r} does not match the filename")
        processes.append({"rank": rank, "emitter_rank": emitter_rank, "pid": pid, "attempt": attempt,
                          "final": record.get("final"), "owner_evidence": record.get("owner_evidence")})
    return {"processes": processes}


def flat_dir(receipts: pathlib.Path, arms: list[str]) -> pathlib.Path:
    """eq-member reads one directory; link every named arm's files into one."""
    flat = pathlib.Path(tempfile.mkdtemp(prefix="ga702-flat-"))
    for arm in arms:
        for path in (receipts / arm).iterdir():
            target = flat / path.name
            if target.exists():
                if ".eq." in path.name and target.read_bytes() != path.read_bytes():
                    raise SystemExit(f"conflicting equality basename: {path.name}")
            else:
                target.symlink_to(path.resolve())
    return flat


def passes(runs: dict, names: list[str], pool: list[str]) -> list[dict]:
    reference = {name: runs[name] for p in pool for name in (p, f"{p}-r2") if name in runs}
    out = []
    for name in names:
        if name not in runs:
            out.append({"name": name, "members": 0, "choices": 0, "missing": True})
            continue
        target = runs[name]
        choices = sum(len(cs) for cs in target.values())
        out.append({"name": name, "members": len(eq_member.members(target, reference)),
                    "choices": choices})
    return out


#: The scope fields every arm of one receipt must share (graph_receipt.SCOPE_FIELDS minus
#: compilation_config, which is what separates a graph arm from its eager pool).
SHARED_SCOPE = tuple(f for f in graph_receipt.SCOPE_FIELDS if f != "compilation_config")
#: What else every arm must share to be one measurement, though no verify() scope names it:
#: the equality script and the runner hooks that ran, the serve flags other than the
#: execution mode, the kernel config other than the operator priority a graph arm may pin
#: (cause 1, judged by the plugin) and the Tessera env. The fabric is scope (v2).
SHARED_SETUP = ("equal_script_sha256", "hooks_sha256", "serve_flags", "kernel_config",
                "tessera_env")
#: What NCCL's banner says per fabric (archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/arm_tp2.sh records ``fabric_observed`` from both ranks).
_BANNER = {"roce": "Using network IB", "socket": "Using network Socket"}
#: The flags that are the execution mode under test, or compared on their own.
_MODE_FLAGS = {"--enforce-eager": 0, "--no-enforce-eager": 0, "--compilation-config": 1, "--kernel-config": 1}
_SCOPE_FLAGS = {"tensor_parallel_size": "--tensor-parallel-size",
                "max_model_len": "--max-model-len", "max_num_seqs": "--max-num-seqs"}
_LAUNCH_VALUE_FLAGS = {*_SCOPE_FLAGS.values(), "--compilation-config", "--kernel-config",
                       "--speculative-config", "--model"}
_LAUNCH_ALIASES = {"-tp": "--tensor-parallel-size", "-cc": "--compilation-config", "-sc": "--speculative-config"}
#: Options that move a scope value past the fields this producer reads: a launch file, the
#: speculative shorthand, another model config than the hashed one (--hf-config-path,
#: --hf-overrides), and compilation settings outside --compilation-config. vLLM dae9b505a
#: has --cudagraph-capture-sizes, --max-cudagraph-capture-size and --optimization-level
#: (-O); the last two names are not its options and are refused if a vLLM adds them.
_UNVERIFIED_SCOPE_FLAGS = {"--config", "--spec-method", "--spec-model", "--spec-tokens",
                           "--hf-config-path", "--hf-overrides", "--optimization-level",
                           "--cudagraph-capture-sizes", "--max-cudagraph-capture-size",
                           "--decode-cudagraph-capture-request-sizes", "--capture-sizes"}
_LAUNCH_SCOPE_FLAGS = _LAUNCH_VALUE_FLAGS | _MODE_FLAGS.keys() | _UNVERIFIED_SCOPE_FLAGS
_REFERENCE = re.compile(r"[a-z0-9./:_-]+@sha256:[0-9a-f]{64}")


def _flag(argv: list[str], name: str, source: str) -> str | None:
    if name not in argv:
        return None
    index = argv.index(name) + 1
    if argv.count(name) != 1 or index == len(argv):
        raise SystemExit(f"{source}: invalid {name} in the launch argv")
    return argv[index]


def _launch_words(words: list[str], source: str) -> list[str]:
    argv = []
    for word in words:
        name, separator, value = word.partition("=")
        if not name.startswith("-"):
            argv.append(word)
            continue
        base, dot, suffix = name.partition(".")
        # vLLM reads -O, -O3 and -O=3 as --optimization-level.
        base = (base.replace("_", "-") if base.startswith("--") else
                "--optimization-level" if base.startswith("-O") else _LAUNCH_ALIASES.get(base, base))
        if (base in _UNVERIFIED_SCOPE_FLAGS or (dot and base in _LAUNCH_SCOPE_FLAGS)
                or (separator and _MODE_FLAGS.get(base) == 0)
                or (base.startswith("--") and base not in _LAUNCH_SCOPE_FLAGS
                    and any(flag.startswith(base) for flag in _LAUNCH_SCOPE_FLAGS))):
            raise SystemExit(f"{source}: unverified launch option {name}")
        if separator and not dot and base in _LAUNCH_VALUE_FLAGS:
            argv.extend((base, value))
        else:
            argv.append(base + dot + suffix + separator + value)
    return argv


def _launch_records(args: dict[str, str], arm: str) -> dict[str, list[str]]:
    records = {}
    for key, command in args.items():
        if not _LAUNCH_ARGV.fullmatch(key):
            continue
        try:
            words = shlex.split(command)
        except ValueError as exc:
            raise SystemExit(f"{arm}: invalid {key} launch record ({exc})") from exc
        if not words:
            raise SystemExit(f"{arm}: empty {key} launch record")
        records[key] = _launch_words(words, f"{arm} {key}")
    return records


def compilation_from_launch(argv: list[str], recorded: str | None, arm: str, *, eager: bool):
    flag = "--compilation-config"
    value = _flag(argv, flag, arm)
    if not eager and (value is None or not recorded):
        raise SystemExit(f"{arm}: graph launch requires {flag} and compilation_json")
    try:
        launch = graph_equality.parse_json(value if value is not None else "null")
        stored = graph_equality.parse_json(recorded or "null")
    except ValueError as exc:
        raise SystemExit(f"{arm}: invalid compilation config ({exc})") from exc
    if (not eager and launch is None) or graph_receipt.canonical(launch) != graph_receipt.canonical(stored):
        raise SystemExit(f"{arm}: compilation_json disagrees with {flag} in the launch argv")
    return launch


def _speculative_config(value: str | None, source: str) -> dict | None:
    try:
        config = graph_equality.parse_json("null" if value is None else value)
    except ValueError as exc:
        raise SystemExit(f"{source}: invalid speculative config ({exc})") from exc
    if config is None or config == {}:
        return None
    tokens = config.get("num_speculative_tokens") if isinstance(config, dict) else None
    if type(tokens) is not int or tokens < 0:
        raise SystemExit(f"{source}: invalid num_speculative_tokens in speculative config")
    return config


def _command_scope(argv: list[str], args: dict[str, str], source: str, *, allow_option_fragment: bool) -> dict:
    option_fragment = allow_option_fragment and argv[0].startswith("--")
    if not option_fragment and (argv[0].rsplit("/", 1)[-1] != "vllm" or argv[1:2] != ["serve"]):
        raise SystemExit(f"{source}: expected a vllm serve command")
    scope = {}
    for field, flag in _SCOPE_FLAGS.items():
        try:
            scope[field] = int(_flag(argv, flag, source))
        except (TypeError, ValueError):
            raise SystemExit(f"{source}: {flag} requires a positive integer")
        if scope[field] < 1:
            raise SystemExit(f"{source}: {flag} requires a positive integer")
    model_flag = _flag(argv, "--model", source)
    model = args.get("model") if option_fragment else model_flag
    if not option_fragment and len(argv) > 2 and not argv[2].startswith("-"):
        model = argv[2]
    if model != args.get("model") or (model_flag is not None and model_flag != model):
        raise SystemExit(f"{source}: launch model disagrees with the recorded model")
    recorded_spec = _speculative_config(args.get("spec_json") or None, source)
    spec_flag = _flag(argv, "--speculative-config", source)
    # The archived TP1 shell driver records an option fragment and stores
    # the speculative config it appends to the actual command separately.
    spec = recorded_spec if spec_flag is None and option_fragment else _speculative_config(spec_flag, source)
    if "spec_json" in args and graph_receipt.canonical(spec) != graph_receipt.canonical(recorded_spec):
        raise SystemExit(f"{source}: --speculative-config disagrees with spec_json")
    return {**scope, "speculative_config": spec}


def _serve_flags(argv: list[str]) -> list[str]:
    out, skip = [], 0
    for word in argv:
        if skip:
            skip -= 1
        elif word in _MODE_FLAGS:
            skip = _MODE_FLAGS[word]
        else:
            out.append(word)
    return out


def arm_scope(args: dict[str, str], arm: str, legacy_scripts: dict | None = None) -> dict:
    """The scope and setup one arm MEASURED, read from what it recorded, never from a default.

    The serve values come from the argv the arm launched (``serve_args`` from the archived arm.sh,
    ``serve_rank0`` from archive/flux-migration/R-CONTESTED/experiments/graph_attest_702/arm_tp2.sh). The image is a whole digest reference: the one the
    runtime gate resolved (``image_resolved_reference``), else the digest-pinned reference the
    arm recorded. A bare ``sha256:`` digest names no image and a
    box-local image id names one box's store, so neither is ever the scope. The equality
    script is the hash the arm recorded, else the legacy provenance (read out of the arm's own
    historical producer snapshot) passed in ``legacy_scripts``.
    """
    launches = _launch_records(args, arm)
    primary = "serve_rank0" if "serve_rank0" in launches else "serve_args"
    if primary not in launches:
        raise SystemExit(f"{arm}: no serve_args or serve_rank0 launch record")
    argv = launches[primary]
    scopes = {key: _command_scope(launch, args, f"{arm} {key}", allow_option_fragment=(key == "serve_args"))
              for key, launch in launches.items()}
    values = scopes[primary]
    for key, scope in scopes.items():
        differ = [field for field in values if graph_receipt.canonical(scope[field]) != graph_receipt.canonical(values[field])]
        if differ:
            raise SystemExit(f"{arm}: {key} disagrees with {primary} in {differ}")
    spec = values.pop("speculative_config")
    missing = []
    image = args.get("image_resolved_reference") or ""
    if not _REFERENCE.fullmatch(image):
        image = args.get("image", "")
    if not _REFERENCE.fullmatch(image):
        missing.append("image (no resolved or declared repository@sha256 reference)")
    model = args.get("model")
    config = pathlib.Path(model) / "config.json" if model else None
    if config is None or not config.is_file():
        missing.append(f"model config ({model!r})")
    for key in ("src_sha256", "hooks_sha256"):
        if not args.get(key):
            missing.append(key)
    script = args.get("equal_script_sha256") or (legacy_scripts or {}).get(arm, {}).get("sha256")
    if not script:
        missing.append("equal_script_sha256 (not recorded, and no legacy provenance for this arm)")
    if missing:
        raise SystemExit(f"{arm}: the arm did not record {missing}; its scope is unknown")
    kernel = json.loads(_flag(argv, "--kernel-config", arm) or args.get("kernel_json") or "{}")
    kernel.pop("ir_op_priority", None)
    digest = sha256(config)
    # An arm that recorded the digest of the config.json it launched with attests those bytes only.
    if args.get("model_config_sha256", digest) != digest:
        raise SystemExit(f"{arm}: {config} is not the config.json that the arm launched with "
                         "(model_config_sha256)")
    return {"image": image, "model_config_sha256": digest,
            "tessera_src_sha256": args["src_sha256"],
            "speculative_tokens": spec["num_speculative_tokens"] if spec is not None else 0,
            **values,
            "equal_script_sha256": script, "hooks_sha256": args["hooks_sha256"],
            "launch_records": launches,
            "serve_flags": _serve_flags(argv), "kernel_config": kernel,
            "tessera_env": args.get("tessera_env") or None,
            "fabric": arm_fabric(args, values["tensor_parallel_size"], arm)}


def arm_fabric(args: dict, tensor_parallel_size: int, arm: str) -> str:
    """The fabric this arm reduced over: none at one rank; else what EVERY rank's NCCL banner
    reported, which must be the fabric the arm asked for. A request alone proves nothing."""
    if tensor_parallel_size == 1:
        return graph_receipt.NO_FABRIC
    requested = args.get("fabric_requested")
    ranks = dict(part.split(":", 1) for part in (args.get("fabric_observed") or "").split(";")
                 if ":" in part)
    want = {f"rank{r}" for r in range(tensor_parallel_size)}
    if requested not in _BANNER or set(ranks) != want:
        raise SystemExit(f"{arm}: fabric unknown: requested {requested!r}, banners from "
                         f"{sorted(ranks)} (need {sorted(want)})")
    if any(banner != _BANNER[requested] for banner in ranks.values()):
        raise SystemExit(f"{arm}: fabric requested {requested!r} but the NCCL banners say {ranks}")
    return requested


def one_measurement(scopes: dict[str, dict]) -> dict:
    """The shared scope and setup of every arm, or refuse naming each field they disagree on."""
    fields = (*SHARED_SCOPE, *SHARED_SETUP)
    differ = [f for f in fields
              if len({graph_receipt.canonical(s.get(f)) for s in scopes.values()}) != 1]
    if differ:
        detail = "; ".join(f"{f}: " + ", ".join(f"{a}={scopes[a].get(f)}" for a in sorted(scopes))
                           for f in differ)
        raise SystemExit(f"the arms are not one measurement, they differ in {differ} ({detail})")
    return dict(next(iter(scopes.values())))


def arm_record(receipts, manifest, runs, screens, arm, pool, legacy_scripts=None, *, eager: bool) -> dict:
    d = receipts / arm
    args = engine_args(d, arm)
    scope = arm_scope(args, arm, legacy_scripts)
    role = "eager" if eager else "graph"
    launches = scope["launch_records"]
    if args.get("eager") != str(int(eager)) or any(
            ("--enforce-eager" in launch) != eager or
            (eager and "--no-enforce-eager" in launch) for launch in launches.values()):
        raise SystemExit(f"{arm}: recorded eager mode conflicts with its declared {role} role")
    configs = {key: compilation_from_launch(launch, args.get("compilation_json"), f"{arm} {key}", eager=eager)
               for key, launch in launches.items()}
    comp = configs.get("serve_rank0", configs.get("serve_args"))
    submission = manifest.get(arm, {})
    if not named(submission.get("flux_job_id")):
        raise SystemExit(f"{arm}: the manifest names no flux_job_id for this arm")
    attempt = None if eager else submission.get("dispatch_attempt")
    if not eager and (not graph_receipt.valid_dispatch_attempt(attempt) or args.get("dispatch_attempt") != attempt):
        raise SystemExit(f"{arm}: dispatch_attempt must match the current launch manifest")
    graph = graph_record(d, arm, scope["tensor_parallel_size"], dispatch_attempt=attempt)
    log = (d / f"{arm}.engine.log").read_text(errors="replace") if (d / f"{arm}.engine.log").exists() else ""
    serve = read_serve_log(log)
    return {
        "name": arm, "arm_schema": "tessera.graph_arm.v2", "flux_job_id": submission.get("flux_job_id"), "host": args.get("host"),
        "execution": role,
        "dispatch_attempt": attempt,
        "compilation_config": comp,
        "kernel_config": json.loads(args["kernel_json"]) if args.get("kernel_json") else None,
        **{k: v for k, v in scope.items() if k in (
            "speculative_tokens", "max_model_len", "max_num_seqs", "tensor_parallel_size", "image",
            "equal_script_sha256")},
        "image_id": args.get("image_id"), "src_sha256": args.get("src_sha256"),
        "model": args.get("model"), "vllm": serve.get("vllm_version"),
        "resolved": serve.get("dispatch"), "enforce_eager": serve.get("enforce_eager"),
        "graph": graph,
        "passes": passes(runs, [arm, f"{arm}-r2"], pool),
        "screen_long": passes(screens, [f"{arm}-long"], [f"{p}-long" for p in pool]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipts", type=pathlib.Path)
    ap.add_argument("manifest", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--eager", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--not-measured", action="append", default=None, metavar="TEXT",
                    help="what this receipt does not cover, one per flag (default: the stub-B list)")
    ap.add_argument("--legacy-script-provenance", type=pathlib.Path, default=None,
                    help="JSON {arm: {sha256, source}} for arms that predate the recorded "
                         "equal_script_sha256; supply the existing historical script provenance")
    ap.add_argument("--interface", default=None,
                    help="the inspected vLLM interface the arms ran on; required unless the model "
                         "names GLM-5.3's index_topk, whose glm53_graphs interface "
                         f"{GLM_INTERFACE} is the default (Qwen4: the cell image's vLLM commit)")
    ap.add_argument("--image", default=None,
                    help="optional cross-check: refuse unless the arms measured this image")
    a = ap.parse_args()
    if a.interface is not None and not named(a.interface):
        raise SystemExit("--interface names no vLLM interface")
    manifest = graph_equality.load_json_object(a.manifest)
    eager, graph = a.eager.split(","), a.graph.split(",")
    why = graph_receipt.names_refusal(eager, graph)
    if why:
        raise SystemExit(why)
    flat = flat_dir(a.receipts, eager + graph)
    file_identities = {}
    runs = {name: graph_equality.load_arm(a.receipts / arm, name, file_identities=file_identities)
            for arm in eager + graph for name in (arm, f"{arm}-r2")}
    long_passes = [f"{arm}-long" for arm in eager + graph] + [f"{arm}-long-r2" for arm in eager]
    screens = {name: eq_member.load_arm(flat, name) for name in long_passes
               if (flat / f"{name}.eq.summary.json").exists()}
    legacy = json.loads(a.legacy_script_provenance.read_text()) if a.legacy_script_provenance else {}
    pool_records = [arm_record(a.receipts, manifest, runs, screens, e, [p for p in eager if p != e], legacy, eager=True)
                    for e in eager]
    arms = [arm_record(a.receipts, manifest, runs, screens, g, eager, legacy, eager=False) for g in graph]
    scope = one_measurement({name: arm_scope(engine_args(a.receipts / name, name), name, legacy)
                             for name in eager + graph})
    if a.image is not None and a.image != scope["image"]:
        raise SystemExit(f"the arms measured image {scope['image']}, not --image {a.image}")
    model = pool_records[0]["model"]
    config = pathlib.Path(model) / "config.json"
    text = json.loads(config.read_text())
    text = text.get("text_config", text)
    threshold = graph_receipt.sparse_threshold(text)
    key = next(iter(threshold))
    interface = a.interface or (GLM_INTERFACE if key == "index_topk" else None)
    if interface is None:
        raise SystemExit(f"a model with {key} (not GLM-5.3's index_topk) needs --interface: the "
                         "receipt must name the vLLM interface its arms ran on")
    receipt = {
        "schema": graph_receipt.SCHEMA, "issue": "tessera#702",
        "runtime": {"image": scope["image"], "fabric": scope["fabric"], "vllm": arms[0]["vllm"],
                    "interface": interface},
        "tessera": {"commit": a.commit, "src_sha256": scope["tessera_src_sha256"]},
        "model": {"path": model, "config_sha256": scope["model_config_sha256"], **threshold},
        "equality_set": {
            "name": "tessera#508", "script_sha256": scope["equal_script_sha256"], "choices_per_pass": graph_equality.CHOICES_PER_PASS,
            # Where each arm's script hash comes from: what the arm recorded, or legacy provenance.
            "script_provenance": {
                n: ("recorded by the arm" if engine_args(a.receipts / n, n).get("equal_script_sha256")
                    else legacy[n]["source"]) for n in eager + graph}},
        "eager_pool": pool_records, "arms": arms,
        "screens": {"long_context": {
            "why": f"above {key} eager is not repeat-exact (stock top-k arrival order); "
                   "membership against the eager pool's outcomes is a screen, never the verdict",
            "eager_pool": {r["name"]: r["screen_long"] for r in pool_records},
            "arms": {r["name"]: r["screen_long"] for r in arms}}},
        "not_measured": [
            # Every receipt: the > threshold class replays only under screen traffic (review #2).
            f"equality of the max_seq_len > {key} class. The long-context screen supplies "
            "replay evidence only.",
            *(a.not_measured if a.not_measured is not None else [
                "tensor_parallel_size 2", "the full GLM-5.3 artifact (u1 stub B, 8 layers)",
                "served KL against BF16 under graphs", "graph-vs-eager speed"])],
    }
    graph_receipt.finish(receipt)
    a.out.write_text(json.dumps(receipt, indent=1, sort_keys=True, allow_nan=False))
    for arm in [*pool_records, *arms]:
        print(f"{arm['name']:6s} {arm['execution']:5s} "
              + " ".join(f"{p['name']}={p['members']}/{p['choices']}" for p in arm["passes"])
              + f" long={arm['screen_long'][0]['members']}/{arm['screen_long'][0]['choices']}"
              + (f" replayed_everything={arm.get('replayed_everything')}" if arm in arms else ""))
    print("verdict:", receipt["verdict"])
    return 0 if receipt["verdict"] == "equal" else 1


if __name__ == "__main__":
    raise SystemExit(main())
