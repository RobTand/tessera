"""tessera#702: run Qwen4-35B-A3B TP1 equality arms and keep the launch manifest of their receipt.

  qwen4_arm_driver.py RECEIPTS --eager rE1,rE2 --graph rG1 --image REPO@sha256:HEX --image-id ID
      --interface VLLM_COMMIT --model DIR --equal-script equal-508.py --max-model-len N
      --max-num-seqs N --compilation-config JSON --flux-job-id ID --window-seconds S
      [--speculative-config JSON] [--kernel-config JSON] [--build-receipt OUT [--commit SHA]]
      [-- MORE VLLM SERVE FLAGS]

Run it in the serving image, on an idle GPU. The image and its id are the launcher's facts:
the driver records them and cannot inspect them. Each arm is one ``vllm serve``. The driver
puts this checkout's ``src/`` and the observer first on the serve's PYTHONPATH, records the
digest of that ``src/``, and removes the observer's research knobs (``T508_*``, ``T695_*``)
from the serve's environment. No CPU test shows that a live serve imports that ``src/``.
The arms run one after the other inside one deadline. For each arm the driver:

1. refuses an arm name that has a directory or a manifest entry (a name is used once), and
   a ``config.json`` whose digest is not the planned one;
2. writes ``RECEIPTS/ARM/engine-args-ARM.txt``;
3. starts the serve with the tessera#702 observer and a new ``GA_DISPATCH_ATTEMPT``;
4. polls the readiness command until it exits 0;
5. runs the equality set twice (ARM, ARM-r2) and the long-context screen once (ARM-long),
   each against 127.0.0.1 with no proxy;
6. sends SIGTERM to the serve, at which the worker must publish its final dispatch snapshot;
7. refuses the arm if the serve exited before that SIGTERM or with an unclean status, if a
   dispatch snapshot is not this launch's final one, or if a graph arm did not replay every
   captured graph (the receipt's own rule);
8. adds the arm to ``RECEIPTS/manifest.json`` only when no check above refused it.

``receipt.py`` beside this file owns the launch-record grammar, and
``tessera.graph_receipt`` owns the verdict. The driver calls them and restates neither.
``--build-receipt`` builds the receipt from the arms of this invocation. Its destination is
outside RECEIPTS, and it is replaced only by a receipt for which ``graph_receipt.verify``
attests the planned scope.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tessera import graph_equality, graph_receipt  # noqa: E402
from tessera.serving.source_identity import serving_source_sha256  # noqa: E402

HOOKS = ROOT / "experiments/glm53_508_graph_qual/digest/usercustomize.py"
_spec = importlib.util.spec_from_file_location("ga702_managed_window", ROOT / "experiments/graph_attest_702/managed_window.py")
managed_window = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(managed_window)
_spec = importlib.util.spec_from_file_location("ga702_receipt", ROOT / "experiments/graph_attest_702/receipt.py")
receipt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(receipt)

MANIFEST = "manifest.json"
#: The release full_replay compilation config: no Torch trace, and FULL decode graphs.
RELEASE_COMPILATION = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}
#: At most one of these names the captured sizes. With none, the serve's own
#: tessera.serving.glm53_graphs.pin_unpadded_capture_sizes captures every decode count.
CAPTURE_SIZE_KEYS = ("cudagraph_capture_sizes", "decode_cudagraph_capture_request_sizes")
#: Rob locked the v89 compiled Qwen4 cells to one rank (2026-12-13).
TENSOR_PARALLEL_SIZE = 1
#: The Qwen4 sparse-attention threshold key of ``graph_receipt.SPARSE_THRESHOLD_KEYS``.
THRESHOLD_KEY = "indexer_budget"
#: The serve flags the driver writes itself; a pass-through flag may not repeat one.
OWNED_FLAGS = receipt._LAUNCH_SCOPE_FLAGS | {"--port", "--served-model-name"}
NOT_MEASURED = ("tensor_parallel_size above 1", "served KL against a BF16 teacher under graphs",
                "graph-versus-eager speed")
#: The observer's research knobs (digests, MoE finalize order, profiler, draft log). A release
#: serve sets none, and the receipt records none, so the serve inherits none.
OBSERVER_KNOBS = ("T508_", "T695_")
#: The exit statuses of a serve that stopped on the driver's SIGTERM: a clean return, death
#: by the signal that it raised again after its shutdown, and the shell spelling of that death.
CLEAN_STOP = (0, -signal.SIGTERM, 128 + signal.SIGTERM)
#: A TP 1 serve listens here; the readiness check and the probes go nowhere else.
LOCALHOST = "127.0.0.1"
_IMAGE_ID = re.compile(r"(?:sha256:)?[0-9a-f]{64}")
_ARM = re.compile(r"\w[\w.-]*")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compilation_refusal(config) -> str | None:
    """Why ``config`` is not the release full_replay compilation config, or None."""
    if not isinstance(config, dict) or {key: config.get(key) for key in RELEASE_COMPILATION} != RELEASE_COMPILATION:
        return f"needs {RELEASE_COMPILATION}"
    sized = sorted(config.keys() - RELEASE_COMPILATION.keys())
    if len(sized) > 1 or not set(sized) <= set(CAPTURE_SIZE_KEYS):
        return f"takes at most one of {list(CAPTURE_SIZE_KEYS)} and no other key, got {sized}"
    for key in sized:
        sizes = config[key]
        if (not isinstance(sizes, list) or not sizes or any(type(n) is not int or n < 1 for n in sizes)
                or sizes != sorted(set(sizes))):
            return f"{key} must be a sorted list of unique positive integers, got {sizes!r}"
    return None


def _config(flag: str, text: str | None) -> dict | None:
    """One JSON object option in its canonical value, or None when the option is absent."""
    if text is None:
        return None
    try:
        value = graph_equality.parse_json(text)
    except ValueError as exc:
        raise SystemExit(f"{flag}: invalid JSON ({exc})") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{flag}: expected a JSON object")
    return value


def arguments(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("receipts", type=pathlib.Path)
    ap.add_argument("--eager", default="", help="comma list of eager arm names")
    ap.add_argument("--graph", default="", help="comma list of full_replay graph arm names")
    for flag in ("--image", "--image-id", "--interface", "--model", "--compilation-config",
                 "--speculative-config", "--kernel-config", "--ready-command"):
        ap.add_argument(flag)
    ap.add_argument("--equal-script", type=pathlib.Path)
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--tensor-parallel-size", type=int, default=TENSOR_PARALLEL_SIZE)
    ap.add_argument("--flux-job-id", default=os.environ.get("FLUX_JOB_ID"))
    ap.add_argument("--window-seconds", type=float, required=True,
                    help="the one deadline of all arms, cleanup reserve included")
    ap.add_argument("--port", type=int, default=8141)
    ap.add_argument("--served-model-name", default="qwen4")
    ap.add_argument("--vllm", default="vllm", help="the vllm executable (its basename must be vllm)")
    ap.add_argument("--build-receipt", type=pathlib.Path, metavar="OUT")
    ap.add_argument("--commit", default="")
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.serve_flags = argv[cut + 1:]  # more vllm serve flags, after --
    return a


def plan(a: argparse.Namespace) -> list[tuple[str, bool, list[str], dict[str, str]]]:
    """``(arm, eager, argv, engine-args record)`` per arm, or refuse by name. Starts nothing."""
    eager, graph = (names.split(",") if names else [] for names in (a.eager, a.graph))
    arms = eager + graph
    why = (graph_receipt.names_refusal(eager, graph) if a.build_receipt or (eager and graph)
           else None if arms and len(set(arms)) == len(arms) else "name each arm once")
    if why or not all(_ARM.fullmatch(arm) for arm in arms):
        raise SystemExit(f"--eager/--graph: {why or 'an arm name is a plain basename'} (got {arms})")
    for name in ("image", "interface", "model", "flux_job_id"):
        if not receipt.named(getattr(a, name)):
            raise SystemExit(f"--{name.replace('_', '-')}: the receipt needs a value that is not blank")
    if not a.image_id or not _IMAGE_ID.fullmatch(a.image_id):
        raise SystemExit(f"--image-id: expected 64 hex digits or sha256:<64 hex>, got {a.image_id!r}")
    if a.tensor_parallel_size != TENSOR_PARALLEL_SIZE:
        raise SystemExit(f"--tensor-parallel-size: the v89 Qwen4 cells are TP {TENSOR_PARALLEL_SIZE} only, "
                         f"got {a.tensor_parallel_size}")
    if a.equal_script is None or not a.equal_script.is_file():
        raise SystemExit(f"--equal-script: {a.equal_script} is not a file")
    managed_window.positive_time(a.window_seconds, "--window-seconds")
    try:  # the bytes that are hashed are the bytes that are read
        config = (pathlib.Path(a.model) / "config.json").read_bytes()
        text = graph_equality.parse_json(config.decode())
        threshold = graph_receipt.sparse_threshold(text.get("text_config", text))
    except (AttributeError, OSError, ValueError) as exc:
        raise SystemExit(f"--model: config.json: {exc}") from exc
    if THRESHOLD_KEY not in threshold:
        raise SystemExit(f"--model: the config names {sorted(threshold)}, not Qwen4's {THRESHOLD_KEY}")
    compilation = _config("--compilation-config", a.compilation_config)
    why = compilation_refusal(compilation) if graph else (
        None if compilation is None else "an eager arm takes --enforce-eager and no compilation config")
    if why:
        raise SystemExit(f"--compilation-config: {why}")
    owned = sorted({word.partition("=")[0] for word in receipt._launch_words(a.serve_flags, "serve flags")}
                   & OWNED_FLAGS)
    if owned:
        raise SystemExit(f"serve flags: the driver writes {owned} itself")
    if a.build_receipt:
        # No directory is listed here, so the one rule that keeps the receipt off every arm's
        # evidence, of this run or another, is a destination outside RECEIPTS. os.replace replaces
        # the literal entry, so the entry is no link and both it and its target are outside.
        out, root = a.build_receipt.resolve(), a.receipts.resolve()
        entry = a.build_receipt.parent.resolve() / a.build_receipt.name
        if (a.build_receipt.is_symlink() or any(p == root or root in p.parents for p in (out, entry))
                or out.is_dir() or not entry.parent.is_dir()):
            raise SystemExit(f"--build-receipt: {a.build_receipt} must be a file outside {a.receipts}, "
                             "in a directory that exists")
    launched = manifest(a.receipts)
    used = [arm for arm in arms if arm in launched or (a.receipts / arm).exists()]
    if used:
        raise SystemExit(f"{used}: the arm directory or manifest entry exists; an arm name is used once "
                         "and its receipts are never merged with another run's")
    shared = {
        "image": a.image, "image_id": a.image_id, "interface": a.interface, "model": a.model,
        "model_config_sha256": hashlib.sha256(config).hexdigest(),
        "host": socket.gethostname(), "flux_job_id": a.flux_job_id,
        "src_sha256": serving_source_sha256(), "hooks_sha256": sha256(HOOKS),
        "equal_script_sha256": sha256(a.equal_script),
        **{key: graph_receipt.canonical(value) if value else "" for key, value in (
            ("spec_json", _config("--speculative-config", a.speculative_config)),
            ("kernel_json", _config("--kernel-config", a.kernel_config)))},
        "tessera_env": graph_receipt.canonical({k: v for k, v in os.environ.items() if k.startswith("TESSERA_")}),
        "fabric_observed": graph_receipt.NO_FABRIC,
    }
    base = [a.vllm, "serve", a.model, "--tensor-parallel-size", str(TENSOR_PARALLEL_SIZE),
            "--max-model-len", str(a.max_model_len), "--max-num-seqs", str(a.max_num_seqs),
            "--port", str(a.port), "--served-model-name", a.served_model_name, *a.serve_flags,
            *(word for flag, key in (("--kernel-config", "kernel_json"), ("--speculative-config", "spec_json"))
              if shared[key] for word in (flag, shared[key]))]
    planned = []
    for arm in arms:
        mode = (["--enforce-eager"] if arm in eager else
                ["--no-enforce-eager", "--compilation-config", graph_receipt.canonical(compilation)])
        record = {"arm": arm, "eager": str(int(arm in eager)), "serve_args": shlex.join(base + mode),
                  "compilation_json": mode[-1] if arm in graph else "",
                  "dispatch_attempt": secrets.token_hex(16), **shared}
        if any("\n" in value for value in record.values()):
            raise SystemExit(f"{arm}: a launch record value holds a newline")
        receipt.arm_scope(record, arm)  # the producer's own reader refuses what it cannot scope
        planned.append((arm, arm in eager, base + mode, record))
    return planned


def manifest(receipts: pathlib.Path) -> dict:
    path = receipts / MANIFEST
    return graph_equality.load_json_object(path) if path.exists() else {}


def record_launch(receipts: pathlib.Path, arm: str, entry: dict) -> None:
    """Add one arm to the launch manifest: one writer at a time, and the file is replaced whole."""
    path = receipts / MANIFEST
    with (receipts / f"{MANIFEST}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launched = manifest(receipts)
        if arm in launched:
            raise SystemExit(f"{arm}: {path} names this arm already")
        tmp = path.with_name(f"{MANIFEST}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**launched, arm: entry}, indent=1, sort_keys=True))
        os.replace(tmp, path)


def run_arm(a: argparse.Namespace, envelope, arm: str, eager: bool, argv: list[str], record: dict) -> None:
    """One serve from launch to a stopped process group, with its probes and dispatch evidence."""
    arm_dir, attempt = a.receipts / arm, record["dispatch_attempt"]
    envelope.remaining()  # no work time left: stop before the arm name is used
    if sha256(pathlib.Path(a.model) / "config.json") != record["model_config_sha256"]:
        raise SystemExit(f"{arm}: {a.model}/config.json changed after the plan; the receipt's scope is the "
                         "planned digest")
    arm_dir.mkdir(parents=True)  # exclusive: a second run of this name stops here
    (arm_dir / f"engine-args-{arm}.txt").write_text("".join(f"{k}={v}\n" for k, v in record.items()))
    python_path = os.pathsep.join(filter(None, [str(HOOKS.parent), str(ROOT / "src"), os.environ.get("PYTHONPATH")]))
    # Paused admission needs the development endpoints. Breakable graphs run mixed batches
    # through graphs that tessera.serving.glm53_graphs.eager_gaps did not inspect.
    serve_env = {**{k: v for k, v in os.environ.items() if not k.startswith(OBSERVER_KNOBS)},
                 "PYTHONPATH": python_path, "GA_DISPATCH_LOG": str(arm_dir / f"{arm}.dispatch"),
                 "GA_DISPATCH_ATTEMPT": attempt, "VLLM_SERVER_DEV_MODE": "1", "VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
    # An inherited T508_HOST or proxy must not send a probe or the readiness check to another server.
    local = {**os.environ, "NO_PROXY": "*", "no_proxy": "*"}
    probe_env = {**local, "T508_HOST": LOCALHOST, "T508_MODEL": a.served_model_name,
                 "T702_MAX_MODEL_LEN": str(a.max_model_len)}
    ready = shlex.split(a.ready_command) if a.ready_command else [
        sys.executable, "-c", "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)",
        f"http://{LOCALHOST}:{a.port}/v1/models"]
    state, log_path = {}, arm_dir / f"{arm}.engine.log"

    def still_serving(code=None):
        """The probes measured this serve only if it ran until the driver stopped it."""
        code = state["server"].poll() if code is None else code
        if code is not None:
            raise SystemExit(f"{arm}: the serve exited ({code}) before the driver stopped it; read {log_path}")

    def tick():
        if "stopped" in state:
            return
        still_serving()
        if envelope.run(ready, check=False, env=local, limit=math.inf).returncode:
            return
        for name, long in ((arm, "0"), (f"{arm}-r2", "0"), (f"{arm}-long", "1")):
            with (arm_dir / f"{name}.eq.txt").open("w") as out:
                envelope.run([sys.executable, str(a.equal_script), str(a.port), str(arm_dir), name],
                             env={**probe_env, "T702_LONG": long}, stdout=out, tick=still_serving, limit=math.inf)
            still_serving()  # a pass that ended is evidence only of a serve that outlived it
        state["server"].send_signal(signal.SIGTERM)
        state["stopped"] = True

    with log_path.open("w") as log:
        served = envelope.run(argv, check=False, env=serve_env, stdout=log, tick=tick,
                              started=lambda process: state.update(server=process), limit=math.inf)
    if "stopped" not in state:
        still_serving(served.returncode)
    if served.returncode not in CLEAN_STOP:
        raise SystemExit(f"{arm}: the serve exited ({served.returncode}) after SIGTERM; a clean stop exits "
                         f"with one of {CLEAN_STOP}; read {log_path}")
    # Both roles: the snapshot is this launch's, and the worker published it at its shutdown.
    graph = receipt.graph_record(arm_dir, arm, TENSOR_PARALLEL_SIZE, dispatch_attempt=attempt)
    if any(process["final"] is not True for process in graph["processes"]):
        raise SystemExit(f"{arm}: a dispatch snapshot is not final: its worker did not shut down cleanly")
    if not eager and not graph_receipt.replayed_everything(graph, TENSOR_PARALLEL_SIZE, attempt):
        raise SystemExit(f"{arm}: the final dispatch snapshot does not show a replay of every captured "
                         "FULL graph (graph_receipt.replayed_everything)")
    # Only an arm that passed every check above is evidence; its directory keeps a refused name used.
    record_launch(a.receipts, arm, {"flux_job_id": a.flux_job_id, "dispatch_attempt": attempt})


def build_receipt(a: argparse.Namespace, planned) -> int:
    """Run the real producer on this invocation's arms; 0 iff the receipt attests the launched scope.

    The producer writes beside the destination. Only a verified receipt replaces the destination.
    """
    names = {role: ",".join(arm for arm, eager, _, _ in planned if eager is (role == "--eager"))
             for role in ("--eager", "--graph")}
    record, out = planned[0][3], a.build_receipt
    spec = json.loads(record["spec_json"] or "null")
    # The planned digest, never a new read. receipt.py refuses a config.json that changed after a
    # launch; this scope holds the same rule for the receipt that it wrote.
    serve = {"image": a.image, "model_config_sha256": record["model_config_sha256"],
             "tessera_src_sha256": record["src_sha256"],
             "compilation_config": json.loads(next(r["compilation_json"] for _, eager, _, r in planned if not eager)),
             "speculative_tokens": spec["num_speculative_tokens"] if spec else 0,
             "max_model_len": a.max_model_len, "max_num_seqs": a.max_num_seqs,
             "tensor_parallel_size": TENSOR_PARALLEL_SIZE, "fabric": graph_receipt.NO_FABRIC}
    unpublished = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        with tempfile.TemporaryDirectory(prefix="ga702-") as scratch:  # the producer's flat directory
            done = subprocess.run(
                [sys.executable, receipt.__file__, str(a.receipts), str(a.receipts / MANIFEST), str(unpublished),
                 *(word for pair in names.items() for word in pair), "--interface", a.interface, "--image", a.image,
                 "--commit", a.commit, *(w for text in NOT_MEASURED for w in ("--not-measured", text))],
                env={**os.environ, "TMPDIR": scratch})
        if done.returncode:
            return done.returncode
        why = graph_receipt.verify(graph_equality.load_json_object(unpublished), serve)
        if why:
            raise SystemExit(f"{out}: not published: {why}")
        os.replace(unpublished, out)
    finally:
        unpublished.unlink(missing_ok=True)
    return 0


def main(argv=None) -> int:
    a = arguments(argv)
    planned = plan(a)
    envelope = managed_window.Envelope(time.time() + a.window_seconds)
    for arm, eager, serve_argv, record in planned:
        run_arm(a, envelope, arm, eager, serve_argv, record)
    return build_receipt(a, planned) if a.build_receipt else 0


if __name__ == "__main__":
    raise SystemExit(main())
