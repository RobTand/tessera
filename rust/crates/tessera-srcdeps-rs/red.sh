#!/bin/bash
# Rule 8 RED, run inside flux.sh: each mutation must apply exactly once, and the
# two scan test files must then fail. Port mutations build a mutated copy of the
# crate; Python mutations edit the scratch checkout and are restored after.
set -euo pipefail
(cd rust/crates/tessera-srcdeps-rs && cargo build --release --locked -q)
python - <<'PY'
import os, pathlib, shutil, subprocess, sys

CRATE = pathlib.Path("rust/crates/tessera-srcdeps-rs")
SOURCE = pathlib.Path("src/tessera/_dev/source_dependencies.py")
TMP = pathlib.Path(os.environ["TMPDIR"])
PORT = [
    ("skeleton", "src/main.rs", "let reply = run(&request);",
     'let reply = declined(request.files.iter().map(|f| (f.0.clone(), "skeleton".to_owned())).collect());'),
    ("call-order", "src/tree.rs", "cat(&[&[func], &args, &keywords])", "cat(&[&[func], &keywords, &args])"),
    ("concat", "src/scan.rs", 'format!("{a}{b}")', 'format!("{b}{a}")'),
    ("no-depth-bound", "src/tree.rs", "if self.depth > MAX_DEPTH {", "if false && self.depth > MAX_DEPTH {"),
    ("bracket-off-by-one", "src/tree.rs", "if level >= MAX_BRACKETS", "if level > MAX_BRACKETS"),
    ("no-regular-file-check", "src/tree.rs", "if !meta.is_file() {", "if false && !meta.is_file() {"),
]
PYTHON = [
    ("bridge-falls-back", 'raise RuntimeError(f"{RUST_SCANNER}={binary} exited', 'return {"declined": []}  # ('),
    ("nul-pre-fix", "except (OSError, ValueError):\n            # Not a link", "except OSError:\n            # Not a link"),
    ("iterdir-pre-fix", "receiver = call.func.value if isinstance(call.func, ast.Attribute) else None",
     "receiver = call.func.value"),
]


def mutate(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"mutation does not apply once: {path}: {old!r}")
    path.write_text(text.replace(old, new))


def run_tests(name, binary):
    env = {**os.environ, "TESSERA_SRCDEPS_RS": str(binary)}
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "4", "--dist",
                             "worksteal", "tests/test_source_dependencies.py", "tests/test_directory_read_census.py"],
                            env=env, capture_output=True, text=True)
    lines = [line[:220] for line in result.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    summary = result.stdout.strip().splitlines()[-1]
    print(f"=== RED {name}: {summary}", *lines, sep="\n", flush=True)
    if result.returncode == 0:
        sys.exit(f"mutation {name} left every test green")


good = pathlib.Path(os.environ["SRCDEPS_RS"])
for name, file, old, new in PORT:
    copy = TMP / name
    shutil.copytree(CRATE, copy, ignore=shutil.ignore_patterns("target"))
    mutate(copy / file, old, new)
    subprocess.run(["cargo", "build", "--release", "--locked", "-q"], cwd=copy, check=True,
                   env={**os.environ, "CARGO_TARGET_DIR": str(TMP / f"target-{name}")})
    run_tests(name, TMP / f"target-{name}/release/tessera-srcdeps-rs")
for name, old, new in PYTHON:
    original = SOURCE.read_text()
    mutate(SOURCE, old, new)
    try:
        run_tests(name, good)
    finally:
        SOURCE.write_text(original)
PY
