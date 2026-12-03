#!/bin/bash
# Before/after cost of the full-repository scan (the directory-read census).
# Run inside flux.sh: BASE=<commit> RUNS=<n> flux.sh LABEL bash rust/crates/tessera-srcdeps-rs/bench.sh
# Arms: the census on BASE (before), on this commit without and with the Rust
# port, and the Rust binary alone on the same request at 1 and at all CPUs.
set -euo pipefail
(cd rust/crates/tessera-srcdeps-rs && cargo build --release --locked -q)
git clone --quiet --shared --no-checkout . "$TMPDIR/base"
git -C "$TMPDIR/base" checkout --quiet --detach "${BASE:?}"
census='import sys; sys.path[:0] = ["src", "tests"]; import test_directory_read_census as c
r = c._unnamed_directory_reads(c.ROOT); print("census modules=%d sites=%d" % (len(r), sum(map(len, r.values()))))'
cpus=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')
python - "$TMPDIR" "$cpus" <<'PY'
import json, sys
from pathlib import Path
sys.path[:0] = ["src", "tests"]
import test_directory_read_census as c
modules, spellings = c._repository_modules(c.ROOT)
for jobs in (1, int(sys.argv[2])):
    request = {"version": 1, "mode": "scan", "root": str(c.ROOT), "jobs": jobs,
               "files": [[str(p), m] for p, m in modules.items()],
               "spellings": {n: [str(p) for p in ps] for n, ps in spellings.items()}}
    Path(sys.argv[1], f"request-{jobs}.json").write_text(json.dumps(request))
print("files", len(modules))
PY
measure() {
    local arm=$1
    shift
    /usr/bin/time -f "$arm wall_s=%e user_s=%U sys_s=%S maxrss_kb=%M" "$@" > "$TMPDIR/out" 2> "$TMPDIR/err" || { cat "$TMPDIR/err"; exit 1; }
    grep "^census " "$TMPDIR/out" || sha256sum < "$TMPDIR/out" | sed "s/^/$arm reply_sha256=/"
    tail -n 1 "$TMPDIR/err"
}
for run in $(seq "${RUNS:-5}"); do
    echo "--- run $run"
    (cd "$TMPDIR/base" && measure base-python env -u TESSERA_SRCDEPS_RS python -c "$census")
    measure branch-python env -u TESSERA_SRCDEPS_RS python -c "$census"
    measure branch-rust env TESSERA_SRCDEPS_RS="$SRCDEPS_RS" python -c "$census"
    measure binary-jobs1 "$SRCDEPS_RS" < "$TMPDIR/request-1.json"
    measure "binary-jobs$cpus" "$SRCDEPS_RS" < "$TMPDIR/request-$cpus.json"
done
