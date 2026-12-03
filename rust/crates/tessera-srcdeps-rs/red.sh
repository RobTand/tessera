#!/bin/bash
# Rule 8 RED: build three broken ports in scratch copies and run the parity tests against each.
set -u
crate=rust/crates/tessera-srcdeps-rs
mutate() {
    local name=$1 file=$2 old=$3 new=$4
    rm -rf "$TMPDIR/$name" && cp -r "$crate" "$TMPDIR/$name"
    python - "$TMPDIR/$name/src/$file" "$old" "$new" <<'PY'
import sys
path, old, new = sys.argv[1:]
text = open(path).read()
assert text.count(old) == 1, (path, old)
open(path, "w").write(text.replace(old, new))
PY
    (cd "$TMPDIR/$name" && CARGO_TARGET_DIR="$TMPDIR/target-$name" cargo build --release --locked -q 2>&1 | tail -3)
    echo "=== RED $name: $file: '$old' -> '$new'"
    TESSERA_SRCDEPS_RS="$TMPDIR/target-$name/release/tessera-srcdeps-rs" python -m pytest -q -p no:cacheprovider \
        tests/test_source_dependencies.py tests/test_directory_read_census.py -k "rust and not raises and not declines and not unreadable" \
        -n 4 --dist worksteal 2>&1 | grep -E "^(FAILED|ERROR)|passed|failed" | cut -c1-300
}
mutate skeleton main.rs 'let reply = run(&request);' 'let reply = declined(request.files.iter().map(|f| (f.0.clone(), "skeleton".to_owned())).collect());'
mutate call-order tree.rs 'let children = cat(&[&[func], &args, &keywords]);' 'let children = cat(&[&[func], &keywords, &args]);'
mutate concat scan.rs 'result.add(Val::Str(format!("{a}{b}")))' 'result.add(Val::Str(format!("{b}{a}")))'
