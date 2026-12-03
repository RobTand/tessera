#!/usr/bin/env bash
# Run a command for tessera-srcdeps-rs on the x86_64 Flux worker, on a fixed commit.
# Usage: flux.sh LABEL [COMMAND ...]   (CORES, MEM, WALL, REV override the defaults)
# The command runs in a clean detached checkout; $SRCDEPS_RS names the release binary.
set -euo pipefail
if [[ -n ${FLUX_JOB_ID:-} ]]; then
    repo=$1 rev=$2 cores=$3
    shift 3
    scratch=/var/tmp/flux-vanilla/$FLUX_JOB_ID
    mkdir -m 700 "$scratch"
    cleanup() {
        rc=$?
        trap - EXIT
        cd /
        rm -rf -- "$scratch" || rc=1
        test ! -e "$scratch" || rc=1
        echo "$rc" > "$OUT/payload-exit-code.txt"
        exit "$rc"
    }
    trap cleanup EXIT
    trap 'exit 143' TERM
    mkdir "$scratch/tmp"
    git clone --quiet --shared --no-checkout "$repo" "$scratch/src"
    git -C "$scratch/src" checkout --quiet --detach "$rev"
    cd "$scratch/src"
    export PATH=/home/rob/.cargo/bin:/home/rob/venvs/pq-cpu312/bin:/usr/bin:/bin
    export CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup RUSTUP_AUTO_INSTALL=0
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/mnt/shared/flux-jobs/tessera-2239-target}
    export TMPDIR="$scratch/tmp" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=$cores RUST_TEST_THREADS=$cores
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export SRCDEPS_RS="$CARGO_TARGET_DIR/release/tessera-srcdeps-rs"
    echo "revision=$(git rev-parse HEAD) host=$(hostname) cores=$cores cpus=$(grep Cpus_allowed_list /proc/self/status | cut -f2)"
    echo "rustc=$(rustc --version) python=$(python -VV | tr '\n' ' ')"
    "$@"
    exit
fi
label=${1:?usage: flux.sh LABEL [COMMAND ...]}
shift
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "${REV:-HEAD}^{commit}")
out=/mnt/shared/flux-jobs/tessera-2239-$label
mkdir "$out"
cp /mnt/shared/flux-migration/INSTANCE "$out/instance.txt"
cp "$0" "$out/payload.sh"
echo "$rev" > "$out/src.commit"
read -r prefix _ < "$out/instance.txt"
export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
export FLUX_URI FLUX_F58_FORCE_ASCII=1
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
cores=${CORES:-4}
flux submit -n1 --resources-shape="slot/[core=$cores;memory=${MEM:-6}]" --requires=x86_64 \
    -t "${WALL:-30m}" --job-name="tessera-2239-$label" --cwd="$out" --input=/dev/null '--env=-*' \
    --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
    --output="$out/stdout" --error="$out/stderr" \
    /bin/bash "$out/payload.sh" "$repo" "$rev" "$cores" "$@" > "$out/jobid"
id=$(cat "$out/jobid")
echo "job=$id receipts=$out"
rc=0
flux job status --json --exception-exit-code=125 "$id" > "$out/status.json" || rc=$?
echo "$rc" > "$out/flux-exit-code.txt"
flux job eventlog "$id" > "$out/eventlog.txt"
flux job info "$id" R > "$out/R.json"
tail -n 60 "$out/stdout" "$out/stderr"
exit "$rc"
