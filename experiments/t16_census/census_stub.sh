#!/usr/bin/env bash

# TP1 route census of one dense census stub on sparky, inside a Flux job.
# Uses the stock GLM-5.3 attention in the vLLM nightly image.
#
#   [CENSUS_ROOT=/abs/root] census_stub.sh NAME CHECKOUT [extra census args...]
#
# The stub is $CENSUS_ROOT/stubs/stub-NAME and the receipt lands under
# $CENSUS_ROOT/census (the default root is the T-16 coverage directory).
#
# Guards: sparky only; no TP2 window (WINDOW_ACTIVE), checked before launch;
# MemAvailable >= 16 GiB plus the serve's planned footprint (the
# --gpu-memory-utilization share of the 121.6 GiB pool); the box's serve lock,
# so no other serve runs beside it. The Podman launcher owns container lifetime.
set -uo pipefail
NAME=${1:?}; CHECKOUT=$(realpath "${2:?}"); shift 2
R=${CENSUS_ROOT:-/mnt/shared/tessera-measurements/t16-coverage-20260930}
MODEL=$R/stubs/stub-$NAME
OUT=${CENSUS_OUT:-$R/census}/$NAME-$(date -u +%Y%m%dT%H%M%SZ)
IMG=${IMG:-localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a}
UTIL=${UTIL:-0.30}
WINDOW=/home/rob/tmp/claude-campaign-20260926/tmp/u4-release/WINDOW_ACTIVE
avail_gib() { awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo; }
NEED_GIB=$(python3 -c "import math; print(16 + math.ceil($UTIL * 121.6))")
[ "$(hostname)" = sparky ] || { echo "census $NAME: sparky only"; exit 3; }
if [ -e "$WINDOW" ]; then echo "census $NAME: a TP2 window is active"; exit 3; fi
[ -f "$MODEL/config.json" ] || { echo "census $NAME: no exported stub at $MODEL"; exit 3; }
[ "$(avail_gib)" -ge "$NEED_GIB" ] || { echo "census $NAME: MemAvailable $(avail_gib) GiB < $NEED_GIB"; exit 3; }
export SERVE_LOCK_OWNER="census-$NAME" SERVE_LOCK_TIMEOUT=${SERVE_LOCK_TIMEOUT:-900}
source "$CHECKOUT/experiments/serve_lock.sh"
serve_lock_acquire || { echo "census $NAME: serve lock unavailable"; exit 3; }
mkdir -p "$OUT"
trap serve_lock_release EXIT
{ echo "name=$NAME"; echo "checkout=$CHECKOUT"; echo "head=$(git -C "$CHECKOUT" rev-parse HEAD)"
  echo "src_tree=$(git -C "$CHECKOUT" rev-parse HEAD:src)"; echo "dirty=$(git -C "$CHECKOUT" status --porcelain | wc -l)"
  echo "image=$IMG"; echo "model=$MODEL"; echo "util=$UTIL need_gib=$NEED_GIB avail_gib=$(avail_gib)"
  echo "args=$*"; echo "started=$(date -u +%FT%TZ)"; } > "$OUT/census-args.txt"
ORACLE_IMAGE="$IMG" TESSERA_SERVE_MODE=resident \
  "$CHECKOUT/experiments/routed_fused_census.sh" "$CHECKOUT" "$OUT" "$MODEL" \
  --kv-cache-dtype fp8_ds_mla --moe-backend triton \
  --kernel-config '{"enable_flashinfer_autotune": false}' --trust-remote-code \
  --gpu-memory-utilization "$UTIL" --kv-cache-memory-bytes 4294967296 --max-model-len 4096 \
  --expect-modules 21 --require-lane tessera_routed_fused_value "$@" > "$OUT/census.log" 2>&1
rc=$?
echo "rc=$rc finished=$(date -u +%FT%TZ)" >> "$OUT/census-args.txt"
echo "census $NAME rc=$rc out=$OUT"; tail -5 "$OUT/census.log"
exit $rc
