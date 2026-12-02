#!/bin/bash
# Run inside IMG-N with kl_tool.py and kl_estimator.py in KL_TOOLS.
set -euo pipefail
model=$1
role=$2
mode=$3
out=$4
here=$(cd "$(dirname "$0")" && pwd)
teacher=/mnt/shared/models/LFM2.5-8B-A1B-BF16
corpus=/mnt/shared/tessera-kl/corpus_n8_s512.json
extra=()
case "$mode" in eager) extra+=(--enforce-eager);; graph) ;; *) exit 2;; esac
role_args=(--role student)
if [[ "$role" == teacher ]]; then role_args=(--role teacher --teacher-label BF16); fi
# Rebuild the token contract on the same WikiText source with LFM's tokenizer.
text=$(python3 - "$corpus" <<'PY'
import hashlib,json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_bytes())
p=Path(c['source_text'])
assert hashlib.sha256(p.read_bytes()).hexdigest()==c['source_sha256']
print(p)
PY
)
python3 "$KL_TOOLS/kl_tool.py" corpus --text "$text" --tokenizer "$teacher" --local-files-only --out "$out/corpus.json"
server_env=()
counter_sock=""
if [[ -n "${TESSERA_EXP_NVFP4_TERMS:-}" ]]; then
  counter_sock="${TMPDIR:-/tmp}/tessera-counter-$$.sock"
  server_env+=(
    PYTHONPATH="$here/vllm_worker:$PYTHONPATH"
    TESSERA_EXP_COUNTER_SOCK="$counter_sock"
    TESSERA_EXP_COUNTER_FINAL="$out/gpu-counters-final.json"
  )
fi
env "${server_env[@]}" vllm serve "$model" --host 127.0.0.1 --port 8300 --served-model-name eval \
  --max-model-len 1024 --max-num-batched-tokens 512 --max-num-seqs 4 --gpu-memory-utilization .35 \
  --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20 "${extra[@]}" >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
until curl -sf http://127.0.0.1:8300/health >/dev/null; do kill -0 "$pid" || { wait "$pid"; exit 1; }; sleep 2; done
if [[ -n "$counter_sock" ]]; then
  python3 "$here/route_counts.py" snapshot "$counter_sock" "$out/counters-after-startup.json"
fi
rc=0
python3 "$here/score_live.py" "$KL_TOOLS" "$out" --model eval --url http://127.0.0.1:8300/v1/completions \
  --out "$out/decode.json" --top-k 20 --corpus-contract "$out/corpus.json" --artifact-path "$model" \
  --regime decode --decode-stride 16 --decode-prime "${role_args[@]}" || rc=$?
if [[ -n "$counter_sock" ]]; then
  python3 "$here/route_counts.py" snapshot "$counter_sock" "$out/counters-after-kl.json"
  python3 "$here/route_counts.py" verify-kl "$out" "$model" "$TESSERA_EXP_NVFP4_TERMS" > "$out/kl-counters-verified.json"
fi
python3 "$here/live_http.py" "$out/corpus.json" "$out"
if [[ -n "$counter_sock" ]]; then
  python3 "$here/route_counts.py" snapshot "$counter_sock" "$out/counters-after-http.json"
  python3 "$here/route_counts.py" verify-http "$out" "$model" "$TESSERA_EXP_NVFP4_TERMS" --min-tokens 1280 > "$out/http-counters-verified.json"
fi
exit "$rc"
