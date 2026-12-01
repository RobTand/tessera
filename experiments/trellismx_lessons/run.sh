#!/bin/bash
# Flux payload. Mount only the input model, capture, pinned source and output.
set -euo pipefail
repo=$OUT/repo
img=localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a
export TESSERA_CONTAINER_ENGINE=podman
export FLUX_MEMORY_GIB=16
source "$repo/experiments/runtime_image.sh"
runtime_image_require "$img"
echo "$RUNTIME_IMAGE_JSON" > "$OUT/image.json"
hostname > "$OUT/host"
model=/mnt/shared/models/GLM-5.3-Flash-BF16
capture=/mnt/shared/dq-runs/glm53-bf16-pread-capture-1469b9b-20260901/act
python3 "$repo/tools/_flux_gpu_jobspec.py" run --out "$OUT" --scratch-root /tmp/trellismx-flux -- \
  -v "$repo:/repo:ro" -v "$OUT:/results" -v "$model:$model:ro" -v "$capture:$capture:ro" \
  -e PYTHONPATH=/repo/src -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e HOME=/tessera-scratch -e OUT=/results -e TRITON_CACHE_DIR=/tessera-scratch/triton \
  -w /tessera-scratch --entrypoint /bin/bash "$img" -euc '
  export PATH=/usr/local/cuda/bin:$PATH
  study=/repo/experiments/trellismx_lessons
  bash "$study/build.sh"
  if ! python3 "$study/bench.py"; then
    compute-sanitizer --tool memcheck --print-limit 4 --kernel-name regex:rd_ --error-exitcode 1 python3 "$study/bench.py" --controls-only
    exit 1
  fi
  python3 "$study/frontier.py"
  '
