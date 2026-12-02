#!/bin/bash
# Run under run_locked.sh with the source tree on PYTHONPATH.
set -eu
case "${1:-}" in
    gemv) ;;
    value|e4m3) export NVCC_PREPEND_FLAGS="-I$(dirname "$(realpath "$0")")/include" ;;
    *) echo "usage: build_window.sh gemv|value|e4m3" >&2; exit 2 ;;
esac
export NVCC_PREPEND_FLAGS="-DTORCH_INDUCTOR_CPP_WRAPPER ${NVCC_PREPEND_FLAGS:-}"
export TESSERA_FUSED_E4M3_MMA=f16
python - "$1" <<'PY'
import os
import sys
from unittest.mock import patch

from torch.utils import cpp_extension
from tessera import kernel_window_gemv, routed_fused

class PlanReady(BaseException):
    pass

def plan(build_directory, *args, **kwargs):
    raise PlanReady(build_directory)

# Let the loader write its Ninja file and release its build locks.
# Replace Python with Ninja so PyTorch and nvcc do not occupy RAM together.
try:
    with patch.object(cpp_extension, "_run_ninja_build", plan):
        if sys.argv[1] == "gemv":
            kernel_window_gemv._ext()
        else:
            routed_fused._ext(sys.argv[1])
except PlanReady as ready:
    os.execlp("ninja", "ninja", "-j1", "-C", ready.args[0])
PY
