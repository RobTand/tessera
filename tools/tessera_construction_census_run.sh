#!/usr/bin/env bash
# Take a construction census inside the pinned serving image, from a snapshot
# of this tree (the snapshot is $PWD).
#
# Usage: tools/tessera_construction_census_run.sh <model-or-config-dir> <out-dir> <receipt-name.json> <image> [census arguments...]
#
# <image> is the digest reference the receipt is scoped to (an LFM census is
# taken on the EUGR image the routed_moe cells attest, not on the default
# dense pin), so it is an explicit argument: experiments/runtime_image.sh
# verifies an explicit digest reference for any repository and exports the
# declaration the tool stamps.  The model directory needs only config.json
# and the tokenizer files; nothing is read on the meta device.  The receipt lands root-owned under <out-dir>
# (the container runs as root; the tree is mounted read-only) and is copied
# into docs/measurements/construction/ by the caller, then
# tools/tessera_update_construction_block.py regenerates the contract block.
set -euo pipefail
(( $# >= 4 )) || { echo "usage: $0 <model-dir> <out-dir> <receipt.json> <image> [census arguments...]" >&2; exit 2; }
model=$1; out=$2; name=$3; image=$4
shift 4
printf -v command '%q ' python3 tools/tessera_construction_census.py /model "/census/$name" --device meta --runtime-image "$image" "$@"
export TS="$PWD" IMG="$image"
export RUNS="${RUNS:-$out/runs}" EXT="${EXT:-$out/ext}"
mkdir -p "$out" "$EXT"
printf -v receipt '%q' "/census/$name"
exec experiments/tessera_plugin_run.sh --network none \
  -v "$model":/model:ro -v "$out":/census \
  -- "$command && python3 - $receipt <<'PYTHON'
import json, sys
with open(sys.argv[1]) as handle:
    data = json.load(handle)
if 'runtime' in data:
    print('runtime', data['runtime'])
for row in data.get('linears', []):
    print(row['prefix_pattern'], row['class'], row.get('output_sizes'))
PYTHON"
