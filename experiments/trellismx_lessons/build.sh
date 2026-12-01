#!/bin/bash
set -eu
study=$(dirname "$(realpath "$0")")
source_file=$study/../../src/tessera/serving/csrc/regdirect_routed.cu
sed -n '/^namespace {/,/^void launch_decode/{ /^void launch_decode/d; p; }' "$source_file" | head -n -1 > mainloop.cuh
patch --fuzz=0 mainloop.cuh "$study/mainloop.patch"
for rate in 2 3 4; do
  pids=()
  for proc in 0 1; do
    (
      name=r${rate}p${proc}
      nvcc -arch=sm_121 -std=c++17 -O3 -lineinfo -DRATE="$rate" -DPROC="$proc" -I. \
        -Xcompiler=-fPIC -Xptxas=-v -shared "$study/bench.cu" -o "$name.so" 2> "$OUT/$name.ptxas"
      cuobjdump --dump-sass "$name.so" | awk '/Function :/ {fn=$NF} /LDS.U8/ {lds[fn]++} /[HQ]MMA/ {mma[fn]++} END {for (f in mma) print f, lds[f]+0, mma[f]}' > "$OUT/$name.sass"
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
done
