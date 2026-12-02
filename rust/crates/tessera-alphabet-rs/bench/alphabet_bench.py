"""Before/after benchmark of tessera.alphabet: one fresh process per workload and repeat.

    python alphabet_bench.py --python PY --arm master=TREE --arm off=TREE --arm on=TREE:LIB \
        --reps 5 --out results.json

An arm is a source tree, and for the engine arm the cdylib that ``TESSERA_ALPHABET_RS`` names.
Each child reports its own workload wall time; the parent reads the child's CPU time
(user + system) and peak RSS from ``os.wait4``. Medians over ``--reps`` go to ``--out``.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

WORKLOADS = {
    "import": "",
    "forest_default": """
for grid in (a.E2M1_GRID, a.tuple_grid(a.E2M1_GRID, 2), a.E4M3_GRID):
    for rate in range(1, grid.rate_cap + 1):
        a.build_forest(rate, grid=grid)
""",
    "forest_linear_encoding": """
samples = a.GAUSSIAN_SOURCE(1 << 14, 1.0)
for grid in (a.E2M1_GRID, a.E4M3_GRID):
    for rate in range(1, grid.rate_cap + 1):
        a.build_forest(rate, samples=samples, grid=grid)
""",
    "lloyd_max_grid16": "a.lloyd_max_grid(16)",
    "grid_digest_bf16": "from dataclasses import replace\na.grid_digest(replace(a.BF16_GRID, name='bench'))",
}

CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
start = time.perf_counter()
import tessera.alphabet as a
imported = time.perf_counter()
exec(sys.argv[2])
done = time.perf_counter()
print(imported - start if sys.argv[3] == "import" else done - imported)
engine = getattr(getattr(a, "_rs", None), "LIB", None)
assert (engine is not None) == (sys.argv[4] == "on"), "the arm did not get the engine it named"
"""


def run(python, tree, lib, name):
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    if lib:
        env["TESSERA_ALPHABET_RS"] = lib
    child = subprocess.Popen([python, "-s", "-c", CHILD, os.path.join(tree, "src"), WORKLOADS[name], name,
                              "on" if lib else "off"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = child.stdout.read(), child.stderr.read()
    _, status, usage = os.wait4(child.pid, 0)
    if status:
        sys.exit(f"{name} failed: {err.decode()}")
    return {"wall_s": float(out), "cpu_s": usage.ru_utime + usage.ru_stime, "max_rss_kib": usage.ru_maxrss}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--arm", action="append", required=True, help="NAME=TREE[:LIB]")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = {}
    for arm in args.arm:
        name, _, spec = arm.partition("=")
        tree, _, lib = spec.partition(":")
        for workload in WORKLOADS:
            runs = [run(args.python, tree, lib, workload) for _ in range(args.reps)]
            results.setdefault(workload, {})[name] = {
                key: statistics.median(r[key] for r in runs) for key in runs[0]} | {"runs": runs}
            row = results[workload][name]
            print(f"{workload:24s} {name:8s} wall {row['wall_s']:9.4f}s cpu {row['cpu_s']:9.4f}s "
                  f"rss {row['max_rss_kib'] / 1024:7.1f} MiB", flush=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
