#!/usr/bin/env python3
"""Refresh the gate's file and node times from Bazel test.xml receipts.

The manifest names the tested commit and, for each test.xml, the BuildBuddy
invocation, the Bazel test label and the [index, total] shard that wrote it:

    {"commit": "<40 hex>", "runs": [{"invocation": "<id>", "label": "//tests:test_a.bytes",
                                     "shard": [1, 2], "junit": "<path to test.xml>"}]}

A refreshed file's lane time is the largest summed JUnit time over its runs;
its node times, kept for sharded runs, are the largest per node. Each refreshed
file replaces its old entries. A run that is missing a shard, holds a failed
case or names another file is refused: it is not a timing.
"""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re

from gate_evidence import cases

DURATIONS = 'tools/ci/gate_durations.json'
QUARANTINE = 'tools/ci/gate_quarantine.json'
ESTIMATOR = ('Bazel test.xml: the largest summed JUnit time of a file over its runs, every shard included; '
             'node_seconds holds the largest time of each node, for sharded runs')


def target(label):
    """(lane, file) of a generated test label: //tests:test_a.bytes is tests/test_a.py in the bytes lane."""
    match = re.fullmatch(r'//([\w/]+):(\w+)(\.bytes)?', label)
    if not match:
        raise ValueError('not a generated test label: ' + label)
    return 'bytes' if match[3] else 'torch', f'{match[1]}/{match[2]}.py'


def refresh(durations, quarantine, manifest):
    """Return durations with every file of the manifest refreshed, and the files refreshed."""
    if not re.fullmatch(r'[0-9a-f]{40}', manifest.get('commit', '')):
        raise ValueError('the manifest needs the full tested commit')
    shards = defaultdict(set)
    seconds = defaultdict(float)
    nodes = defaultdict(lambda: defaultdict(float))
    sources = defaultdict(list)
    for run in manifest['runs']:
        lane, path = target(run['label'])
        index, total = run['shard']
        key = run['invocation'], lane, path
        if not run['invocation'] or (index, total) in shards[key]:
            raise ValueError(f'{run["label"]}: no invocation, or shard {index}/{total} twice')
        shards[key].add((index, total))
        for case in cases(run['junit']):
            if case['path'] != path:
                raise ValueError(f'{run["junit"]} holds {case["path"]}, not {path}')
            if case['status'] == 'failed':
                raise ValueError(f'{case["nodeid"]} failed in {run["invocation"]}: a red run is not a timing')
            if case['nodeid'] not in quarantine[lane]:
                seconds[key] += case['seconds']
                if '::' in case['nodeid']:
                    nodes[key][case['nodeid'].removeprefix(path + '::')] += case['seconds']
        sources[lane, path].append({'invocation': run['invocation'], 'shard': [index, total],
                                    'junit_sha256': hashlib.sha256(Path(run['junit']).read_bytes()).hexdigest()})
    lanes, measured = durations['lanes'], durations.setdefault('node_seconds', {})
    refreshed = {(lane, path) for _, lane, path in shards}
    for lane, path in refreshed:
        lanes[lane][path] = 0
        measured.get(lane, {}).pop(path, None)
    for (invocation, lane, path), seen in shards.items():
        total = next(iter(seen))[1]
        if seen != {(index, total) for index in range(1, total + 1)}:
            raise ValueError(f'{invocation} {lane} {path}: shards {sorted(seen)} are not all of {total}')
        lanes[lane][path] = max(lanes[lane][path], round(seconds[invocation, lane, path], 3))
        if total > 1:
            own = measured.setdefault(lane, {}).setdefault(path, {})
            for name, value in nodes[invocation, lane, path].items():
                own[name] = max(own.get(name, 0), round(value, 3))
    bazel = durations.setdefault('bazel_source', {})
    for lane, path in refreshed:
        bazel.setdefault(lane, {})[path] = {'commit': manifest['commit'], 'runs': sources[lane, path]}
    durations['bazel_estimator'] = ESTIMATOR
    return durations, sorted(refreshed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    path = args.root / DURATIONS
    durations, refreshed = refresh(json.loads(path.read_text()),
                                   json.loads((args.root / QUARANTINE).read_text())['lanes'],
                                   json.loads(args.manifest.read_text()))
    path.write_text(json.dumps(durations, indent=2) + '\n')
    print(json.dumps({'refreshed': [f'{lane} {file}' for lane, file in refreshed]}))


if __name__ == '__main__':
    main()
