"""Paths that force the Bazel gate to run every test."""
from fnmatch import fnmatch

# A change to any of these can move every target: test everything. Patterns
# without '/' name root files. Other workflows are ordinary inputs.
FALLBACK = [
    'MODULE.bazel', 'MODULE.bazel.lock', '.bazelrc', '.bazelversion', '.bazelignore', 'BUILD.bazel',
    'tools/bazel/*', '.github/workflows/gate.yml', 'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py',
    'tools/ci/full_shards.py', 'tests/conftest.py',
]

# fnmatch's * also crosses '/', so 'tools/bazel/*' covers the whole tree. These two only add data to
# existing rules, whose hashes bazel-diff compares; the inputs check verifies the shard lists every gate.
IMPACT_INPUTS = ['tools/bazel/full_targets/*', 'tools/bazel/test_inputs.bzl']


def fallback_files(changed):
    return sorted(path for path in changed if not any(fnmatch(path, pattern) for pattern in IMPACT_INPUTS)
                  and any(fnmatch(path, pattern) if '/' in pattern else path == pattern for pattern in FALLBACK))
