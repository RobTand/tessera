"""Paths that force the Bazel gate to run every test."""
from fnmatch import fnmatch

# A change to any of these can move every target: test everything. Patterns
# without '/' name root files. Other workflows are ordinary inputs.
FALLBACK = [
    'MODULE.bazel', 'MODULE.bazel.lock', '.bazelrc', '.bazelversion', '.bazelignore', 'BUILD.bazel',
    'tools/bazel/*', '.github/workflows/gate.yml', 'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py',
    'tools/ci/full_shard_plan.py', 'tests/conftest.py',
]

# bazel-diff can select the rules whose declared test inputs changed.
IMPACT_INPUTS = ['tools/bazel/test_inputs.bzl']


def fallback_files(changed):
    return sorted(path for path in changed if path not in IMPACT_INPUTS
                  and any(fnmatch(path, pattern) if '/' in pattern else path == pattern for pattern in FALLBACK))
