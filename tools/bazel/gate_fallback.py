"""Paths that force the Bazel gate to run every test."""
from fnmatch import fnmatch

# A change to any of these can move every target: test everything. Patterns
# without '/' name root files. Other workflows are ordinary inputs. No target
# reads a crate's Cargo.toml or Cargo.lock: MODULE.bazel's crate hubs do.
FALLBACK = [
    'MODULE.bazel', 'MODULE.bazel.lock', '.bazelrc', '.bazelversion', '.bazelignore', 'BUILD.bazel',
    'tools/bazel/*', '.github/workflows/gate.yml', 'tools/ci/bazel_gate.py', 'tools/ci/remote_gate.py',
    'tools/ci/full_shard_plan.py', 'tests/conftest.py', 'rust/crates/*/Cargo.toml', 'rust/crates/*/Cargo.lock',
]

# Tables that only set attributes of the rules that load them: bazel-diff selects
# the rules whose declared test inputs or bytes-lane tags changed.
IMPACT_INPUTS = ['tools/bazel/test_inputs.bzl', 'tools/bazel/bytes_lane.bzl']


def fallback_files(changed):
    return sorted(path for path in changed if path not in IMPACT_INPUTS
                  and any(fnmatch(path, pattern) if '/' in pattern else path == pattern for pattern in FALLBACK))
