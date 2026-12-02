"""Read the verdict in a pytest controller's population."""

import json
import sys

ROCPROFILER_REGISTER = "ROCPROFILER_REGISTER_ENABLED"
SURFACE_SCHEMAS = tuple(f"tessera.test_surface.v{version}" for version in (1, 2, 3))
FAILURE_COUNTS = ("failed", "error")


def _counts(population):
    counts = population.get("counts") if isinstance(population, dict) else None
    return counts if isinstance(counts, dict) else {}


def require_counts(population, *extra):
    counts = _counts(population)
    for key in (*FAILURE_COUNTS, *extra):
        value = counts.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"population counts.{key} must be a nonnegative integer")
    return counts


def has_test_failures(population):
    counts = _counts(population)
    return any(type(counts.get(key)) is int and counts[key] > 0 for key in FAILURE_COUNTS)


def require_population(population):
    if (not isinstance(population, dict) or population.get("role") != "population"
            or population.get("schema") not in SURFACE_SCHEMAS):
        raise ValueError("expected a pytest controller population")
    require_counts(population)
    return population


def read_population(path, previous=None):
    if previous is not None and publication_stamp(path) == previous:
        raise ValueError(f"pytest did not publish a new population at {path}")
    return require_population(json.loads(path.read_bytes()))


def publication_stamp(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def checked_exit(status, path, previous):
    if status:
        return status
    counts = read_population(path, previous)["counts"]
    if counts["failed"] or counts["error"]:
        print(f'{path} reports {counts["failed"]} failed, {counts["error"]} errors', file=sys.stderr)
        return 1
    return 0
