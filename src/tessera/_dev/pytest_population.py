"""Collect the controller's verdict before pytest process teardown."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .surface_publication import POPULATION, digest_bytes, publication_line

ROCPROFILER_REGISTER = "ROCPROFILER_REGISTER_ENABLED"
_EXIT_STATUS = "TESSERA_PYTEST_EXIT_STATUS"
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
    if not is_controller(population):
        raise ValueError("expected a pytest controller population")
    require_counts(population)
    return population


def is_controller(population):
    return (isinstance(population, dict) and population.get("role") == "population"
            and population.get("schema") in SURFACE_SCHEMAS)


def decode_controller(raw):
    population = json.loads(raw)
    if not is_controller(population):
        raise ValueError("expected a pytest controller population")
    return population


def pytest_configure(config):
    path = os.environ.get(_EXIT_STATUS)
    if (not path or hasattr(config, "workerinput")
            or config.getoption("--surface-json", default=None) != str(Path(path).with_name("surface.json"))):
        return
    import pytest

    class ExitReport:
        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_sessionfinish(self, session):
            result = yield
            Path(path).write_text(str(int(session.exitstatus)))
            return result

    config.pluginmanager.register(ExitReport())


def configure_attempt(environment, directory):
    environment.setdefault(ROCPROFILER_REGISTER, "0")
    plugins = environment.get("PYTEST_PLUGINS")
    environment["PYTEST_PLUGINS"] = ",".join(filter(None, (__name__, plugins)))
    environment[_EXIT_STATUS] = str(directory / "exit-status")


def session_status(directory):
    status = (directory / "exit-status").read_text()
    if status not in ("0", "1", "2", "3", "4", "5"):
        raise ValueError("invalid pytest session exit status")
    return int(status)


def retarget_surface(command, public, private):
    option = "--surface-json"
    command = list(command)
    for index, part in enumerate(command):
        if part == f"{option}={public}":
            command[index] = f"{option}={private}"
            return command
        if part == option and command[index + 1:index + 2] == [str(public)]:
            command[index + 1] = str(private)
            return command
    raise ValueError("pytest command does not name the declared population")


def publish_report(source, destination, *, announce=False):
    if not source.is_file():
        return
    raw = source.read_bytes()
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
        path = Path(staged.name)
        try:
            staged.write(raw)
            staged.close()
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)
    if announce:
        print(publication_line(POPULATION, destination, digest_bytes(raw)), flush=True)
    return raw


def checked_exit(process, surface, attempt):
    private = attempt / "surface.json"
    raw = publish_report(private, surface, announce=True)
    if process:
        return process
    if raw is None:
        raise ValueError(f"pytest did not publish {private}")
    population = decode_controller(raw)
    if has_test_failures(population):
        return 1
    require_counts(population)
    return session_status(attempt)
