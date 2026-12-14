"""Collect an exact gate assignment with one traversal of each directory."""
from __future__ import annotations

from collections import defaultdict
from fnmatch import fnmatch
from copy import copy
from decimal import Decimal
from heapq import heappop, heappush
import json
import os
from pathlib import Path, PurePosixPath

import pytest
from _pytest.runner import runtestprotocol
from _pytest.scope import Scope

from gate_flaky import read_table
from gate_junit import test_name


def pytest_addoption(parser):
    parser.addoption('--gate-shard', nargs=2, type=int, metavar=('INDEX', 'COUNT'))
    parser.addoption('--gate-shard-costs', type=lambda value: json.loads(value, parse_float=Decimal))
    parser.addoption('--gate-component-count', type=Path, metavar='FILE')


def _module_fixtures(item):
    """Follow static requests, including an override that requests its parent."""
    info = item._fixtureinfo
    scopes = getattr(getattr(item, 'callspec', None), '_arg2scope', {})

    def visit(name, parents):
        definitions = info.name2fixturedefs.get(name, ())
        depth = parents.count(name)
        if depth < len(definitions):
            definition = definitions[-1 - depth]
            if scopes.get(name, definition._scope) == Scope.Module:
                yield name
            for dependency in definition.argnames:
                yield from visit(dependency, (*parents, name))

    return {name for root in info.initialnames for name in visit(root, ())}


def _group_names(item):
    return {str(mark.args[0] if mark.args else mark.kwargs.get('name', 'default'))
            for mark in item.iter_markers('xdist_group')}


def _fixture_components(items):
    """Yield connected fixture or xdist-group consumers first, then individual tests."""
    users = defaultdict(list)
    keys = {}
    for item in items:
        keys[item] = ([('fixture', item.path.as_posix(), name) for name in _module_fixtures(item)]
                      + [('group', name) for name in _group_names(item)])
        for key in keys[item]:
            users[key].append(item)
    for key in sorted(users):
        if key in users:
            group = []
            pending = [key]
            while pending:
                for item in users.pop(pending.pop(), ()):
                    if item in keys:
                        pending.extend(keys.pop(item))
                        group.append(item)
            yield True, group
    for item in sorted(keys, key=lambda item: item.nodeid):
        yield False, [item]


def _shard_groups(items, components, count, costs):
    groups = (group for _, group in components)
    if not costs or not any(item.nodeid in costs[1] for item in items):
        for i, group in enumerate(groups):
            yield i % count, group
        return
    unknown, seconds = costs
    order = {item: index for index, item in enumerate(items)}
    work = [(-sum(seconds.get(item.nodeid, unknown) for item in group), min(map(order.get, group)), group)
            for group in groups]
    # Fewest groups breaks equal-load ties even when every measured cost is zero.
    loads = [(0, 0, index) for index in range(count)]
    for negative_cost, _, group in sorted(work):
        load, size, index = heappop(loads)
        heappush(loads, (load - negative_cost, size + 1, index))
        yield index, group


def _schedule(config, items):
    components = list(_fixture_components(items))
    # Each shard counts the whole file. The Bazel runner publishes the count in its inventory.
    # The file is an option, not a variable: a test that starts its own collection must not inherit it.
    if published := config.getoption('--gate-component-count'):
        published.write_text(str(len(components)))
    shard = config.getoption('--gate-shard')
    if shard:
        index, count = shard
        if not 0 <= index < count:
            raise pytest.UsageError('--gate-shard needs 0 <= INDEX < COUNT')
        costs = config.getoption('--gate-shard-costs')
        removed = {item for owner, group in _shard_groups(items, components, count, costs)
                   if owner != index for item in group}
        config.hook.pytest_deselected(items=[item for item in items if item in removed])
        items[:] = [item for item in items if item not in removed]
    elif getattr(config.option, 'loadgroup', False):
        for i, (shared, group) in enumerate(components):
            if not shared:
                break
            # xdist joins every mark on an item. Give all consumers the same set.
            names = {name for item in group for name in _group_names(item)}
            names.add(f'tessera_fixture_{i}')
            for item in group:
                for name in sorted(names):
                    item.add_marker(pytest.mark.xdist_group(name=name))


class GateCollection:
    def __init__(self, root, files, config):
        self.root = root
        self.config = config
        try:
            self.flaky = read_table(root)
            for node in self.flaky:
                if not (root / node.split('::', 1)[0]).is_file():
                    raise ValueError('flaky node names a missing file: ' + node)
        except (OSError, ValueError) as error:
            raise pytest.UsageError(str(error)) from error
        self.ranks = {root / path: rank for rank, path in enumerate(files)}
        self.collected = set()
        self.directories = {parent for path in self.ranks for parent in path.parents
                            if parent == root or root in parent.parents}

    def pytest_ignore_collect(self, collection_path):
        if collection_path not in self.ranks and collection_path not in self.directories:
            return True
        return None

    def pytest_collectreport(self, report):
        path = report.nodeid.split('::', 1)[0]
        if path and report.outcome in ('passed', 'skipped'):
            candidate = Path(path)
            if not candidate.is_absolute():
                candidate = self.root / candidate
            if candidate in self.ranks:
                self.collected.add(candidate.relative_to(self.root).as_posix())

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        targets = json.loads(os.environ.get('GATE_DESELECT', '[]'))
        timeouts = json.loads(os.environ.get('GATE_TEST_TIMEOUTS', '{}'))
        nodes = {item.nodeid for item in items}
        files = {item.path.relative_to(self.root).as_posix() for item in items}
        for node in self.flaky:
            filename = node.split('::', 1)[0]
            if filename in self.collected or filename in files:
                if node not in nodes:
                    raise pytest.UsageError('flaky mark is not an exact collected node: ' + node)
        for node in timeouts:
            # A file with no collected test, as a torch file in the bytes lane, has no node to compare.
            if node.split('::', 1)[0] in files and node not in nodes:
                raise pytest.UsageError('slow budget is not an exact collected node: ' + node)
        removed = []
        for target in targets:
            filename = target.split('::', 1)[0]
            # The bytes lane cannot collect torch modules; the torch lane
            # independently requires complete collection and validates these.
            if filename not in self.collected and filename not in files:
                continue
            if target not in nodes and target not in self.collected and target not in files:
                raise pytest.UsageError('quarantine is not an exact collected node or file: ' + target)
        kept = []
        for item in items:
            filename = item.path.relative_to(self.root).as_posix()
            (removed if item.nodeid in targets or filename in targets else kept).append(item)
        items[:] = kept
        if removed:
            config.hook.pytest_deselected(items=removed)
        items.sort(key=lambda item: self.ranks[item.path])
        for item in items:
            if item.nodeid in timeouts:
                item.add_marker(pytest.mark.timeout(timeouts[item.nodeid]), append=False)
        _schedule(config, items)
        yield

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        node = test_name(item.nodeid)
        if node not in self.flaky:
            return None
        item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
        reports = runtestprotocol(item, nextitem=nextitem, log=False)
        failed = next((report for report in reports if report.failed), None)
        if failed is not None:
            entry = self.flaky[node]
            # One nonfailure report carries the first attempt through xdist.
            # Use call phase so JUnit closes only on the final teardown, and
            # charge all of the first attempt's time to this node's budget.
            retry = copy(failed)
            retry.outcome, retry.when = 'rerun', 'call'
            retry.duration = sum(report.duration for report in reports)
            retry.gate_flaky_retry = (
                f"GATE_FLAKY_RETRY: {node} issue #{entry['issue']} "
                f"retry 1/1: {entry['reason']}")
            item.ihook.pytest_runtest_logreport(report=retry)
            item.user_properties.extend([('gate_flaky_issue', entry['issue']),
                                         ('gate_flaky_attempts', 2)])
            reports = runtestprotocol(item, nextitem=nextitem, log=False)
        for report in reports:
            item.ihook.pytest_runtest_logreport(report=report)
        item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
        return True

    @pytest.hookimpl(tryfirst=True)
    def pytest_report_teststatus(self, report):
        if getattr(report, 'gate_flaky_retry', None):
            return 'rerun', 'R', 'RERUN'

    def pytest_runtest_logreport(self, report):
        message = getattr(report, 'gate_flaky_retry', None)
        if not message or hasattr(self.config, 'workerinput'):
            return
        terminal = self.config.pluginmanager.get_plugin('terminalreporter')
        if terminal:
            terminal.write_line(message)
        else:
            print(message, flush=True)
        if summary := os.environ.get('GITHUB_STEP_SUMMARY'):
            with Path(summary).open('a') as handle:
                handle.write('\n' + message + '\n')

    def pytest_collection_finish(self, session):
        destination = os.environ.get('GATE_COLLECTION_DIR')
        worker = os.environ.get('PYTEST_XDIST_WORKER')
        if destination and worker:
            counts = {path.relative_to(self.root).as_posix(): 0 for path in self.ranks}
            for item in session.items:
                counts[item.path.relative_to(self.root).as_posix()] += 1
            path = Path(destination) / f'collection.{worker}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'collected': sorted(self.collected), 'items': counts}) + '\n')


@pytest.hookimpl(specname='pytest_configure')
def pytest_gate_configure(config):
    try:
        files = json.loads(os.environ['GATE_ASSIGNED_FILES'])
        if (not isinstance(files, list) or not files or
                any(not isinstance(path, str) or not path or
                    PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts
                    for path in files) or len(files) != len(set(files))):
            raise ValueError('assignment must contain unique repository-relative files')
        root = Path(config.rootpath)
        if any(not (root / path).is_file() for path in files):
            raise ValueError('an assigned test file is missing')
    except (KeyError, ValueError, TypeError) as error:
        raise pytest.UsageError('invalid gate collection assignment: ' + str(error)) from error
    # Match explicit unusual filenames without assertion-rewriting every imported
    # production dependency, which would change Python's bytecode policy.
    for filename in sorted({Path(path).name for path in files}):
        if not any(fnmatch(filename, pattern) for pattern in config.getini('python_files')):
            config.addinivalue_line('python_files', filename)
    if not hasattr(config.option, 'numprocesses'):
        config.addinivalue_line('markers', 'xdist_group(name): keep these tests on one xdist worker')
    config.pluginmanager.register(GateCollection(root, files, config), 'gate-assigned-collection')
