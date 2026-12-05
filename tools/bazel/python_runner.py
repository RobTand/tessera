"""Run one gate test file in one lane as tools/ci/gate_run.py runs a hosted shard.

pytest runs from the repository root with tests/conftest.py, pyproject.toml,
the gate's environment, its collection plugin, its node-level quarantine and
its per-test timeouts. The per-test budgets in tools/ci/gate_budget.json apply
with gate_run's tolerance. Each Bazel shard runs whole fixture groups. After the run,
test.outputs/inventory.json records each node's outcome for parity, and the
file's seconds; test.outputs/tl3b_outcomes.json records the native pytest
outcomes envelope (prismaquant.tl3b_outcomes.v1) for TL3b. Per-test time
budgets produce budget_warnings.json and never change a verdict. Assertion
failures and hard timeouts are not rerun.

With TS_TRACE=1 (`--test_env=TS_TRACE=1`), every Python process the test
starts records the repository files it imports or opens, and the inventory
lists them as `executed`: the dynamic floor that static selection is measured
against (#1588).

The bytes lane has no torch. A file that needs a third-party package that lane
lacks is not collected there (tests/conftest.py decides, as on the hosted
gate) and passes with no tests; the torch lane must collect every file.
"""
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

# Import siblings by path: tools/ci has modules with common names.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import checkout_of, prepare_remote_test  # noqa: E402
from tessera._dev.pytest_population import (  # noqa: E402
    JUNIT_READ_ERRORS, configure_attempt, decode_controller, has_test_failures, junit_outcomes,
    publish_report, pytest_command, require_counts, session_status,
)
sys.path.pop(0)

PYTEST_TIMEOUT_SECONDS = 300

TRACE_SITE = '''
import atexit
import os
import sys

_ROOT = os.environ['TS_TRACE_ROOT']
_OPENED = set()


def _audit(event, args):
    if event == 'open' and args:
        try:
            path = os.fspath(args[0])
        except TypeError:
            return
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        path = os.path.abspath(path)
        if path.startswith(_ROOT):
            _OPENED.add(path)


sys.addaudithook(_audit)


@atexit.register
def _record():
    files = set(_OPENED)
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if isinstance(name, str) and os.path.abspath(name).startswith(_ROOT):
            files.add(os.path.abspath(name))
    with open(os.path.join(os.environ['TS_TRACE_DIR'], f'{os.getpid()}.txt'), 'a') as handle:
        handle.write(''.join(path + '\\n' for path in sorted(files)))
'''


def traced(trace, root):
    """Repository-relative files every traced process imported or opened."""
    found = set()
    for record in trace.glob('*.txt'):
        for line in record.read_text().splitlines():
            if line.startswith(str(root) + os.sep):
                found.add(line[len(str(root)) + 1:])
    return sorted(found)


def _atomic_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    try:
        temporary.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
        temporary.replace(path)
    except OSError as error:
        print(f'cannot write TL3b outcomes to {path}: {error}', file=sys.stderr)


def _cpu_check(args):
    return '--cpu-check' in args or os.environ.get('TL3B_CPU_CHECK') == '1'


def install_tl3b_outcomes(config, snapshot):
    """Record the native reports that pytest publishes for this file and shard.

    Under xdist the controller is the only writer (#2513). The workers relay
    each test report and each failed or skipped collection report to it.
    Only the workers collect, so each worker also sends its collection.
    """
    from collections import defaultdict
    from heapq import nlargest
    from weakref import WeakSet

    import pytest

    cpu_check = _cpu_check(config.invocation_params.args)
    worker = hasattr(config, 'workerinput')
    device_skips = WeakSet()
    phase_names = ('setup_s', 'call_s', 'teardown_s')
    # From latest to earliest import; a merge keeps the earliest, as TL3b merges partitions.
    torch_phases = ('none', 'call', 'collect', 'startup')
    cases = defaultdict(lambda: dict.fromkeys(phase_names, 0.0))
    collect_times = defaultdict(float)
    outcomes, reasons, terminal, shares = {}, [], set(), {}

    class Recorder:
        selected = None
        deselected = 0
        collection_error = False
        worker_lost = False
        timed_out = False
        torch_import_phase = 'none'

        def note_torch(self, phase):
            if self.torch_import_phase == 'none' and 'torch' in sys.modules:
                self.torch_import_phase = phase

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_collection(self):
            self.note_torch('startup')
            try:
                return (yield)
            finally:
                self.note_torch('collect')

        @pytest.hookimpl(wrapper=True)
        def pytest_make_collect_report(self, collector):
            file = collector.getparent(pytest.File)
            started = time.monotonic()
            report = yield
            if file is not None:
                collect_times[file.nodeid] += time.monotonic() - started
            return report

        def pytest_deselected(self, items):
            self.deselected += len(items)

        def pytest_collection_finish(self, session):
            self.selected = [item.nodeid for item in session.items]

        def pytest_collectreport(self, report):
            node = report.nodeid
            if report.failed:
                self.collection_error = True
                node += '::<collection>'
                outcomes[node] = 'error'
            self.reason(report, node, 'collect')

        @pytest.hookimpl(wrapper=True)
        def pytest_fixture_setup(self, fixturedef):
            try:
                return (yield)
            except pytest.skip.Exception as skip:
                if cpu_check and fixturedef.argname == 'device':
                    device_skips.add(skip)
                raise

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, call):
            report = yield
            self.note_torch('call')
            exc = call.excinfo
            if report.skipped:
                gpu = (call.when == 'setup' and exc is not None
                       and exc.errisinstance(pytest.skip.Exception) and exc.value in device_skips)
                report.tl3b_outcome = 'gpu-skip' if gpu else 'skip'
            elif report.failed:
                assertion = exc is None or exc.errisinstance((AssertionError, pytest.fail.Exception))
                report.tl3b_outcome = 'fail' if call.when == 'call' and assertion else 'error'
            else:
                report.tl3b_outcome = 'pass'
            return report

        def pytest_runtest_logreport(self, report):
            node, phase = report.nodeid, report.when
            if phase == '???':
                # xdist's report for a node whose worker died: no phase, and no worker made it.
                outcomes[node] = 'error'
                return self.reason(report, node, phase)
            cases[node][phase + '_s'] += report.duration
            # gate_collect charges the first attempt to a rerun report. Only the final attempt sets the verdict.
            if report.outcome == 'rerun':
                return
            outcome = report.tl3b_outcome
            before = outcomes.get(node, 'pass')
            if before == 'pass' or before in ('skip', 'gpu-skip') and outcome in ('fail', 'error'):
                outcomes[node] = outcome
            self.reason(report, node, phase)
            if phase == 'teardown':
                terminal.add(node)

        def reason(self, report, node, phase):
            xfail = getattr(report, 'wasxfail', None)
            if report.passed and xfail is None:
                return
            why = report.longrepr
            detail = why[-1] if isinstance(why, tuple) else getattr(getattr(why, 'reprcrash', None), 'message', why)
            line = str(detail or xfail or '').partition('\n')[0][:512]
            printable = ''.join(char if char.isprintable() else ' ' for char in line)
            text = ' '.join(printable.split())
            if 'timeout' in text.lower():
                self.timed_out = True
            if len(reasons) >= 100:
                return
            if report.failed:
                kind = 'failed' if phase == 'call' else 'error'
            elif report.skipped:
                kind = 'skipped' if xfail is None else 'xfailed'
            else:
                kind = 'xpassed'
            # xdist relays a failed collection from each worker; an equal row adds nothing.
            if (row := [node, phase, kind, text]) not in reasons:
                reasons.append(row)

        @pytest.hookimpl(optionalhook=True)
        def pytest_testnodedown(self, node, error):
            # A lost worker sent no collection, and it can die after the last report of a node.
            share = getattr(node, 'workeroutput', {}).get('tl3b')
            if error is None and share is not None:
                shares[node.gateway.id] = share
            else:
                self.worker_lost = True

        def pytest_sessionfinish(self, session):
            if worker:
                config.workeroutput['tl3b'] = {
                    'selected': self.selected, 'deselected': self.deselected,
                    'collect_s': dict(collect_times), 'torch_import_phase': self.torch_import_phase}
                return
            for share in shares.values():
                collection = share['selected'], share['deselected']
                if self.selected is None:
                    self.selected, self.deselected = collection
                elif (self.selected, self.deselected) != collection:
                    self.collection_error = True
                for path, seconds in share['collect_s'].items():
                    collect_times[path] += seconds
                self.torch_import_phase = max(self.torch_import_phase, share['torch_import_phase'],
                                              key=torch_phases.index)
            files = defaultdict(lambda: {'collect_s': 0.0, **dict.fromkeys(phase_names, 0.0), 'cases': 0})
            for path, seconds in collect_times.items():
                files[path]['collect_s'] = seconds
            for node, phases in cases.items():
                row = files[node.partition('::')[0]]
                row['cases'] += 1
                for phase, seconds in phases.items():
                    row[phase] += seconds
            for row in files.values():
                row['total_s'] = row['collect_s'] + sum(row[key] for key in phase_names)
            slowest = nlargest(20, cases, key=lambda node: sum(cases[node].values()))
            complete = (self.selected is not None and not (session.shouldstop or session.shouldfail or self.collection_error
                                                         or self.worker_lost)
                        and len(self.selected) == len(outcomes) and set(self.selected) == terminal == outcomes.keys())
            payload = {
                'outcomes': outcomes, 'reasons': reasons, 'deselected': self.deselected,
                'durations': {'files': files, 'slowest_cases': [
                    {'nodeid': node, **cases[node], 'total_s': sum(cases[node].values())} for node in slowest]},
                'torch_import_phase': self.torch_import_phase, 'session_complete': complete, 'cpu_check': cpu_check,
            }
            if self.timed_out:
                payload['timed_out'] = True
            _atomic_json(Path(snapshot), payload)

    config.pluginmanager.register(Recorder(), 'bazel-tl3b-outcomes')


def publish_tl3b_outcomes(outputs, snapshot, status):
    empty = {'outcomes': {}, 'reasons': [], 'durations': {'files': {}, 'slowest_cases': []},
             'torch_import_phase': 'none', 'session_complete': False, 'cpu_check': _cpu_check(sys.argv[3:])}
    try:
        data = json.loads(snapshot.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not all(isinstance(data.get(k), type(v)) for k, v in empty.items()):
            raise ValueError('invalid TL3b snapshot')
        fidelity = 'tl3b_native'
    except (OSError, ValueError) as error:
        if not isinstance(error, FileNotFoundError):
            print(f'cannot read TL3b outcomes from {snapshot}: {error}', file=sys.stderr)
        data, fidelity = empty, 'incomplete'
    _atomic_json(outputs / 'tl3b_outcomes.json', {
        **data, 'schema': 'prismaquant.tl3b_outcomes.v1', 'assertion_fidelity': fidelity,
        'exit_code': status, 'session_complete': data['session_complete'] and status in (0, 1, 5),
    })


def outcomes(junit):
    """Return node outcomes and whether any testcase ran."""
    found = {}
    executed = False
    for case, outcome in junit_outcomes(junit):
        filename = case.get('file', '').removeprefix('./')
        module = filename.removesuffix('.py').replace('/', '.')
        classes = case.get('classname', '')[len(module):].lstrip('.').replace('.', '::')
        node = filename + '::' + (classes + '::' if classes else '') + case.get('name', '')
        executed |= outcome != 'skipped'
        if outcome == 'passed':
            found.setdefault(node, outcome)
        elif found.get(node) != 'failed':
            found[node] = outcome
    return found, executed


def write_junit_error(junit, path):
    suite = ET.Element('testsuite', name='pytest', tests='1', errors='1',
                       failures='0', skipped='0', time='0')
    case = ET.SubElement(suite, 'testcase', file=path, name='junit_report', time='0')
    ET.SubElement(case, 'error', message='pytest JUnit report is missing or invalid')
    ET.ElementTree(suite).write(junit, encoding='utf-8', xml_declaration=True)


def budget(root, argument):
    """gate_run and this file's slice of tools/ci/gate_budget.json, which
    tools/bazel/build_files.py passes as --budget."""
    sys.path.insert(0, str(root / 'tools/ci'))
    import gate_run
    return gate_run, gate_run._budget_limits(json.loads(argument))


def main():
    root = Path.cwd().resolve()
    if os.environ.get('TS_BAZEL_LANE') == 'runner':
        # Hosted shards run pytest in a git checkout; so does the runner lane.
        root = checkout_of(root)
    path, lane, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    deselect = [argument.removeprefix('--deselect=') for argument in extra if argument.startswith('--deselect=')]
    budget_argument = next(argument.removeprefix('--budget=') for argument in extra if argument.startswith('--budget='))
    extra = [argument for argument in extra if not argument.startswith(('--deselect=', '--budget='))]
    scratch, environment = prepare_remote_test(root)
    private = Path(os.environ['TEST_TMPDIR'])
    outputs = Path(os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR', private))
    outputs.mkdir(parents=True, exist_ok=True)
    public_junit = Path(os.environ.get('XML_OUTPUT_FILE') or outputs / 'junit.xml')
    public_junit.parent.mkdir(parents=True, exist_ok=True)
    junit = scratch / 'junit.xml'
    surface = scratch / 'surface.json'
    gate_run, config = budget(root, budget_argument)
    configure_attempt(environment, scratch)
    environment['GATE_ASSIGNED_FILES'] = json.dumps([path])
    environment['GATE_DESELECT'] = json.dumps(deselect)
    environment['GATE_TEST_TIMEOUTS'] = json.dumps({
        node: limit * gate_run.BUDGET_ENFORCEMENT_TOLERANCE for node, limit in config['slow'].items()
        if node.split('::', 1)[0] == path and limit * gate_run.BUDGET_ENFORCEMENT_TOLERANCE > PYTEST_TIMEOUT_SECONDS})
    environment['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    pytest_options = ['-p', 'gate_collect', '-p', 'pytest_timeout']
    snapshot = None
    if 'TEST_UNDECLARED_OUTPUTS_DIR' in os.environ:
        snapshot = scratch / 'tl3b.json'
        plugin = scratch / 'plugin'
        plugin.mkdir()
        (plugin / 'bazel_tl3b_outcomes.py').write_text(
            'from runpy import run_path\n\n'
            'def pytest_addoption(parser):\n'
            "    parser.addoption('--cpu-check', action='store_true')\n\n"
            'def pytest_configure(config):\n'
            f"    run_path({str(Path(__file__).resolve())!r})['install_tl3b_outcomes'](config, {str(snapshot)!r})\n")
        environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(plugin), environment.get('PYTHONPATH'))))
        pytest_options += ['-p', 'bazel_tl3b_outcomes']
    if os.environ.get('TEST_TOTAL_SHARDS'):
        Path(os.environ['TEST_SHARD_STATUS_FILE']).touch()
        pytest_options += ['--gate-shard', os.environ['TEST_SHARD_INDEX'], os.environ['TEST_TOTAL_SHARDS']]
        if measured := config.get('node_seconds'):
            pytest_options += ['--gate-shard-costs', json.dumps([median(measured.values()), measured])]
        elif config['slow']:
            pytest_options += ['--gate-shard-costs', json.dumps([config['seconds'], config['slow']])]
    # The repository root, as gate_run passes it: gate_collect keeps only the
    # assigned file, and tests/conftest.py's collect_ignore applies, which a
    # file named on the command line would bypass.
    command = [sys.executable, '-m', 'pytest', str(root), '-q', '-ra', '--durations=10',
               f'--timeout={PYTEST_TIMEOUT_SECONDS}', '--surface-json=' + str(surface),
               '--rootdir=' + str(root), '--junitxml=' + str(junit), '-o', 'junit_family=xunit1',
               '-o', 'cache_dir=' + str(private / 'pytest-cache'), *pytest_options, *extra]
    trace = None
    if os.environ.get('TS_TRACE') == '1':
        trace, site = private / 'trace', private / 'trace-site'
        trace.mkdir()
        site.mkdir()
        (site / 'sitecustomize.py').write_text(TRACE_SITE)
        environment['PYTHONPATH'] = str(site) + os.pathsep + environment['PYTHONPATH']
        environment['TS_TRACE_DIR'], environment['TS_TRACE_ROOT'] = str(trace), str(root)
    started = time.monotonic()
    population = None
    junit_to_publish = None
    try:
        status = subprocess.run(pytest_command(command), cwd=root, env=environment, check=False).returncode
        try:
            population = decode_controller(surface.read_bytes())
            if status in (0, 5):
                if has_test_failures(population):
                    status = 1
                else:
                    require_counts(population)
                    actual = session_status(scratch)
                    if actual != status:
                        print(f'pytest process exited {status}, session exited {actual}', file=sys.stderr)
                        status = actual if 0 < actual < 5 else 2
        except (OSError, ValueError) as error:
            print(f'no CPU population for {path}: {error}', file=sys.stderr)
            status = 2 if status in (0, 5) else status
        try:
            nodes, executed = outcomes(junit)
        except JUNIT_READ_ERRORS as error:
            print(f'no JUnit verdict for {path}: {error}', file=sys.stderr)
            replacement = scratch / 'junit-error.xml'
            write_junit_error(replacement, path)
            junit_to_publish = replacement
            nodes = None
            status = 2 if status in (0, 5) else status
        else:
            junit_to_publish = junit
        if nodes is not None and 'failed' in nodes.values() and status in (0, 5):
            status = 1
        elif nodes is not None and status == 5 and executed:
            print('pytest reported exit 5 with executed JUnit testcases', file=sys.stderr)
            status = 2
        if snapshot is not None:
            publish_tl3b_outcomes(outputs, snapshot, status)
        if population is None or nodes is None:
            return status
        record = {'file': path, 'lane': lane, 'shard': os.environ.get('TEST_SHARD_INDEX'),
                  'seconds': round(time.monotonic() - started, 3)}
        if trace is not None:
            record['executed'] = traced(trace, root)
        not_collected = {name if name.startswith('tests/') else 'tests/' + name
                         for name in population.get('not_collected', [])}
        if population.get('cuda_surface', {}).get('executed'):
            print(f'{path} exercised CUDA in a CPU lane', file=sys.stderr)
            return 1
        if path in not_collected:
            if lane == 'torch':
                print(f'the torch lane must collect {path}', file=sys.stderr)
                return 1
            print(f'{path} is not collected without torch, as on the hosted no-torch lane')
            (outputs / 'inventory.json').write_text(json.dumps(dict(record, collected=False, nodes={})))
            return 0 if status in (0, 5) else status
        if status == 5:
            # gate_run's rule: no collected test, such as a module-level
            # importorskip, or a shard that holds no group of a small file.
            status = 0
        warnings = []
        if any(outcome != 'skipped' for outcome in nodes.values()):
            try:
                timings = gate_run._budget_timings(junit, [path], config, require_all=False)
            except ValueError as error:
                print(f'no per-test timings for {path}: {error}', file=sys.stderr)
                return 1
            warnings = timings
            if warnings:
                gate_run._write_budget_warnings(junit, warnings)
                (outputs / 'budget_warnings.json').write_text(json.dumps({'warnings': warnings}))

        if status == 0:
            (outputs / 'inventory.json').write_text(json.dumps(
                dict(record, collected=True, nodes=nodes, budget_warnings=warnings,
                     skip_reasons=population.get('skip_reasons', {}))))
        return status
    finally:
        try:
            if junit_to_publish is not None:
                publish_report(junit_to_publish, public_junit)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
