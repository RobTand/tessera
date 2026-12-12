#!/usr/bin/env python3
"""The Bazel merge gate. Runs on a BuildBuddy Remote Bazel runner (#1589).

pr mode selects the tests a change can affect with bazel-diff and runs them on
remote executors or, for the runner lane, on the runner itself.
main mode runs every test on amd64 and arm64 after a merge and
records whether the merged change's own selection would have caught each
failure. Both write gate-result.json to the BuildBuddy artifacts directory,
and tools/ci/remote_gate.py reads it back. Any detection failure is a gate
failure, never an empty pass.

Per-test budget overruns are warnings and are recorded without changing a
verdict. Assertion failures and hard timeouts fail on their first attempt.
There are no test reruns.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from contextvars import ContextVar
import fcntl
from functools import partial
import hashlib
from http.client import IncompleteRead
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
# Name the policy file so the BUILD generator includes it in the runfiles.
sys.path.insert(0, str((ROOT / 'tools/bazel/gate_fallback.py').parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_no_secret_leak  # noqa: E402
import full_shard_plan  # noqa: E402
from gate_fallback import fallback_files  # noqa: E402

SCHEMA = 'tessera.bazel-gate.v1'
RESULT = 'gate-result.json'

# The one bazel-diff pin TL3, PrismaQuant and Tessera share.
BAZEL_DIFF_URL = 'https://github.com/Tinder/bazel-diff/releases/download/v70.0.2/bazel-diff-rust-linux-amd64'
BAZEL_DIFF_SHA256 = '44226a1d1d5239abc8bc6158de1f886fcbbf58e44479ec178df8c01e7e32102e'

# CPython 3.14.0, build 20251014, from Astral uv 0.9.5 download-metadata.json.
# Verify the complete archive before extracting or executing any of its bytes.
SCANNER_PYTHONS = {
    'x86_64': (
        'https://github.com/astral-sh/python-build-standalone/releases/download/20251014/cpython-3.14.0%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz',
        '493c477b4a88bb1ea2f6c6f57fa0e88ffbe55d9e7b1405c4699f2d41c04eb154'),
    'aarch64': (
        'https://github.com/astral-sh/python-build-standalone/releases/download/20251014/cpython-3.14.0%2B20251014-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz',
        '7dbb43b742c040835a277318355fb359b41e509dbf4fbb614da38005a9290e16'),
}

CONFIGS = {'amd64': 'remote', 'arm64': 'remote-arm64'}
DIAGNOSTICS = ['bazel-remote-grpc.log', 'execution_log.binpb.zst']
TESTS = 'tests(//...)'
# A Remote Bazel runner holds BuildBuddy's API key. Only the in-process
# artifact scanner reads it; children use the runner's configured Bazel auth.
SECRET_NAMES = {'BUILDBUDDY_API_KEY', 'MERGIFY_TOKEN', 'GITHUB_TOKEN'}


class GateError(RuntimeError):
    """Detection could not establish what to test. The gate fails."""


def child_environment(environ=None):
    environ = os.environ if environ is None else environ
    return {name: value for name, value in environ.items()
            if name not in SECRET_NAMES and not name.endswith(('_API_KEY', '_TOKEN'))}


def _download_verified(url, expected_sha256, *, timeout=120, attempts=4, backoff=(1., 2., 4.), sleep=time.sleep):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                data = response.read()
        except (OSError, IncompleteRead) as error:
            if isinstance(error, urllib.error.HTTPError) and not (
                    error.code in (408, 429) or 500 <= error.code < 600):
                raise
            if attempt + 1 == attempts:
                raise
            sleep(backoff[min(attempt, len(backoff) - 1)])
        else:
            if hashlib.sha256(data).hexdigest() != expected_sha256:
                raise GateError('download SHA256 mismatch')
            return data
    raise ValueError('a download needs at least one attempt')


@contextlib.contextmanager
def _private_cache(name):
    directory = Path(tempfile.gettempdir(), f'tessera-{os.getuid()}-{name}')
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise GateError('unsafe bootstrap cache owner or permissions')
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield directory
    finally:
        os.close(fd)


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
            and not info.st_mode & 0o7022)


def _matches_archive(tree, archive):
    """Compare every installed entry to the pinned archive, including symlink targets."""
    entries = set(tree.rglob('*'))
    directories = set()
    for member in archive:
        path = tree / member.name
        if path not in entries:
            return False
        directories.update(path.parents)
        if member.isdir():
            directories.add(path)
            continue
        entries.remove(path)
        if member.issym():
            if not path.is_symlink() or os.readlink(path) != member.linkname:
                return False
        elif member.isfile() and _regular(path):
            info = path.stat()
            if (info.st_size != member.size or stat.S_IMODE(info.st_mode) != tarfile.data_filter(member, tree).mode
                    or path.read_bytes() != archive.extractfile(member).read()):
                return False
        else:
            return False
    for path in entries:
        info = path.lstat()
        if (path not in directories or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o7022):
            return False
    return True


def _scanner_install(cache, url, expected):
    install = cache / 'install'
    marker, pinned = install / '.verified', install / 'archive.tar.gz'
    staging = cache / 'staging'
    if staging.exists():
        shutil.rmtree(staging)  # The previous installer stopped while it held this lock.
    data = None
    if install.exists() or install.is_symlink():
        info = install.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700):
            raise GateError('unsafe scanner install directory')
        if _regular(pinned):
            candidate = pinned.read_bytes()
            if hashlib.sha256(candidate).hexdigest() == expected:
                data = candidate
        tree = install / 'tree'
        if (data is not None and _regular(marker) and marker.stat().st_size == len(expected)
                and marker.read_bytes() == expected.encode() and not tree.is_symlink() and tree.is_dir()
                and tree.stat().st_uid == os.getuid() and not tree.stat().st_mode & 0o7022):
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
                if _matches_archive(tree, archive):
                    return install
    if data is None:
        data = _download_verified(url, expected)
    staging.mkdir(mode=0o700)
    try:
        staged = staging / 'install'
        staged.mkdir(mode=0o700)
        tree = staged / 'tree'
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
            archive.extractall(tree, filter='data')
        for directory, _, _ in os.walk(tree):
            os.chmod(directory, 0o700)
        for name, contents in ((pinned.name, data), (marker.name, expected.encode())):
            path = staged / name
            path.write_bytes(contents)
            path.chmod(0o600)
        if install.exists():
            install.rename(staging / 'old')
        staged.rename(install)
    finally:
        shutil.rmtree(staging)
    return install


def require_scan_python():
    """Keep the keyed scanner in-process, using Python's stdlib zstd decoder."""
    machine = os.uname().machine
    if machine not in SCANNER_PYTHONS:
        raise GateError(f'unsupported scanner machine: {machine}')
    if sys.version_info[:2] == (3, 14):
        return
    url, expected = SCANNER_PYTHONS[machine]
    try:
        with _private_cache(f'scanner-{machine}-{expected}') as cache:
            install = _scanner_install(cache, url, expected)
            python = str(install / 'tree/python/bin/python3.14')
            os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
            os.execv(python, [python, *sys.argv])
    except (OSError, IncompleteRead, tarfile.TarError, ValueError) as error:
        raise GateError(f'scanner bootstrap failed: {type(error).__name__}') from error


def build_graph(path):
    return Path(path).name in ('BUILD.bazel', 'BUILD') or path.endswith('.bzl')


def everything(reason, tests):
    return {'selection': 'fallback', 'reason': sorted(reason), 'selected': sorted(tests),
            'build': ['//...'], 'scopes': [], 'all_scopes': True}


def gate_decision(changed, deleted, impacted, used_sources, tests, retries=frozenset()):
    """Decide what to test. Pure; every input comes from git or Bazel.

    A Python file no target reads means the BUILD files are stale: fail. Any
    other file no target reads is no test's input and selects nothing; the
    generated-input check in the same run still fails a stale BUILD file.
    """
    if not changed and not deleted:
        raise GateError('no changed files between base and head; refusing to pass an empty diff')
    if missing := retries - tests:
        raise GateError(f'missing retry test targets: {sorted(missing)}')
    forced = fallback_files(changed | deleted)
    if forced:
        return everything(forced, tests)
    unmapped = sorted(path for path in changed - deleted if path not in used_sources and path.endswith('.py'))
    if unmapped:
        raise GateError('changed Python files that no Bazel target holds: ' + ', '.join(unmapped)
                        + '. Run tools/bazel/generate.sh and commit what it writes (docs/bazel.md).')
    relevant = [path for path in changed | deleted if path in used_sources or path in deleted]
    if not impacted and relevant and all(build_graph(path) for path in relevant):
        # A BUILD or .bzl edit that changes no rule hash (formatting, comments): test everything.
        return everything(relevant, tests)
    if not impacted and relevant:
        raise GateError('bazel-diff found no impacted targets for build-relevant changes')
    impacted = impacted | retries
    selected = sorted(impacted & tests)
    scopes = sorted({label.split(':', 1)[0] for label in impacted if label.startswith('//')})
    build = sorted(label for label in impacted if label not in tests)
    return {'selection': 'impacted' if impacted else 'irrelevant', 'reason': [], 'selected': selected,
            'build': build, 'scopes': scopes, 'all_scopes': False}


def verdict_of(selected, statuses):
    """Every selected test must report PASSED; a missing status fails."""
    failed = sorted(label for label in selected if statuses.get(label) != 'PASSED')
    return ('fail' if failed else 'pass' if selected else 'skipped'), failed


def population_query(architecture):
    """The cloud gate's tests: manual targets (gpu, quarantined files) are out,
    and on arm64 so is the runner lane, whose runner VM is amd64."""
    query = f'{TESTS} except attr(tags, "\\bmanual\\b", //...)'
    if architecture == 'arm64':
        query += ' except attr(tags, "\\brunner\\b", //...)'
    return query


def test_events(bep_path):
    """(per-label status, per-test budget warnings) from one invocation's build events.

    Only the files that a testResult names are read: bazel-testlogs also holds outputs of older runs (#3019).
    """
    statuses, files = {}, set()
    for line in bep_path.read_text().splitlines() if bep_path.exists() else ():
        event = json.loads(line)
        summary = event.get('id', {}).get('testSummary')
        if summary:
            statuses[canonical_label(summary['label'])] = event.get('testSummary', {}).get('overallStatus',
                                                                                           'NO_STATUS')
        for output in event.get('testResult', {}).get('testActionOutput', ()):
            if output['name'] == 'test.outputs/budget_warnings.json':
                if not output['uri'].startswith('file:///'):
                    raise GateError('budget warnings are not in a local file: ' + output['uri'])
                files.add((canonical_label(event['id']['testResult']['label']), output['uri']))
    try:
        return statuses, [{'label': label, **row} for label, uri in sorted(files) for row in json.loads(
            Path(urllib.request.url2pathname(uri.removeprefix('file://'))).read_text())['warnings']]
    except (OSError, ValueError, KeyError) as error:
        raise GateError(f'cannot read the budget warnings: {error}') from error


def canonical_label(label):
    return label[1:] if label.startswith('@//') else label.removeprefix('@@')


def impacted_labels(output):
    """get-impacted-targets output: a JSON list of {label, distances} when it
    read dependency edges, else one label per line."""
    if output.lstrip().startswith('['):
        values = json.loads(output)
        if any(not isinstance(value, dict) or not isinstance(value.get('label'), str) for value in values):
            raise GateError('malformed impacted-target output')
        return {canonical_label(value['label']) for value in values}
    return {canonical_label(label) for label in output.split()}


class Workspace:
    """Git and Bazel on the runner. Every failure raises GateError."""

    def __init__(self, root=ROOT, bazel='bazel'):
        self.root, self.bazel = root, bazel

    def run(self, *command, capture=True, check=True):
        print('$ ' + shlex.join(map(str, command)), flush=True)
        environment = child_environment()
        result = subprocess.run(list(map(str, command)), cwd=self.root, text=True, env=environment,
                                stdout=subprocess.PIPE if capture else None)
        if check and result.returncode:
            raise GateError(f'{shlex.join(map(str, command))} exited {result.returncode}')
        return result.stdout if capture else result.returncode

    def ensure_history(self, head):
        """Hydrate the exact tested revision before queries or runner-lane tests."""
        from remote_gate import prepare_full_history
        if not prepare_full_history(head, root=self.root):
            raise GateError('full history preparation failed; refusing Bazel')

    def ensure_commit(self, sha):
        if not sha:
            raise GateError('empty base or head; the queue-aware refs were unavailable')
        present = subprocess.run(['git', 'cat-file', '-e', f'{sha}^{{commit}}'], cwd=self.root,
                                 stderr=subprocess.DEVNULL, env=child_environment())
        if present.returncode:
            self.run('git', 'fetch', '--quiet', '--no-tags', 'origin', sha)

    def changes(self, base, head):
        output = self.run('git', 'diff', '--name-status', '--no-renames', '-z', base, head)
        parts = output.split('\0')
        changed, deleted = set(), set()
        for status, path in zip(parts[0::2], parts[1::2]):
            (deleted if status.startswith('D') else changed).add(path)
        return changed, deleted

    def checkout(self, sha):
        self.run('git', 'checkout', '--quiet', '--force', '--end-of-options', sha, '--')

    def query(self, expression):
        return self.run(self.bazel, 'query', expression, '--output=label', '--keep_going=false').split()

    def tests(self, architecture='amd64'):
        return set(map(canonical_label, self.query(population_query(architecture))))

    def retry_targets(self):
        # The generated filegroup names every file with an exact-node retry mark.
        return {canonical_label(label).removesuffix('.py')
                for label in self.query('labels(srcs, //tests:gate_flaky_inputs)')}

    def used_sources(self):
        labels = self.query('kind("source file", deps(//...))') + self.query('buildfiles(//...)')
        return {label.removeprefix('//').replace(':', '/').lstrip('/') for label in map(canonical_label, labels)
                if label.startswith('//')}

    def bazel_diff(self, base, head):
        """bazel-diff's impacted targets between two commits; it leaves each
        revision's dependency edges (deps.json) beside the hashes."""
        try:
            with _private_cache(f'bazel-diff-{BAZEL_DIFF_SHA256}') as cache:
                executable = cache / 'bazel-diff'
                if not (_regular(executable) and executable.stat().st_mode & stat.S_IXUSR
                        and hashlib.sha256(executable.read_bytes()).hexdigest() == BAZEL_DIFF_SHA256):
                    data = _download_verified(BAZEL_DIFF_URL, BAZEL_DIFF_SHA256)
                    with tempfile.TemporaryDirectory(dir=cache) as temporary:
                        binary = Path(temporary) / 'bazel-diff'
                        binary.write_bytes(data)
                        binary.chmod(0o700)
                        binary.replace(executable)
        except (OSError, IncompleteRead) as error:
            raise GateError(f'bazel-diff bootstrap failed: {type(error).__name__}') from error
        directory = Path(tempfile.mkdtemp(prefix='tessera-bazel-diff-'))
        hashes = {name: directory / f'{name}-hashes.json' for name in ['base', 'head']}
        edges = {name: directory / f'{name}-deps.json' for name in ['base', 'head']}
        impacted = directory / 'impacted.json'
        for name, sha in [('base', base), ('head', head)]:
            self.checkout(sha)
            self.run(executable, 'generate-hashes', '--workspacePath', self.root, '--bazelPath', self.bazel,
                     '--excludeExternalTargets', '--includeTargetType', '--depEdgesFile', edges[name], hashes[name])
        self.run(executable, 'get-impacted-targets', '--workspacePath', self.root, '--bazelPath', self.bazel,
                 '--targetType', 'Rule', '--startingHashes', hashes['base'], '--finalHashes', hashes['head'],
                 '--depEdgesFile', edges['head'], '--output', impacted)
        self.diff_files = {'hashes': hashes, 'edges': edges, 'executable': executable}
        return impacted_labels(impacted.read_text())

    def test(self, targets, config, metadata, log_name, extra=(), pattern_file=None, *, build_targets=()):
        """Run targets; return (per-label status, per-test budget warnings)."""
        self.last_test_exit = 0
        if not targets and pattern_file is None:
            return {}, []
        patterns = pattern_file or Path(tempfile.gettempdir(), f'{log_name}-targets.txt')
        if pattern_file is None:
            patterns.write_text('\n'.join(targets) + '\n')
        if build_targets:
            extra = (*extra, '--build_tests_only=false', '--test_tag_filters=-manual')
        bep = Path(tempfile.gettempdir(), f'{log_name}-bep.json')
        bep.unlink(missing_ok=True)
        # Without path conversion, each testResult names its outputs by their file: URIs on this runner.
        self.last_test_exit = self.run(self.bazel, 'test', f'--config={config}', '--config=ci',
                 '--jobs=16', '--spawn_strategy=remote,local', '--keep_going',
                 f'--target_pattern_file={patterns}', f'--build_event_json_file={bep}',
                 '--nobuild_event_json_file_path_conversion', *diagnostic_logs(log_name), *extra,
                 *[f'--build_metadata={key}={value}' for key, value in metadata.items()],
                 capture=False, check=False)
        return test_events(bep)

    def full_query(self):
        return self.run(self.bazel, 'query', '//...', '--output=xml', '--keep_going=false', '--lockfile_mode=error')

    def full_plan(self, architectures):
        try:
            plan = full_shard_plan.planned(self.root, self.full_query())
            return {'plan_digest': plan['plan_digest'],
                    'architectures': {arch: plan['architectures'][arch] for arch in architectures}}
        except KeyError as error:
            raise GateError(f'invalid full-shard architecture: {error}') from error
        except (OSError, ValueError) as error:
            raise GateError(str(error)) from error

    def full_shard_target(self, architecture, index):
        try:
            target_dir = Path(tempfile.mkdtemp(prefix='tessera-full-shard-'))
            return full_shard_plan.select_shard(self.root, self.full_query(), architecture, index,
                                                target_dir)
        except (OSError, ValueError) as error:
            raise GateError(str(error)) from error

    def build(self, targets, config, metadata, log_name):
        if not targets:
            return True
        patterns = Path(tempfile.gettempdir(), f'{log_name}-build-targets.txt')
        patterns.write_text('\n'.join(targets) + '\n')
        return not self.run(self.bazel, 'build', f'--config={config}', '--config=ci', '--keep_going',
                            f'--target_pattern_file={patterns}', *diagnostic_logs(f'{log_name}-build'),
                            *[f'--build_metadata={key}={value}' for key, value in metadata.items()],
                            capture=False, check=False)

    def inputs_check(self):
        """Generated files current, lock export current, population parity."""
        problems = []
        commands = ([sys.executable, 'tools/bazel/build_files.py', '--check'],
                    [sys.executable, 'tools/bazel/requirements.py', '--check'],
                    [sys.executable, 'tools/ci/bazel_parity.py'])
        run = partial(subprocess.run, cwd=self.root, text=True, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, env=child_environment())
        with ThreadPoolExecutor(len(commands)) as pool:
            for command, result in zip(commands, pool.map(run, commands)):
                name = shlex.join(command)
                print(f'$ {name}\n{result.stdout}', end='', file=_check_log.get(), flush=True)
                if result.returncode:
                    problems.append(f'{name} exited {result.returncode}: {result.stdout.strip()[-8192:]}')
        return problems

    def graph_impact(self, base):
        """The graph-impact check's summary line and verdict, when the tool is present."""
        tool = self.root / 'tools/ci/graph_impact_tessera.py'
        if not tool.exists():
            return None
        result = subprocess.run([sys.executable, str(tool), 'check', '--base', base], cwd=self.root, text=True,
                                capture_output=True, env=child_environment())
        print(result.stdout + result.stderr, file=_check_log.get(), flush=True)
        return {'summary': result.stdout.strip().splitlines()[0] if result.stdout.strip() else '',
                'failures': result.stderr.strip().splitlines(), 'exit': result.returncode}


def diagnostic_logs(prefix):
    return [f'--remote_grpc_log={prefix}-{DIAGNOSTICS[0]}',
            f'--execution_log_compact_file={prefix}-{DIAGNOSTICS[1]}']


def write_result(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / RESULT).write_text(json.dumps(result, indent=2) + '\n')
    for suffix in DIAGNOSTICS:
        for log in ROOT.glob(f'*{suffix}'):
            log.replace(directory / log.name)


def scan_artifacts(directory, required=('BUILDBUDDY_API_KEY',)):
    """Refuse raw event/command logs and scan the actual upload directory."""
    deferred = os.environ.get('BBRUN_FINAL_SCAN') == '1'
    names = ['BUILDBUDDY_API_KEY'] + sorted(
        name for name, value in os.environ.items() if value and name != 'BUILDBUDDY_API_KEY'
        and (name in SECRET_NAMES or name.endswith(('_API_KEY', '_TOKEN'))))
    arguments = [str(directory), *[arg for name in names for arg in ('--env', name)],
                 *[arg for name in required for arg in ('--require', name)]]
    if not deferred and any(not os.environ.get(name) for name in required):
        print('secret scan blind: key unavailable', flush=True)
        check_no_secret_leak.main(arguments)
        return False
    forbidden = False
    if directory.resolve() == (ROOT / 'gate-artifacts').resolve():
        artifacts = list((ROOT / 'gate-artifacts').rglob('*'))
    elif directory.resolve() == (ROOT / 'gate-output').resolve():
        artifacts = list((ROOT / 'gate-output').rglob('*'))
    else:
        print('refusing an upload directory outside the gate staging paths', flush=True)
        return False
    for path in artifacts:
        name = path.name.lower()
        if (path.is_file() or path.is_symlink()) and (
                'bep' in name or name.endswith('.binpb') or name == 'command.log' or 'command_log' in name):
            display = str(path.relative_to(directory))
            for variable in names:
                if value := os.environ.get(variable):
                    for form in check_no_secret_leak.secret_byte_forms(value):
                        display = display.replace(form.decode(errors='replace'), '')
            print(display, flush=True)
            path.unlink()
            forbidden = True
    if deferred:
        print('secret scan deferred to bbrun final scan', flush=True)
        return not forbidden
    def scan():
        diagnostics = io.StringIO()
        with contextlib.redirect_stdout(diagnostics), contextlib.redirect_stderr(diagnostics):
            status = check_no_secret_leak.main(arguments)
        return status, diagnostics.getvalue()

    status, diagnostics = scan()
    if diagnostics:
        forms = sorted({form.decode(errors='replace')
                        for name in names if (value := os.environ.get(name))
                        for form in check_no_secret_leak.secret_byte_forms(value)}, key=len, reverse=True)

        def redact(message):
            while any(value in message for value in forms):
                for value in forms:
                    message = message.replace(value, '')
            return message

        reasons = ('zstd: not scanned (compression.zstd unavailable)',
                   'compressed nesting limit, not scanned', 'gzip member unreadable, not scanned',
                   'zstd member unreadable, not scanned', 'unreadable path, not scanned')
        reports = {}
        for path in artifacts:
            if path.is_dir():
                continue
            for reason in reasons:
                report = redact(f'{path}: {reason}')
                if report in reports and reports[report] != path:
                    status = 1
                    break
                reports[report] = path
        lines = diagnostics.splitlines()
        # Secret hits, directory failures and unknown diagnostics stay fatal,
        # including a hit hidden by the shared scanner's incomplete-scan status.
        if status in (0, 75) and all(line in reports for line in lines):
            for path in {reports[line] for line in lines}:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    print('artifact exclusion failed; upload refused', flush=True)
                    return False
                print(redact(f'{path}: excluded from upload (not fully scanned)'), flush=True)
            status, diagnostics = scan()
            if diagnostics:
                status = 75
        else:
            status = status or 75
    print(diagnostics, end='', flush=True)
    if status:
        for path in sorted(artifacts, key=lambda item: len(item.parts), reverse=True):
            try:
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                print('private artifact cleanup failed; upload refused', flush=True)
                return False
    return status == 0 and not forbidden


def publish_artifacts(directory):
    """Publish fixed staging only after its complete scan or explicit deferral."""
    if not scan_artifacts(directory):
        return False
    upload = Path(os.environ.get('BUILDBUDDY_ARTIFACTS_DIRECTORY', directory))
    if upload != directory:
        # Each runner step owns its initially empty automatic upload directory.
        upload.parent.mkdir(parents=True, exist_ok=True)
        os.replace(directory, upload)
    return True


_check_log = ContextVar('check_log', default=None)


@contextlib.contextmanager
def pending_checks(workspace, base=None):
    """Join every check before returning or raising. Print check logs in submission order."""
    checks = {'inputs': workspace.inputs_check}
    if base is not None:
        checks['graph_impact'] = partial(workspace.graph_impact, base)
    logs = {name: io.StringIO() for name in checks}

    def run(name):
        _check_log.set(logs[name])
        return checks[name]()

    result = {}
    try:
        with ThreadPoolExecutor(len(checks)) as pool:
            futures = {name: pool.submit(run, name) for name in checks}
            yield result
            result.update((name, future.result()) for name, future in futures.items())
    finally:
        for log in logs.values():
            print(log.getvalue(), end='', flush=True)


def run_impacted(workspace, selected, build, metadata, log_name):
    inputs, statuses, warnings, bazel_exit = [], {}, [], 0
    if selected:
        targets = sorted([*selected, *build])
        options = {'build_targets': build} if build else {}
        statuses, warnings = workspace.test(targets, CONFIGS['amd64'], metadata, log_name, **options)
        bazel_exit = getattr(workspace, 'last_test_exit', 0)
        if bazel_exit:
            detail = ' with impacted build targets: ' + ' '.join(build) if build else ''
            inputs.append('bazel test exited nonzero' + detail)
    elif build and not workspace.build(build, CONFIGS['amd64'], metadata, log_name):
        inputs.append('bazel build of impacted targets failed: ' + ' '.join(build))
    verdict, failed = verdict_of(selected, statuses)
    return {'verdict': 'fail' if inputs else verdict, 'failed': failed, 'bazel_exit': bazel_exit,
            'inputs': inputs, 'budget_warnings': warnings}


def gate_pr(workspace, base, head, metadata):
    started = time.monotonic()
    for sha in [base, head]:
        workspace.ensure_commit(sha)
    workspace.checkout(head)
    workspace.ensure_history(head)
    changed, deleted = workspace.changes(base, head)
    forced = fallback_files(changed | deleted)
    used = set() if forced else workspace.used_sources()
    reads = {path for path in changed | deleted if path in used or path in deleted}
    impacted = set() if forced or not reads else workspace.bazel_diff(base, head)
    workspace.checkout(head)
    tests = workspace.tests('amd64')
    decision = gate_decision(changed, deleted, impacted, used, tests, workspace.retry_targets())
    durations = {'selection': round(time.monotonic() - started, 1)}
    selected, build = decision['selected'], decision['build']
    with pending_checks(workspace, base) as checks:
        if decision['selection'] == 'fallback':
            result = full_populations(workspace, ['amd64'])
        else:
            plan = None
            if len(selected) > 1:
                try:
                    plan = full_shard_plan.selected_plan(
                        base, head, tests, selected, build, full_shard_plan.target_durations(workspace.root))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise GateError(f'invalid impacted shard plan: {error}') from error
            if plan:
                result = {'selected_plan': plan}
            else:
                test_started = time.monotonic()
                result = run_impacted(workspace, selected, build, metadata, 'pr')
                durations['tests'] = round(time.monotonic() - test_started, 1)
    checks['inputs'].extend(result.get('inputs', []))
    durations['total'] = round(time.monotonic() - started, 1)
    return {**decision, **result, **checks, 'changed': sorted(changed | deleted), 'durations': durations}


def gate_main(workspace, base, head, metadata):
    """Full run after a merge, on both architectures, plus what selection would have run."""
    started = time.monotonic()
    for sha in [base, head]:
        workspace.ensure_commit(sha)
    workspace.checkout(head)
    workspace.ensure_history(head)
    changed, deleted = workspace.changes(base, head)
    selection_error = None
    try:
        used = workspace.used_sources()
        forced = fallback_files(changed | deleted)
        impacted = set() if forced else workspace.bazel_diff(base, head)
        workspace.checkout(head)
        selection = gate_decision(changed, deleted, impacted, used, workspace.tests('amd64'), workspace.retry_targets())
    except GateError as error:
        workspace.checkout(head)
        selection_error = str(error)
        selection = {'selection': 'error', 'reason': [selection_error], 'selected': []}
    with pending_checks(workspace) as checks:
        plan = full_populations(workspace, CONFIGS)
    return {**checks, 'selection': selection['selection'], 'reason': selection['reason'],
            'selection_error': selection_error,
            'selected': selection['selected'], **plan,
            'changed': sorted(changed | deleted),
            'durations': {'total': round(time.monotonic() - started, 1)}}


def full_populations(workspace, architectures):
    plan = workspace.full_plan(architectures)
    populations = {arch: {kind: sorted(label for part in shards for label in part[kind])
                          for kind in ('rules', 'tests')} for arch, shards in plan['architectures'].items()}
    if any(not row['tests'] for row in populations.values()):
        raise GateError('an architecture has no eligible tests')
    return {'full_populations': populations, 'full_plan_digest': plan['plan_digest']}


def gate_full_shard(workspace, head, metadata, architecture, index):
    workspace.ensure_commit(head)
    workspace.checkout(head)
    workspace.ensure_history(head)
    part = workspace.full_shard_target(architecture, index)
    statuses, warnings = workspace.test(
        part['tests'], CONFIGS[architecture], metadata, f'full-{architecture}-{index}',
        extra=('--noremote_accept_cached', '--nocache_test_results'), pattern_file=Path(part['path']))
    verdict, failed = verdict_of(part['tests'], statuses)
    bazel_exit = workspace.last_test_exit
    return {'full_shard': {'architecture': architecture, 'index': index,
                           'plan_digest': part['plan_digest'], 'sha256': part['sha256']},
            'selected': part['tests'], 'full_rules': part['rules'], 'failed': failed,
            'verdict': 'fail' if bazel_exit else verdict, 'bazel_exit': bazel_exit,
            'budget_warnings': warnings, 'inputs': []}


def passed(result):
    if result.get('error') or result.get('inputs'):
        return False
    if result.get('selected_plan'):
        return not (result.get('graph_impact') or {}).get('exit')
    if result.get('full_populations'):
        return True  # A plan is not a test verdict; remote_gate requires every shard.
    if result.get('full_shard'):
        return result['verdict'] != 'fail' and not result['bazel_exit']
    if result['mode'] == 'main':
        return all(arch['verdict'] == 'pass' for arch in result['architectures'].values())
    impact = result.get('graph_impact')
    return result['verdict'] != 'fail' and not (impact and impact['exit'])


def main(argv=None, workspace=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['scan-artifacts']:
        parser = argparse.ArgumentParser(description='Scan the complete upload set; exclude unscannable files.')
        parser.add_argument('directory', type=Path)
        parser.add_argument('--require', action='append', default=[])
        args = parser.parse_args(argv[1:])
        required = tuple(dict.fromkeys(['BUILDBUDDY_API_KEY', *args.require]))
        return 0 if scan_artifacts(args.directory, required) else 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pr', 'main'])
    parser.add_argument('--base', required=True)
    parser.add_argument('--head', required=True)
    parser.add_argument('--branch', default='')
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--selected-shard', nargs=3, metavar=('INDEX', 'DIGEST', 'ASSIGNMENT'))
    operation.add_argument('--plan-full', action='store_true', help='return full plans for separate Run requests')
    operation.add_argument('--full-shard', help='architecture:index of a runtime-planned full shard')
    args = parser.parse_args(argv)
    output = ROOT / 'gate-artifacts'
    metadata = {'COMMIT_SHA': args.head, 'BRANCH_NAME': args.branch}
    result = {'schema': SCHEMA, 'mode': args.mode, 'base': args.base, 'head': args.head}
    try:
        if args.selected_shard:
            if args.mode != 'pr':
                raise GateError('selected shards require PR mode')
            try:
                part, coordinate = full_shard_plan.selected_assignment(args.base, args.head, *args.selected_shard)
            except ValueError as error:
                raise GateError(str(error)) from error
            workspace = workspace or Workspace()
            workspace.ensure_commit(args.head)
            workspace.checkout(args.head)
            workspace.ensure_history(args.head)
            tested = run_impacted(workspace, part['selected'], part['build'], metadata, f"pr-{coordinate['index']}")
            result.update(part, **tested, selected_shard=coordinate)
        elif args.full_shard:
            try:
                architecture, number = args.full_shard.split(':')
                index = int(number)
                full_shard_plan.require_coordinates(architecture, index)
            except ValueError as error:
                raise GateError('invalid full-shard coordinates') from error
            result.update(gate_full_shard(workspace or Workspace(), args.head, metadata, architecture, index))
        else:
            gate = gate_pr if args.mode == 'pr' else gate_main
            result.update(gate(workspace or Workspace(), args.base, args.head, metadata))
        result['error'] = None
    except GateError as error:
        result['error'] = str(error)
    if result.get('error') or result.get('inputs'):
        result['verdict'] = 'fail'
    try:
        write_result(result, output)
    finally:
        safe_artifacts = publish_artifacts(output)
    print(json.dumps({key: result.get(key) for key in ['selection', 'error', 'verdict', 'inputs', 'budget_warnings']}))
    return 0 if safe_artifacts and passed(result) else 1


if __name__ == '__main__':
    require_scan_python()
    sys.exit(main())
