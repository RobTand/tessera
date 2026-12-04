#!/usr/bin/env python3
"""Start the Bazel gate on a BuildBuddy Remote Bazel runner and report its result.

Runs in the GitHub job. The runner executes tools/ci/bazel_gate.py and leaves
gate-result.json. Actions use the amd64 pool or hosted arm64 executors.
This script fetches the result and fails if the run or result is not valid.
"""
import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_shard_plan  # noqa: E402

API = 'https://app.buildbuddy.io/api/v1/'
IMAGE = ('docker://gcr.io/flame-public/rbe-ubuntu24-04@sha256:'
         '5f0c01e5f6d79e58d7a996330de33aa38ce599bf8431eaf27521e7602daadf50')
REPOSITORY = 'https://github.com/RobTand/tessera'
RESULT = 'gate-result.json'
ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'tessera.bazel-gate.v1'
GIT_SHA = r'[0-9a-f]{40}'
# Diagnostic logs, by suffix: each test or build run names its own.
DIAGNOSTICS = ('bazel-remote-grpc.log', 'execution_log.binpb.zst')
DONE = 'COMPLETE_INVOCATION_STATUS'
LOST = 'DISCONNECTED_INVOCATION_STATUS'
PARTIAL = 'PARTIAL_INVOCATION_STATUS'
RECONCILE_SECONDS = 10
RECONCILE_INTERVAL = 2
GATE_SHARD_CONCURRENCY = full_shard_plan.COUNT


class RemoteError(RuntimeError):
    pass


def _require_sha(value, field):
    if not isinstance(value, str) or not re.fullmatch(GIT_SHA, value):
        raise RemoteError(f'{field} must be a full lowercase Git SHA')
    return value


def extract_checking_base_sha(metadata):
    """Read the top-level SHA from a Mergify YAML mapping."""
    match = re.search(rf"^checking_base_sha:[ \t]*(['\"]?)({GIT_SHA})\1[ \t]*\r?$",
                      metadata or '', re.MULTILINE)
    return match.group(2) if match else None


def _read_mergify_note(git, head_ref, head):
    notes_ref = f'refs/notes/mergify/{head_ref}'
    if git('check-ref-format', notes_ref).returncode:
        return None
    git('fetch', '--no-tags', '--quiet', 'origin', f'+{notes_ref}:{notes_ref}')
    note = git('notes', f'--ref=mergify/{head_ref}', 'show', head)
    return note.stdout if note.returncode == 0 else None


def resolve_git_refs(event, *, batch_draft, merge_sha, root=ROOT, notes_reader=None):
    """Return the base and head of the tree that both gate jobs check."""
    def git(*args):
        try:
            return subprocess.run(['git', *args], cwd=root, capture_output=True,
                                  encoding='utf-8', errors='replace')
        except OSError as error:
            raise RemoteError('Cannot run Git to resolve gate commits') from error

    if not batch_draft:
        head = _require_sha(merge_sha, '--merge-sha')
        if git('cat-file', '-e', head).returncode:
            if git('fetch', '--quiet', '--no-tags', 'origin', head).returncode:
                raise RemoteError('Cannot fetch the GitHub merge commit')
        parent = git('rev-parse', f'{head}^1')
        base = parent.stdout.strip() if parent.returncode == 0 else None
        return _require_sha(base, 'First parent of the GitHub merge commit'), head

    try:
        pr = event['pull_request']
        head = pr['head']['sha']
    except (KeyError, TypeError) as error:
        raise RemoteError('Missing batch draft pull_request.head.sha') from error
    head = _require_sha(head, 'Batch draft pull_request.head.sha')
    head_ref = pr['head'].get('ref')
    if head_ref:
        note = notes_reader(head_ref, head) if notes_reader else _read_mergify_note(git, head_ref, head)
        base = extract_checking_base_sha(note)
        if base:
            return base, head

    body = pr.get('body')
    block = re.search(r'^```yaml[ \t]*\r?\n(.*?)^```[ \t]*\r?$', body,
                      re.MULTILINE | re.DOTALL) if isinstance(body, str) else None
    base = extract_checking_base_sha(block.group(1)) if block else None
    return _require_sha(base, 'Mergify checking_base_sha in the Git note or pull request body'), head


class BuildBuddy:
    def __init__(self, key, api=API):
        if not key:
            raise RemoteError('BUILDBUDDY_API_KEY is empty')
        self.key, self.api = key, api

    def call(self, method, body, timeout=120, raw=False):
        """JSON in; JSON out, or the raw body for GetFile."""
        base = (urllib.parse.urljoin(self.api, '/rpc/BuildBuddyService/')
                if method in ('GetExecution', 'CancelExecutions') else self.api)
        request = urllib.request.Request(
            base + method, data=json.dumps(body).encode(),
            headers={'x-buildbuddy-api-key': self.key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read() if raw else json.load(response)
        except (OSError, http.client.HTTPException, ValueError) as error:
            detail = re.sub(r'\w[\w+.-]*://\S+', '<URL>', str(error)).replace(self.key, '<redacted>')
            raise RemoteError(f'BuildBuddy {method} failed: {detail}') from None


def cancel_runs(client, invocation_ids):
    """Stop each live Bazel child before its runner. A failed lookup still permits parent cleanup."""
    def lookup(target, **options):
        try:
            reply = client.call('GetInvocation', {'selector': {'invocation_id': target}, **options}, timeout=30)
            row, = reply['invocation']
            if isinstance(row, dict):
                return row
        except (RemoteError, LookupError, TypeError, ValueError):
            pass
        print(f'Could not read remote run {target} for cancellation', flush=True)
        return {}

    seen = set()
    for invocation_id in dict.fromkeys(invocation_ids):
        parent = lookup(invocation_id, include_child_invocations=True)
        children = parent.get('childInvocations')
        for row in [*(children if isinstance(children, list) else []), {**parent, 'invocationId': invocation_id}]:
            target = row.get('invocationId') if isinstance(row, dict) else None
            if not isinstance(target, str) or not target or target in seen:
                continue
            seen.add(target)
            # BuildBuddy can return just the child ID, even after both runs have finished.
            if target != invocation_id and not row.get('invocationStatus'):
                row = lookup(target)
            if row.get('invocationStatus') == DONE:
                continue
            try:
                client.call('CancelExecutions', {'invocation_id': target}, timeout=60)
                print(f'Requested cancellation of remote run {target}', flush=True)
            except RemoteError:
                print(f'Could not cancel remote run {target}', flush=True)


def cancel_main(argv):
    parser = argparse.ArgumentParser(description='Cancel the BuildBuddy runs recorded by this job.')
    parser.add_argument('--record', type=Path, required=True)
    record = parser.parse_args(argv).record
    try:
        ids = record.read_text().split()
    except FileNotFoundError:
        return 0
    if ids:
        key = os.environ.get('BUILDBUDDY_API_KEY')
        if key:
            cancel_runs(BuildBuddy(key), ids)
        else:
            print('Cannot cancel recorded runs without BUILDBUDDY_API_KEY', flush=True)
    return 0


def history_environment(environ):
    return {
        name: value for name, value in environ.items()
        if (name in ('PATH', 'HOME', 'TMPDIR', 'LANG', 'VIRTUAL_ENV',
                     'BUILDBUDDY_ARTIFACTS_DIRECTORY', 'BBRUN_FINAL_SCAN')
            or name.startswith(('LC_', 'UV_', 'PYTHON')))
        and not name.endswith(('_API_KEY', '_TOKEN'))
    }


def prepare_full_history(expected_commit, root=None):
    """Runner-only: hydrate origin without exposing Git diagnostics or credentials."""
    import json
    from pathlib import Path
    import re
    import subprocess

    root = Path.cwd() if root is None else Path(root)
    environment = history_environment(os.environ)
    environment.pop('BBRUN_FINAL_SCAN', None)
    facts = {'fetched': False, 'objects': 0, 'HEAD': None}
    stage = 'validate-commit'

    def git(arguments, *, accepted=(0,), failure='Git command failed'):
        result = subprocess.run(['git', '-c', 'gc.auto=0', '-c', 'maintenance.auto=false',
                                 *arguments], cwd=root, env=environment,
                                capture_output=True, text=True, timeout=300)
        if result.returncode not in accepted:
            raise RuntimeError(failure)
        return result

    try:
        if not re.fullmatch(r'[0-9a-f]{40}', expected_commit):
            raise RuntimeError('a full lowercase commit SHA is required')
        stage = 'git-version'
        version = git(['--version']).stdout
        match = re.match(r'git version (\d+)\.(\d+)', version)
        if not match or tuple(map(int, match.groups())) < (2, 36):
            raise RuntimeError('Git 2.36 or newer is required for fetch --refetch --no-filter')
        stage = 'shallow-check'
        shallow = git(['rev-parse', '--is-shallow-repository']).stdout.strip()
        if shallow not in ('true', 'false'):
            raise RuntimeError('cannot determine whether checkout is shallow')
        fetch = ['fetch', '--refetch', '--no-filter', '--tags']
        if shallow == 'true':
            fetch.append('--unshallow')
        fetch.extend(['origin', '+refs/heads/*:refs/remotes/origin/*'])
        stage = 'fetch'
        git(fetch, failure='full fetch with --refetch --no-filter failed; refusing Bazel')
        facts['fetched'] = True
        stage = 'head-check'
        head = git(['rev-parse', '--verify', 'HEAD']).stdout.strip()
        if re.fullmatch(r'[0-9a-f]{40}', head):
            facts['HEAD'] = head
        if head != expected_commit:
            raise RuntimeError('HEAD differs from requested commit after full fetch')
        stage = 'object-check'
        objects = git(['rev-list', '--objects', '--missing=print', '--all', 'HEAD'],
                      failure='cannot verify complete object graph').stdout.splitlines()
        if not objects or any(line.startswith('?') for line in objects):
            raise RuntimeError('missing objects remain after full fetch')
        if any(not re.fullmatch(r'[0-9a-f]{40}', line.split(' ', 1)[0]) for line in objects):
            raise RuntimeError('cannot verify object identifiers')
        facts['objects'] = len(objects)
        # A successful unfiltered refetch can leave old promisor pack markers.
        # Only discard their metadata after proving the reachable graph complete.
        stage = 'promisor-cleanup'
        pack = root / Path(git(['rev-parse', '--git-path', 'objects/pack']).stdout.strip())
        if pack.resolve() != (ROOT / '.git/objects/pack').resolve():
            raise RuntimeError('the Remote Bazel clone has a nonstandard object-pack path')
        for marker in (ROOT / '.git/objects/pack').glob('*.promisor'):
            try:
                marker.unlink()
            except FileNotFoundError:
                pass
        stage = 'partial-clone-cleanup'
        for name in ('remote.origin.promisor', 'remote.origin.partialclonefilter',
                     'extensions.partialclone'):
            git(['config', '--local', '--unset-all', name], accepted=(0, 5),
                failure='cannot remove partial-clone metadata')
        stage = 'metadata-check'
        metadata = git(['config', '--get-regexp',
                        r'^(remote\..*\.(promisor|partialclonefilter)|extensions\.partialclone)$'],
                       accepted=(0, 1), failure='cannot verify partial-clone metadata')
        if metadata.returncode != 1 or any((ROOT / '.git/objects/pack').glob('*.promisor')):
            raise RuntimeError('promisor metadata remains after full fetch')
        stage = 'shallow-check'
        if git(['rev-parse', '--is-shallow-repository']).stdout.strip() != 'false':
            raise RuntimeError('shallow history remains after full fetch')
        return True
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        print(f'full history preparation failed: {stage} ({type(error).__name__})',
              file=sys.stderr, flush=True)
        return False
    finally:
        print('full history: ' + json.dumps(facts, sort_keys=True), flush=True)

def run_request(args, full_shard=None, selected_shard=None):
    if not args.base or not args.head:
        raise RemoteError('empty base or head: the queue-aware refs were unavailable')
    command = ['tools/ci/bazel_gate.py', args.mode, '--base', args.base,
               '--head', args.head, '--branch', args.branch]
    if selected_shard is not None:
        index, plan = selected_shard
        if (args.mode != 'pr' or full_shard is not None or type(index) is not int
                or index not in range(len(plan['shards']))):
            raise RemoteError('invalid selected-shard coordinates')
        command.extend(['--selected-shard', *full_shard_plan.selected_arguments(plan, index)])
    elif full_shard is not None:
        arch, index = full_shard
        try:
            full_shard_plan.require_coordinates(arch, index)
        except ValueError as error:
            raise RemoteError(str(error)) from error
        command.extend(['--full-shard', f'{arch}:{index}'])
    else:
        command.append('--plan-full')
    return {
        'repo': args.repo,
        'branch': args.branch,
        'commit_sha': args.checkout or args.head,
        # The runner image's Python 3.12 is the version Tessera's gate runs.
        'steps': [{'run': 'python3 ' + shlex.join(command)}],
        'env': {'GIT_REPO_DEFAULT_BRANCH': 'master', 'PYTHONDONTWRITEBYTECODE': '1'},
        'platform_properties': {
            # The runner hosts only the Bazel client; tests go to remote execution.
            'EstimatedCPU': str(args.cpu),
            'EstimatedMemory': args.memory,
            # 1,030 test actions' input trees; see .bazelrc's --nobuild_runfile_links.
            'EstimatedFreeDiskBytes': '50GB',
            'container-image': IMAGE,
            'workload-isolation-type': 'firecracker',
            'recycle-runner': 'true',
        },
        # BuildBuddy's free tier disconnects every Remote Bazel run at one hour.
        'timeout': f'{min(args.timeout, 55)}m',
        'wait_until': 'QUEUED',
    }


def _single_record(reply, field):
    if isinstance(reply, dict) and not reply.get('nextPageToken') and not reply.get('next_page_token'):
        rows = reply.get(field)
        if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict):
            return rows[0]
    return {}


def _invocation_record(reply, invocation_id):
    row = _single_record(reply, 'invocation')
    identity = row.get('id')
    if (isinstance(identity, dict) and identity.get('invocationId') == invocation_id
            and all(record.get(key, invocation_id) == invocation_id
                    for record in (row, identity) for key in ('invocationId', 'invocation_id'))):
        return row
    return {}


def _execution_failure(reply, invocation_id):
    row = _single_record(reply, 'execution')
    execution_id = row.get('executionId')
    if (row.get('actionMnemonic') != 'RemoteBazelRun' or row.get('stage') not in ('COMPLETED', 4)
            or not isinstance(execution_id, str) or not execution_id.strip()
            or any(row.get(key, invocation_id) != invocation_id for key in ('invocationId', 'invocation_id'))):
        return None
    status = row.get('status', {})
    code = status.get('code', 0) if isinstance(status, dict) else None
    exit_code = row.get('exitCode', 0)
    if type(code) is not int or type(exit_code) is not int:
        return None
    if code:
        return 'invocation cancelled' if code == 1 else f'RPC status {code}'
    if exit_code:
        return f'exit code {exit_code}'
    return None


def await_invocation(client, invocation_id, deadline, interval=None, clock=time.monotonic, sleep=time.sleep,
                     retries=3):
    """Wait for this runner's terminal invocation record."""
    errors = polls = 0
    reconcile_until = None
    reconciling = False

    def budget():
        remaining = (reconcile_until if reconciling else deadline) - clock()
        if remaining <= 0:
            reason = 'disconnected' if reconciling else 'did not finish in time'
            raise RemoteError(f'remote run {invocation_id} {reason}')
        return remaining

    while True:
        delay = interval if interval is not None else (3 if polls < 5 else 5)
        polls += 1
        timeout = min(budget(), RECONCILE_INTERVAL if reconciling else 120)
        try:
            reply = client.call('GetInvocation', {'selector': {'invocation_id': invocation_id},
                                                  'include_artifacts': True}, timeout=timeout)
            errors = 0
        except RemoteError:
            if not reconciling:
                errors += 1
                remaining = deadline - clock()
                if errors > retries or remaining <= 0:
                    raise
                sleep(min(15 if interval is None else interval, remaining))
                continue
            reply = {}
        budget()
        invocation = _invocation_record(reply, invocation_id)
        status = invocation.get('invocationStatus')
        if status == DONE:
            return invocation
        if status == LOST:
            if reconcile_until is None:
                reconcile_until = min(deadline, clock() + RECONCILE_SECONDS)
            reconciling = True
        elif status == PARTIAL:
            reconciling = False
        if reconciling:
            next_poll = clock() + RECONCILE_INTERVAL
            timeout = min(budget(), RECONCILE_INTERVAL)
            try:
                evidence = client.call('GetExecution', {'execution_lookup': {'invocation_id': invocation_id}},
                                       timeout=timeout)
            except RemoteError:
                evidence = {}
            budget()
            failure = _execution_failure(evidence, invocation_id)
            if failure:
                raise RemoteError(f'remote run {invocation_id} disconnected: {failure}')
            delay = next_poll - clock()
        delay = min(delay, budget())
        if delay > 0:
            sleep(delay)


def diagnostics(client, invocation):
    for artifact in invocation.get('artifacts', []):
        name = artifact.get('name', '')
        if name.endswith(DIAGNOSTICS):
            yield Path(name).name, client.call('GetFile', {'uri': artifact['uri']}, timeout=300, raw=True)


def fetch(client, invocation, name):
    for artifact in invocation.get('artifacts', []):
        if artifact.get('name') == name:
            return client.call('GetFile', {'uri': artifact['uri']}, timeout=300, raw=True)
    return None


def parse_result(raw, head):
    if raw is None:
        raise RemoteError(f'the remote run left no {RESULT}')
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RemoteError(f'{RESULT} is not JSON: {error}') from error
    if not isinstance(result, dict) or result.get('schema') != SCHEMA or result.get('head') != head:
        raise RemoteError(f'{RESULT} has the wrong schema or head')
    if result.get('mode') not in ('pr', 'main'):
        raise RemoteError(f'{RESULT} has the wrong mode')
    if (result.get('error') is None and result.get('mode') == 'pr'
            and 'full_populations' not in result and 'selected_plan' not in result and result.get('verdict') not in (
            'pass', 'fail', 'skipped')):
        raise RemoteError(f'{RESULT} has no verdict')
    if (result.get('error') is None and result['mode'] == 'main'
            and 'full_populations' not in result and 'full_shard' not in result
            and set(result.get('architectures', {})) != {'amd64', 'arm64'}):
        raise RemoteError(f'{RESULT} has no complete post-merge verdict')
    return result


def selected_parts(plan):
    """Verify the plan before submission and again when merging independent receipts."""
    try:
        manifest = plan['selected_plan']
        parts = manifest['shards']
        impact = plan['graph_impact']
        if (plan['schema'] != SCHEMA or plan['mode'] != 'pr' or plan['selection'] != 'impacted'
                or plan['error'] is not None or 'full_populations' in plan
                or not isinstance(plan['inputs'], list)
                or (impact is not None and (not isinstance(impact, dict) or type(impact.get('exit')) is not int))
                or not isinstance(parts, list) or not 2 <= len(parts) <= full_shard_plan.COUNT
                or any(not isinstance(part, dict) or set(part) != {'selected', 'build'} for part in parts)
                or manifest['digest'] != full_shard_plan.selected_digest(plan['base'], plan['head'], parts)):
            raise ValueError
        for field in ('selected', 'build'):
            labels = [label for part in parts for label in part[field]]
            if (any(not isinstance(part[field], list) for part in parts)
                    or any(not isinstance(label, str) or not label or any(c.isspace() for c in label)
                           for label in labels)
                    or sorted(labels) != plan[field] or len(labels) != len(set(labels))):
                raise ValueError
        if set(plan['selected']).intersection(plan['build']) or any(not part['selected'] for part in parts):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise RemoteError('invalid impacted shard plan or target union') from error
    return parts


def merge_selected_shards(plan, parts):
    assignments = selected_parts(plan)
    count = len(assignments)
    if len(parts) != count:
        raise RemoteError('impacted run is missing shard records')
    seen, failed, warnings, inputs = set(), [], [], list(plan['inputs'])
    for row in parts:
        try:
            shard = row['selected_shard']
            index = shard['index']
            if (type(index) is not int or index not in range(count) or index in seen
                    or type(shard['count']) is not int or shard['count'] != count
                    or shard['digest'] != plan['selected_plan']['digest'] or row['error'] is not None
                    or any(row[key] != plan[key] for key in ('schema', 'head', 'mode', 'base'))
                    or any(row[key] != assignments[index][key] for key in ('selected', 'build'))):
                raise ValueError
            seen.add(index)
            if (type(row['bazel_exit']) is not int or not isinstance(row['failed'], list)
                    or not set(row['failed']) <= set(row['selected'])
                    or len(row['failed']) != len(set(row['failed']))
                    or not isinstance(row['inputs'], list) or not all(isinstance(s, str) for s in row['inputs'])
                    or not isinstance(row['budget_warnings'], list)):
                raise ValueError
            bad = row['bazel_exit'] or row['failed'] or row['inputs']
            if row['verdict'] != ('fail' if bad else 'pass'):
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise RemoteError('invalid impacted shard assignment or test/build verdict') from error
        failed.extend(row['failed'])
        warnings.extend(row['budget_warnings'])
        inputs.extend(row['inputs'])
        if row['bazel_exit']:
            inputs.append(f"bazel impacted shard {index} exited {row['bazel_exit']}")
    verdict = 'fail' if failed or inputs or (plan['graph_impact'] or {}).get('exit') else 'pass'
    merged = dict(plan, failed=sorted(failed), inputs=inputs, budget_warnings=warnings, verdict=verdict)
    del merged['selected_plan']
    return merged


def merge_full_shards(plan, parts):
    """Accept every complete, disjoint shard result per requested arch."""
    arches = ['amd64'] if plan['mode'] == 'pr' else ['amd64', 'arm64']
    digest = plan.get('full_plan_digest')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise RemoteError('full plan has no valid plan digest')
    if set(plan.get('full_populations', {})) != set(arches):
        raise RemoteError('full plan has the wrong architecture populations')
    if len(parts) != full_shard_plan.COUNT * len(arches):
        raise RemoteError('full run is missing shard records')
    merged = dict(plan, inputs=list(plan.get('inputs', [])))
    records = {}
    for arch in arches:
        expected = plan['full_populations'][arch]
        rows = [part for part in parts if part.get('full_shard', {}).get('architecture') == arch]
        if (len(rows) != full_shard_plan.COUNT
                or {part['full_shard'].get('index') for part in rows} != set(range(full_shard_plan.COUNT))
                or any(type(part['full_shard'].get('index')) is not int for part in rows)):
            raise RemoteError('full run has missing or duplicate shard coordinates')
        rows.sort(key=lambda row: row['full_shard']['index'])
        for kind, field in (('tests', 'selected'), ('rules', 'full_rules')):
            labels = [label for row in rows for label in row.get(field, [])]
            if (not expected.get(kind) or len(expected[kind]) != len(set(expected[kind]))
                    or len(labels) != len(set(labels)) or set(labels) != set(expected[kind])):
                raise RemoteError('full shard union differs from the planned ' + kind)
        failed, warnings, bad = set(), [], False
        for row in rows:
            if row['full_shard'].get('plan_digest') != digest:
                raise RemoteError('full shard plan digest differs from the initial plan')
            if row.get('head') != plan['head'] or row.get('mode') != plan['mode'] or row.get('error'):
                raise RemoteError('full shard has the wrong head, mode or an error')
            if (row.get('verdict') not in ('pass', 'fail', 'skipped')
                    or type(row.get('bazel_exit')) is not int
                    or not isinstance(row.get('failed'), list)
                    or (row.get('verdict') == 'skipped' and row['selected'])
                    or not set(row['failed']) <= set(row['selected'])):
                raise RemoteError('full shard has no valid test/build verdict')
            if row['bazel_exit'] and not (row['bazel_exit'] == 3 and row['failed']):
                merged['inputs'].append(f"bazel full shard {arch}:{row['full_shard']['index']} exited {row['bazel_exit']}")
            merged['inputs'].extend(row.get('inputs', []))
            failed.update(row['failed'])
            warnings.extend(row.get('budget_warnings', []))
            bad |= bool(row['bazel_exit'] or row['failed'] or row['verdict'] == 'fail')
        records[arch] = {'verdict': 'fail' if bad else 'pass', 'failed': sorted(failed),
                         'tests': len(expected['tests']), 'budget_warnings': warnings,
                         'missed': [] if plan.get('selection_error') else sorted(failed - set(plan['selected']))}
    merged.pop('full_populations')
    if plan['mode'] == 'pr':
        merged.update({key: records['amd64'][key]
                       for key in ('verdict', 'failed', 'budget_warnings')})
    else:
        merged['architectures'] = records
    return merged


def outputs(result):
    """GitHub step outputs for the pull request gate."""
    if result.get('mode') != 'pr':
        return {}
    impact = result.get('graph_impact') or {}
    ok = (not result.get('error') and not result.get('inputs') and not impact.get('exit')
          and 'selected_plan' not in result and result.get('verdict') in ('pass', 'skipped'))
    return {'tests': 'success' if ok else 'failure'}


def bisect_verdict(plan, failed):
    """A red window's verdict for one merge: its own selection (base = the head before it) against the failures."""
    missed = [] if plan.get('selection_error') else sorted(set(failed) - set(plan['selected']))
    return dict({key: value for key, value in plan.items() if key != 'full_populations'}, architectures={'amd64': {
        'verdict': 'fail', 'failed': sorted(failed), 'tests': len(plan['selected']), 'budget_warnings': [],
        'missed': missed}})


def post_merge_record(result, prs, seconds):
    """One machine-readable line per post-merge run."""
    failures = {arch: info['failed'] for arch, info in result.get('architectures', {}).items()}
    missed = {arch: info['missed'] for arch, info in result.get('architectures', {}).items()}
    if result.get('error') or result.get('inputs') or result.get('selection_error'):
        verdict = 'gate-error'
    elif missed.get('amd64'):
        verdict = 'detection-miss'
    elif failures.get('amd64') or result.get('architectures', {}).get('amd64', {}).get('verdict') == 'fail':
        verdict = 'selected-but-failed'
    elif failures.get('arm64') or result.get('architectures', {}).get('arm64', {}).get('verdict') == 'fail':
        verdict = 'arm64-only'
    else:
        verdict = 'pass'
    return {'merge_sha': result['head'], 'base_sha': result['base'], 'prs': prs,
            'verdict': verdict, 'selection': result.get('selection'),
            'selected': len(result.get('selected', [])),
            'tests': {arch: row['tests'] for arch, row in result.get('architectures', {}).items()},
            'failures': failures, 'missed': missed, 'seconds': round(seconds, 1),
            'error': result.get('error'), 'selection_error': result.get('selection_error'),
            'inputs': result.get('inputs'),
            'invocations': result.get('invocations', []),
            'budget_warnings': {arch: row.get('budget_warnings', [])
                                for arch, row in result.get('architectures', {}).items()}}


def explain(result, prs):
    lines = [f"Bazel gate ({result['mode']}) {result['base'][:12]}..{result['head'][:12]}"]
    if result.get('error'):
        lines.append(f"Detection failed: {result['error']}")
    if result.get('selection_error'):
        lines.append('Post-merge selection failed: ' + result['selection_error'])
    if result.get('inputs'):
        lines.append('Stale generated inputs, parity drift or growing budgets; fix with '
                     'tools/bazel/generate.sh: ' + '; '.join(result['inputs']))
    if result['mode'] == 'pr':
        lines.append(f"Selection: {result.get('selection')}, {len(result.get('selected', []))} tests")
        impact = result.get('graph_impact')
        if impact:
            lines.append('graph-impact: ' + impact['summary'])
            lines.extend('graph-impact: FAIL ' + line for line in impact['failures'])
        lines.extend(f"BUDGET_WARNING: {row['nodeid']}: {row['seconds']:.3f}s > "
                     f"{row['budget_seconds']:.3f}s policy ({row['label']})"
                     for row in result.get('budget_warnings', []))
        lines.extend(f'FAILED: {label}' for label in result.get('failed', []))
    else:
        lines.append(f"Merged PRs: {', '.join(f'#{pr}' for pr in prs) or 'unknown'}")
        for arch, info in result.get('architectures', {}).items():
            lines.extend(f"BUDGET_WARNING: {row['nodeid']}: {row['seconds']:.3f}s > "
                         f"{row['budget_seconds']:.3f}s policy ({arch}, {row['label']})"
                         for row in info.get('budget_warnings', []))
            for label in info['failed']:
                caught = 'not selected: detection miss' if label in info['missed'] else 'was selected'
                if result.get('selection_error'):
                    caught = 'selection unavailable: detection failed'
                elif arch == 'arm64':
                    caught = 'arm64 runs only after merge'
                lines.append(f'FAILED on {arch}: {label} ({caught})')
    return '\n'.join(lines)


def aggregate(needs):
    """Require the Bazel job, its test verdict, and the boundary job to pass."""
    gate = needs.get('bazel', {})
    if gate.get('result') != 'success':
        raise RuntimeError('The Bazel job failed: see the Bazel job')
    if gate.get('outputs', {}).get('tests') != 'success':
        raise RuntimeError('The Bazel gate failed: see the Bazel job')
    if needs.get('boundary', {}).get('result') != 'success':
        raise RuntimeError('The boundary job failed: see it')


def write_github(path_variable, text):
    path = os.environ.get(path_variable)
    if path:
        with open(path, 'a') as handle:
            handle.write(text)


def git_refs_main(argv):
    parser = argparse.ArgumentParser(prog='remote_gate.py git-refs')
    parser.add_argument('--event', type=Path, default=os.environ.get('GITHUB_EVENT_PATH'))
    parser.add_argument('--batch-draft', choices=['true', 'false'], required=True)
    parser.add_argument('--merge-sha', required=True)
    args = parser.parse_args(argv)
    if args.event is None:
        parser.error('set --event or GITHUB_EVENT_PATH')
    try:
        event = json.loads(args.event.read_text(encoding='utf-8'))
        base, head = resolve_git_refs(event, batch_draft=args.batch_draft == 'true',
                                      merge_sha=args.merge_sha, root=ROOT)
    except (OSError, ValueError):
        parser.exit(1, 'Cannot read the GitHub event JSON\n')
    except RemoteError as error:
        parser.exit(1, f'{error}\n')
    refs = f'base={base}\nhead={head}\n'
    write_github('GITHUB_OUTPUT', refs)
    print(refs, end='')
    return 0


def execute(client, args):
    """Run PR shards concurrently. Run post-merge shards in order."""

    stopped = threading.Event()
    record_lock = threading.Lock()

    def pause(seconds):
        if stopped.wait(seconds):
            raise CancelledError()

    def run(coordinates=None, *, selected_shard=None):
        if stopped.is_set():
            raise CancelledError()
        request = run_request(args, full_shard=coordinates, selected_shard=selected_shard)
        invocation_id = client.call('Run', request, timeout=600).get('invocationId')
        if not invocation_id:
            raise RemoteError('BuildBuddy Run returned no invocation id')
        record = {'id': invocation_id, 'full_shard': coordinates, 'success': None}
        invocation = None
        # Each worker owns its Run from acknowledgement until the runner reaches a terminal state.
        try:
            with record_lock:
                write_github('REMOTE_SHARDS', invocation_id + '\n')
            if stopped.is_set():
                raise CancelledError()
            print(f'Remote Bazel run: https://app.buildbuddy.io/invocation/{invocation_id}', flush=True)
            deadline = time.monotonic() + (int(request['timeout'][:-1]) + 10) * 60
            invocation = await_invocation(client, invocation_id, deadline, sleep=pause)
        except CancelledError:
            return None, record
        finally:
            if invocation is None:
                stopped.set()
                cancel_runs(client, [invocation_id])
        for name, data in diagnostics(client, invocation):
            (args.output_dir / f'{invocation_id}-{name}').write_bytes(data)
        result = parse_result(fetch(client, invocation, RESULT), args.head)
        if result.get('mode') != args.mode or result.get('base') != args.base:
            raise RemoteError('remote result has the wrong mode or base')
        # Retain each result for diagnostics; the workflow scans everything before upload.
        (args.output_dir / f'{invocation_id}-{RESULT}').write_text(json.dumps(result, indent=2))
        record['success'] = invocation.get('success') is True
        if selected_shard is not None:
            if result.get('error'):
                raise RemoteError(f"selected shard {selected_shard[0]}: {result['error']}")
            coordinate = result.get('selected_shard')
            if not isinstance(coordinate, dict) or coordinate.get('index') != selected_shard[0]:
                raise RemoteError('remote result has the wrong selected shard index')
            record['selected_shard'] = result['selected_shard']
        elif 'selected_shard' in result:
            raise RemoteError('unexpected selected shard result')
        if (invocation.get('success') is not True and result.get('verdict') != 'fail'
                and not result.get('error') and not result.get('inputs')):
            result.setdefault('inputs', []).append('remote runner did not succeed: ' + invocation_id)
            result['verdict'] = 'fail'
        return result, record

    def parallel(submit, items, merge):
        def failed(row):
            return row.get('verdict') == 'fail' or row.get('error') or row.get('inputs')

        def worker(item):
            try:
                row, record = submit(item)
            except CancelledError:
                return None
            except BaseException:
                stopped.set()
                raise
            if row is not None and failed(row):
                stopped.set()
            return row, record

        with ThreadPoolExecutor(max_workers=min(GATE_SHARD_CONCURRENCY, len(items))) as workers:
            try:
                completed = [part for part in workers.map(worker, items) if part is not None]
            finally:
                stopped.set()
        runs.extend(record for _, record in completed)
        rows = [row for row, _ in completed if row is not None]
        if len(rows) < len(items):
            row = next(row for row in rows if failed(row))
            return dict(plan, verdict='fail', failed=row.get('failed', []), inputs=row.get('inputs', []),
                        budget_warnings=row.get('budget_warnings', []), error=row.get('error'))
        return merge(plan, rows)

    plan, initial = run()
    runs = [initial]
    if 'selected_plan' in plan and not plan.get('error') and not plan.get('inputs'):
        parts = selected_parts(plan)
        if (plan['graph_impact'] or {}).get('exit') or plan.get('verdict') == 'fail':
            result = dict(plan, verdict='fail')
        else:
            def submit(index):
                return run(selected_shard=(index, plan['selected_plan']))

            result = parallel(submit, range(len(parts)), merge_selected_shards)
    elif args.failed and not plan.get('error') and not plan.get('inputs'):
        result = bisect_verdict(plan, args.failed.split(','))
    elif 'full_populations' in plan and not plan.get('error') and not plan.get('inputs'):
        arches = ['amd64'] if args.mode == 'pr' else ['amd64', 'arm64']
        coordinates = [(arch, index) for arch in arches for index in range(full_shard_plan.COUNT)]
        if args.mode == 'pr':
            if plan.get('selection') != 'fallback':
                raise RemoteError('only gate fallback may submit parallel full shards')
            result = parallel(run, coordinates, merge_full_shards)
        else:
            completed = [run(coordinate) for coordinate in coordinates]
            runs.extend(record for _, record in completed)
            result = merge_full_shards(plan, [part for part, _ in completed])
    else:
        result = plan
    result['invocations'] = runs
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['cancel']:
        return cancel_main(argv[1:])
    if argv[:1] == ['git-refs']:
        return git_refs_main(argv[1:])
    if argv[:1] == ['aggregate']:
        try:
            aggregate(json.loads(os.environ['NEEDS_JSON']))
        except (RuntimeError, KeyError, ValueError) as error:
            sys.exit(str(error))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pr', 'main'])
    parser.add_argument('--base', default='')
    parser.add_argument('--head', required=True)
    parser.add_argument('--checkout', default='', help='commit the runner clones before the gate fetches HEAD')
    parser.add_argument('--branch', required=True)
    parser.add_argument('--repo', default=REPOSITORY)
    parser.add_argument('--prs', default='', help='comma-separated merged PR numbers')
    parser.add_argument('--failed', default='', help='main only: labels a red record failed; run only this '
                        "merge's selection (--base = the head before the merge) and record its verdict")
    parser.add_argument('--cpu', type=int, default=4)
    parser.add_argument('--memory', default='8GB')
    parser.add_argument('--timeout', type=int, default=45, help='minutes')
    parser.add_argument('--output-dir', type=Path, default=Path('gate-output'))
    args = parser.parse_args(argv)
    prs = [int(pr) for pr in args.prs.split(',') if pr]
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        client = BuildBuddy(os.environ.get('BUILDBUDDY_API_KEY', ''))
        result = execute(client, args)
    except RemoteError as error:
        print(f'::error::{error}', flush=True)
        write_github('GITHUB_OUTPUT', 'tests=failure\n')
        return 1
    (args.output_dir / RESULT).write_text(json.dumps(result, indent=2))
    summary = explain(result, prs)
    print(summary, flush=True)
    write_github('GITHUB_STEP_SUMMARY', '```\n' + summary + '\n```\n')
    values = outputs(result)
    write_github('GITHUB_OUTPUT', ''.join(f'{k}={v}\n' for k, v in values.items()))
    ok = not result.get('error') and not result.get('inputs')
    if args.mode == 'main':
        record = post_merge_record(result, prs, time.monotonic() - started)
        line = json.dumps(record)
        (args.output_dir / 'post-merge-record.jsonl').write_text(line + '\n')
        print('POST_MERGE_RECORD ' + line, flush=True)
        write_github('GITHUB_STEP_SUMMARY', f'\n`POST_MERGE_RECORD {line}`\n')
        ok = ok and record['verdict'] == 'pass'
    else:
        ok = ok and values.get('tests') == 'success'
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
