"""Quarantine cannot hide regressions in the same change."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('gate_select', ROOT / 'tools/ci/gate_select.py')
select = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(select)
QUARANTINE = 'tools/ci/gate_quarantine.json'


def policy_at(root, monkeypatch):
    """tools/ci/gate_policy.py, the gate's quarantine check, reading `root`."""
    spec = importlib.util.spec_from_file_location('gate_policy', ROOT / 'tools/ci/gate_policy.py')
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    monkeypatch.setattr(policy, 'ROOT', root)
    monkeypatch.setattr(policy, 'budget_policy', lambda *args: None)
    return policy


def entry(target='tests/test_one.py::test_bad', issue=3201):
    return {'target': target, 'issue': issue, 'lane': 'torch'}


@pytest.mark.parametrize('current', [
    [entry(), entry('tests/test_other.py')],
    [entry('tests/test_one.py')],
    [entry(issue=3202)],
])
def test_quarantine_growth_cannot_accompany_code_changes(current):
    with pytest.raises(ValueError, match='quarantine-only'):
        select.quarantine_policy(current, [entry()],
                                 [QUARANTINE, 'src/tessera/owner.py'])


@pytest.mark.parametrize('changed', [[QUARANTINE], [QUARANTINE, 'docs/ci_gate.md']])
def test_quarantine_only_change_can_add_entries(changed):
    select.quarantine_policy([entry(), entry('tests/test_other.py')],
                             [entry()], changed)


def test_removal_and_file_to_exact_node_are_always_allowed():
    select.quarantine_policy([entry()],
        [entry('tests/test_one.py'), entry('tests/test_other.py')],
        [QUARANTINE, 'src/tessera/owner.py'])


def test_first_policy_bootstraps_when_base_has_no_policy():
    select.quarantine_policy([entry()], None, [QUARANTINE, 'tools/ci/gate_select.py'])


@pytest.mark.parametrize('response', [{'state': 'closed'}, {'state': 'open', 'pull_request': {}}])
def test_owner_must_be_an_open_issue(response):
    with pytest.raises(ValueError, match='open issue'):
        select.check_quarantine_owners([entry()], fetch=lambda issue: response)


def test_owner_lookup_is_deduplicated():
    calls = []
    def fetch(issue):
        calls.append(issue)
        return {'state': 'open'}
    select.check_quarantine_owners([entry(), entry('tests/test_other.py')], fetch=fetch)
    assert calls == [3201]


def test_owner_api_failure_is_no_verdict():
    def unavailable(issue):
        raise TimeoutError('GitHub unavailable')
    with pytest.raises(RuntimeError, match='no verdict'):
        select.check_quarantine_owners([entry()], fetch=unavailable)


def test_owner_rate_limit_and_server_error_are_no_verdict():
    import urllib.error
    for status in (403, 429, 500, 503):
        def fetch(issue):
            raise urllib.error.HTTPError('https://api.github.com', status, 'unavailable', {}, None)
        with pytest.raises(RuntimeError, match='no verdict'):
            select.check_quarantine_owners([entry()], fetch=fetch)


def _captured_request(monkeypatch, token):
    import io
    import json
    seen = {}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout):
        seen['headers'] = {key.lower(): value for key, value in request.header_items()}
        return Response(json.dumps({'state': 'open'}).encode())

    if token is None:
        monkeypatch.delenv('GITHUB_TOKEN', raising=False)
    else:
        monkeypatch.setenv('GITHUB_TOKEN', token)
    monkeypatch.setattr(select.urllib.request, 'urlopen', urlopen)
    assert select.fetch_quarantine_owner(3201) == {'state': 'open'}
    return seen['headers']


def test_owner_lookup_authenticates_with_the_workflow_token(monkeypatch):
    # Unauthenticated REST shares a small per-IP limit across hosted runners
    # and returned HTTP 403 in run 41289555169; the job token avoids that.
    headers = _captured_request(monkeypatch, 'job-token')
    assert headers['authorization'] == 'Bearer job-token'


def test_owner_lookup_without_a_token_stays_anonymous(monkeypatch):
    assert 'authorization' not in _captured_request(monkeypatch, None)


_OLD = 'tests/test_old.py::test_known_bad'
_NEW = 'tests/test_new.py::test_regress'


@pytest.mark.parametrize('config', [
    {'lanes': {'bytes': [], 'torch': [_OLD, _NEW]}, 'issues': {_OLD: 1566, _NEW: 1},
     'entries': [{'lane': 'torch', 'target': _OLD, 'issue': 1566}]},
    {'entries': [{'lane': 'torch', 'target': _OLD, 'issue': 1566}]},
    {'lanes': {'bytes': [], 'torch': [_OLD]}, 'issues': {_OLD: 1566}, 'unexpected': []},
    {'lanes': {'bytes': [], 'torch': [_OLD], 'cuda': []}, 'issues': {_OLD: 1566}},
    {'lanes': {'bytes': [], 'torch': [_OLD]}, 'issues': {_OLD: 1566, _NEW: 1}},
], ids=['split', 'entries_only', 'extra', 'unknown_lane', 'extra_owner'])
def test_exclusion_entries_rejects_unvalidated_quarantine_shapes(config):
    """The reviewer's closed-owner bypass shapes fail the schema itself."""
    with pytest.raises(ValueError, match='quarantine schema'):
        select.exclusion_entries(config)

@pytest.mark.parametrize('target', ['tests/test_one.py::', 'tests/test_one.py::test_bad[a',
                                    'tests/../test_one.py', '/tests/test_one.py'])
def test_quarantine_rejects_non_exact_syntax(target):
    with pytest.raises(ValueError, match='exact'):
        select.exclusion_entries({'lanes': {'bytes': [], 'torch': [target]}, 'issues': {target: 3201}})


def test_base_must_exist_before_bootstrap(tmp_path):
    import subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        select.base_quarantine(tmp_path, 'a' * 40)


@pytest.mark.parametrize('target,code', [
    ('tests/test_one.py::test_bad[a]', 0),
    ('tests/test_one.py::test_bad[ab]', 1),
    ('tests/test_one.py::test_bad[a', 4),
    ('tests/test_one.py::', 4),
    ('tests/test_one.py::test_missing', 4),
    ('tests/test_one.py', 5),
])
def test_collection_deselects_only_exact_nodes(tmp_path, target, code):
    import json, os, subprocess, sys
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_one.py').write_text(
        'import pytest\n@pytest.mark.parametrize("value", ["a", "ab"])\n'
        'def test_bad(value): assert value != "a"\n')
    env = dict(os.environ, GATE_ASSIGNED_FILES=json.dumps(['tests/test_one.py']),
               GATE_DESELECT=json.dumps([target]), GATE_COLLECTION_DIR=str(tmp_path / 'out'),
               PYTHONPATH=str(ROOT / 'tools/ci'))
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'gate_collect',
                             '--rootdir', str(tmp_path), str(tmp_path)], env=env,
                            capture_output=True, text=True)
    assert result.returncode == code, result.stdout + result.stderr


def _commit(root, message='fixture'):
    import subprocess
    subprocess.run(['git', 'add', '.'], cwd=root, check=True)
    subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    'commit', '-qm', message], cwd=root, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()


def test_policy_refuses_a_quarantine_file_outside_the_population(tmp_path, monkeypatch, capsys):
    import json, subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    config = tmp_path / 'tools/ci'; config.mkdir(parents=True)
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_one.py').write_text('def test_one(): pass\n')
    (config / 'gate_quarantine.json').write_text(json.dumps({
        'lanes': {'bytes': [], 'torch': ['tests/test_missing.py::test_bad']},
        'issues': {'tests/test_missing.py::test_bad': 3201}}))
    _commit(tmp_path, 'base')
    policy = policy_at(tmp_path, monkeypatch)
    monkeypatch.setattr(policy.gate_select, 'base_quarantine', lambda *args: None)
    monkeypatch.setattr(policy.gate_select, 'check_quarantine_owners', lambda entries: None)
    assert policy.main(['--base', 'HEAD']) == 1
    assert 'population' in capsys.readouterr().err


def test_renaming_code_into_docs_cannot_hide_quarantine_growth(tmp_path, monkeypatch, capsys):
    import json, subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    for directory in ['tools/ci', 'tests', 'src', 'docs']:
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    (tmp_path / 'src/owner.py').write_text('VALUE = 1\n')
    (tmp_path / 'tests/test_one.py').write_text('def test_bad(): assert False\n')
    config = tmp_path / 'tools/ci'
    quarantine = config / 'gate_quarantine.json'
    quarantine.write_text(json.dumps({'lanes': {'bytes': [], 'torch': []}, 'issues': {}}))
    base = _commit(tmp_path, 'base')
    (tmp_path / 'src/owner.py').rename(tmp_path / 'docs/owner.md')
    quarantine.write_text(json.dumps({'lanes': {'bytes': [], 'torch': ['tests/test_one.py::test_bad']},
                                     'issues': {'tests/test_one.py::test_bad': 3201}}))
    _commit(tmp_path, 'rename code and add quarantine')
    policy = policy_at(tmp_path, monkeypatch)
    monkeypatch.setattr(policy.gate_select, 'check_quarantine_owners', lambda entries: None)
    assert policy.main(['--base', base]) == 1
    assert 'quarantine-only' in capsys.readouterr().err


def test_quarantine_growth_with_quoted_docs_path_passes(tmp_path, monkeypatch):
    import json, subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(['git', 'config', 'core.quotePath', 'true'], cwd=tmp_path, check=True)
    for directory in ('tools/ci', 'tests', 'docs'):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / 'tests/test_one.py').write_text('def test_bad(): assert False\n')
    quarantine = tmp_path / QUARANTINE
    quarantine.write_text(json.dumps({'lanes': {'bytes': [], 'torch': []}, 'issues': {}}))
    base = _commit(tmp_path, 'base')
    (tmp_path / 'docs/caf\u00e9 note.md').write_text('quarantine note\n')
    quarantine.write_text(json.dumps({'lanes': {'bytes': [], 'torch': ['tests/test_one.py::test_bad']},
                                      'issues': {'tests/test_one.py::test_bad': 3201}}))
    _commit(tmp_path, 'quarantine and quoted doc')
    policy = policy_at(tmp_path, monkeypatch)
    monkeypatch.setattr(policy.gate_select, 'check_quarantine_owners', lambda entries: None)
    assert policy.main(['--base', base]) == 0


@pytest.mark.parametrize('shape', ['split', 'entries_only', 'extra', 'unknown_lane', 'extra_owner'])
def test_policy_rejects_unvalidated_quarantine_shapes(tmp_path, monkeypatch, capsys, shape):
    """The reviewer's closed-owner bypass must fail the policy."""
    import io, json, subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'tests').mkdir()
    config = tmp_path / 'tools/ci'; config.mkdir(parents=True)
    old = 'tests/test_old.py::test_known_bad'
    new = 'tests/test_new.py::test_regress'
    (tmp_path / 'tests/test_old.py').write_text('def test_known_bad(): assert False\n')
    baseline = {'lanes': {'bytes': [], 'torch': [old]}, 'issues': {old: 1566}}
    quarantine = config / 'gate_quarantine.json'
    quarantine.write_text(json.dumps(baseline))
    base = _commit(tmp_path)
    current = json.loads(json.dumps(baseline))
    if shape == 'split':
        current['entries'] = [{'lane': 'torch', 'target': old, 'issue': 1566}]
        current['lanes']['torch'].append(new)
        current['issues'][new] = 1
    elif shape == 'entries_only':
        current = {'entries': [{'lane': 'torch', 'target': old, 'issue': 1566}]}
    elif shape == 'extra':
        current['unexpected'] = []
    elif shape == 'unknown_lane':
        current['lanes']['cuda'] = []
    else:
        current['issues'][new] = 1
    quarantine.write_text(json.dumps(current))
    (tmp_path / 'tests/test_new.py').write_text('def test_regress(): assert False\ndef test_fine(): pass\n')
    _commit(tmp_path)
    def urlopen(request, timeout):
        return io.BytesIO(json.dumps({'state': 'closed' if request.full_url.endswith('/1') else 'open'}).encode())
    policy = policy_at(tmp_path, monkeypatch)
    monkeypatch.setattr(policy.gate_select.urllib.request, 'urlopen', urlopen)
    assert policy.main(['--base', base]) == 1
    assert 'quarantine schema' in capsys.readouterr().err


@pytest.mark.parametrize('owner,code', [({'state': 'closed'}, 1), ({'state': 'open', 'pull_request': {}}, 1), (None, 75)])
def test_retry_requires_an_open_owner_even_without_quarantine(tmp_path, monkeypatch, owner, code):
    import io, json, subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    path = tmp_path / QUARANTINE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'lanes': {'bytes': [], 'torch': []}, 'issues': {}}))
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_old.py').write_text('def test_known_bad(): pass')
    path.with_name('gate_flaky.json').write_text(json.dumps({_OLD: {'issue': 1, 'reason': 'probe'}}))
    base = _commit(tmp_path)
    policy = policy_at(tmp_path, monkeypatch)

    def fetch(request, timeout):
        assert request.full_url.endswith('/1')
        if owner is None:
            raise TimeoutError()
        return io.BytesIO(json.dumps(owner).encode())

    monkeypatch.setattr(policy.gate_select.urllib.request, 'urlopen', fetch)
    assert policy.main(['--base', base]) == code
