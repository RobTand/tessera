"""The hosted workflows, held to the properties a reviewer cannot see.

A workflow file is code that runs with the repository's credentials, and the
two properties that make it safe are invisible in a diff of the thing it
protects: *what* code an ``uses:`` line actually runs, and *which* commit a
publish is cut from.  Both are asserted here, from the file itself, so a
regression is a red test rather than a supply-chain incident nobody sees.

The bytes-only CI job has no YAML parser. These tests read workflow text and
fail if a required field is missing.
"""
from __future__ import annotations

import os
import re
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

#: ``owner/repo@ref``, plus whatever trails it on the line (a comment, we hope).
USES = re.compile(r"^\s*-?\s*uses:\s*(?P<action>[^\s#]+)(?P<rest>.*)$")
#: A git commit object name: the only ref a third party cannot move under us.
COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
#: The version the SHA was, without which the pin is unreadable and unbumpable.
VERSION_COMMENT = re.compile(r"#\s*v\d+(\.\d+)*")


def _workflow_files() -> list[Path]:
    files = sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))
    assert files, f"no workflow files under {WORKFLOWS}"
    return files


def test_every_action_is_pinned_to_a_commit_sha():
    """A tag or a branch in ``uses:`` is code someone else can change later.

    ``actions/checkout@v4`` runs whatever ``v4`` points at *when the job
    starts*, and the same is true of ``@release/v1``.  Both are mutable refs
    owned by another account: whoever controls them controls a step that runs
    beside this repository's OIDC token.  The rule is derived, not a roster --
    every ``uses:`` in every workflow, whatever the action.
    """
    unpinned = []
    for path in _workflow_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = USES.match(line)
            if match is None:
                continue
            action = match.group("action")
            ref = action.partition("@")[2]
            if not COMMIT_SHA.match(ref):
                unpinned.append(f"{path.name}:{number}: {action} is not a commit SHA")
            elif not VERSION_COMMENT.search(match.group("rest")):
                unpinned.append(
                    f"{path.name}:{number}: {action} has no '# vX.Y.Z' comment, "
                    "so nobody can read or bump the pin"
                )
    assert not unpinned, "unpinned or unlabelled actions:\n" + "\n".join(unpinned)


# ---------------------------------------------------------------------------
# The publish gate: which commit a tag is allowed to publish.
# ---------------------------------------------------------------------------

#: The one home of the reachability rule.  The workflow calls it; so do these
#: tests, which is the point of it being a file and not an inline `run:` block.
ANCESTRY_SCRIPT = ROOT / ".github" / "scripts" / "require_tag_on_master.sh"


def _job_block(text: str, name: str) -> str:
    """The body of one job, sliced by indentation.

    Fails closed: an anchor that is not there is an error, never an empty
    block that every ``in`` below would then pass on.
    """
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line == f"  {name}:"]
    assert len(starts) == 1, f"expected exactly one '  {name}:' line, found {len(starts)}"
    body = []
    for line in lines[starts[0] + 1 :]:
        if line.strip() and not line.startswith("    "):
            break
        body.append(line)
    assert body, f"job {name!r} has an empty body"
    return "\n".join(body)


def test_ci_workflow_cancels_superseded_pr_runs_not_tag_publishes():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert (
        "\nconcurrency:\n"
        "  group: ci-${{ github.event.action == 'edited' && github.run_id || "
        "github.event.pull_request.number || github.ref }}\n"
        "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n"
    ) in text, (
        "PR edits must use per-run groups so they cancel neither active code checks "
        "nor overlapping branch-rule edit runs, and tag publishes must finish"
    )


def test_pure_job_runs_on_release_tags_and_fork_prs_only():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    pure = _job_block(text, "pure")
    guard = re.search(r"^    if: (.+(?:\n      .+)*)$", pure, re.M)
    assert guard, "pure must have a job-level condition"
    assert " ".join(guard[1].removeprefix(">-").split()) == (
        "startsWith(github.ref, 'refs/tags/v') || (github.event_name == 'pull_request' && "
        "github.event.action != 'edited' && github.event.pull_request.head.repo.full_name != github.repository)"
    )
    setup, = (step for step in pure.split("\n      - ") if step.startswith("uses: actions/setup-python@"))
    assert "          cache: pip" in setup.splitlines()
    assert "          cache-dependency-path: tools/ci/gate_requirements.txt" in setup.splitlines()
    assert [line.strip() for line in pure.splitlines() if "pip install " in line] == [
        "- run: python -m pip install -r tools/ci/gate_requirements.txt"
    ]
    publish = _job_block(text, "publish")
    assert [line.strip() for line in publish.splitlines() if "pip install " in line] == [
        "- run: python -m pip install -r tools/ci/gate_requirements.txt"
    ]
    assert "cache:" not in publish, "publish runs with PyPI OIDC credentials and must not restore pip caches"


def test_publish_gates_the_tag_before_it_builds_anything():
    """A ``v*`` tag is not a review gate, so the job needs one of its own.

    Three properties, and each is load-bearing on its own: the ancestry check
    is called at all; it runs before the build, so an unreviewable commit is
    refused rather than packaged and then refused; and the checkout is deep,
    because ``git merge-base --is-ancestor`` cannot answer reachability from
    a shallow clone.  ``needs: pure`` requires the bytes-only tests to pass
    before the release can publish.
    """
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    publish = _job_block(text, "publish")

    assert "needs: pure" in publish, "publish must not run before the pure job is green"
    assert "fetch-depth: 0" in publish, (
        "the publish checkout must be deep: reachability cannot be answered "
        "from a shallow clone"
    )
    call = ANCESTRY_SCRIPT.relative_to(ROOT).as_posix()
    assert call in publish, f"publish never calls {call}"

    lines = publish.splitlines()
    check_at = next(i for i, line in enumerate(lines) if call in line)
    build_at = next(i for i, line in enumerate(lines) if "python -m build" in line)
    assert check_at < build_at, (
        "the ancestry check runs after the build; refuse the commit before "
        "packaging it"
    )


#: A job-level key sits at four spaces; a step's own keys are deeper.  The
#: depth is the discriminator, so `environment:` under some future step cannot
#: be mistaken for the gate on the job.
JOB_ENVIRONMENT = re.compile(r"^    environment:\s*(?P<name>\S+)\s*$", re.M)


def test_publish_runs_inside_a_protected_environment():
    """The ancestry check says *which commit*; the environment says *who says so*.

    Reachability from master is a property of the commit, and a commit is on
    master because a review put it there -- but nothing in the tag path asks a
    person before the OIDC token is minted.  A GitHub ``environment`` is the
    only place that question can be asked, because it is the only gate that
    sits between the job being scheduled and its credentials existing.  The
    protection itself lives in repository settings, which no test in this tree
    can read; what is asserted here is the half that lives in the file, and
    without which the settings half has nothing to attach to.

    Job-level, by indentation: an ``environment:`` on a step gates nothing.
    """
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    publish = _job_block(text, "publish")
    found = JOB_ENVIRONMENT.search(publish)
    assert found is not None, (
        "the publish job declares no job-level `environment:`, so the OIDC "
        "token is minted with no gate between a pushed tag and PyPI"
    )
    assert found.group("name") not in {"", "~", "null"}, (
        f"publish names environment {found.group('name')!r}, which gates nothing"
    )


# --- the script's own behaviour, on real repositories -----------------------

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.environ.get("HOME", ""),
}


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, env=GIT_ENV, check=True,
    )
    return done.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    (repo / "file").write_text(message, encoding="utf-8")
    _git(repo, "add", "file")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def origin_and_clone(tmp_path):
    """An origin with two commits on master and one on a side branch, plus a
    full clone of it -- the shape a tag build sees."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    # Name the branch here rather than inheriting whatever the installation
    # defaults to: the script under test takes the branch as an argument, so
    # the fixture has to say which one it built, and `git init -b` is a newer
    # spelling than `symbolic-ref` (the suite runs on two boxes).
    _git(origin, "symbolic-ref", "HEAD", "refs/heads/master")
    first = _commit(origin, "one")
    tip = _commit(origin, "two")
    _git(origin, "checkout", "-q", "-b", "side")
    side = _commit(origin, "side")
    _git(origin, "checkout", "-q", "master")

    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", str(origin), str(clone)],
        check=True, env=GIT_ENV, capture_output=True, text=True,
    )
    return SimpleNamespace(origin=origin, clone=clone, first=first, tip=tip, side=side)


def _run_check(repo: Path, commit: str, *extra: str):
    return subprocess.run(
        ["bash", str(ANCESTRY_SCRIPT), commit, *extra],
        cwd=str(repo), capture_output=True, text=True, env=GIT_ENV,
    )


def test_a_commit_on_master_is_publishable(origin_and_clone):
    for name, commit in (("tip", origin_and_clone.tip), ("older", origin_and_clone.first)):
        done = _run_check(origin_and_clone.clone, commit)
        assert done.returncode == 0, (
            f"{name} commit on master refused: {done.stdout}{done.stderr}"
        )


def test_a_commit_off_master_is_refused(origin_and_clone):
    """The whole point: a tag pushed at an unreviewed commit publishes nothing."""
    done = _run_check(origin_and_clone.clone, origin_and_clone.side)
    assert done.returncode != 0, "a commit that is not on master was accepted"
    assert origin_and_clone.side[:12] in (done.stdout + done.stderr)


def test_a_shallow_checkout_is_refused_rather_than_guessed(origin_and_clone):
    """A shallow clone answers reachability from the history it happens to
    have.  Refuse, and name the checkout setting that fixes it."""
    shallow = origin_and_clone.clone.parent / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1",
         f"file://{origin_and_clone.origin}", str(shallow)],
        check=True, env=GIT_ENV, capture_output=True, text=True,
    )
    done = _run_check(shallow, origin_and_clone.tip)
    assert done.returncode != 0, "a shallow clone was accepted"
    assert "fetch-depth" in (done.stdout + done.stderr)


def test_a_branch_that_does_not_exist_is_refused(origin_and_clone):
    """Fail closed on the ref, too: no branch, no publish."""
    done = _run_check(origin_and_clone.clone, origin_and_clone.tip, "origin", "no-such-branch")
    assert done.returncode != 0, "a missing branch was treated as reachable"
    assert "no-such-branch" in (done.stdout + done.stderr), (
        "the refusal must name the branch it could not read; any non-zero "
        "exit passes this test otherwise, including the script being absent"
    )


BRANCH_SCRIPT = ROOT / ".github" / "scripts" / "require_pr_branch.py"


def _run_branch_check(tmp_path, branch, body, created_at="2026-10-09T17:00:00Z",
                      action="opened"):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({
        "action": action,
        "pull_request": {
            "head": {"ref": branch},
            "body": body,
            "created_at": created_at,
        },
    }), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", str(BRANCH_SCRIPT), str(event), "RobTand/tessera"],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("branch", ["tessera-123", "tessera-123-gpu", "tessera-123-gpu-2"])
@pytest.mark.parametrize("body", [
    "Closes #123.",
    "Fixes tessera#123.",
    "Resolves RobTand/tessera#123.",
    "Fixes https://github.com/RobTand/tessera/issues/123.",
    "See [the issue](https://github.com/RobTand/tessera/issues/123).",
    "Related: #124 and #123.",
])
def test_pr_branch_matches_a_linked_issue(tmp_path, branch, body):
    done = _run_branch_check(tmp_path, branch, body)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("branch", [
    "fix/something", "tessera-124", "tessera-123-", "tessera-123--gpu",
    "tessera-123-GPU", "tessera-123-gpu_test", "tessera-123-gpu/test",
    "tessera-123\n", "tessera-0123", "tlx/release-operation", "tl",
])
def test_pr_branch_refusal_names_the_rule_and_expected_branch(tmp_path, branch):
    done = _run_branch_check(tmp_path, branch, "Closes #123.")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "rule 12" in done.stderr
    assert "tessera-<issue>" in done.stderr
    assert "tessera-123" in done.stderr


@pytest.mark.parametrize("branch", [
    "ig/train/x-9", "ig/old-work", "release", "release-1.0",
    "tl/release-operation", "tl/other-operation",
])
def test_pr_branch_prefix_exemptions_need_no_issue(tmp_path, branch):
    done = _run_branch_check(tmp_path, branch, None)
    assert done.returncode == 0, done.stdout + done.stderr


def test_pr_branch_accepts_trustladder_release_with_batch_references(tmp_path):
    done = _run_branch_check(tmp_path, "tl/release-operation", "Refs #123\nRefs #124")
    assert done.returncode == 0, done.stdout + done.stderr


def test_pr_branch_cutoff_is_inclusive(tmp_path):
    before = _run_branch_check(
        tmp_path, "fix/something", None, "2026-10-09T16:59:59Z",
    )
    assert before.returncode == 0, before.stdout + before.stderr
    for created_at in ("2026-10-09T17:00:00Z", "2026-10-10T00:00:00Z"):
        done = _run_branch_check(tmp_path, "fix/something", "Closes #123.", created_at)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "rule 12" in done.stderr


@pytest.mark.parametrize("body", [
    None, "", "Fixes other#123.", "Fixes OtherOwner/tessera#123.",
    "Fixes RobTand/other#123.", "See https://github.com/RobTand/other/issues/123.",
    "See https://github.com/OtherOwner/tessera/issues/123.",
    "An identifier: abc#123.", "Not an issue: #123abc.",
    "A different issue: #1234.",
])
def test_pr_branch_requires_an_issue_link_in_this_repository(tmp_path, body):
    done = _run_branch_check(tmp_path, "tessera-123", body)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "tessera-<issue>" in done.stderr


def test_pr_branch_rechecks_the_edited_body(tmp_path):
    before = _run_branch_check(tmp_path, "tessera-123", "Closes #123.")
    assert before.returncode == 0, before.stdout + before.stderr
    after = _run_branch_check(tmp_path, "tessera-123", "Closes #124.", action="edited")
    assert after.returncode == 1, after.stdout + after.stderr
    assert "tessera-124" in after.stderr


def test_pr_branch_reads_shell_syntax_as_data(tmp_path):
    marker = tmp_path / "must-not-exist"
    body = f"Closes #123.\n$(touch {marker})\n'; touch {marker}; #"
    done = _run_branch_check(tmp_path, "tessera-123", body)
    assert done.returncode == 0, done.stdout + done.stderr
    assert not marker.exists()


def test_gate_checks_out_the_target_before_reading_pins_or_policy():
    workflow = (WORKFLOWS / 'gate.yml').read_text()
    target = "${{ env.BATCH_DRAFT == 'true' && github.event.pull_request.head.sha || github.sha }}"
    for job in ('bazel', 'boundary', 'pr-gate', 'gate'):
        steps = _job_block(workflow, job).split('\n      - ')[1:]
        assert steps[0].startswith('uses: actions/checkout@')
        ref = '&gate-ref ' + target if job == 'bazel' else '*gate-ref'
        assert '          ref: ' + ref in steps[0].splitlines()
        assert not any('checkout' in step for step in steps[1:])
    boundary = _job_block(workflow, 'boundary')
    assert boundary.index('git-refs') < boundary.index('actions/setup-python@') < boundary.index('pip install')


def test_gate_cancellation_uses_the_admitting_steps_record():
    workflow = (WORKFLOWS / 'gate.yml').read_text()
    for job, step_id in [('bazel', 'gate'), ('post-merge', 'full')]:
        steps = _job_block(workflow, job).split('\n      - ')
        index = next(i for i, step in enumerate(steps) if step.startswith(f'id: {step_id}\n'))
        submit, cancel = steps[index:index + 2]
        assert 'REMOTE_SHARDS: ${{ runner.temp }}/remote-shards.txt' in submit
        assert cancel.startswith('name: Cancel own Remote Bazel shards\n')
        assert ("if: ${{ !success() && (github.event_name != 'pull_request' || "
                "github.event.pull_request.head.repo.full_name == github.repository) }}") in cancel
        assert 'REMOTE_SHARDS: ${{ runner.temp }}/remote-shards.txt' in cancel
        assert 'BUILDBUDDY_API_KEY: ${{ secrets.BUILDBUDDY_API_KEY }}' in cancel
        assert 'python3 tools/ci/remote_gate.py cancel --record "$REMOTE_SHARDS"' in cancel


def test_closed_gate_cancels_only_its_own_active_runs(monkeypatch):
    from textwrap import dedent
    path = WORKFLOWS / 'cancel-closed-gate.yml'
    assert path.is_file(), 'missing closed-PR gate cancellation workflow'
    text = path.read_text()
    assert re.search(r"^'on':\n  pull_request:\n    types: \[closed\]\n\n\S", text, re.M)
    assert re.search(r"^permissions:\n  actions: write\n\n\S", text, re.M)
    assert 'uses:' not in text and 'pull_request_target' not in text
    assert text.count('    if: github.event.pull_request.head.repo.full_name == github.repository\n') == 1
    assert 'GH_TOKEN: ${{ github.token }}' in text
    assert 'HEAD_SHA: ${{ github.event.pull_request.head.sha }}' in text
    assert 'HEAD_BRANCH: ${{ github.event.pull_request.head.ref }}' in text
    assert 'PR_NUMBER: ${{ github.event.pull_request.number }}' in text
    assert 'shell: python' in text
    script = dedent(text.split('        run: |\n')[1])
    assert '${{' not in script
    repo, branch, sha = 'org/repo', 'mergify/merge-queue/hash', 'a' * 40
    for k, v in dict(GITHUB_REPOSITORY=repo, HEAD_BRANCH=branch, HEAD_SHA=sha, PR_NUMBER='7', CLOSED_AT='2026-12-02T05:38:00Z').items():
        monkeypatch.setenv(k, v)
    common = dict(head_repository={'full_name': repo}, head_branch=branch, head_sha=sha,
                  event='pull_request', pull_requests=[], status='in_progress', created_at='2026-12-02T05:00:00Z')
    rows = [dict(common, id=1), dict(common, id=2, status='queued', pull_requests=[{'number': 7}]),
            dict(common, id=3, status='completed'), dict(common, id=4, head_repository={'full_name': 'fork/repo'}),
            dict(common, id=5, pull_requests=[{'number': 8}]), dict(common, id=6, created_at='2026-12-02T06:00:00Z'),
            dict(common, id=7, head_branch='different'), dict(common, id=8, head_sha='b' * 40),
            dict(common, id=9, event='workflow_dispatch'), dict(common, id=10, status='pending')]
    posts = []
    def gh(command, **kwargs):
        assert command[:2] == ['gh', 'api']
        endpoint = next(arg for arg in command if arg.startswith('repos/'))
        if endpoint.endswith('/runs'):
            assert endpoint == 'repos/org/repo/actions/workflows/gate.yml/runs'
            assert {'--paginate', '--slurp', 'event=pull_request', f'branch={branch}', f'head_sha={sha}'} <= set(command)
            return subprocess.CompletedProcess(command, 0, json.dumps([{'workflow_runs': rows[:1]},
                                                                       {'workflow_runs': rows[1:]}]))
        assert 'POST' in command and '--include' in command
        posts.append(endpoint)
        return subprocess.CompletedProcess(command, 1 if len(posts) == 1 else 0,
                                          'HTTP/2.0 409 Conflict\n' if len(posts) == 1 else 'HTTP/2.0 202 Accepted\n')

    monkeypatch.setattr(subprocess, 'run', gh)
    exec(compile(script, str(path), 'exec'), {})
    assert posts == [f'repos/org/repo/actions/runs/{i}/cancel' for i in (1, 2, 10)]
    assert '    timeout-minutes: 5' in _job_block(text, 'cancel')
