"""The paired receipt can bind the finite, source-sealed container runner.

Its resume names the population's producer without scanning unrelated history,
and its submission comparisons stay attached to their checkout after HEAD moves.
"""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tessera._dev import surface_publication

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import _suite_container as owner
from suite_flux_fixtures import NativeJobs, _module as native_merge_module
from tests.merge_suite_support import _population


def merge_module():
    tool = Path(__file__).resolve().parents[1] / "tools" / "merge_suite.py"
    spec = importlib.util.spec_from_file_location("_merge_container", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_container_runner_names_its_effective_population():
    argv = command()
    output, refusal = merge_module()._effective_surface_json(argv)
    assert refusal is None, refusal
    assert output == "/receipts/run/surface.gpu.json"


def command(surface="/receipts/run/surface.gpu.json", cache="/cache/run", site="/scoped/site-packages"):
    return ["/usr/bin/python3", "-s", owner.RUNNER, "--image", "sha256:" + "a" * 64,
            "--deps-site", site, "--deps-sha256", "b" * 64,
            "--surface-dir", str(Path(surface).parent), "--cache-dir", cache,
            "--", "/usr/bin/python3", "-s", "-m", "pytest", "tests", "-o", "addopts=",
            "-p", "no:cacheprovider", "--strict-cuda",
            "--junitxml", str(Path(surface).parent / "junit.gpu.xml"), "--surface-json", surface]


@pytest.mark.parametrize("mutation", ["entrypoint", "environment", "duplicate", "escape", "overlap", "second-output", "foreign-command", "rootdir", "plugin", "short-shadow", "foreign-test", "workers"])
def test_container_command_shadows_are_refused(mutation):
    argv = command()
    cut = argv.index("--")
    if mutation == "entrypoint":
        argv[cut:cut] = ["--entrypoint", "/bin/sh"]
    elif mutation == "environment":
        argv[cut:cut] = ["--env", "PYTHONPATH=/foreign"]
    elif mutation == "duplicate":
        argv[cut:cut] = ["--image", "sha256:" + "c" * 64]
    elif mutation == "escape":
        argv[-1] = "/receipts/run/../foreign.json"
    elif mutation == "overlap":
        argv[argv.index("--cache-dir") + 1] = "/receipts/run/cache"
    elif mutation == "second-output":
        argv += ["--surface-json", "/receipts/run/other.json"]
    elif mutation == "foreign-command":
        argv[cut + 1:] = ["/bin/sh", "-c", "echo pytest --surface-json /receipts/run/surface.gpu.json"]
    elif mutation == "rootdir":
        argv += ["--rootdir", "/foreign"]
    elif mutation == "plugin":
        argv += ["-p", "foreign.plugin"]
    elif mutation == "short-shadow":
        argv += ["-opythonpath=/foreign"]
    elif mutation == "foreign-test":
        argv += ["/foreign/test.py"]
    elif mutation == "workers":
        argv += ["-n", "auto"]
    output, refusal = merge_module()._effective_surface_json(argv)
    assert output is None and refusal


@pytest.mark.parametrize("path", ["other/suite_container.py", "./tools/suite_container.py", "/foreign/tools/suite_container.py", "tools/../tools/suite_container.py"])
def test_a_runner_basename_establishes_no_authority(path):
    argv = command()
    argv[2] = path
    assert merge_module()._effective_surface_json(argv)[0] is None


def mounts(tmp_path):
    source, site, surface, cache, data = [tmp_path / p for p in ("source", "site", "surface", "cache", "data")]
    for path in (source, site, surface, data):
        path.mkdir()
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    argv = command(str(surface / "surface.gpu.json"), str(cache), str(site))
    cut = argv.index("--")
    argv[cut:cut] = ["--data-root", str(data)]
    spec = owner.command_spec(argv)
    env = {"FLUX_JOB_ID": "f123", "TMPDIR": str(cache / "f123")}
    return source, spec, env


def build(spec, source, env):
    return owner.podman_command(spec, source, env, cidfile=Path(spec["--surface-dir"]) / "container.cid", affinity=[2, 42], gpus=1)


@pytest.mark.parametrize("architecture,expected", [
    ("aarch64", ["--userns=keep-id", "--user=1000:1000"]),
    ("x86_64", ["--user=0:0"]),
])
def test_qualified_rootless_user_is_explicit(tmp_path, monkeypatch, architecture, expected):
    from types import SimpleNamespace
    source, spec, environment = mounts(tmp_path)
    monkeypatch.setattr(owner.os, "uname", lambda: SimpleNamespace(machine=architecture))
    argv = build(spec, source, environment)
    assert all(flag in argv for flag in expected)
    if architecture == "x86_64":
        assert "--userns=keep-id" not in argv


def test_podman_builder_preserves_scope_route_readonly_source_and_owned_cache(tmp_path, monkeypatch):
    source, spec, env = mounts(tmp_path)
    built = build(spec, source, env)
    assert built[:2] == ["/usr/bin/podman", "create"]
    assert built[built.index("--cpuset-cpus") + 1] == "2,42"
    assert built[built.index("--entrypoint") + 1] == "/usr/bin/python3"
    assert built[built.index("--workdir") + 1] == str(source)
    assert f"type=bind,src={source},dst={source},readonly" in built
    assert "PYTHONNOUSERSITE=1" in built
    assert "PYTHONDONTWRITEBYTECODE=1" in built
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1" in built
    assert f"{owner.artifact_specs()['scratch'].env}={spec['--cache-dir']}/f123/container-cache/tmp" in built
    assert "--pull=never" in built and "--network=none" in built
    for name in owner.THREAD_LIMITS:
        assert f"{name}=1" in built


@pytest.mark.parametrize("problem", ["source-cache", "symlink-source", "artifact-environment", "missing-native-id"])
def test_mount_and_environment_controls_fail_closed(tmp_path, problem, monkeypatch):
    source, spec, env = mounts(tmp_path)
    if problem == "source-cache":
        spec["--cache-dir"] = str(source / "cache")
    elif problem == "symlink-source":
        link = tmp_path / "source-link"
        link.symlink_to(source, target_is_directory=True)
        source = link
    elif problem == "artifact-environment":
        env["TESSERA_RUNS_DIR"] = "/unsealed-runs"
    else:
        env.pop("FLUX_JOB_ID")
    with pytest.raises(ValueError):
        build(spec, source, env)


def test_dependency_versions_and_bytes_are_both_sealed(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    for name, version in (("pytest", "9.0.3"), ("pytest-xdist", "3.8.0")):
        metadata = site / (name + ".dist-info")
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    code = site / "pytest.py"
    code.write_text("old bytes")
    body, before = owner.dependency_manifest(site)
    assert ["pytest", "9.0.3"] in [list(row) for row in body["versions"]]
    code.write_text("changed bytes")
    assert owner.dependency_manifest(site)[1] != before
    code.unlink()
    code.symlink_to(site / "pytest.dist-info/METADATA")
    with pytest.raises(ValueError, match="symlink"):
        owner.dependency_manifest(site)


class SubmissionReached(Exception):
    pass


def _mount(mount_id, mountpoint, filesystem, *, parent_id=1):
    escaped = str(mountpoint).replace("\\", r"\134").replace(" ", r"\040")
    return f"{mount_id} {parent_id} 0:{mount_id} / {escaped} rw - {filesystem} source rw\n"


@pytest.fixture
def admission(tmp_path, monkeypatch):
    module = merge_module()
    root = Path(__file__).resolve().parents[1]
    tool = root / "tools" / "merge_suite.py"
    monkeypatch.setattr(module, "DEFAULT_RECEIPT_ROOT", tmp_path / "receipts")
    original_read = Path.read_text
    mount_table, reported = [], ["1"]

    def read(path, *args, **kwargs):
        if str(path) == "/proc/self/mountinfo":
            return "".join(mount_table)
        if str(path).startswith("/proc/self/fdinfo/"):
            return "pos:\t0\nmnt_id:\t" + reported[0] + "\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)

    def submit(*args, **kwargs):
        raise SubmissionReached("suite submission was reached")

    monkeypatch.setattr(module, "_submit", submit)

    def run(cache, mounts, mnt_id=1):
        mount_table[:] = mounts
        reported[0] = str(mnt_id)
        monkeypatch.setattr(sys, "argv", [str(tool), "--arm", "gpu",
            "--gpu-tag", "fake-worker", "--checkout", str(root),
            "--gpu-image", "sha256:" + "a" * 64,
            "--gpu-deps-site", str(tmp_path / "dependencies"),
            "--gpu-deps-sha256", "b" * 64, "--gpu-cache-dir", str(cache)])
        try:
            module.suite_container.require_local_cache(cache)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2)
        raise SubmissionReached("local filesystem provenance accepted; transport still unqualified")

    return run


@pytest.mark.parametrize("filesystem", ["nfs", "nfs4", "cifs", "smb3", "fuse.sshfs"])
def test_network_cache_refuses_before_submission(tmp_path, admission, capsys, filesystem):
    with pytest.raises(SystemExit) as error:
        admission(tmp_path, [_mount(1, "/", filesystem)])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--gpu-cache-dir" in message
    assert str(tmp_path) in message
    assert "mount point /" in message
    assert f"filesystem type {filesystem}" in message
    assert "local disk" in message
    assert not (tmp_path / "receipts").exists()


@pytest.mark.parametrize("filesystem", ["ext4", "xfs", "btrfs", "tmpfs"])
def test_local_cache_is_admitted(tmp_path, admission, filesystem):
    with pytest.raises(SubmissionReached):
        admission(tmp_path, [_mount(1, "/", filesystem)])


def test_nested_network_mount_wins_over_local_root(tmp_path, admission, capsys):
    mountpoint = tmp_path / "network cache"
    mountpoint.mkdir()
    cache = mountpoint / "cache"
    cache.mkdir()
    # The cache sits inside the network mount, so its descriptor reports
    # mount 2; table order and mount-point depth play no part.
    with pytest.raises(SystemExit):
        admission(cache, [_mount(2, mountpoint, "nfs"), _mount(1, "/", "ext4")], mnt_id=2)
    assert f"mount point {mountpoint}" in capsys.readouterr().err


@pytest.mark.parametrize("filesystem,refused", [("nfs4", True), ("ext4", False)])
def test_missing_cache_uses_nearest_existing_parent(tmp_path, admission, capsys, filesystem, refused):
    cache = tmp_path / "not yet created" / "cache"
    assert not cache.exists()
    # The mount entry at the not-yet-created parent is never consulted: the
    # walk stops at tmp_path, whose descriptor reports mount 2.
    mounts = [_mount(1, "/", "ext4"), _mount(2, tmp_path, filesystem),
              _mount(3, cache.parent, "ext4" if refused else "nfs")]
    if refused:
        with pytest.raises(SystemExit):
            admission(cache, mounts, mnt_id=2)
        message = capsys.readouterr().err
        assert str(cache) in message
        assert f"mount point {tmp_path}" in message
        assert f"filesystem type {filesystem}" in message
    else:
        with pytest.raises(SubmissionReached):
            admission(cache, mounts, mnt_id=2)
    assert not cache.exists()


def test_network_mount_prefix_does_not_match_sibling(tmp_path, admission):
    mountpoint = tmp_path / "network"
    mountpoint.mkdir()
    cache = tmp_path / "network-local"
    cache.mkdir()
    with pytest.raises(SubmissionReached):
        admission(cache, [_mount(1, "/", "ext4"), _mount(2, mountpoint, "nfs")])


def test_cache_symlink_is_judged_by_its_target(tmp_path, admission, capsys):
    mountpoint = tmp_path / "network"
    mountpoint.mkdir()
    alias = tmp_path / "local-alias"
    alias.symlink_to(mountpoint, target_is_directory=True)
    with pytest.raises(SystemExit):
        admission(alias / "cache", [_mount(1, "/", "ext4"), _mount(2, mountpoint, "nfs")], mnt_id=2)
    assert f"mount point {mountpoint}" in capsys.readouterr().err


@pytest.mark.parametrize("mounts", [[], ["not a mount table\n"]])
def test_unknown_mount_provenance_refuses(tmp_path, admission, capsys, mounts):
    with pytest.raises(SystemExit):
        admission(tmp_path, mounts)
    message = capsys.readouterr().err
    assert "--gpu-cache-dir" in message
    assert str(tmp_path) in message
    assert "mount" in message


class _MountTable(list):
    """Fake kernel state: mountinfo lines plus the id an opened fd reports."""

    def __init__(self):
        super().__init__()
        self.reported = ["1"]


@pytest.fixture
def cache_mount_table(monkeypatch):
    original_read = Path.read_text
    table = _MountTable()

    def read(path, *args, **kwargs):
        if str(path) == "/proc/self/mountinfo":
            return "".join(table)
        if str(path).startswith("/proc/self/fdinfo/"):
            return "pos:\t0\nmnt_id:\t" + table.reported[0] + "\n"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    return table


@pytest.mark.parametrize("filesystem", ["nfs", "nfs4", "cifs", "smb3", "fuse.sshfs"])
def test_container_network_cache_refuses_before_command(tmp_path, monkeypatch, cache_mount_table, filesystem):
    source, spec, env = mounts(tmp_path)
    cache_mount_table[:] = [_mount(1, "/", "ext4"), _mount(2, tmp_path, filesystem)]
    cache_mount_table.reported[0] = "2"
    with pytest.raises(ValueError) as error:
        build(spec, source, env)
    message = str(error.value)
    assert "--cache-dir" in message
    assert spec["--cache-dir"] in message
    assert f"mount point {tmp_path}" in message
    assert f"filesystem type {filesystem}" in message
    assert "local disk" in message
    assert not Path(spec["--cache-dir"]).exists()


@pytest.mark.parametrize("filesystem", ["ext4", "xfs", "btrfs", "tmpfs"])
def test_container_local_cache_is_admitted(tmp_path, monkeypatch, cache_mount_table, filesystem):
    source, spec, env = mounts(tmp_path)
    cache_mount_table[:] = [_mount(1, "/", filesystem)]
    assert build(spec, source, env)[:2] == ["/usr/bin/podman", "create"]
    assert not Path(spec["--cache-dir"]).exists()


@pytest.mark.parametrize("filesystem,refused", [("nfs", True), ("ext4", False)])
def test_container_missing_cache_uses_existing_mount(tmp_path, monkeypatch, cache_mount_table, filesystem, refused):
    source, spec, env = mounts(tmp_path)
    cache = tmp_path / "missing" / "cache"
    spec["--cache-dir"] = str(cache)
    env["TMPDIR"] = str(cache / "f123")
    cache_mount_table[:] = [_mount(1, "/", "ext4"), _mount(2, tmp_path, filesystem),
                           _mount(3, cache.parent, "ext4" if refused else "nfs")]
    cache_mount_table.reported[0] = "2"
    if refused:
        with pytest.raises(ValueError, match=f"mount point {tmp_path}"):
            build(spec, source, env)
    else:
        assert build(spec, source, env)[:2] == ["/usr/bin/podman", "create"]
    assert not cache.parent.exists()


def test_container_cache_refuses_before_creating_or_launching(tmp_path, monkeypatch, cache_mount_table, capsys):
    source, spec, env = mounts(tmp_path)
    cache_mount_table[:] = [_mount(1, "/", "ext4"), _mount(2, tmp_path, "nfs4")]
    cache_mount_table.reported[0] = "2"
    monkeypatch.chdir(source)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TESSERA_SUITE_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("TESSERA_SUITE_LAUNCH_SHA256", "a" * 64)
    monkeypatch.setattr(owner, "admitted_context", lambda *args, **kwargs: {"resources": {"cores": 1, "gpus": 1}, "container": spec})
    monkeypatch.setattr(owner, "dependency_manifest", lambda *args: ({}, "b" * 64))
    launches = []
    monkeypatch.setattr(owner.subprocess, "call", lambda argv: launches.append(argv) or 0)
    argv = command(spec["surface"], spec["--cache-dir"], spec["--deps-site"])
    cut = argv.index("--")
    argv[cut:cut] = ["--data-root", str(tmp_path / "data")]
    from _suite_runtime import identity
    assert owner.main(argv[argv.index(owner.RUNNER) + 1:],
                      transport=merge_module().suite_flux, runtime_identity=identity) == 2
    assert "filesystem type nfs4" in capsys.readouterr().err
    assert launches == []
    assert not Path(spec["--cache-dir"]).exists()


# Exact /proc/self/mountinfo lines read on 2026-10-05. No test accesses /mnt/shared.
_FLEET_SHARED_MOUNTS = {
    "celestia": (
        "8498 44 0:106 / /mnt/shared rw,relatime shared:783 - autofs systemd-1 rw,fd=101,pgrp=1,timeout=0,minproto=5,maxproto=5,direct,pipe_ino=626733\n",
        "8533 8498 0:109 / /mnt/shared rw,noatime shared:802 - nfs4 192.168.1.107:/storage_pool/shared rw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,hard,fatal_neterrors=none,proto=tcp,nconnect=8,timeo=600,retrans=2,sec=sys,clientaddr=192.168.1.68,local_lock=none,addr=192.168.1.107\n",
    ),
    "sparky": (
        "52 36 0:40 / /mnt/shared rw,relatime shared:30 - autofs systemd-1 rw,fd=62,pgrp=1,timeout=0,minproto=5,maxproto=5,direct,pipe_ino=20555\n",
        "211 52 0:66 / /mnt/shared rw,noatime shared:729 - nfs4 10.100.98.3:/storage_pool/shared rw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,hard,fatal_neterrors=none,proto=rdma,nconnect=16,port=20049,timeo=600,retrans=2,sec=sys,clientaddr=0.0.0.0,local_lock=none,addr=10.100.98.3\n",
    ),
    "sparklina": (
        "52 37 0:41 / /mnt/shared rw,relatime shared:30 - autofs systemd-1 rw,fd=64,pgrp=1,timeout=0,minproto=5,maxproto=5,direct,pipe_ino=21625\n",
        "772 52 0:76 / /mnt/shared rw,noatime shared:751 - nfs4 10.100.99.3:/storage_pool/shared rw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,hard,fatal_neterrors=none,proto=rdma,nconnect=16,port=20049,timeo=600,retrans=2,sec=sys,clientaddr=10.100.99.2,local_lock=none,addr=10.100.99.3\n",
    ),
}
_CELESTIA_LOCAL_MOUNT = "44 1 259:14 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw\n"


@pytest.mark.parametrize("host", _FLEET_SHARED_MOUNTS)
@pytest.mark.parametrize("mounted,filesystem", [(True, "nfs4"), (False, "autofs")])
def test_real_fleet_shared_mounts_refuse_by_type_and_admit_local_cache(
        tmp_path, monkeypatch, cache_mount_table, host, mounted, filesystem):
    cache = Path("/mnt/shared")
    directory_stat = tmp_path.stat()
    original_resolve, original_stat = Path.resolve, Path.stat

    def resolve(path, *args, **kwargs):
        return cache if path == cache else original_resolve(path, *args, **kwargs)

    def stat(path, *args, **kwargs):
        return directory_stat if path == cache else original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "stat", stat)
    automount, network = _FLEET_SHARED_MOUNTS[host]
    # Reverse the entries: the descriptor reports the id of the mount the
    # kernel serves, not table order. The descriptor itself is faked so no
    # test opens /mnt/shared.
    cache_mount_table[:] = ([network, automount] if mounted else [automount]) + [_CELESTIA_LOCAL_MOUNT]
    monkeypatch.setattr(os, "open", lambda path, flags, *args, **kwargs: 17)
    monkeypatch.setattr(os, "close", lambda fd: None)
    cache_mount_table.reported[0] = (network if mounted else automount).split()[0]
    expected = (
        "suite container: --cache-dir (merge-suite --gpu-cache-dir): "
        f"cache path /mnt/shared is on mount point /mnt/shared with filesystem type {filesystem}; "
        "use local disk for native build locks and mapped inode identity"
    )
    with pytest.raises(ValueError) as error:
        owner.require_local_cache(cache)
    assert str(error.value) == expected
    # The same real mount table must still admit an unrelated local directory.
    cache_mount_table.reported[0] = _CELESTIA_LOCAL_MOUNT.split()[0]
    owner.require_local_cache(tmp_path)



_MALFORMED_ENTRY = "103 44 0:103 relative rw - nfs source rw\n"


@pytest.mark.parametrize("mount_id,refusal", [
    pytest.param("101", "mount provenance is ambiguous", id="duplicate-id"),
    pytest.param("102", "mount provenance is not recorded", id="absent-id"),
    pytest.param("103", "mount provenance is malformed", id="malformed-entry"),
])
def test_served_mount_provenance_refuses(tmp_path, cache_mount_table, mount_id, refusal):
    """The descriptor's mount id must resolve to exactly one well-formed entry.

    The former table-geometry refusals (sibling stacks, parent cycles) tested
    visibility inference the descriptor's own mount id replaces: geometry the
    kernel does not serve can no longer decide anything.
    """
    cache_mount_table[:] = [_mount(44, "/", "ext4"),
                            _mount(101, tmp_path, "ext4", parent_id=44),
                            _mount(101, tmp_path, "nfs", parent_id=44),
                            _MALFORMED_ENTRY]
    cache_mount_table.reported[0] = mount_id
    with pytest.raises(ValueError, match=refusal):
        owner.require_local_cache(tmp_path)


def test_hidden_submount_is_judged_by_the_mount_the_descriptor_serves(
        tmp_path, monkeypatch, cache_mount_table):
    """A later, shallower mount can hide an earlier submount entirely; the
    opened descriptor's mount id, not the deepest mount point, decides (#949)."""
    from tessera import native_identity

    data = tmp_path / "data"
    hidden = data / "cache"
    data.mkdir()
    hidden.mkdir()
    cache = hidden / "run"
    cache_mount_table[:] = [_mount(1, "/", "ext4"),
                            _mount(30, hidden, "nfs", parent_id=20),
                            _mount(40, data, "ext4", parent_id=1)]
    monkeypatch.setattr(native_identity, "_fd_mount_id", lambda fd: "40")
    assert native_identity.native_cache_mount(cache)[1:] == (data, "ext4")
    owner.require_local_cache(cache)


def test_visible_refused_submount_is_still_refused(tmp_path, monkeypatch, cache_mount_table):
    """Without a later covering mount, the refused submount itself decides."""
    from tessera import native_identity

    data = tmp_path / "data"
    sub = data / "cache"
    data.mkdir()
    sub.mkdir()
    cache = sub / "run"
    cache_mount_table[:] = [_mount(1, "/", "ext4"),
                            _mount(30, sub, "nfs", parent_id=1)]
    monkeypatch.setattr(native_identity, "_fd_mount_id", lambda fd: "30")
    assert native_identity.native_cache_mount(cache)[1:] == (sub, "nfs")
    with pytest.raises(ValueError, match="filesystem type nfs"):
        owner.require_local_cache(cache)


def test_resume_does_not_scan_unrelated_finished_actions(tmp_path, monkeypatch):
    original = Path.glob
    def bounded(path, pattern):
        if path.name in ("done", "failed") and pattern == "*.json":
            raise AssertionError("resume scanned unrelated completed actions")
        return original(path, pattern)
    monkeypatch.setattr(Path, "glob", bounded)
    module = native_merge_module()
    jobs = NativeJobs(module, monkeypatch)
    jobs.add(tmp_path, "x86", _population("x86")["surface"])
    record = module._resume("x86", module.ARMS["x86"], tmp_path)
    assert record["exit_status_observed"] is True
    assert record["returncode"] == 0


@pytest.mark.parametrize("at_master", [True, False, None])
@pytest.mark.parametrize("restart", [False, True])
def test_master_comparison_belongs_to_the_submission_checkout(tmp_path, at_master, restart):
    """An arm placed after HEAD moves cannot borrow the earlier comparison.

    Before the fix, the moved checkout's row incorrectly inherited ``yes`` or
    ``no``, and the original checkout's row lost it. The unknown case also lost
    the captured checkout association entirely. Pre-fix failure line::

        E AssertionError: ('a moved checkout must not inherit the submission comparison', ...)
    """

    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), "-c", "user.name=Test",
             "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
             *args], text=True).strip()

    git("init", "-q", "--initial-branch=measured")
    git("commit", "-q", "--allow-empty", "-m", "submitted checkout")
    submitted = git("rev-parse", "HEAD")
    moved = git("commit-tree", "HEAD^{tree}", "-p", submitted, "-m", "later checkout")
    if at_master is not None:
        git("update-ref", "refs/heads/master", submitted if at_master else moved)
    run = tmp_path / "run"
    run.mkdir()
    module = merge_module()
    module._write_submission_master(checkout, run)
    git("reset", "--hard", moved)
    if restart:
        module = merge_module()
    arms = [
        {"arm": name, "returncode": 0, "surface": {
            "commit": commit, "device": "fixture CPU", "counts": {
                "passed": 3, "failed": 0, "skipped": 0}, "not_collected": []}}
        for name, commit in (("x86", submitted), ("gpu", moved))
    ]
    receipt = module._assemble_receipt(
        arms, checkout, assembled_by="resume" if restart else "submit",
        submission_master=module._read_submission_master(run))
    ledger = tmp_path / "ledger.md"
    module._record_markdown(ledger, receipt)
    rows = [line for line in ledger.read_text().splitlines() if "fixture CPU" in line]
    original = next(row for row in rows if "| x86 |" in row)
    later = next(row for row in rows if "| gpu |" in row)
    assert "| unknown | gpu |" in later, (
        "a moved checkout must not inherit the submission comparison", later)
    expected = "unknown" if at_master is None else ("yes" if at_master else "no")
    assert f"| {expected} | x86 |" in original, original
    assert receipt["population"]["checkout_commit_at_submit"] == submitted
    assert receipt["population"]["commit"] == moved
    assert receipt["population"]["is_master_head"] is at_master
    assert receipt["arms"] == arms


@pytest.mark.parametrize("association,measured", [(None, "a" * 40), ("a" * 40, None)])
def test_a_ledger_comparison_needs_an_established_subject(tmp_path, association, measured):
    """Unknown associations and assumed measured commits cannot establish yes.

    Before the fix both cases emitted ``| yes | x86 |`` from the current commit.
    Pre-fix failure line: ``assert "| unknown | x86 |" in row, row``.
    """

    module = merge_module()
    ledger = tmp_path / "ledger.md"
    module._record_markdown(ledger, {
        "generated_utc": "now",
        "population": {"commit": "a" * 40, "checkout_commit_at_submit": association,
                       "is_master_head": True},
        "arms": [{"arm": "x86", "returncode": 0, "surface": {
            "commit": measured, "device": "fixture CPU", "counts": {"passed": 3}}}],
    })
    row = next(line for line in ledger.read_text().splitlines() if "fixture CPU" in line)
    assert "| unknown | x86 |" in row, row
