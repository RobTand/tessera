"""CPU tests for JIT lock recovery (#600) and mapped libraries (#1161).

A child takes Tessera's flock and torch's FileBaton in the guarded directory.
SIGKILL releases the flock. Tessera must clear the baton before the next load.
The pre-fix loader raised Wedged after WAIT_DEADLINE_S.

Two workers build under one cache root and hold both file mappings open.
The loader double uses atomic rename to model the linker's output.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import importlib.util
import json
import mmap
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import types

import pytest
import torch.utils.cpp_extension as cpp_extension

from tessera.serving import ext
from tessera import load_built as retained
from tessera import routed_fused
from tessera.serving import backend

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WAIT_DEADLINE_S = 5.0


class Wedged(RuntimeError):
    pass


def _baton_load(calls):
    """A stand-in for ``load`` with torch's ``FileBaton`` serialization."""
    def load(name, *, build_directory, **_kwargs):
        baton = Path(build_directory) / ext.TORCH_BATON_NAME
        deadline = time.monotonic() + WAIT_DEADLINE_S
        while True:
            try:
                fd = os.open(baton, os.O_CREAT | os.O_EXCL)
                break
            except FileExistsError:
                if time.monotonic() > deadline:
                    raise Wedged(f"waited {WAIT_DEADLINE_S}s on {baton}")
                time.sleep(0.02)
        try:
            calls.append(name)
            return object()
        finally:
            os.close(fd)
            os.remove(baton)
    return load


def _run_child(script: str, env_extra: dict) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(SRC), os.environ.get("PYTHONPATH", "")]), **env_extra)
    return subprocess.Popen([sys.executable, "-c", script], env=env)


def _killed_builder(build_directory) -> None:
    """Run a child that takes the guard and the baton, then SIGKILL it."""
    ready = Path(build_directory).parent / "builder.ready"
    script = textwrap.dedent(f"""
        import os, time
        from pathlib import Path
        from tessera.serving.ext import jit_build_lock, TORCH_BATON_NAME
        d = Path({str(build_directory)!r})
        with jit_build_lock(d):
            os.open(d / TORCH_BATON_NAME, os.O_CREAT | os.O_EXCL)
            Path({str(ready)!r}).write_text('ready')
            time.sleep(600)
    """)
    child = _run_child(script, {})
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert child.poll() is None, "builder exited before taking the baton"
            assert time.monotonic() < deadline, "builder never took the baton"
            time.sleep(0.02)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()
    assert child.returncode == -signal.SIGKILL
    assert (Path(build_directory) / ext.TORCH_BATON_NAME).exists()


def _cuda_torch(capability=(12, 1)):
    """The same shape of fake CUDA torch ``test_serving_backend.py`` drives
    ``_ext()`` with: no real device, no ``get_device_capability`` call that
    could reach one."""
    torch = types.SimpleNamespace()
    torch.version = types.SimpleNamespace(hip=None, cuda="13.0")
    torch.cuda = types.SimpleNamespace(
        get_device_capability=lambda device=0: capability,
        get_device_properties=lambda device=0: types.SimpleNamespace(name="fake"),
    )
    return torch


@pytest.fixture
def ext_build_directory(tmp_path, monkeypatch):
    """Give the fake sm_121 loader a shared cache root and return its guard path."""
    import tessera.kernel_window_gemv as kg
    from tessera.serving import backend as backend_module

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.delenv("TESSERA_WINDOW_GEMV_PF", raising=False)
    monkeypatch.delenv("TESSERA_WINDOW_GEMV_VERBOSE", raising=False)
    monkeypatch.delenv(backend_module.PLATFORM_TOKEN_ENV, raising=False)
    monkeypatch.setattr(kg, "torch", _cuda_torch())
    monkeypatch.setattr(kg, "_ensure_toolchain_on_path", lambda: None)
    kg._ext.cache_clear()
    yield tmp_path / ("tessera_window_gemv_sm_121" + ext.GUARDED_BUILD_SUFFIX)
    kg._ext.cache_clear()


# --------------------------------------------------------------------------
# the fix, wired into _ext() -- the integration proof
# --------------------------------------------------------------------------

def test_ext_survives_a_killed_builder(ext_build_directory, monkeypatch):
    import tessera.kernel_window_gemv as kg

    with ext.jit_build_directory(ext_build_directory) as workspace:
        pass
    _killed_builder(workspace)
    calls: list = []
    monkeypatch.setattr(cpp_extension, "load", _baton_load(calls))
    kg._ext()
    assert calls == ["tessera_window_gemv"]
    assert not (Path(workspace) / ext.TORCH_BATON_NAME).exists()


def test_ext_does_not_steal_a_live_legacy_builders_baton(
        ext_build_directory, monkeypatch):
    """A pre-upgrade FileBaton builder has no reason to hold our new flock."""
    import tessera.kernel_window_gemv as kg

    legacy = ext_build_directory.with_name(
        ext_build_directory.name.removesuffix(ext.GUARDED_BUILD_SUFFIX))
    legacy.mkdir(parents=True)
    ready = legacy.parent / "legacy.ready"
    child = _run_child(textwrap.dedent(f"""
        import os, time
        from pathlib import Path
        directory = Path({str(legacy)!r})
        fd = os.open(directory / 'lock', os.O_CREAT | os.O_EXCL)
        Path({str(ready)!r}).write_text('building')
        time.sleep(600)
        os.close(fd)
    """), {})
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert child.poll() is None, "legacy builder exited before its baton"
            assert time.monotonic() < deadline, "legacy builder never took its baton"
            time.sleep(0.02)
        seen = {}

        def load(name, *, build_directory, **_kwargs):
            directory = Path(build_directory)
            calls = []
            result = _baton_load(calls)(name, build_directory=directory)
            seen.update(directory=directory, legacy_still_building=child.poll() is None,
                        calls=calls)
            return result

        monkeypatch.setattr(cpp_extension, "load", load)
        kg._ext()
        assert seen["calls"] == ["tessera_window_gemv"]
        assert seen["legacy_still_building"]
        assert seen["directory"] != legacy
        assert (legacy / ext.TORCH_BATON_NAME).exists(), "live legacy baton was removed"
    finally:
        child.kill()
        child.wait(timeout=5)


def test_ext_holds_the_guard_while_load_runs(ext_build_directory, monkeypatch):
    """The direct proof that ``load`` runs INSIDE the guard, not merely after
    the module is imported: a non-blocking flock on the guard file taken from
    inside the fake ``load`` must fail."""
    import tessera.kernel_window_gemv as kg

    held_during_load = {}

    def fake_load(name, *, build_directory, **_kwargs):
        guard = os.open(Path(ext_build_directory) / ext.GUARD_NAME, os.O_RDWR)
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            held_during_load["locked"] = True
        else:
            held_during_load["locked"] = False
            fcntl.flock(guard, fcntl.LOCK_UN)
        finally:
            os.close(guard)
        (Path(build_directory) / f"{name}.so").write_bytes(b"")
        return "module"

    monkeypatch.setattr(cpp_extension, "load", fake_load)
    kg._ext()
    assert held_during_load == {"locked": True}


def _load_mapped_library(loader, monkeypatch):
    from tessera import kernel_window_gemv as kg

    def link(name, *, build_directory, **_kwargs):
        library = Path(build_directory) / f"{name}.so"
        output = library.with_suffix(".link")
        output.write_bytes(b"library")
        output.replace(library)
        with library.open("rb") as handle:
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            return library, os.fstat(handle.fileno()).st_ino, mapped

    monkeypatch.setattr(cpp_extension, "load", link)
    torch = _cuda_torch()
    monkeypatch.setattr(kg, "torch", torch)
    monkeypatch.setattr(kg, "_ensure_toolchain_on_path", lambda: None)
    monkeypatch.setattr(routed_fused, "torch", torch)
    monkeypatch.setattr(backend, "ensure_toolchain_on_path", lambda *_: None)
    if loader == "window":
        return kg._ext()
    name = "tessera_routed_fused_value"
    return routed_fused.build_library(
        name, name, lambda _source, directory, *_: link(name, build_directory=directory))


def _mapped_worker(loader, start, linked, results):
    with pytest.MonkeyPatch.context() as monkeypatch:
        start.wait(timeout=30)
        path, inode, mapped = _load_mapped_library(loader, monkeypatch)
        with mapped:
            linked.wait(timeout=30)
            results.put((str(path), inode, path.stat().st_ino, mapped[:]))


@pytest.mark.parametrize("loader", ["window", "routed"])
def test_concurrent_loads_preserve_mapped_inode(loader, ext_build_directory, monkeypatch):
    context = multiprocessing.get_context("spawn")
    start, linked = context.Barrier(2), context.Barrier(2)
    results = context.Queue()
    workers = [context.Process(target=_mapped_worker, args=(loader, start, linked, results)) for _ in range(2)]
    try:
        for process in workers:
            process.start()
        observed = [results.get(timeout=60) for _ in workers]
        for process in workers:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.kill()
                process.join()
        results.close()
    for path, mapped_inode, current_inode, contents in observed:
        assert mapped_inode == current_inode, f"a later link replaced the mapped library at {path}"
        assert contents == b"library"
    paths = {record[0] for record in observed}
    assert len(paths) == 2
    path, _, mapped = _load_mapped_library(loader, monkeypatch)
    with mapped:
        assert str(path) in paths


def test_raising_load_quarantines_workspace_and_retries(ext_build_directory, monkeypatch):
    from tessera import kernel_window_gemv as kg

    attempts = []

    def load(name, *, build_directory, **_kwargs):
        attempts.append(Path(build_directory))
        if len(attempts) == 1:
            raise RuntimeError("link interrupted")
        return name

    monkeypatch.setattr(cpp_extension, "load", load)
    with pytest.raises(RuntimeError, match="link interrupted"):
        kg._ext()
    assert (attempts[0] / "tessera.building").is_file()
    assert kg._ext() == "tessera_window_gemv"
    assert attempts[1] != attempts[0]
    assert not (attempts[1] / "tessera.building").exists()


@pytest.mark.parametrize("ending", ["interrupt", "crash"])
def test_next_process_avoids_abandoned_build(tmp_path, ending):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    signal_name = "SIGINT" if ending == "interrupt" else "SIGKILL"
    child = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(f"""
            import os, signal
            from tessera.serving.ext import jit_build_directory

            try:
                with jit_build_directory({str(directory)!r}) as workspace:
                    print(workspace, flush=True)
                    os.kill(os.getpid(), signal.{signal_name})
            except KeyboardInterrupt:
                raise SystemExit(23)
        """)], capture_output=True, text=True, timeout=60)
    expected_exit = 23 if ending == "interrupt" else -signal.SIGKILL
    assert child.returncode == expected_exit, child.stderr
    abandoned = Path(child.stdout.splitlines()[-1])
    with ext.jit_build_directory(directory) as workspace:
        assert Path(workspace) != abandoned
    assert (abandoned / "tessera.building").is_file()


def test_reload_keeps_the_mapped_library_lease(tmp_path):
    subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import fcntl, importlib, mmap, os, sys
        from pathlib import Path
        import pytest
        register = os.register_at_fork
        registrations = []

        def observe(**callbacks):
            child = callbacks.get("after_in_child")
            if getattr(child, "__module__", None) == "tessera.serving.ext":
                lock = sys.modules[child.__module__]._FD_LOCK
                assert lock.acquire(blocking=False), "fork registration held the descriptor lock"
                lock.release()
                registrations.append(lock)
            register(**callbacks)

        os.register_at_fork = observe
        from tessera.serving import ext
        eager = list(registrations)
        directory = Path({str(tmp_path)!r}) / ("build" + ext.GUARDED_BUILD_SUFFIX)
        with ext.jit_build_directory(directory) as workspace:
            library = Path(workspace) / "library.so"
            library.write_bytes(b"library")
        with library.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ):
            registry, workspaces = ext._TRANSIENT_FILES, ext._WORKSPACES
            generation = ext._FORK_GENERATION
            importlib.reload(ext)
            assert eager == registrations == [ext._FD_LOCK]
            assert ext._TRANSIENT_FILES is registry and ext._WORKSPACES is workspaces
            assert ext._FORK_GENERATION == generation
            with (Path(workspace) / "tessera.library.flock").open("a") as contender:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ext.jit_build_directory(directory) as reloaded:
                assert reloaded == workspace, "reload lost the reserved workspace"
            assert registrations == eager
    """)], check=True, timeout=60)


def test_fork_keeps_mapping_leases_and_releases_transient_descriptors(tmp_path):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    with subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import fcntl, mmap, os, sys
            from pathlib import Path
            from tessera.serving.ext import GUARD_NAME, jit_build_directory, jit_build_lock

            directory = Path({str(directory)!r})
            with jit_build_directory(directory) as workspace:
                library = Path(workspace) / "library.so"
                library.write_bytes(b"library")
            with library.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ):
                with jit_build_lock(directory):
                    if os.fork() != 0:
                        os._exit(0)
                    sys.stdin.readline()
                    for path in (directory / GUARD_NAME, Path(workspace) / "tessera.library.flock"):
                        with path.open("a") as contender:
                            try:
                                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                print("locked", flush=True)
                            else:
                                print("available", flush=True)
                    os._exit(0)
        """)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as parent:
        assert parent.wait(timeout=60) == 0
        output, errors = parent.communicate("continue\n", timeout=60)
    assert output.splitlines() == ["available", "locked"], errors


def test_a_stale_baton_without_any_builder_is_cleared(tmp_path, monkeypatch):
    directory = tmp_path / "torch_extensions" / ("pkg" + ext.GUARDED_BUILD_SUFFIX)
    directory.mkdir(parents=True)
    os.close(os.open(directory / ext.TORCH_BATON_NAME, os.O_CREAT | os.O_EXCL))
    flock = fcntl.flock

    def nfs_flock(fd, operation):
        if operation & fcntl.LOCK_EX and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
            raise OSError(errno.EBADF, "NFS requires a writable fd for LOCK_EX")
        flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", nfs_flock)
    with ext.jit_build_lock(directory) as removed:
        assert removed is True
    assert not (directory / ext.TORCH_BATON_NAME).exists()


def test_fork_during_guard_open_cannot_inherit_a_future_lock(tmp_path):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    with subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import fcntl, os, sys
            from pathlib import Path
            from tessera.serving import ext

            open_file = ext.FileIO

            def open_and_fork(path, mode):
                handle = open_file(path, mode)
                ext.FileIO = open_file
                assert ext._FD_LOCK.acquire(blocking=False), "open held the fork registry"
                ext._FD_LOCK.release()
                if os.fork() == 0:
                    sys.stdin.readline()
                    with path.open("a") as contender:
                        fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    print("available", flush=True)
                    os._exit(0)
                return handle

            ext.FileIO = open_and_fork
            with ext.jit_build_lock(Path({str(directory)!r})):
                os._exit(0)
        """)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as parent:
        try:
            status = parent.wait(timeout=60)
            output, errors = parent.communicate("continue\n", timeout=60)
        finally:
            if parent.poll() is None:
                parent.kill()
    assert status == 0, errors
    assert output.strip() == "available", errors


def test_fork_before_guard_registration_releases_the_child_guard(tmp_path):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    contender = textwrap.dedent("""
        import fcntl, sys
        with open(sys.argv[1], "a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    """)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(f"""
            import os, subprocess, sys
            from pathlib import Path
            from tessera.serving import ext

            getpid, open_file = os.getpid, ext.FileIO
            directory = Path({str(directory)!r})

            def fork_once():
                os.getpid, ext.FileIO = getpid, open_file
                child = os.fork()
                if child:
                    os._exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))

            def read_pid_and_fork():
                pid = getpid()
                fork_once()
                return pid

            def fork_and_open(path, mode):
                fork_once()
                return open_file(path, mode)

            os.getpid, ext.FileIO = read_pid_and_fork, fork_and_open
            with ext.jit_build_lock(directory):
                pass
            subprocess.run([sys.executable, "-c", {contender!r}, str(directory / ext.GUARD_NAME)],
                           check=True, timeout=30)
        """)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_interrupted_guard_cleanup_allows_another_owner(tmp_path, monkeypatch):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    lock = ext._FD_LOCK

    class InterruptedAcquire:
        def __enter__(self):
            monkeypatch.setattr(ext, "_FD_LOCK", lock)
            raise KeyboardInterrupt

        def __exit__(self, *_):
            raise AssertionError("the interrupted acquire did not enter the lock")

    with pytest.raises(KeyboardInterrupt):
        with ext.jit_build_lock(directory):
            monkeypatch.setattr(ext, "_FD_LOCK", InterruptedAcquire())
    with (directory / ext.GUARD_NAME).open("a") as contender:
        fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("location", ["shared guard", "workspace"])
def test_read_only_baton_uses_a_safe_workspace(tmp_path, monkeypatch, location):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    with ext.jit_build_directory(directory) as workspace:
        pass
    baton = (directory if location == "shared guard" else Path(workspace)) / ext.TORCH_BATON_NAME
    baton.touch(mode=0o444)
    open_file = ext.FileIO

    def open_with_permissions(path, mode):
        if path == baton and mode == "r+":
            raise PermissionError(errno.EACCES, "read-only baton", path)
        return open_file(path, mode)

    monkeypatch.setattr(ext, "FileIO", open_with_permissions)
    with ext.jit_build_directory(directory) as selected:
        assert not (Path(selected) / ext.TORCH_BATON_NAME).exists()
        if location == "workspace":
            assert selected != workspace
    assert baton.is_file()


def test_legacy_directory_is_never_reaped(tmp_path):
    legacy = tmp_path / "tessera_window_gemv_sm_121"
    legacy.mkdir()
    baton = legacy / ext.TORCH_BATON_NAME
    baton.touch()
    with pytest.raises(ValueError, match="legacy JIT build directory"):
        ext.clear_stale_baton(legacy)
    with pytest.raises(ValueError, match="legacy JIT build directory"):
        with ext.jit_build_lock(legacy):
            pass
    assert baton.exists()


def test_a_live_flock_holder_keeps_its_lock(tmp_path):
    """A torch that flocks ``lock`` itself (pytorch#189245): a live holder is
    never robbed."""
    directory = tmp_path / ("pkg" + ext.GUARDED_BUILD_SUFFIX)
    directory.mkdir()
    baton = directory / ext.TORCH_BATON_NAME
    holder = os.open(baton, os.O_RDWR | os.O_CREAT)
    try:
        # A separate open file description conflicts with this one's flock,
        # exactly as another process's would.
        fcntl.flock(holder, fcntl.LOCK_EX)
        assert ext.clear_stale_baton(directory) is False
        assert baton.exists()
    finally:
        os.close(holder)
    assert ext.clear_stale_baton(directory) is True
    assert not baton.exists()


def test_the_guard_serializes_builders_and_is_released_by_a_kill(tmp_path):
    directory = tmp_path / ("build" + ext.GUARDED_BUILD_SUFFIX)
    ready = tmp_path / "builder.ready"
    script = textwrap.dedent(f"""
        import time
        from pathlib import Path
        from tessera.serving.ext import jit_build_lock
        with jit_build_lock({str(directory)!r}):
            Path({str(ready)!r}).write_text('ready')
            time.sleep(600)
    """)
    child = _run_child(script, {})
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        guard = os.open(directory / ext.GUARD_NAME, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(guard)
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()
    with ext.jit_build_lock(directory) as removed:
        assert removed is False  # the kill left no baton behind, only the guard


def test_load_after_a_killed_builder_finishes(tmp_path, monkeypatch):
    """The guard module's own contract, independent of ``_ext()``: a real
    child takes the guard and the baton in one directory, is SIGKILLed, and a
    later caller of the guard proceeds instead of waiting on the corpse."""
    directory = tmp_path / "torch_extensions" / ("pkg" + ext.GUARDED_BUILD_SUFFIX)
    directory.mkdir(parents=True)
    _killed_builder(directory)
    calls: list = []
    monkeypatch.setattr(cpp_extension, "load", _baton_load(calls))
    with ext.jit_build_lock(directory):
        cpp_extension.load(name="pkg", build_directory=directory)
    assert calls == ["pkg"]
    assert not (directory / ext.TORCH_BATON_NAME).exists()


def create_built(tmp_path, monkeypatch):
    root = tmp_path / "built"
    library = root / "_speedups" / "_speedups.so"
    library.parent.mkdir(parents=True)
    spec = importlib.util.find_spec("markupsafe._speedups")
    assert spec is not None and spec.origin and spec.origin.endswith(".so") and Path(spec.origin).is_file(), "MarkupSafe must provide a shared extension file"
    shutil.copyfile(spec.origin, library)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    row = dict(key="cpu-control", name="_speedups", cflags=["-gencode", "arch=compute_121,code=sm_121"],
               library=dict(path="/original/mount/_speedups.so", sha256=digest), library_so_sha256=digest,
               library_canonical_code_sha256="1" * 64, cubin_canonical_sha256s=["2" * 64])
    manifest = root / "build.json"
    manifest.write_text(json.dumps(dict(libraries=[row])))
    records = tmp_path / "records"
    records.mkdir()
    monkeypatch.setenv(retained.ENV, str(root))
    monkeypatch.setenv(retained.RECORD_ENV, str(records))
    monkeypatch.setattr(backend, "platform_token", lambda **kw: "sm_121")
    monkeypatch.setattr(backend, "probed_platform_token", lambda **kw: "sm_121")
    monkeypatch.setattr(cpp_extension, "load", lambda **kw: pytest.fail("compile called"))
    return root, library, manifest, records, row


def load():
    return routed_fused.build_library("_speedups", "unused", lambda *a: pytest.fail("compile callback called"))


@pytest.mark.parametrize("fault,error,message", [
    ("missing", FileNotFoundError, "_speedups.so"),
    ("hash", RuntimeError, "sha256 does not match"),
    ("entry", RuntimeError, "exactly one retained library"),
])
def test_refuses_missing_or_changed_libraries(tmp_path, monkeypatch, fault, error, message):
    root, library, manifest, records, row = create_built(tmp_path, monkeypatch)
    if fault == "missing":
        library.unlink()
    elif fault == "hash":
        library.write_bytes(b"wrong library")
    else:
        manifest.write_text('{"libraries": []}')
    with pytest.raises(error, match=message):
        load()
    assert list(records.iterdir()) == []


def test_wrong_platform_refuses(tmp_path, monkeypatch):
    built = create_built(tmp_path, monkeypatch)
    monkeypatch.setattr(backend, "probed_platform_token", lambda **kw: "sm_120")
    with pytest.raises(RuntimeError, match="platform does not match"):
        load()


def test_read_only_relocated_load_checks_bytes_and_record(tmp_path, monkeypatch):
    root, library, manifest, records, row = create_built(tmp_path, monkeypatch)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    library.chmod(0o444)
    manifest.chmod(0o444)
    library.parent.chmod(0o555)
    root.chmod(0o555)
    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: pytest.fail("makedirs called"))
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: pytest.fail("mkdir called"))
    try:
        monkeypatch.setenv("RANK", "private-rank-value")
        assert load()._escape_inner("<") == "&lt;"
        data = [json.loads(path.read_text()) for path in records.glob("*.jsonl")]
        assert data == [dict(key="cpu-control", name="_speedups", sha256=row["library_so_sha256"],
                            identity_check="PASS", build_json_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                            library_canonical_code_sha256="1" * 64, cubin_canonical_sha256s=["2" * 64])]
        assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    finally:
        root.chmod(0o755)
        library.parent.chmod(0o755)


def test_record_directory_must_exist_outside_build_tree(tmp_path, monkeypatch):
    built = create_built(tmp_path, monkeypatch)
    monkeypatch.setenv(retained.RECORD_ENV, str(built[0]))
    with pytest.raises(RuntimeError, match="outside the built tree"):
        load()


def test_special_builds_refuse_in_retained_mode(tmp_path, monkeypatch):
    from tessera.serving.mla_prefill import MlaPrefillBuild
    from tessera.serving.mhc_fusion import MhcFusedLibrary
    monkeypatch.setenv(retained.ENV, str(tmp_path))
    with pytest.raises(RuntimeError, match="no retained loader"):
        MlaPrefillBuild(None)
    with pytest.raises(RuntimeError, match="no retained loader"):
        MhcFusedLibrary()
