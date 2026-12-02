"""Guard JIT builds and reserve their output paths (#600, #1161).

Torch's FileBaton can survive a killed builder. The kernel releases Tessera's
flock when the builder exits. In the guarded namespace, a held Tessera flock
lets the next builder remove an abandoned torch baton. A live torch flock
holder on the baton still has priority.

The build flock serializes source conversion and links. A second flock
reserves the output until its last holder exits or calls exec. Other
processes get private output directories.
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
from io import FileIO
import os
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock

__all__ = [
    "GUARD_NAME",
    "GUARDED_BUILD_SUFFIX",
    "TORCH_BATON_NAME",
    "clear_stale_baton",
    "jit_build_directory",
    "jit_build_lock",
]

#: The file this module flocks; distinct from torch's own ``lock``.
GUARD_NAME = "tessera.build.flock"
# A pre-#600 builder never uses this build directory. Do not reuse the legacy
# name: its live FileBaton owner cannot be detected by flock.
GUARDED_BUILD_SUFFIX = "_tessera_guarded_v1"
#: The file ``torch.utils.cpp_extension`` serializes a build with.
TORCH_BATON_NAME = "lock"
_BUILDING = "tessera.building"
_LOCK_CONFLICTS = (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)

# Keep the descriptor registry and workspace choices across module reloads.
if "_TRANSIENT_FILES" not in globals():
    _TRANSIENT_FILES: set[FileIO] = set()
    _FD_LOCK = Lock()
    _FORK_GENERATION = 0
    _WORKSPACES: dict[tuple[Path, int], Path] = {}

    def _release_after_fork():
        global _FORK_GENERATION
        _FORK_GENERATION += 1
        _FD_LOCK.release()

    def _close_inherited_guards():
        for handle in _TRANSIENT_FILES:
            handle.close()
        _TRANSIENT_FILES.clear()
        _release_after_fork()

    os.register_at_fork(before=_FD_LOCK.acquire, after_in_parent=_release_after_fork,
                        after_in_child=_close_inherited_guards)


def _close_transient_file(handle: FileIO, pid: int):
    interrupt = None
    while True:
        try:
            if os.getpid() == pid:
                with _FD_LOCK:
                    handle.close()
                    _TRANSIENT_FILES.discard(handle)
            break
        except KeyboardInterrupt as error:
            # FileIO.close is idempotent, even if the fd was reused.
            interrupt = error
    if interrupt is not None:
        raise interrupt


@contextmanager
def _transient_file(path: Path, mode: str):
    while True:
        pid, generation, handle = os.getpid(), _FORK_GENERATION, None
        try:
            handle = FileIO(path, mode)
            with _FD_LOCK:
                # A fork during open may inherit this handle before registration.
                if generation != _FORK_GENERATION:
                    continue
                _TRANSIENT_FILES.add(handle)
            yield handle
            return
        finally:
            if handle is not None:
                _close_transient_file(handle, pid)


def clear_stale_baton(build_directory) -> bool:
    """Remove torch's ``lock`` only in our guarded build namespace.

    Call only while holding :func:`jit_build_lock` for ``build_directory``:
    that is what makes a ``FileBaton`` found here a dead builder's. Returns
    True when a file was removed.
    """
    directory = Path(build_directory)
    if not directory.name.endswith(GUARDED_BUILD_SUFFIX):
        raise ValueError(f"refusing to clear a legacy JIT build directory: {directory}")
    try:
        path = directory / TORCH_BATON_NAME
        with _transient_file(path, "r+") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in _LOCK_CONFLICTS:
                    return False
                raise
            path.unlink(missing_ok=True)
            return True
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.EACCES):
            return False
        raise


@contextmanager
def jit_build_lock(build_directory):
    """Hold the build directory's kernel-released lock; clear a dead baton.

    Yields whether a stale ``lock`` file was removed.
    """
    directory = Path(build_directory)
    if not directory.name.endswith(GUARDED_BUILD_SUFFIX):
        raise ValueError(f"refusing to guard a legacy JIT build directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    with _transient_file(directory / GUARD_NAME, "a+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        removed = clear_stale_baton(directory)
        if removed:
            print(f"[jit-build-lock] removed a stale torch build lock left by a "
                  f"killed builder: {directory / TORCH_BATON_NAME}", flush=True)
        yield removed


def _reserve_reusable_directory(directory: Path) -> Path | None:
    stem = directory.name.removesuffix(GUARDED_BUILD_SUFFIX)
    reusable = directory.with_name(f"{stem}_leased{GUARDED_BUILD_SUFFIX}")
    reusable.mkdir(exist_ok=True)
    # A failed build can leave a compiler running in this directory.
    if (reusable / _BUILDING).exists():
        return None
    lease = os.open(reusable / "tessera.library.flock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as error:
        os.close(lease)
        if not isinstance(error, OSError) or error.errno not in _LOCK_CONFLICTS:
            raise
        return None
    # The kernel closes this lease when the last holder exits or calls exec.
    return reusable


@contextmanager
def jit_build_directory(build_directory):
    """Hold the shared guard and yield a build directory owned by this process."""
    directory = Path(build_directory).resolve()
    pid = os.getpid()
    key = directory, pid
    with jit_build_lock(directory):
        workspace = _WORKSPACES.get(key) or _reserve_reusable_directory(directory)
        stem = directory.name.removesuffix(GUARDED_BUILD_SUFFIX)
        while True:
            if workspace is None or (workspace / _BUILDING).exists():
                workspace = Path(mkdtemp(prefix=f"{stem}_worker-{pid}-",
                                         suffix=GUARDED_BUILD_SUFFIX, dir=directory.parent))
            with jit_build_lock(workspace):
                if not (workspace / TORCH_BATON_NAME).exists():
                    _WORKSPACES[key] = workspace
                    marker = workspace / _BUILDING
                    marker.touch(exist_ok=False)
                    yield str(workspace)
                    if os.getpid() == pid:
                        marker.unlink()
                    return
            workspace = None
