"""D30 owned TERM->SIGKILL grace regressions (#959) for the real ``Envelope``.

Controlled process groups and a fake clock drive real ``Envelope.run`` and
``_terminate`` policy without depending on host scheduling.

The rank-window adapter, rendezvous and container-ownership cases of this file
belonged to the PrismaBuild-admitted window driver, now archived under
``archive/flux-migration/R-CONTESTED/``.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/graph_attest_702"
sys.path.insert(0, str(HERE))
import managed_window as window


from managed_window_support import FakeClock


def signal_names(record):
    return [event["signal"] for event in record["signals"]]


class CleanupProcesses(FakeClock):
    """Model process events while the real Envelope owns timeout and signal policy."""

    def __init__(self, monkeypatch, *, cooperative=False, descendants=False):
        super().__init__()
        self.cooperative, self.pid, self.returncode = cooperative, 4242, None
        self.descendants = descendants
        self.groups = {9000: {9000}}
        self.exit_at, self.events, self.reaped = None, [], False
        monkeypatch.setattr(window, "time", self)
        monkeypatch.setattr(window, "subprocess", SimpleNamespace(
            Popen=self.launch, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
            STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired,
            CompletedProcess=subprocess.CompletedProcess))
        monkeypatch.setattr(window, "os", SimpleNamespace(killpg=self.killpg))

    def time(self):
        return 1_800_000_000 + self.monotonic() - 100

    def launch(self, argv, **kwargs):
        pgid = self.pid if kwargs.get("start_new_session") else 9000
        self.groups.setdefault(pgid, set()).update(
            {self.pid, *({self.pid + 1} if self.descendants else set())})
        return self

    def advance(self, seconds):
        self.monotonic_value = round(self.monotonic_value + seconds, 8)
        self.unix_value = self.time()
        if self.exit_at is not None and self.monotonic() >= self.exit_at:
            self.groups[self.pid].clear()
            self.returncode = 0
            self.events.append(("graceful-exit", self.exit_at))
            self.exit_at = None

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.advance(seconds)

    def communicate(self, *, input, timeout):
        self.advance(timeout)
        raise subprocess.TimeoutExpired("controlled-child", timeout)

    def poll(self):
        return self.returncode

    def killpg(self, pgid, sig):
        members = self.groups.get(pgid)
        if members is None:
            raise ProcessLookupError(pgid)
        if not members:
            raise ProcessLookupError(pgid)
        if sig:
            self.events.append((sig.name, self.monotonic(), pgid, frozenset(members)))
            if sig == signal.SIGTERM and self.cooperative:
                self.exit_at = self.monotonic() + 3
            elif sig == signal.SIGKILL:
                members.clear()
                self.returncode = -9

    def wait(self, *, timeout):
        if self.returncode is None:
            self.advance(timeout)
        self.reaped = True
        self.events.append(("reaped", self.monotonic()))
        return self.returncode


def test_term_ignoring_child_group_is_killed_only_after_the_full_grace(monkeypatch):
    model = CleanupProcesses(monkeypatch, descendants=True)
    envelope = window.Envelope(model.time() + 60, cleanup_seconds=15)
    with pytest.raises(TimeoutError, match="subprocess deadline: controlled-child"):
        envelope.run(["controlled-child"], limit=1)
    assert model.events == [("SIGTERM", 101, 4242, frozenset({4242, 4243})),
                            ("SIGKILL", 111, 4242, frozenset({4242, 4243})),
                            ("reaped", 111)]
    assert model.groups == {4242: set(), 9000: {9000}} and model.reaped
    (record,) = envelope.terminations
    assert record["pid"] == 4242 and signal_names(record) == ["SIGTERM", "SIGKILL"]
    assert [event["monotonic"] for event in record["signals"]] == [101, 111]
    assert record["returncode"] == -9 and not record["deadline_shortened_grace"]


def test_cooperative_child_exits_within_grace_without_a_kill(monkeypatch):
    model = CleanupProcesses(monkeypatch, cooperative=True)
    envelope = window.Envelope(model.time() + 300, cleanup_seconds=30)
    with pytest.raises(TimeoutError, match="subprocess deadline: controlled-child"):
        envelope.run(["controlled-child"], limit=2)
    assert model.events == [("SIGTERM", 102, 4242, frozenset({4242})),
                            ("graceful-exit", 105), ("reaped", 105)]
    (record,) = envelope.terminations
    assert record["pid"] == 4242 and signal_names(record) == ["SIGTERM"]
    assert record["returncode"] == 0


def test_finite_cleanup_deadline_shortens_the_kill_grace(monkeypatch):
    model = CleanupProcesses(monkeypatch)
    envelope = window.Envelope(model.time() + 8, cleanup_seconds=2)
    with pytest.raises(TimeoutError, match="subprocess deadline: controlled-child"):
        envelope.run(["controlled-child"], limit=1, cleanup=True)
    assert model.events == [("SIGTERM", 101, 4242, frozenset({4242})),
                            ("SIGKILL", 108, 4242, frozenset({4242})),
                            ("reaped", 108)]
    assert model.groups == {4242: set(), 9000: {9000}} and model.reaped
    (record,) = envelope.terminations
    assert record["pid"] == 4242 and signal_names(record) == ["SIGTERM", "SIGKILL"]
    assert [event["monotonic"] for event in record["signals"]] == [101, 108]
    assert record["deadline_shortened_grace"] and record["returncode"] == -9


def test_delayed_kill_reap_preserves_deadline_and_records_cleanup(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(window, "time", clock)
    envelope = window.Envelope(clock.time() + 8, cleanup_seconds=2)
    signals, waits = [], []

    class DelayedProcess:
        pid = 4242
        returncode = None

        def communicate(self, *, input, timeout):
            clock.advance(timeout)
            raise subprocess.TimeoutExpired("delayed-child", timeout)

        def poll(self):
            return self.returncode

        def wait(self, *, timeout):
            waits.append(timeout)
            assert signals == [(self.pid, signal.SIGTERM), (self.pid, signal.SIGKILL)]
            clock.advance(timeout)
            assert .02 > timeout
            raise subprocess.TimeoutExpired("delayed-child", timeout)

    process = DelayedProcess()
    monkeypatch.setattr(window.subprocess, "Popen", lambda *args, **kwargs: process)

    def killpg(pid, sig):
        assert pid == process.pid, "cleanup must signal only the owned process group"
        if sig:
            signals.append((pid, sig))

    monkeypatch.setattr(window.os, "killpg", killpg)
    started = clock.monotonic()
    with pytest.raises(TimeoutError, match="subprocess deadline: delayed-child") as excinfo:
        envelope.run(["delayed-child"], limit=1, cleanup=True)
    assert type(excinfo.value) is TimeoutError
    assert waits == [.01], "the final reap has only 10 ms after the absolute deadline"
    assert clock.monotonic() - started == pytest.approx(8.01)
    (record,) = envelope.terminations
    assert record["pid"] == process.pid
    assert signal_names(record) == ["SIGTERM", "SIGKILL"]
    assert record["deadline_shortened_grace"] is True
    assert record["reap_timed_out"] is True
    assert record["reap_timeout_seconds"] == .01
    assert record["returncode"] is None
    assert record["ended_unix"] == clock.time()
