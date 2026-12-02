"""Shared fixtures for kda probe durability tests."""
import stat


def observe_publication(probe, monkeypatch):
    events = []
    fsync, replace = probe.os.fsync, probe.os.replace

    def synced(fd):
        kind = "directory" if stat.S_ISDIR(probe.os.fstat(fd).st_mode) else "file"
        fsync(fd)
        events.append(kind)

    def renamed(source, target):
        replace(source, target)
        events.append("replace")

    monkeypatch.setattr(probe.os, "fsync", synced)
    monkeypatch.setattr(probe.os, "replace", renamed)
    return events
