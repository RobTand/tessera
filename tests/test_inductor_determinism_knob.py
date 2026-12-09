"""The determinism knob's derived finding (issue #30, second change).

``experiments/inductor_determinism_probe.py`` measures what
``TESSERA_SERVE_DETERMINISTIC=1`` (``TORCHINDUCTOR_DETERMINISTIC=1``) does to a
build. ``tests/test_serve_build_identity.py`` proves the wiring: the env var
flips the installed torch's config, it enters the fingerprint, and the
warm-cache no-op is refused. This file pins the probe's one derived rule:
``knob.summary`` says the flag reset after a compile only when the attribute
read True at import and False after the compile.

The probe run itself (three arms x two fresh-cache CPU Inductor builds) is not
a merge-gate test. On CPU no Triton autotune runs, so that run cannot say
whether the flag suppresses device benchmarking; it measured a property of
the host torch, not of tessera code. Run the probe by hand for a receipt. The
flag stays OFF in serving.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _probe_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "inductor_determinism_probe",
        ROOT / "experiments" / "inductor_determinism_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_knob_summary_names_the_post_compile_reset():
    """``knob.summary`` derives the finding the probe's docstring claims.

    The module attribute cannot serve as evidence the flag was in force,
    because on the torch measured here it reads False after a compile ran
    whether or not the flag was set.  That has to be a derived field in the
    report, not a shape the reader must notice in ``knob.reads``.
    """
    probe = _probe_module()
    measured = {
        "off": {"at_import": [False, False],
                "after_first_compile": [False, False],
                "after_second_compile": [False, False]},
        "on": {"at_import": [True, True],
               "after_first_compile": [False, False],
               "after_second_compile": [False, False]},
    }
    assert probe._knob_summary(measured) == {
        "off": {"live_at_import": False, "resets_after_compile": False},
        "on": {"live_at_import": True, "resets_after_compile": True},
    }
    # The rule, not today's roster: a torch that kept reporting True would not
    # be called reset, and one where the flag never arrived would not be live.
    honest = {
        "off": {"at_import": [False], "after_first_compile": [False],
                "after_second_compile": [False]},
        "on": {"at_import": [True], "after_first_compile": [True],
               "after_second_compile": [True]},
    }
    assert probe._knob_summary(honest) == {
        "off": {"live_at_import": False, "resets_after_compile": False},
        "on": {"live_at_import": True, "resets_after_compile": False},
    }
