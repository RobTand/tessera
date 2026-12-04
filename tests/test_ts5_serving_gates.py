"""The MoE campaign must propagate every required serve's result."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_failed_route_census_cannot_report_successful_campaign(tmp_path, relative):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    driver = experiments / "ts5_moe_served.sh"
    shutil.copyfile(ROOT / "experiments" / driver.name, driver)
    for name, status in (("serve_and_dump_kl.sh", 0),
                         ("tessera_plugin_served.sh", 0),
                         ("tessera_plugin_run.sh", 23)):
        stub = experiments / name
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@"\nexit {status}\n')
        stub.chmod(0o755)
    env = dict(os.environ, EXT=str(tmp_path / "ext"),
               TESSERA_CENSUS_LOCAL=str(tmp_path / "census"))
    wire = tmp_path / "wire"
    wire.mkdir()
    result = subprocess.run(
        ["bash", str(driver), "bf16", "./wire" if relative else str(wire), str(tmp_path / "output")],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=15)
    assert "teacher=0 student=0 census=23" in result.stdout
    assert result.returncode != 0, result.stdout
    args = result.stdout.splitlines()
    assert next(arg for arg in args if arg.endswith(":ro")) == f"{wire}:/model:ro"
    assert f"{env['TESSERA_CENSUS_LOCAL']}:/census" in args
    assert "tools/tessera_route_census.py /model /census/census.json" in result.stdout
