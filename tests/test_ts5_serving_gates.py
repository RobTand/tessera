"""The MoE campaign must propagate every required serve's result."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
@pytest.mark.parametrize("census_status", [0, 23], ids=["success", "failure"])
def test_route_census_publishes_only_successful_run(tmp_path, relative, census_status):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    driver = experiments / "ts5_moe_served.sh"
    shutil.copyfile(ROOT / "experiments" / driver.name, driver)
    for name in ("serve_and_dump_kl.sh", "tessera_plugin_served.sh", "tessera_plugin_run.sh"):
        stub = experiments / name
        body = '#!/bin/sh\nprintf "%s\\n" "$@"\n'
        if name == "tessera_plugin_run.sh":
            if census_status == 0:
                body += 'for arg; do case "$arg" in *:/census) echo fresh > "${arg%:/census}/census.json";; esac; done\n'
            body += f"exit {census_status}\n"
        stub.write_text(body)
        stub.chmod(0o755)
    local = tmp_path / "census"
    local.mkdir()
    (local / "census.json").write_text("stale\n")
    output = tmp_path / "output"
    env = dict(os.environ, EXT=str(tmp_path / "ext"),
               TESSERA_CENSUS_LOCAL=str(local))
    wire = tmp_path / "wire"
    wire.mkdir()
    result = subprocess.run(
        ["bash", str(driver), "bf16", "./wire" if relative else str(wire), str(output)],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=15)
    assert f"teacher=0 student=0 census={census_status}" in result.stdout
    assert (result.returncode == 0) == (census_status == 0), result.stdout
    if census_status == 0:
        assert (output / "census.json").read_text() == "fresh\n"
    else:
        assert not (output / "census.json").exists()
    args = result.stdout.splitlines()
    assert next(arg for arg in args if arg.endswith(":ro")) == f"{wire}:/model:ro"
    run_dir = Path(next(arg.removesuffix(":/census") for arg in args if arg.endswith(":/census")))
    assert run_dir.parent == local
    assert not run_dir.exists()
    assert (local / "census.json").read_text() == "stale\n"
    assert "tools/tessera_route_census.py /model /census/census.json" in result.stdout
