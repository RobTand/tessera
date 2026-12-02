import pytest

from experiments.sm86 import probe_sm86 as probe


def test_device_record():
    row = '"NVIDIA GeForce RTX 3080", 8.6, 550.163.01\n'
    assert probe.parse_device(row) == {
        "name": "NVIDIA GeForce RTX 3080", "arch": "sm_86", "driver": "550.163.01",
    }


@pytest.mark.parametrize("row", [
    "GPU, 8.0, 550.163.01",
    "GPU, 8.60, 550.163.01",
    "GPU, 8.6",
    "GPU, 8.6, 550.163.01\nGPU2, 8.6, 550.163.01",
])
def test_refuse_other_or_ambiguous_devices(row):
    with pytest.raises(ValueError, match="sm_86"):
        probe.parse_device(row)
