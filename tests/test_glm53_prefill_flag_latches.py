"""CPU checks for the KDA conv split selector in issue #1250."""
import pytest

from tessera.serving import flags
from tessera.serving import glm53_prefill as gp


KDA = "TESSERA_GLM53_KDA_CONV_SPLIT"
REQUIRED = "TESSERA_TEST_REQUIRED_PREFILL_MODE"
READERS = {KDA: gp.kda_conv_split_mode}


@pytest.fixture(autouse=True)
def fresh_flags(monkeypatch):
    for flag in (*READERS, REQUIRED):
        flags.reset_for_tests(flag)
        monkeypatch.delenv(flag, raising=False)
    try:
        yield
    finally:
        for flag in (*READERS, REQUIRED):
            flags.reset_for_tests(flag)


def _setting(monkeypatch, flag, raw):
    if raw is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, raw)


def _requires_restart(reader, flag):
    with pytest.raises(RuntimeError, match=flag) as error:
        reader()
    assert "restart" in str(error.value).lower()


def _required_selector_stays_required(monkeypatch):
    """An opt-in mode default must not change the existing no-default API."""
    kwargs = dict(modes=("resident", "stream"), meaning="test residency",
                  unset_help="declare the test residency explicitly")
    with pytest.raises(ValueError, match=REQUIRED) as error:
        flags.latched_mode(REQUIRED, **kwargs)
    assert kwargs["unset_help"] in str(error.value)
    monkeypatch.setenv(REQUIRED, " ReSiDeNt ")
    assert flags.latched_mode(REQUIRED, **kwargs) == "resident"
    monkeypatch.setenv(REQUIRED, "stream")
    _requires_restart(lambda: flags.latched_mode(REQUIRED, **kwargs), REQUIRED)


@pytest.mark.parametrize("flag,raw,want,repeat,changed,changed_want", [
    pytest.param(KDA, None, "off", "off", "on", "on", id="kda-unset"),
    pytest.param(KDA, "off", "off", " OFF ", "on", "on", id="kda-off"),
    pytest.param(KDA, "on", "on", " ON ", "off", "off", id="kda-on"),
    pytest.param(KDA, " On ", "on", "on", "off", "off", id="kda-normalized"),
])
def test_accepted_settings_and_default_latch(monkeypatch, flag, raw, want,
                                             repeat, changed, changed_want):
    _required_selector_stays_required(monkeypatch)
    reader = READERS[flag]
    _setting(monkeypatch, flag, raw)
    assert reader() == want
    _setting(monkeypatch, flag, repeat)
    assert reader() == want  # normalized spellings remain idempotent

    _setting(monkeypatch, flag, changed)
    _requires_restart(reader, flag)
    _setting(monkeypatch, flag, repeat)
    assert reader() == want  # a refused mutation did not replace the latch

    # The public serving reset must own the latch, not a new reader-local cache.
    flags.reset_for_tests(flag)
    _setting(monkeypatch, flag, changed)
    assert reader() == changed_want


@pytest.mark.parametrize("flag,invalid,valid,want,changed,accepted", [
    *[pytest.param(KDA, raw, "on", "on", "off", ("on", "off"),
                   id=f"kda-invalid-{label}")
      for label, raw in (("empty", ""), ("blank", " \t "), ("true", "true"),
                         ("boolean", "1"), ("mode", "auto"), ("unknown", "sometimes"))],
])
def test_invalid_diagnostics_do_not_poison_latch(monkeypatch, flag, invalid,
                                                valid, want, changed, accepted):
    reader = READERS[flag]
    _setting(monkeypatch, flag, invalid)
    with pytest.raises(ValueError, match=flag) as error:
        reader()
    message = str(error.value)
    assert all(value in message for value in accepted), message
    assert repr(invalid.strip().lower()) in message, message

    _setting(monkeypatch, flag, valid)
    assert reader() == want  # only the first *successfully parsed* value latches
    _setting(monkeypatch, flag, invalid)
    with pytest.raises(ValueError, match=flag):
        reader()  # parsing remains strict even after a successful first read
    _setting(monkeypatch, flag, valid)
    assert reader() == want
    _setting(monkeypatch, flag, changed)
    _requires_restart(reader, flag)


def test_unsetting_an_enabled_flag_requires_restart(monkeypatch):
    flag, enabled, want = KDA, "on", "on"
    reader = READERS[flag]
    monkeypatch.setenv(flag, enabled)
    assert reader() == want
    monkeypatch.delenv(flag)
    _requires_restart(reader, flag)
