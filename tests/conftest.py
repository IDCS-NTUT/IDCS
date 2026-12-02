"""Tests exercise the strict motion checks (resident_hil.tuning.strict_checks) unless a test opts out."""
from dataclasses import replace

import pytest


@pytest.fixture(autouse=True)
def _blackbox_never_writes_under_var_log(tmp_path_factory, monkeypatch):
    """Black-box dumps (common.blackbox) go to a throwaway directory in every test, never /var/log/idcs/blackbox."""
    monkeypatch.setenv('IDCS_BLACKBOX_DIR', str(tmp_path_factory.mktemp('blackbox')))


@pytest.fixture(autouse=True)
def _strict_hil_checks():
    from common import hil_timing
    saved = list(hil_timing._current)
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=True)
    yield
    hil_timing._current[:] = saved
