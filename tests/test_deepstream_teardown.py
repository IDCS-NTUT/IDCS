from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from jetson.deepstream.teardown import stop_pipeline

GST = NS(State=NS(NULL="null", PLAYING="playing"),
         StateChangeReturn=NS(FAILURE="failure", SUCCESS="success", ASYNC="async"),
         SECOND=1_000_000_000)


def test_shutdown_waits_for_all_native_tasks_before_releasing_branch_probes():
    events = []
    branches = NS(prepare_shutdown=lambda: events.append("unlock"),
                  close=lambda: events.append("close"))
    pipeline = NS(set_state=lambda state: events.append(("state", state)),
                  get_state=lambda timeout: (events.append(("wait", timeout)) or
                                            ("success", "null", None)))
    stop_pipeline(pipeline, GST, branches)
    assert events == ["unlock", ("state", "null"), ("wait", 5_000_000_000), "close"]


@pytest.mark.parametrize("result,state", [("failure", "null"), ("async", "playing")])
def test_failed_or_incomplete_shutdown_is_visible_and_preserves_branch_resources(result, state):
    branches = Mock()
    pipeline = NS(set_state=lambda state: "success",
                  get_state=lambda timeout: (result, state, "null"))
    with pytest.raises(RuntimeError, match="did not reach NULL"):
        stop_pipeline(pipeline, GST, branches)
    branches.close.assert_not_called()


def test_refused_null_transition_is_not_treated_as_stopped():
    pipeline = Mock()
    pipeline.set_state.return_value = "failure"
    with pytest.raises(RuntimeError, match="transition failed"):
        stop_pipeline(pipeline, GST)
    pipeline.get_state.assert_not_called()


def test_argus_shutdown_order_is_a_systemd_dependency():
    from pathlib import Path
    from configparser import ConfigParser
    unit = ConfigParser(interpolation=None, strict=False)
    unit.read(Path(__file__).resolve().parents[1] /
              "deploy/resident-systemd/jetson/idcs-perception.service")
    assert "nvargus-daemon.service" in unit["Unit"]["Wants"].split()
    assert "nvargus-daemon.service" in unit["Unit"]["After"].split()
