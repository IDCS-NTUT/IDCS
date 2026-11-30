"""Perception recovers a wedged SIM input by itself (bench 2026-11-25: three manual perception restarts)."""
import time
from types import SimpleNamespace as NS

import pytest

from jetson.deepstream import resident_ingest as ri

NOW = 10_000_000_000


def native(*, parsed_age_ns=None, decoded_age_ns=None, fault=None):
    stages = {} if parsed_age_ns is None else {'sim_parsed': {'last_ns': NOW - parsed_age_ns}}
    seen = {} if decoded_age_ns is None else {'sim': NOW - decoded_age_ns}
    return NS(input_stages=stages, seen=seen, input_faults={} if fault is None else {'sim': fault},
              clock=lambda: NOW)


def test_wedged_only_while_a_renderer_streams_and_nothing_decodes():
    assert ri.sim_wedged(native(parsed_age_ns=200_000_000, decoded_age_ns=5_000_000_000), NOW)
    assert ri.sim_wedged(native(parsed_age_ns=200_000_000), NOW)                       # never decoded
    assert ri.sim_wedged(native(parsed_age_ns=200_000_000, fault='decoder error'), NOW)  # quarantined
    assert not ri.sim_wedged(native(parsed_age_ns=200_000_000, decoded_age_ns=100_000_000), NOW)  # healthy
    assert not ri.sim_wedged(native(parsed_age_ns=3_000_000_000, decoded_age_ns=9_000_000_000), NOW)  # no renderer
    assert not ri.sim_wedged(native(fault='decoder error'), NOW)  # no renderer: a restart would not help yet


def test_self_restart_is_rate_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(ri, 'restart_reason', None)
    guard = str(tmp_path / 'guard'); kills = []
    assert ri.request_self_restart('wedged', wall=1000.0, kill=lambda: kills.append(1), guard=guard)
    assert ri.restart_reason == 'wedged'
    time.sleep(0.7); assert kills == [1]                         # SIGTERM after the reply went out
    assert not ri.request_self_restart('again', wall=1000.0 + 60, kill=lambda: kills.append(2), guard=guard)
    assert ri.request_self_restart('later', wall=1000.0 + 700, kill=lambda: kills.append(3), guard=guard)
    time.sleep(0.7); assert kills == [1, 3]


def test_quarantined_sim_refusal_triggers_the_self_restart(monkeypatch):
    calls = []
    monkeypatch.setattr(ri, 'request_self_restart', lambda reason, **kw: calls.append(reason) or True)
    owner = ri.ResidentIngestOwner(native(parsed_age_ns=100_000_000, fault='decoder error'),
                                   NS(video_trace=object(), roi_pipeline=None))
    with pytest.raises(ValueError, match='perception restarting'):
        owner.prepare(NS(source='sim', processing='yolo'), token=None)
    assert calls and 'quarantined' in calls[0]
    calls.clear()
    owner = ri.ResidentIngestOwner(native(fault='decoder error'), NS(video_trace=object(), roi_pipeline=None))
    with pytest.raises(ValueError, match='quarantined: sim$'):  # no renderer streaming: plain refusal
        owner.prepare(NS(source='sim', processing='yolo'), token=None)
    assert calls == []


def test_quarantined_camera_refusal_triggers_the_self_restart(monkeypatch):
    """Bench 2026-11-30: a quarantined camera branch refused every Enable until perception was restarted by hand."""
    calls = []
    monkeypatch.setattr(ri, 'request_self_restart', lambda reason, **kw: calls.append(reason) or True)
    camera = NS(input_stages={}, seen={}, input_faults={'camera': 'camera device lost'}, clock=lambda: NOW)
    owner = ri.ResidentIngestOwner(camera, NS(video_trace=object(), roi_pipeline=None))
    with pytest.raises(ValueError, match='camera; perception restarting'):
        owner.prepare(NS(source='camera', processing='yolo'), token=None)
    assert calls == ['camera input quarantined (camera device lost)']
    calls.clear()
    monkeypatch.setattr(ri, 'request_self_restart', lambda reason, **kw: calls.append(reason) and False)
    with pytest.raises(ValueError, match='quarantined: camera$'):  # restart used recently: plain refusal
        owner.prepare(NS(source='camera', processing='yolo'), token=None)
