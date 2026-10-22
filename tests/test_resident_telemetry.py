"""Read-only atomic telemetry and watchdog provenance; no sockets/devices."""
import subprocess
import sys

import pytest
from pydantic import ValidationError

from common.runtime_state import RuntimeClockMapping
from common.runtime_telemetry import RuntimeControlTelemetry
from jetson.control.resident import ResidentController,ResidentControlProfile
from jetson.motion.bridge import ResidentMotionBridge
from jetson.motion.backends import SimulatedBackend
from tests.test_resident_motion import token,control_config,panel,snapshot


def session(*,pc=False,fire=False):
    profile=ResidentControlProfile(source_clock='pc_monotonic' if pc else 'jetson_monotonic')
    tok=token(profile);now=1_000_000_000
    owner=ResidentController(tok,control_config(),profile,active=True,config_digest='c'*64)
    bridge=ResidentMotionBridge();bridge.switch(tok,SimulatedBackend(),now_ns=now)
    pose=bridge.sample(now_ns=now)
    if pc:
        pose=pose.model_copy(update={'clock_mapping':RuntimeClockMapping(offset_min_ns=9_000_000_000,
            offset_max_ns=9_001_000_000,observed_jetson_ns=now,max_drift_ppm=1500.)})
    assert owner.pose(pose,now_ns=now)
    owner.panel(panel(fire=fire,fire_arm=fire),now_ns=now)
    frame=snapshot(tok,now,1)
    if pc:
        frame=frame.model_copy(update={'frame':frame.frame.model_copy(update={
            'source_clock_domain':'pc_monotonic','source_time_ns':frame.frame.source_time_ns+9_000_000_000})})
    assert owner.observe(frame,now_ns=now)
    return owner,now


def test_atomic_telemetry_retains_actual_decision_provenance_and_separate_pid_ff():
    owner,now=session();intent,decision=owner.tick(now_ns=now)
    result=owner.last_telemetry
    assert RuntimeControlTelemetry.model_validate_json(result.model_dump_json())==result
    assert result.token==intent.token
    assert result.observation.source_time_ns==now-20_000_000
    assert result.observation.created_monotonic_ns==result.intent.issued_monotonic_ns==now
    assert result.diagnostics.config_digest=='c'*64
    assert result.diagnostics.yaw.final_rate_rad_s==intent.intent.yaw_rate_rad_s
    assert result.diagnostics.yaw.feedforward_term_rad_s==0.
    assert result.diagnostics.yaw.feedback_term_rad_s!=0.
    assert result.clock_reason=='same_host'


def test_rejects_mixed_tick_or_changed_rate_diagnostics():
    owner,now=session();owner.tick(now_ns=now);result=owner.last_telemetry
    mixed=result.diagnostics.model_copy(update={'intent_sequence':result.intent.sequence+1})
    with pytest.raises(ValidationError,match='atomic decision'):
        RuntimeControlTelemetry.model_validate(dict(result.model_dump(),diagnostics=mixed))
    modified=result.intent.model_copy(update={'yaw_rate_rad_s':.7})
    with pytest.raises(ValidationError,match='atomic decision'):
        RuntimeControlTelemetry.model_validate(dict(result.model_dump(),intent=modified))


def test_fire_event_is_record_only_and_scoped_to_the_same_observation():
    owner,now=session(fire=True);owner.tick(now_ns=now)
    event=owner.last_telemetry.engagement
    assert event is not None and event.type=='engage'
    assert event.track_id==1 and event.monotonic_ns==now
    owner.tick(now_ns=now+20_000_000)
    assert owner.last_telemetry.engagement is None  # held button cannot repeat engagement.
    assert owner.last_telemetry.diagnostics.engaged_track_id==1


def test_configured_clock_watchdog_fault_cannot_fall_back_to_cached_pose_mapping():
    owner,now=session(pc=True)
    intent,_=owner.tick(now_ns=now,clock=None,allow_pose_clock=False,
        clock_reason='clock_drift_policy_violated')
    assert intent.intent.yaw_rate_rad_s==intent.intent.pitch_rate_rad_s==0.
    assert owner.last_telemetry.clock_reason=='clock_drift_policy_violated'
    assert owner.last_telemetry.observation.target.valid
    assert owner.clock_mapping is not None  # presence is not permission to bypass the fault.


def test_explicit_lan_panel_and_readonly_telemetry_are_static_check_only():
    result=subprocess.run([sys.executable,'-m','jetson.control.resident_runtime','--check',
        '--panel','tcp://0.0.0.0:25559','--telemetry-bind','tcp://0.0.0.0:25570',
        '--record-bind','tcp://127.0.0.1:25571'],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    import json
    state=json.loads(result.stdout)
    assert state['real_capable'] is False and state['panel_required']
    assert state['panel']=='tcp://0.0.0.0:25559'
