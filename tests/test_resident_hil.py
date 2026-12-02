"""Resident HIL SOFTWARE qualification. All wire operations hit this fake bus.

No service lifecycle, serial driver construction, GPIO, camera, GPU or real
endpoint. Physical stop/timing/load qualification is explicitly outside scope.
"""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest

from common.resident_hil import HilAxis,HilEnvelope,HilGrant,HilPanelSample,enabled
from common.runtime_ipc import OwnerCommand
from common.runtime_state import RuntimeSelection
from jetson.control.resident import ResidentControlProfile
from jetson.control.resident_runtime import SoftwareControllerOwner
from jetson.deepstream.runtime_session import ResidentPerceptionSession
from jetson.hil_transaction import HilRuntimeTransaction
from jetson.motion.hil_serial import HilSerialOwner
from jetson.motion.hil_owner import HilMotionOwner
from jetson.runtime_coordinator import RuntimeCoordinator
from tools.resident_hil_serial import dispatch
from tests.test_resident_motion import control_config,command,panel,snapshot
from tests.test_resident_sim import renderer
from jetson.motion.backends import SimulatedBackend

NOW=10_000_000_000


ACTUATION={'value':None}  # None: the model default (f5_lead); tests pinned to F6 set 'f6_timed'


def envelope():
    extra={} if ACTUATION['value'] is None else dict(actuation=ACTUATION['value'])
    return HilEnvelope(**extra,axes=tuple(HilAxis(address=address,axis='yaw' if address==1 else 'pitch',
        motor_sign=-1 if address==3 else 1,feedback_sign=-1 if address==3 else 1,
        gear_ratio=1.,counts_per_rev=16384,steps_per_rev=3200,zero_rad=0.) for address in (1,2,3)),
        yaw_min=-1.,yaw_max=1.,pitch_min=-.2,pitch_max=1.,rate_limit=.8,
        acceleration_limit=20.,accel_byte=10,runtime_ms=100,feedback_max_age_ns=100_000_000,
        agreement_rad=.02,pitch_divergence_rad=.03,stop_margin_rad=.01,
        timing_limits=__import__('common.hil_timing',fromlist=['x']).limits_dict())


def grant(profile,now=NOW,**changes):
    data=dict(grant_id='bench-grant',boot_id='boot',coordinator_session='coordinator',bridge_session='bridge',
        serial_session='serial',panel_session='panel',profile_digests=(profile.digest,),
        calibration_digest='a'*64,qualification_digest='b'*64,envelope=envelope(),sources=('camera','sim'),
        issued_ns=now,expires_ns=now+60_000_000_000,wiring_repaired=True,every_motor_answers=True,loaded_stop_qualified=True)
    data.update(changes);return HilGrant(**data)


class FakeBus:
    max_retries=0
    def __init__(self,now):
        self.now=now;self._serial=SimpleNamespace(timeout=.01,write_timeout=.01)
        self.calls=[];self.moving=set();self.missing=set();self.fail=None
        self.counts={1:0,2:0,3:0};self.step_counts={1:0,2:0,3:0}
        self.last_tx_complete_monotonic_ns=None;self.last_tx_monotonic_ns=None
    def send_command(self,address,function,payload,**kwargs):
        self.now[0]+=100_000
        self.last_tx_monotonic_ns=self.now[0]
        self.last_tx_complete_monotonic_ns=None
        self.calls.append((address,function,tuple(payload)))
        if self.fail==address and function in (0xF5,0xF6):raise OSError('injected broken wire')
        self.now[0]+=100_000;self.last_tx_complete_monotonic_ns=self.now[0]
        if address in self.missing:return b''
        if function==0xF6:
            if ((payload[0]&15)<<8|payload[1]):self.moving.add(address)
            else:self.moving.discard(address)
            return b'\x01'
        if function==0xF5:
            # Streamed F5 target: moving unless the target is the current encoder count.
            target=int.from_bytes(bytes(payload[3:7]),'big',signed=True)
            if target!=self.counts[address]:self.moving.add(address)
            else:self.moving.discard(address)
            return b'\x01'
        if function==0xF7:self.moving.discard(address);return b''
        if function==0xF1:return b'\x04' if address in self.moving else b'\x01'
        if function==0x3E:return b'\x00'
        if function==0x31:return self.counts[address].to_bytes(6,'big',signed=True)
        if function==0x33:return self.step_counts[address].to_bytes(4,'big',signed=True)
        raise AssertionError('forbidden fake bus function '+hex(function))


class Peer:
    """The real service's dispatcher with a deterministic in-process transport."""
    def __init__(self,owner):self.owner=owner
    def status(self):return self.owner.status()
    def authorize(self,grant_id):return dispatch(self.owner,dict(action='authorize',body=grant_id))
    def activate(self,lease):return dispatch(self.owner,dict(action='activate',body=json.loads(lease.model_dump_json())))
    def renew(self,lease):return dispatch(self.owner,dict(action='renew',body=json.loads(lease.model_dump_json())))
    def motion(self,batch):return dispatch(self.owner,dict(action='motion',body=json.loads(batch.model_dump_json())))
    def stop(self):return dispatch(self.owner,dict(action='stop',body=None))
    def pause(self,hold_only=False):return dispatch(self.owner,dict(action='pause',body='hold-only' if hold_only else None))
    def resume(self):return dispatch(self.owner,dict(action='resume',body=None))
    def revoke(self,reason):return dispatch(self.owner,dict(action='revoke',body=reason))
    def pump(self):
        # The real serial owner ticks continuously; a tick with an empty queue starts a feedback round.
        if self.owner.runtime is not None and not self.owner.runtime.queue:self.owner.tick()
        for _ in range(80):
            if self.owner.runtime is None or not self.owner.runtime.queue:return
            self.owner.tick()
        raise AssertionError('fake queue did not drain within80 ticks')


def fixture(monkeypatch,actuation=None):
    from tools import serial_io_service as service
    monkeypatch.setitem(ACTUATION,'value',actuation)
    now=[NOW];monkeypatch.setattr(service.time,'monotonic_ns',lambda:now[0])
    profile=ResidentControlProfile(acceleration_limit=20.)
    receipt=[grant(profile)];bus=FakeBus(now)
    serial=HilSerialOwner(capable=True,bus_factory=lambda:bus,grant_reader=lambda:receipt[0],
        boot_id='boot',clock=lambda:now[0],session='serial')
    # These scenarios step the fake bus by whole radians in one sample (stall/divergence/offset tests) to reach the
    # backend's downstream checks; the position-jump guard has its own tests (test_blackbox_jump_guard.py).
    serial.JUMP_BASE_RAD=1e3
    peer=Peer(serial)
    bridge=HilMotionOwner(serial=peer,grant_reader=lambda:receipt[0],boot_id='boot',clock=lambda:now[0],
        simulated=SimulatedBackend,session='bridge')
    owners=dict(bridge=bridge,controller=SoftwareControllerOwner(control_config(),real_capable=True),
        perception=ResidentPerceptionSession(lambda selection,token:selection,lambda prepared,token:None,real_capable=True),renderer=renderer())
    owners['renderer'].real_capable=True
    calls=[]
    def call(role,cmd):
        calls.append((role,cmd));result=owners[role].handle(cmd,now_ns=now[0])
        if role=='controller' and cmd.phase=='commit' and cmd.token.backend=='real':
            # Versioned deterministic inputs: detector and cross-host clock
            # estimation are not the responsibilities this wire test measures.
            session=owners[role].session
            pose=bridge.bridge.sample(now_ns=now[0]);session.pose(pose,now_ns=now[0])
            frame=snapshot(cmd.token,now[0],1)
            frame=frame.model_copy(update={'frame':frame.frame.model_copy(update={'source_clock_domain':session.profile.source_clock})})
            session.observe(frame,now_ns=now[0]);session.panel(panel(control_cmd_enabled=False),now_ns=now[0])
            from jetson.control.timing import ClockBounds
            session.tick(now_ns=now[0],clock=ClockBounds.identity(now[0]))
        return result
    transaction=HilRuntimeTransaction(call,serial=peer,grant_reader=lambda:receipt[0],boot_id='boot',clock=lambda:now[0],
        coordinator=RuntimeCoordinator(session='coordinator',real_capable=True))
    return SimpleNamespace(now=now,profile=profile,grant=receipt,bus=bus,serial=serial,peer=peer,
        bridge=bridge,owners=owners,transaction=transaction,calls=calls)


def physical(f,**changes):
    seq=0 if f.bridge.panel is None else f.bridge.panel.sequence+1
    data=dict(panel_session='panel',sequence=seq,received_ns=f.now[0],emergency=False,emergency_valid=True,
        auto=False,auto_valid=True,manual=False,manual_valid=True,centred=True,pc_override=False,joystick_valid=True)
    data.update(changes);value=HilPanelSample(**data)
    f.bridge.on_panel(value,now_ns=f.now[0]);return value


def transition(f,source='camera',backend='real',profile=None):
    return f.transaction.transition(str(uuid.uuid4()),f.transaction.coordinator.revision,
        RuntimeSelection(source=source,backend=backend,execution='shadow' if backend=='disabled' else 'active'),
        profile or f.profile,expected_session='coordinator')


def enter(f):
    physical(f)
    state=transition(f)
    assert state['error'] is None,state
    assert f.bridge.hil_state=='ready' and not f.bridge.inhibited
    assert not f.bus.moving
    return state


def move(f,reason='tracking'):
    physical(f,auto=True,manual=reason=='manual')
    value=command(f.bridge.bridge.token,now=f.now[0],yaw_rate_rad_s=.3,pitch_rate_rad_s=.3,reason=reason)
    receipt=f.bridge.apply(value,now_ns=f.now[0]);assert receipt.accepted,receipt
    assert not receipt.applied
    f.peer.pump();f.bridge.poll(f.now[0])
    return value


def test_default_off_strict_flag_and_ipc_never_admit_real():
    assert not enabled({}) and not enabled({'resident_hil':{'enabled':False}})
    for bad in (1,'true',None):
        with pytest.raises(ValueError):enabled({'resident_hil':{'enabled':bad}})
    from tests.test_resident_motion import token
    with pytest.raises(ValueError,match='unavailable'):
        OwnerCommand(request_id='x',phase='commit',token=token(backend='real'))
    with pytest.raises(ValueError,match='disabled'):
        HilSerialOwner(capable=False,bus_factory=lambda:pytest.fail('bus factory'),grant_reader=lambda:None,
            boot_id='boot',clock=lambda:NOW)


def test_full_authorize_real_intents_actual_fake_wire_and_explicit_software_resume(monkeypatch):
    f=fixture(monkeypatch,actuation='f6_timed')  # F6 wire codec; F5 flow: tests/test_resident_f5.py
    try:
        enter(f);move(f)
        writes=[c for c in f.bus.calls if c[1]==0xF6]
        assert {v[0] for v in writes}=={1,2,3}
        assert all(len(v[2])==7 and v[2][-1]==10 for v in writes)
        assert f.bridge.bridge.pending_application is None
        assert f.bridge.bridge.sample(now_ns=f.now[0]).state.control_activity.applied
        assert f.transaction.revoke()
        assert not f.bus.moving and f.bridge.hil_state=='disabled'
        assert f.bridge.bridge.backend.kind=='real'  # no automatic simulated substitution
        physical(f)
        result=transition(f,backend='simulated')
        assert result['error'] is None,result
        assert f.bridge.bridge.backend.kind=='simulated'
    finally:f.transaction.close()


@pytest.mark.parametrize('fault',['revoke','estop','panel_loss','manual_unreadable','permit',
    'grant_missing','grant_changed','pose_stale','pitch_divergence','controller','perception','network','serial_restart','bridge_restart'])
def test_all_faults_fence_stop_latch_and_never_rearm(monkeypatch,fault):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        if fault=='revoke':f.bridge.revoke('operator revoke',f.now[0])
        elif fault=='estop':physical(f,emergency=True)
        elif fault=='pc_override':physical(f,pc_override=True)
        elif fault=='manual_unreadable':physical(f,manual_valid=False)
        elif fault=='panel_loss':f.now[0]+=100_000_001;f.bridge.poll(f.now[0])
        elif fault=='permit':f.now[0]=f.bridge.permit_until_ns;physical(f);f.bridge.poll(f.now[0])
        elif fault=='grant_missing':
            def missing():raise FileNotFoundError('grant removed')
            f.bridge.grant_reader=missing;f.bridge.poll(f.now[0])
        elif fault=='grant_changed':f.grant[0]=f.grant[0].model_copy(update={'grant_id':'replacement'});f.bridge.poll(f.now[0])
        elif fault=='pose_stale':f.now[0]+=100_000_001;physical(f);f.bridge.poll(f.now[0])
        elif fault=='pitch_divergence':
            stamp=f.now[0];f.serial.feedback[2]=(stamp,.1,0.);f.serial.feedback[3]=(stamp,-.1,0.);f.bridge.poll(f.now[0])
        elif fault=='serial_restart':f.serial.session='replacement';f.bridge.poll(f.now[0])
        elif fault=='bridge_restart':f.bridge.session='replacement';f.bridge.poll(f.now[0])
        else:
            original=f.transaction.call
            def failing(role,cmd):
                if cmd.phase=='status' and role==('renderer' if fault=='network' else fault):
                    raise TimeoutError('injected owner/link loss')
                return original(role,cmd)
            if fault=='network':
                # Camera has no required PC; explicitly test loss of Pi/control
                # link using mandatory controller health instead.
                def failing(role,cmd):
                    if role=='controller' and cmd.phase=='status':raise TimeoutError('Pi/control link lost')
                    return original(role,cmd)
            f.now[0]+=f.transaction.REAL_RENEW_INTERVAL_NS  # next health round (renewal throttled to 50 ms)
            f.transaction.call=failing;f.transaction.maintain()
        assert f.bridge.inhibited and not f.bridge.permit_allowed
        assert f.bridge.hil_state in ('disabled','fault')
        assert f.bridge.bridge.backend.kind=='real'
        assert f.serial.runtime.fence.inhibited
        assert not f.bus.moving
        physical(f)  # releasing E-stop/restoring a link does not renew permission
        f.bridge.poll(f.now[0])
        assert f.bridge.inhibited and not f.bridge.permit_allowed
    finally:f.transaction.close()


def test_partial_write_unknown_stop_never_becomes_simulated(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);physical(f,auto=True);f.bus.fail=2
        value=command(f.bridge.bridge.token,now=f.now[0],yaw_rate_rad_s=.3,pitch_rate_rad_s=.3)
        assert f.bridge.apply(value,now_ns=f.now[0]).accepted
        f.peer.pump();f.bridge.poll(f.now[0]);f.peer.pump()
        assert f.serial.runtime.fence.uncertain_wire
        assert f.bridge.hil_state=='fault'
        assert 'STOP UNCONFIRMED' in f.bridge.bridge.fault
        f.bridge.revoke('retry',f.now[0]);physical(f)
        result=transition(f,backend='simulated')
        assert result['error'] and f.bridge.bridge.backend.kind=='real'
    finally:f.transaction.close()


@pytest.mark.parametrize('address',[1,2,3])
def test_missing_individual_stop_reply_refuses_return(monkeypatch,address):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f);f.bus.missing.add(address)
        assert not f.bridge.revoke('missing stop reply',f.now[0])
        assert f.bridge.hil_state=='fault'
        assert f.bridge.bridge.backend.kind=='real'
        assert f.serial.status()['stopped'] is False
    finally:f.transaction.close()


@pytest.mark.parametrize('manual',[False,True])
@pytest.mark.parametrize('on,readable',[(False,True),(True,False),(False,False),(True,True)])
def test_fire_ctrl_master_gates_both_authorities_on_fake_bus(monkeypatch,manual,on,readable):
    f=fixture(monkeypatch)
    try:
        enter(f)
        physical(f,manual=manual,auto=on,auto_valid=readable)
        value=command(f.bridge.bridge.token,now=f.now[0],yaw_rate_rad_s=.3,pitch_rate_rad_s=.3,
                      reason='manual' if manual else 'tracking')
        receipt=f.bridge.apply(value,now_ns=f.now[0])
        assert receipt.accepted == (on and readable)
        f.peer.pump();f.bridge.poll(f.now[0])
        # Motion writes of either actuation (F5 starts with its null-move hold, so 'moving' lags).
        assert any(c[1] in (0xF5,0xF6) for c in f.bus.calls) == (on and readable)
        # HilPanelSample has no GPIO16 field: it cannot authorize movement.
    finally:f.bridge.revoke('test cleanup',f.now[0]);f.transaction.close()


def test_real_pose_preserves_each_axis_acquisition_time(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f)
        pose=f.bridge.bridge.sample(now_ns=f.now[0])
        assert pose.state.hardware_available is True
        assert pose.state.pan_sample_monotonic_ns!=pose.state.tilt_sample_monotonic_ns
        assert min(pose.state.pan_sample_monotonic_ns,pose.state.tilt_sample_monotonic_ns)<pose.state.state_monotonic_ns
    finally:f.transaction.close()


@pytest.mark.parametrize('manual',[False,True])
@pytest.mark.parametrize('off,readable',[(True,True),(False,False)])
def test_gpio12_withdrawal_cancels_queued_work_for_both_authorities(monkeypatch,manual,off,readable):
    f=fixture(monkeypatch,actuation='f6_timed')  # authority logic; F5 hold/resume in test_resident_f5
    try:
        enter(f);physical(f,auto=True,manual=manual)
        pending=command(f.bridge.bridge.token,now=f.now[0],yaw_rate_rad_s=.3,pitch_rate_rad_s=.3,
                        reason='manual' if manual else 'tracking')
        assert f.bridge.apply(pending,now_ns=f.now[0]).accepted
        assert len(f.serial.runtime.queue)==3
        physical(f,manual=manual,auto=not off,auto_valid=readable)
        assert f.bridge.paused and not f.bus.moving
        assert not any(c[1]==0xF6 for c in f.bus.calls)
        denied=command(pending.token,now=f.now[0],sequence=2,yaw_rate_rad_s=.3,pitch_rate_rad_s=.3,
                       reason='manual' if manual else 'tracking')
        assert not f.bridge.apply(denied,now_ns=f.now[0]).accepted
        assert f.bridge.grant.grant_id not in f.bridge.revoked
        # Readability restoration alone is not an operator action: prove OFF, then ON.
        if not readable:
            physical(f,manual=manual,auto=True,auto_valid=True)
            assert not f.bridge.deliberate
            assert not f.bridge.apply(denied,now_ns=f.now[0]).accepted
            assert not f.bus.moving
        physical(f,manual=manual,auto=False,auto_valid=True)
        physical(f,manual=manual,auto=True,auto_valid=True)
        resumed=command(pending.token,now=f.now[0],sequence=3,yaw_rate_rad_s=.3,pitch_rate_rad_s=.3,
                        reason='manual' if manual else 'tracking')
        assert f.bridge.apply(resumed,now_ns=f.now[0]).accepted
        f.peer.pump();assert f.bus.moving=={1,2,3}
    finally:f.bridge.revoke('test complete',f.now[0]);f.transaction.close()


def test_capable_bridge_restart_never_assumes_an_unopened_serial_port_is_stopped(monkeypatch):
    f=fixture(monkeypatch)
    try:
        status=f.bridge.handle(OwnerCommand(request_id='boot-status',phase='status'),now_ns=f.now[0])
        assert status['hil_state']=='fault' and not status['stopped']
        assert not f.bus.calls and f.serial.runtime is None
        software=transition(f,backend='simulated')
        assert software['error'] and f.bridge.bridge.backend.kind=='disabled'
        assert not f.bus.calls
    finally:f.transaction.close()


@pytest.mark.parametrize('change',[{'boot_id':'other'},{'coordinator_session':'other'},
    {'bridge_session':'other'},{'serial_session':'other'},{'panel_session':'other'},
    {'sources':('sim',)},{'profile_digests':('0'*64,)},{'expires_ns':NOW+1}])
def test_authorization_scope_and_expiry_refuse_before_motion(monkeypatch,change):
    f=fixture(monkeypatch)
    try:
        f.grant[0]=f.grant[0].model_copy(update=change)
        physical(f);f.now[0]+=1
        try:result=transition(f)
        except (ValueError,RuntimeError):pass
        else:assert result['error'] is not None
        assert not any(c[1]==0xF6 for c in f.bus.calls)
    finally:f.transaction.close()


@pytest.mark.parametrize('change',[{'yaw_rate_rad_s':.9},{'yaw_rate_rad_s':.5},
    {'reason':'unscoped_motion'},{'issued_monotonic_ns':NOW-200_000_000,'valid_until_monotonic_ns':NOW-150_000_000}])
def test_limits_and_invalid_intents_fail_closed(monkeypatch,change):
    f=fixture(monkeypatch)
    try:
        enter(f);physical(f,auto=True)
        values=dict(yaw_rate_rad_s=.3,pitch_rate_rad_s=.3);values.update(change)
        value=command(f.bridge.bridge.token,now=f.now[0],**values)
        assert not f.bridge.apply(value,now_ns=f.now[0]).accepted
        if 'valid_until_monotonic_ns' in change:
            # An expired arrival is ignored (never acted on); the intent watchdog covers a missing valid one.
            assert not f.bus.moving and f.bridge.hil_state in ('ready','active')
        else:assert f.bridge.inhibited and not f.bus.moving
        assert not any(c[1]==0xF6 for c in f.bus.calls)
    finally:f.transaction.close()


def test_sim_hil_camera_handover_preserves_owners_and_requires_new_control_edge(monkeypatch):
    f=fixture(monkeypatch)
    try:
        # Explicit second hardware clock profile, separate from software SIM gains.
        sim_profile=replace(f.profile,source_clock='pc_monotonic')
        f.grant[0]=f.grant[0].model_copy(update={'profile_digests':(f.profile.digest,sim_profile.digest)})
        enter(f);physical(f)
        result=transition(f,source='sim',profile=sim_profile)
        assert result['error'] is None,result
        assert f.bridge.bridge.token.backend=='real' and f.bridge.hil_state=='ready'
        assert f.owners['renderer'].token==f.bridge.bridge.token
        assert not f.owners['renderer'].render_inhibited and not f.bus.moving
        physical(f)
        result=transition(f)
        assert result['error'] is None,result
        assert len({reply.pid if hasattr(reply,'pid') else id(reply) for reply in f.owners.values()})==4
        assert not f.bus.moving and f.bridge.deliberate is False
    finally:f.transaction.close()


def test_controller_source_clock_failure_latches_even_without_a_target(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);session=f.owners['controller'].session
        assert session.hil_ready
        f.now[0]+=200_000_000
        cmd,_=session.tick(now_ns=f.now[0])
        if session.hil_fault is None:                # pose gap: hold first, then latch
            assert cmd.intent.reason=='hil_source_hold'
            f.now[0]+=session.HIL_HOLD_GRACE_NS+20_000_000
            cmd,_=session.tick(now_ns=f.now[0])
        assert session.hil_fault and cmd.intent.reason=='hil_source_fault'
        assert (cmd.intent.yaw_rate_rad_s,cmd.intent.pitch_rate_rad_s)==(0.,0.)
        f.bridge.apply(cmd,now_ns=f.now[0])
        assert f.bridge.inhibited
    finally:f.transaction.close()


def test_update_and_rollback_refuse_hil_capability_before_any_service_action(tmp_path):
    from tests.test_resident_update_in_place import fixture as update_fixture,touched
    owner,files,system,old_source=update_fixture(tmp_path)
    owner.fake_probe=lambda name:dict(pid=int(system.rows[name]['MainPID']),real_capable=True,
        hil_state='disabled',stopped=True)  # disabled still isn't a fake owner
    for operation in (owner.baseline,owner.quiesce_old,owner.start_previous):
        with pytest.raises(RuntimeError):operation()
    assert not touched(system.calls,'start') and not touched(system.calls,'stop')


def test_real_command_roundtrip_requires_explicit_context_at_each_nested_pc_boundary(monkeypatch):
    from common.runtime_pc import PcRuntimeTask
    f=fixture(monkeypatch)
    try:
        enter(f)
        cmd=f.transaction.command(request_id='roundtrip',phase='commit',token=f.bridge.bridge.token)
        task=PcRuntimeTask.model_validate(dict(task_id='task',peer_session='pc',role='renderer',command=cmd,ttl_ms=100),
            context={'resident_hil':True})
        with pytest.raises(ValueError):PcRuntimeTask.model_validate_json(task.model_dump_json())
        assert PcRuntimeTask.model_validate_json(task.model_dump_json(),context={'resident_hil':True}).command==cmd
    finally:f.transaction.close()


def test_default_off_entrypoint_does_not_import_hil_composition_or_construct_devices():
    import subprocess,sys
    code="""import builtins
real=builtins.__import__
def guarded(name,*args,**kwargs):
    if name=='common.resident_hil_rpc' or name.startswith('jetson.motion.hil'):
        raise AssertionError('OFF imported HIL composition '+name)
    module=real(name,*args,**kwargs)
    # Base typed config historically imports the serial speed helper. Preserve
    # that import behavior while forbidding any actual device construction.
    def forbidden(*args,**kwargs):raise AssertionError('OFF constructed a physical device')
    if name=='serial':module.Serial=forbidden
    if name in ('smbus','smbus2'):module.SMBus=forbidden
    return module
builtins.__import__=guarded
from jetson.motion.runtime import main
assert main(['--config','configs/base','--check'])==0
"""
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['real_capable'] is False


def test_capability_flag_is_restart_tier_and_strict_in_authored_config():
    from common.config_schema import tier,validate_fields
    assert tier('resident_hil.enabled')=='restart'
    validate_fields({'resident_hil':{'enabled':False}})
    with pytest.raises(ValueError):validate_fields({'resident_hil':{'enabled':1}})


def test_protected_grant_reader_refuses_user_writable_and_symlink_files(tmp_path):
    from common.resident_hil import GrantReader
    marker=tmp_path/'permission';marker.write_text('test-only marker, no authority')
    grant_path=tmp_path/'grant';grant_path.write_text('{}')
    reader=GrantReader(grant_path,marker)
    with pytest.raises((ValueError,PermissionError)):reader()
    link=tmp_path/'link';link.symlink_to(grant_path)
    with pytest.raises((ValueError,OSError)):GrantReader(link,marker)()


def test_compatible_fresh_grant_can_reenter_after_explicit_software_resume(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f);assert f.transaction.revoke()
        physical(f);assert transition(f,backend='simulated')['error'] is None
        f.now[0]+=1_000_000_000  # old F1 evidence must not be reused
        f.grant[0]=f.grant[0].model_copy(update={'grant_id':'new-explicit-bench-grant','issued_ns':f.now[0]})
        f.transaction.enable_request();physical(f)
        state=transition(f)
        assert state['error'] is None,state
        assert f.bridge.hil_state=='ready'
        assert not f.bus.moving
    finally:f.transaction.close()


def test_actual_controller_forwards_typed_panel_before_any_source_commit(tmp_path):
    """Bounded CPU subprocess/loopback integration; no source, bus or GPIO."""
    import os,socket,subprocess,sys,time
    import zmq
    ports=[]
    for _ in range(6):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0));ports.append(probe.getsockname()[1])
    commands,intents,pose,panel_port,frames,hil_panel=[f'tcp://127.0.0.1:{p}' for p in ports]
    import yaml
    from common.config import load_config_bundle,resolve_config_paths
    config=load_config_bundle(resolve_config_paths('configs/base')).mutable_copy()
    config['resident_hil']['enabled']=True
    flag=tmp_path/'capability.yaml';flag.write_text(yaml.safe_dump(config))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',IDCS_LIVE_CONFIG=str(tmp_path/'absent-live.yaml'))
    child=subprocess.Popen([sys.executable,'-m','jetson.control.resident_runtime',
        '--config',str(flag),'--commands',commands,'--intents',intents,
        '--pose',pose,'--panel',panel_port,'--snapshots',frames,'--hil-panel',hil_panel,'--duration-s','3'],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    context=zmq.Context();sub=context.socket(zmq.SUB);push=context.socket(zmq.PUSH)
    for s in (sub,push):s.setsockopt(zmq.LINGER,0)
    sub.setsockopt(zmq.SUBSCRIBE,b'');sub.connect(hil_panel);push.connect(panel_port)
    push.setsockopt(zmq.SNDTIMEO,20)
    sample=HilPanelSample(panel_session='physical-fixture',sequence=1,received_ns=0,emergency=False,
        emergency_valid=True,auto=False,auto_valid=True,manual=False,manual_valid=True,centred=True,
        pc_override=False,joystick_valid=True)
    metadata=sample.model_dump(exclude={'received_ns','type'})
    message=panel(source='rpi.runtime_control',control_cmd_enabled=False,hil=metadata)
    found=None
    try:
        deadline=time.monotonic()+2.5
        while time.monotonic()<deadline and child.poll() is None:
            try:push.send_string(message.model_dump_json())
            except zmq.Again:pass
            if sub.poll(30):
                found=HilPanelSample.model_validate_json(sub.recv());break
        assert found is not None,'no typed physical panel forwarded before first source commit'
        assert found.type=='HilPanelSample' and found.panel_session=='physical-fixture'
        assert 0<=time.monotonic_ns()-found.received_ns<100_000_000
    finally:
        sub.close(0);push.close(0);context.term()
        try:output,_=child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            child.terminate();output,_=child.communicate(timeout=3)
        (tmp_path/'controller-process.log').write_text(output)
    assert child.returncode==0,output


def test_serial_status_latency_is_not_mistaken_for_future_feedback(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f)
        original=f.peer.status
        def delayed_status():
            f.now[0]+=200_000
            return original()
        f.peer.status=delayed_status
        move(f)
        assert f.bridge.hil_state=='active' and f.bridge.bridge.fault is None
    finally:f.transaction.close()


def test_serial_authorize_drains_only_its_finite_read_budget(monkeypatch):
    f=fixture(monkeypatch)
    try:
        physical(f)
        # Longer than the periodic feedback interval: background polling must
        # not make authorization's drain loop self-replenishing/unbounded.
        original=f.bus.send_command
        def slow_read(*args,**kwargs):
            result=original(*args,**kwargs);f.now[0]+=4_000_000;return result
        f.bus.send_command=slow_read
        f.peer.authorize('bench-grant')
        assert len(f.bus.calls)==12
        assert {v[1] for v in f.bus.calls}=={0xF1,0x31,0x33,0x3E}
        assert not f.bus.moving
    finally:f.transaction.close()


def test_hil_operator_actions_are_explicit_and_stale_status_is_unknown(monkeypatch):
    from common.operator_commands import OperatorCommand,parse_command
    from jetson.runtime_menu import RuntimeMenuActions
    from rpi.display.status import SystemStatus
    with pytest.raises(ValueError):parse_command('{"type":"OperatorCommand","command":"hil_enable"}')
    assert parse_command(OperatorCommand('hil_enable',mode='sim').to_json()).mode=='sim'
    f=fixture(monkeypatch)
    try:
        enter(f)
        runtime=RuntimeMenuActions(f.transaction,hardware_sim_profile=replace(f.profile,source_clock='pc_monotonic'))
        status=SystemStatus();status.on_agent(dict(runtime=runtime.status(),mode='camera'),1.)
        assert 'REAL:' in status.agent_text(1.,include_source=False)
        f.now[0]+=100_000_001
        state=runtime.status()['hil']
        assert state['state']=='UNKNOWN' and state['actual_backend']=='unknown'
    finally:f.transaction.close()


@pytest.mark.parametrize('attestation',['wiring_repaired','every_motor_answers','loaded_stop_qualified'])
def test_bench_attestations_require_actual_boolean_true(attestation):
    with pytest.raises(ValueError):grant(ResidentControlProfile(),**{attestation:1})


def sim_enter(f):
    profile=replace(f.profile,source_clock='pc_monotonic')
    f.grant[0]=f.grant[0].model_copy(update={'profile_digests':(f.profile.digest,profile.digest)})
    physical(f)
    result=transition(f,source='sim',profile=profile)
    assert result['error'] is None,result
    return profile


def test_required_sim_renderer_link_loss_revokes_real_motion(monkeypatch):
    f=fixture(monkeypatch)
    try:
        sim_enter(f);move(f)
        original=f.transaction.call
        def unavailable(role,cmd):
            if role=='renderer' and cmd.phase=='status':raise TimeoutError('PC media link lost')
            return original(role,cmd)
        f.now[0]+=f.transaction.REAL_RENEW_INTERVAL_NS  # next health round (renewal throttled to 50 ms)
        f.transaction.call=unavailable;f.transaction.maintain()
        assert f.transaction.revoked.is_set() and f.bridge.inhibited and not f.bus.moving
        assert f.bridge.bridge.backend.kind=='real'
    finally:f.transaction.close()


def test_sim_clock_loss_with_no_target_latches_without_fallback(monkeypatch):
    f=fixture(monkeypatch)
    try:
        sim_enter(f);session=f.owners['controller'].session
        frame=snapshot(session.token,f.now[0],2)
        frame=frame.model_copy(update={'tracks':(),'selection':None,
            'frame':frame.frame.model_copy(update={'source_clock_domain':'pc_monotonic'})})
        session.observe(frame,now_ns=f.now[0]);f.now[0]+=1_000_000
        value,_=session.tick(now_ns=f.now[0],clock=None,allow_pose_clock=False)
        assert session.hil_fault=='clock_unavailable'
        assert value.intent.reason=='hil_source_fault'
        f.bridge.apply(value,now_ns=f.now[0])
        assert f.bridge.inhibited and f.bridge.bridge.backend.kind=='real'
    finally:f.transaction.close()


def test_camera_real_has_no_optional_pc_health_dependency(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        original=f.transaction.call;pc_calls=[]
        def no_pc(role,cmd):
            if role=='renderer':pc_calls.append(cmd);raise TimeoutError('optional PC absent')
            return original(role,cmd)
        f.transaction.call=no_pc;f.transaction.maintain()
        assert not pc_calls and not f.transaction.revoked.is_set() and not f.bridge.inhibited
    finally:f.transaction.close()


@pytest.mark.parametrize('address',[1,2,3])
def test_one_independently_stale_motor_sample_revokes_without_waiting_for_permit(monkeypatch,address):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        old=f.serial.feedback[address]
        f.serial.feedback[address]=(f.now[0]-100_000_001,*old[1:])
        f.bridge.poll(f.now[0])
        assert 'feedback' in f.bridge.hil_reason
        assert f.bridge.inhibited and not f.bus.moving
    finally:f.transaction.close()


def test_serial_encoder_step_fault_is_visible_before_the_next_motion_intent(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        f.bus.counts[2]=300
        f.serial.query_feedback();f.peer.pump()
        assert f.serial.fault=='encoder/step disagreement'
        f.bridge.poll(f.now[0])
        assert f.bridge.inhibited and f.bridge.hil_state in ('disabled','fault')
        assert not f.bus.moving
    finally:f.transaction.close()



def _sample(f,seq,age_ns=0,**changes):
    data=dict(panel_session='panel',sequence=seq,received_ns=f.now[0]-age_ns,emergency=False,emergency_valid=True,
        auto=False,auto_valid=True,manual=False,manual_valid=True,centred=True,pc_override=False,joystick_valid=True)
    data.update(changes);return HilPanelSample(**data)


def test_superseded_old_samples_in_a_batch_do_not_revoke(monkeypatch):
    """Bench 2026-11-23: samples queued behind a blocking step are older than 100 ms; the newest is fresh."""
    f=fixture(monkeypatch)
    try:
        enter(f);seq=f.bridge.panel.sequence
        f.bridge.on_panels([_sample(f,seq+1,180_000_000),_sample(f,seq+2,130_000_000),_sample(f,seq+3,5_000_000)],
                           now_ns=f.now[0])
        assert f.bridge.hil_state=='ready',f.bridge.hil_reason
    finally:f.transaction.close()


def test_batch_with_estop_or_stale_newest_still_revokes(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);seq=f.bridge.panel.sequence
        f.bridge.on_panels([_sample(f,seq+1,150_000_000,emergency=True),_sample(f,seq+2)],now_ns=f.now[0])
        assert f.bridge.hil_state!='ready' and 'E-stop' in f.bridge.hil_reason
    finally:f.transaction.close()
    f=fixture(monkeypatch)
    try:
        enter(f);seq=f.bridge.panel.sequence
        f.bridge.on_panels([_sample(f,seq+1,150_000_000)],now_ns=f.now[0])
        assert f.bridge.hil_state!='ready' and 'stale' in f.bridge.hil_reason
    finally:f.transaction.close()


def test_panel_relay_keeps_stamping_while_the_main_loop_is_busy():
    """The relay thread forwards fresh typed samples although nobody reads the main-loop side."""
    import socket,threading,time
    import zmq
    from jetson.control.resident_runtime import panel_relay
    ports=[]
    for _ in range(2):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0));ports.append(probe.getsockname()[1])
    ingress,hil=[f'tcp://127.0.0.1:{p}' for p in ports]
    context=zmq.Context();stop=threading.Event();ready=threading.Event()
    main=context.socket(zmq.PULL);main.setsockopt(zmq.LINGER,0);main.bind('inproc://relay-test')  # never read
    thread=threading.Thread(target=panel_relay,args=(context,ingress,hil,stop),
        kwargs=dict(main_endpoint='inproc://relay-test',ready=ready),daemon=True)
    thread.start();assert ready.wait(5)
    sub=context.socket(zmq.SUB);push=context.socket(zmq.PUSH)
    for s in (sub,push):s.setsockopt(zmq.LINGER,0)
    sub.setsockopt(zmq.SUBSCRIBE,b'');sub.connect(hil);push.connect(ingress)
    metadata=HilPanelSample(panel_session='p',sequence=0,received_ns=0,emergency=False,emergency_valid=True,
        auto=False,auto_valid=True,manual=False,manual_valid=True,centred=True,pc_override=False,
        joystick_valid=True).model_dump(exclude={'received_ns','type'})
    got=[]
    try:
        time.sleep(.2)
        for seq in range(60):  # 3 s at 20 Hz; far beyond any main-loop queue limit
            push.send_string(panel(source='rpi.runtime_control',control_cmd_enabled=False,
                hil=dict(metadata,sequence=seq)).model_dump_json())
            time.sleep(.05)
            while sub.poll(0):
                value=HilPanelSample.model_validate_json(sub.recv())
                got.append((value.sequence,time.monotonic_ns()-value.received_ns))
        assert len(got)>=55,len(got)
        assert max(age for _,age in got)<100_000_000
    finally:
        stop.set();thread.join(2);sub.close(0);push.close(0);main.close(0);context.term()


def test_prepare_waits_for_post_stop_feedback_then_refuses_if_absent():
    from types import SimpleNamespace as NS
    now = [1_000_000_000]
    grant = NS(envelope=NS(feedback_max_age_ns=100_000_000, axes=[NS(address=1), NS(address=3)]))

    class Serial:
        def __init__(self, ready_after): self.calls = 0; self.ready_after = ready_after
        def status(self):
            self.calls += 1
            if self.ready_after is not None and self.calls > self.ready_after:
                return dict(feedback={"1": [now[0], 0., 0.], "3": [now[0], 0., 0.]})
            return dict(feedback={"1": [now[0], 0., 0.]})
    owner = HilMotionOwner.__new__(HilMotionOwner); owner.clock = lambda: now[0]
    owner.serial = Serial(3); owner._await_feedback(grant, interval_s=0)
    assert owner.serial.calls == 4
    owner.serial = Serial(None)
    with pytest.raises(ValueError, match="feedback not established"):
        owner._await_feedback(grant, polls=5, interval_s=0)


def test_freshness_is_judged_after_draining_waiting_panel_samples(monkeypatch):
    """Rehearsal 2026-11-23: a serial RPC inside poll let the stored sample age to 111 ms while fresh ones waited."""
    f=fixture(monkeypatch)
    try:
        enter(f)
        def age_stored():  # only the stored panel sample is old; feedback and permit stay current
            f.bridge.panel=f.bridge.panel.model_copy(update={'received_ns':f.now[0]-150_000_000})
        age_stored()
        f.bridge.panel_drain=lambda:physical(f)  # a fresh one is waiting in the channel
        f.bridge.poll(f.now[0])
        assert f.bridge.hil_state=='ready',f.bridge.hil_reason
        age_stored()
        f.bridge.panel_drain=lambda:None         # nothing arrived: the strict rule still revokes
        f.bridge.poll(f.now[0])
        assert f.bridge.hil_state!='ready' and 'freshness' in f.bridge.hil_reason
    finally:f.transaction.close()




def test_pc_panel_in_control_is_a_valid_panel(monkeypatch):
    """User 2026-11-23: the PC panel may drive real motors; its samples are as valid as the physical panel's."""
    f=fixture(monkeypatch)
    try:
        enter(f)
        physical(f,pc_override=True)
        assert f.bridge.hil_state=='ready',f.bridge.hil_reason
        physical(f,pc_override=True,emergency=True)   # either E-stop still stops
        assert f.bridge.hil_state!='ready'
    finally:f.transaction.close()


def test_repeated_revoke_does_not_recontact_the_serial_owner_within_a_second(monkeypatch):
    """Rehearsal 2026-11-24: each fault event after a revoke re-sent it; with the serial owner gone every call
    waited 750 ms and the bridge stopped answering."""
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        owner=f.bridge;calls=[]
        original=owner.serial.revoke
        def counted(reason='x'):
            calls.append(reason);return original(reason)
        owner.serial.revoke=counted
        owner.revoke('first fault',f.now[0])
        state=owner.hil_state;assert len(calls)==1 and owner.inhibited and not f.bus.moving
        owner.revoke('pose/stop fault',f.now[0]);owner.revoke('panel replay/identity fault',f.now[0])
        assert len(calls)==1 and owner.hil_state==state and owner.hil_reason=='first fault'
        f.now[0]+=1_100_000_000
        owner.revoke('later fault',f.now[0])
        assert len(calls)==2 and owner.inhibited
    finally:f.transaction.close()


def test_enable_after_the_guided_check_does_not_recheck_switches(monkeypatch):
    """User 2026-11-24: the guided button check confirms the switches; FIRE CTRL unreadable (lamp dark) and
    an off-centre stick no longer refuse the enable."""
    f=fixture(monkeypatch)
    try:
        physical(f,auto_valid=False,centred=False)
        state=transition(f)
        assert state['error'] is None,state
        assert f.bridge.hil_state=='ready' and not f.bus.moving
    finally:f.transaction.close()


def test_enable_still_needs_the_estop_released(monkeypatch):
    f=fixture(monkeypatch)
    try:
        physical(f,emergency=True)
        state=transition(f)
        assert state['error'] is not None and 'E-stop' in str(state['error'])
        assert not f.bus.moving
    finally:f.transaction.close()


def test_soft_checks_warn_instead_of_stopping(capsys):
    """User 2026-11-24: motion-quality checks warn; the E-stop is the safety."""
    from dataclasses import replace
    from common import hil_timing, soft_check
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    soft_check.check('f5_null','F5 null move: a motor moved')
    soft_check.check('f5_null','F5 null move: a motor moved')
    assert soft_check.counts['f5_null']>=2 and '[soft-check] f5_null' in capsys.readouterr().out
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=True)
    with pytest.raises(ValueError,match='null move'):soft_check.check('f5_null','F5 null move: a motor moved')


def test_default_configuration_is_soft():
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    _,tun=hil_timing.from_config(load_config_bundle(resolve_config_paths('configs/base')).mutable_copy())
    assert tun.strict_checks is False


def test_soft_mode_reenable_after_a_stop_keeps_the_grant(monkeypatch):
    """User 2026-11-24: after any stop the operator re-enables from the menu; no new grant, no serial restart."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        f.transaction.revoke('explicit operator revoke')
        assert f.bridge.inhibited and not f.bus.moving
        f.now[0]+=500_000_000
        f.transaction.enable_request();physical(f)
        state=transition(f)
        assert state['error'] is None,state
        assert f.bridge.hil_state=='ready' and not f.bus.moving
    finally:f.transaction.close()


def test_panel_test_grant_issued_by_the_coordinator_and_reissued_after_a_session_change(monkeypatch,tmp_path):
    """User 2026-11-24: the guided panel test is the grant until power-down; no grant file from the bench."""
    from dataclasses import replace
    from pathlib import Path
    from common import hil_timing
    from common.resident_hil import PanelTestGrantReader,panel_test_passed
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    f=fixture(monkeypatch)
    try:
        envelope=Path('deploy/hil/envelope-yaw-b-20261124-open.json')
        physical(f)
        with pytest.raises(ValueError,match='panel test'):
            f.transaction.issue_panel_grant((f.profile,),envelope,directory=tmp_path)  # no test passed yet
        grant=f.transaction.issue_panel_grant((f.profile,),envelope,record=True,directory=tmp_path)
        assert panel_test_passed(f.transaction.boot_id,tmp_path)
        assert PanelTestGrantReader(tmp_path)()==grant
        assert grant.envelope.yaw_max>30 and grant.envelope.pitch_min==pytest.approx(-0.174533)
        # Same power-up, test already passed: a later issue needs no new test.
        again=f.transaction.issue_panel_grant((f.profile,),envelope,directory=tmp_path)
        assert again.grant_id!=grant.grant_id and PanelTestGrantReader(tmp_path)()==again
    finally:f.transaction.close()


def test_panel_test_grant_reader_refuses_before_the_test(tmp_path):
    from common.resident_hil import PanelTestGrantReader
    with pytest.raises(ValueError,match='panel test not passed'):PanelTestGrantReader(tmp_path)()


def test_soft_mode_intent_watchdog_holds_without_revoking_and_the_next_command_resumes(monkeypatch):
    """User 2026-11-24: one dead-man -- commands stop, motors stop; the session and the arming stay."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        f.now[0]+=200_000_000                      # no command for 200 ms (TTL 50 ms)
        physical(f,auto=True)                      # panel still fresh and armed
        f.bridge.poll(f.now[0])
        assert f.bridge.paused and not f.bridge.inhibited and f.bridge.hil_state!='disabled'
        assert not f.transaction.revoked.is_set()
        value=command(f.bridge.bridge.token,now=f.now[0],sequence=50,yaw_rate_rad_s=.1,pitch_rate_rad_s=0.)
        receipt=f.bridge.apply(value,now_ns=f.now[0])
        assert receipt.accepted,receipt
        assert not f.bridge.paused
    finally:f.transaction.close()


def test_soft_mode_disables_the_unused_pitch_motor_when_the_bus_opens():
    """User 2026-11-24: pitch A powered and coupled all day fought B; A is disabled (shaft free) at bus open."""
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from common import hil_timing
    from jetson.motion.hil_serial import HilSerialOwner
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    sent=[]
    class Bus:
        def send_command(self,addr,func,data=None,**kw):sent.append((addr,func,tuple(data or ())));return b'\x01'
    owner=HilSerialOwner.__new__(HilSerialOwner)
    owner.grant=NS(envelope=NS(addresses=(1,3)))
    owner._free_unused_pitch_motors(Bus())
    assert sent==[(2,0xF3,(0,))]
    owner.grant=NS(envelope=NS(addresses=(1,2,3)))   # dual envelope: A is in use, leave it
    sent.clear();owner._free_unused_pitch_motors(Bus())
    assert sent==[]
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=True)
    owner.grant=NS(envelope=NS(addresses=(1,3)));owner._free_unused_pitch_motors(Bus())
    assert sent==[]


def test_panel_test_grant_reader_caches_until_the_file_is_replaced(tmp_path,monkeypatch):
    """Bench 2026-11-24: parsing the grant on every serial/bridge tick cost ~30 %/15 % of their Python time."""
    from common import resident_hil as rh
    from jetson.control.resident import ResidentControlProfile
    first=grant(ResidentControlProfile(),now=NOW)
    rh._write_private(tmp_path/'grant.json',first.model_dump_json())
    calls=[]
    original=rh.HilGrant.model_validate_json
    monkeypatch.setattr(rh.HilGrant,'model_validate_json',classmethod(lambda cls,data:calls.append(1) or original(data)))
    reader=rh.PanelTestGrantReader(tmp_path)
    assert reader()==first and reader()==first and len(calls)==1      # parsed once
    second=first.model_copy(update={'grant_id':'replaced-grant'})
    rh._write_private(tmp_path/'grant.json',second.model_dump_json())  # atomic replace: new inode
    assert reader().grant_id=='replaced-grant' and len(calls)==2
    (tmp_path/'grant.json').unlink()
    with pytest.raises(ValueError,match='panel test not passed'):reader()


def test_soft_mode_power_up_software_source_resumes_with_the_bus_never_opened(monkeypatch):
    """Scripted full-workflow run 2026-11-24: after power-up every software source was refused ('software resume:
    STOP UNCONFIRMED') until a HIL enable opened the bus. Strict mode keeps the refusal (test above)."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1]=replace(hil_timing._current[1],strict_checks=False)
    f=fixture(monkeypatch)
    try:
        status=f.bridge.handle(OwnerCommand(request_id='boot-status',phase='status'),now_ns=f.now[0])
        assert status['hil_state']=='fault' and f.serial.runtime is None
        software=transition(f,backend='simulated')
        assert software['error'] is None,software
        assert f.bridge.bridge.backend.kind=='simulated' and f.bridge.bridge.fault is None
        assert not f.bus.calls                      # nothing was written to the motors
    finally:f.transaction.close()


def test_active_envelope_2026_11_25_pitch_b_reversed_and_yaw_within_half_turn():
    # Stage reversed after the 2026-11-25 rework (IMU-checked); direct Ethernet cable -> yaw +-pi (user).
    import json, math, yaml
    from pathlib import Path
    cfg = yaml.safe_load(Path('configs/base/controller.yaml').read_text())
    path = cfg['resident_hil']['envelope_file'] if 'resident_hil' in cfg else None
    assert path == 'deploy/hil/envelope-yaw-b-20261129-ms128.json'  # same axes/signs/limits, 128 microsteps (11-29)
    e = json.loads(Path(path).read_text())
    b = next(a for a in e['axes'] if a['address'] == 3)
    assert (b['motor_sign'], b['feedback_sign']) == (-1, -1)
    assert e['yaw_min'] == pytest.approx(-math.pi, abs=1e-5) and e['yaw_max'] == pytest.approx(math.pi, abs=1e-5)
    assert [a['address'] for a in e['axes']] == [1, 3]


def test_soft_mode_unreadable_fire_ctrl_holds_but_keeps_arming_until_it_reads_off(monkeypatch):
    # Bench 2026-11-25: the FIRE CTRL lamp went dark, the contact became unreadable and the bridge withdrew the
    # arming; the switch, still ON, then never re-armed.
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f=fixture(monkeypatch)
    try:
        enter(f);move(f);assert f.bridge.deliberate
        physical(f,auto=True,auto_valid=False)               # lamp dark: unreadable, switch untouched
        assert f.bridge.paused and f.bridge.deliberate and f.bridge.unreadable_hold
        physical(f,auto=True)                                  # readable again, still ON
        value=command(f.bridge.bridge.token,now=f.now[0],sequence=99,yaw_rate_rad_s=.3,pitch_rate_rad_s=.3)
        assert f.bridge.apply(value,now_ns=f.now[0]).accepted     # continues without a new OFF->ON edge
        physical(f,auto=True,auto_valid=False);physical(f,auto=False)   # unreadable, then reads OFF
        assert not f.bridge.deliberate
    finally:f.transaction.close()


def test_strict_mode_unreadable_fire_ctrl_still_withdraws_arming(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f);assert f.bridge.deliberate
        physical(f,auto=True,auto_valid=False)
        assert not f.bridge.deliberate
    finally:f.transaction.close()


def test_operator_hil_status_reports_bridge_arming(monkeypatch):
    # The Pi shows RE-ARM instead of ARMED when the bridge has withdrawn the deliberate edge (bench 2026-11-25).
    # Soft mode (production): a renewal gap holds the motors without revoking (strict would revoke).
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f=fixture(monkeypatch)
    try:
        def renew():  # the operator renews (and re-reads the bridge) every 50 ms; the fixture clock stands still
            f.now[0]+=60_000_000;physical(f,auto=f.bridge.panel.auto,manual=f.bridge.panel.manual);f.transaction.maintain()
        enter(f);renew()
        assert f.transaction.status()['hil']['armed'] is False  # enabled, no FIRE CTRL edge yet
        move(f);renew()
        assert f.transaction.status()['hil']['armed'] is True
        assert f.transaction.revoke();renew()
        assert f.transaction.status()['hil']['armed'] in (False, None)
    finally:f.transaction.close()


def test_stage_not_following_revokes_hil_with_the_reason(monkeypatch):
    # Bench 2026-11-25: the controller wound the yaw motor 28 deg .. 2.1 rad while the stage did not follow.
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        f.bridge.bridge.backend.stage_lost='yaw_stage_not_following: 12.0 deg > 10.0 deg (suspect yaw)'
        f.bridge.poll(f.now[0])
        assert f.bridge.hil_state in ('disabled','fault') and f.bridge.inhibited
        assert 'yaw stage not following' in str(f.bridge.hil_reason)
        assert f.bridge.bridge.backend.stage_lost is None and not f.bus.moving
    finally:f.transaction.close()


def test_stage_not_following_is_only_a_warning_in_sim_hil(monkeypatch):
    # SIM HIL renders from the motor encoder: a yaw stage that does not follow cannot make it run away (user 2026-11-25).
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f=fixture(monkeypatch)
    try:
        enter(f)
        f.bridge.active_source='sim'
        move(f)
        f.bridge.bridge.backend.stage_lost='yaw_stage_not_following: 12.0 deg > 10.0 deg (suspect yaw)'
        f.bridge.poll(f.now[0])
        assert f.bridge.hil_state not in ('disabled','fault') and not f.bridge.inhibited
        assert f.bridge.bridge.backend.stage_lost is None
    finally:f.transaction.close()


def test_rs485_port_resolves_to_present_adapter_and_detects_replug(tmp_path, monkeypatch):
    # Bench 2026-11-25: replugged with the old port open, the adapter came back as ttyCH341USB1 and the owner
    # timed out forever on the dead handle until both services were restarted by hand.
    import os
    from types import SimpleNamespace as NS
    from jetson.motion import hil_serial
    m0, s0 = os.openpty(); m1, s1 = os.openpty()
    try:
        usb0, usb1 = tmp_path / 'ttyCH341USB0', tmp_path / 'ttyCH341USB1'
        usb0.symlink_to(os.ttyname(s0))
        monkeypatch.setattr(hil_serial, 'RS485_GLOB', str(tmp_path / 'ttyCH341USB*'))
        assert hil_serial.resolve_rs485_port(str(usb0)) == str(usb0)
        bus = NS(_serial=NS(port=str(usb0), fileno=lambda: s0))
        assert not hil_serial.bus_replaced(bus)
        usb0.unlink(); usb1.symlink_to(os.ttyname(s1))  # replug: old node gone, adapter is USB1 now
        assert hil_serial.resolve_rs485_port(str(usb0)) == str(usb1)
        assert hil_serial.bus_replaced(bus)
        usb1.unlink()  # unplugged
        assert hil_serial.bus_replaced(bus)
        assert not hil_serial.bus_replaced(NS())  # simulated/in-memory buses are never 'replugged'
    finally:
        for fd in (m0, s0, m1, s1): os.close(fd)


def test_replugged_adapter_drops_the_dead_port_and_enable_reopens_it(monkeypatch):
    from jetson.motion import hil_serial
    f=fixture(monkeypatch)
    opened=[];factory=f.serial.bus_factory
    def counting():
        opened.append(1);return factory()
    f.serial.bus_factory=counting
    try:
        enter(f);assert len(opened)==1
        monkeypatch.setattr(hil_serial,'bus_replaced',lambda bus:True)
        f.now[0]+=hil_serial.REPLUG_CHECK_NS
        f.serial.tick()
        status=f.serial.status()
        assert not status['opened'] and status['fault'].startswith('RS485 adapter replugged')
        assert f.serial.runtime is None  # nothing can be admitted on the dead port
        # The operator's Enable reaches the owner as authorize: it opens the present adapter like a first enable.
        monkeypatch.setattr(hil_serial,'bus_replaced',lambda bus:False)
        status=f.serial.authorize(f.grant[0].grant_id)
        assert len(opened)==2 and status['opened'] and status['fault'] is None
        assert f.serial.runtime.queue  # stop proof and feedback reads queued on the new port
        assert not f.bus.moving
    finally:f.transaction.close()



def test_soft_manual_switch_keeps_arming_and_sends_no_stop(monkeypatch):
    # Event 2026-11-27: MANUAL <-> automatic with FIRE CTRL on must not need a re-arm nor stop first.
    from dataclasses import replace
    from common import hil_timing
    before = hil_timing._current[1]
    hil_timing._current[1] = replace(before, strict_checks=False)
    f = fixture(monkeypatch)
    try:
        enter(f)
        move(f, 'manual')                                    # armed in MANUAL (MANUAL on + FIRE CTRL on)
        assert f.bridge.deliberate and not f.bridge.paused
        physical(f, auto=True, manual=False)                 # MANUAL off, FIRE CTRL stays on
        assert f.bridge.deliberate and not f.bridge.paused and not f.bridge.bridge.gate.stopped
        stale = command(f.bridge.bridge.token, now=f.now[0], sequence=10, yaw_rate_rad_s=.3, pitch_rate_rad_s=.3,
                        reason='manual')
        receipt = f.bridge.apply(stale, now_ns=f.now[0])     # last manual command still in flight
        assert not receipt.accepted and 'previous control mode' in receipt.reason
        assert f.bridge.hil_state not in ('disabled', 'fault') and not f.bridge.inhibited
        tracking = command(f.bridge.bridge.token, now=f.now[0], sequence=11, yaw_rate_rad_s=.2, pitch_rate_rad_s=.1)
        assert f.bridge.apply(tracking, now_ns=f.now[0]).accepted   # automatic continues, no re-arm
        physical(f, auto=True, manual=True)                  # and back to MANUAL
        assert f.bridge.deliberate and not f.bridge.paused
        physical(f, auto=False, manual=True)                 # FIRE CTRL off still disarms and stops
        assert not f.bridge.deliberate and f.bridge.paused
    finally:
        f.transaction.close()
        hil_timing._current[1] = before



def test_pitch_a_is_disabled_when_the_serial_owner_starts(monkeypatch):
    # Event 2026-11-27: pitch A powers up enabled; the serial owner (Jetson boot) disables it.
    from dataclasses import replace
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    from jetson.motion.hil_serial import HilSerialOwner
    from tools.resident_hil_serial import unused_pitch_addresses
    before = hil_timing._current[1]
    hil_timing._current[1] = replace(before, strict_checks=False)
    try:
        assert unused_pitch_addresses(load_config_bundle(resolve_config_paths('configs/base')).data) == (2,)
        sent = []
        class Bus:
            closed = False
            def send_command(self, addr, func, data=(), **kw):
                sent.append((addr, func, tuple(data))); return b'\x00' if func == 0x3A else b'\x01'
            def close(self): Bus.closed = True
        owner = HilSerialOwner(capable=True, bus_factory=Bus, grant_reader=lambda: None, boot_id='b', clock=lambda: 0)
        assert owner.disable_at_start((2,)) == {2: 'disabled'}
        assert sent == [(2, 0xF3, (0,)), (2, 0x3A, ()), (2, 0x47, ())] and Bus.closed and owner.runtime is None
        def broken(): raise OSError('no adapter')
        owner.bus_factory = broken
        assert owner.disable_at_start((2,)) == {}          # never fatal
        hil_timing._current[1] = replace(before, strict_checks=True)
        sent.clear(); owner.bus_factory = Bus
        assert owner.disable_at_start((2,)) == {} and sent == []   # strict mode: no startup writes
    finally:
        hil_timing._current[1] = before


def test_pitch_a_en_level_is_read_at_start_and_a_change_warns(monkeypatch, capsys):
    # 2026-11-29: pitch A's En level (00, active low) is the user's setting on its display; the serial owner reads
    # it at start (47H, never writes it) and warns in soft mode when it is not 00.
    from dataclasses import replace
    from common import hil_timing, soft_check
    from jetson.motion.hil_serial import HilSerialOwner
    before = hil_timing._current[1]
    hil_timing._current[1] = replace(before, strict_checks=False)
    try:
        for level, warned in ((0x00, False), (0x02, True)):
            params = bytes([4, 5, 0xDC, 4, 0x10, level] + [0] * 28)
            sent = []
            class Bus:
                def send_command(self, addr, func, data=(), **kw):
                    sent.append((addr, func))
                    return params if func == 0x47 else (b'\x00' if func == 0x3A else b'\x01')
                def close(self): pass
            soft_check.counts.pop('pitch_a_en', None); soft_check._last.pop('pitch_a_en', None)
            owner = HilSerialOwner(capable=True, bus_factory=Bus, grant_reader=lambda: None, boot_id='b', clock=lambda: 0)
            assert owner.disable_at_start((2,)) == {2: 'disabled'}
            assert (2, 0x47) in sent and not any(f in (0x46, 0x85) for _, f in sent)
            assert (soft_check.counts.get('pitch_a_en', 0) > 0) is warned
    finally:
        hil_timing._current[1] = before


def test_software_never_rewrites_pitch_a_en_level():
    import pytest
    from common.gimbal.mks_servo42_rs485 import RS485Bus, UserOwnedSettingError
    writes = []
    class Port:
        timeout = 0.05
        def reset_input_buffer(self): pass
        def write(self, frame): writes.append(bytes(frame))
        def flush(self): pass
    bus = RS485Bus.__new__(RS485Bus)
    bus._serial = Port(); bus.max_retries = 0
    for addr, func in ((2, 0x85), (2, 0x46), (2, 0x3F), (0x50, 0x85), (0x00, 0x46)):
        with pytest.raises(UserOwnedSettingError):
            bus.send_command(addr, func, [0], response_expected=False)
        with pytest.raises(UserOwnedSettingError):
            bus.send_multi_command_frame([(3, 0xF6, [0, 0, 0]), (addr, func, [0])])
    assert writes == []
    bus.send_command(3, 0x85, [2], response_expected=False)      # other drivers' settings stay writable
    bus.send_command(2, 0xF3, [0], response_expected=False)      # disabling A is still allowed
    assert len(writes) == 2


def test_changed_gains_reissue_the_panel_grant_before_a_real_transition(monkeypatch,tmp_path):
    """Bench 2026-11-30 run D1: Settings > Gains reached the agent after the Enable had issued the panel grant; the
    YOLO/ROI switch then carried a profile digest the grant did not list ('bench grant runtime/profile scope
    differs', then 'outlives lease'). Soft mode re-issues the grant before such a transition."""
    from dataclasses import replace
    from pathlib import Path
    from common import hil_timing
    from common.resident_hil import PanelTestGrantReader
    from jetson.runtime_menu import RuntimeMenuActions
    saved=hil_timing._current[1]
    hil_timing._current[1]=replace(saved,strict_checks=False)
    f=fixture(monkeypatch)
    try:
        envelope=Path('deploy/hil/envelope-yaw-b-20261124-open.json')
        physical(f)
        first=f.transaction.issue_panel_grant((f.profile,),envelope,record=True,directory=tmp_path)
        menu=RuntimeMenuActions.__new__(RuntimeMenuActions)
        menu.transaction=f.transaction;menu.camera_profile=f.profile;menu.hardware_sim_profile=f.profile
        menu.envelope_path=envelope;menu.grant_directory=tmp_path
        assert menu._grant_covers(f.profile) is False                    # already listed: grant untouched
        assert PanelTestGrantReader(tmp_path)().grant_id==first.grant_id
        gains=replace(f.profile,yaw_kp=f.profile.yaw_kp+1.0)
        menu.camera_profile=gains
        assert menu._grant_covers(gains) is True
        grant=PanelTestGrantReader(tmp_path)()
        assert grant.grant_id!=first.grant_id
        assert gains.digest in grant.profile_digests and f.profile.digest in grant.profile_digests
        assert menu._grant_covers(gains) is False                        # covered now
        # The running real session keeps its own profile until its next transition: it stays covered.
        running=replace(f.profile,pitch_kp=f.profile.pitch_kp+0.5)
        token=f.transaction.coordinator.token
        f.transaction.coordinator.token=token.model_copy(update=dict(backend='real',profile_digest=running.digest))
        menu.camera_profile=replace(gains,yaw_kp=9.0)
        assert menu._grant_covers(menu.camera_profile) is True
        grant=PanelTestGrantReader(tmp_path)()
        assert {running.digest,menu.camera_profile.digest,f.profile.digest}<=set(grant.profile_digests)
        hil_timing._current[1]=replace(saved,strict_checks=True)
        menu.camera_profile=replace(gains,yaw_kp=7.0)
        assert menu._grant_covers(menu.camera_profile) is False          # strict: the bench grant stays as is
    finally:
        hil_timing._current[1]=saved;f.transaction.close()
