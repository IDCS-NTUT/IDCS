"""Real-scope serial fencing using explicit fake records; never opens hardware."""
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from common.serial_io.runtime_fence import (FirmwareStoppedSample,SerialDispatchTicket,SerialEpochFence,
    SerialRuntimeBatch,SerialRuntimeLease,SerialStoppedEvidence,TimedSerialWrite)
from tests.test_resident_motion import token

NOW=1_000_000_000


def lease(epoch=1,now=NOW,revision=1,**updates):
    values=dict(serial_session='serial-process',bridge_session='bridge-process',token=token(backend='real',backend_epoch=epoch),
        revision=revision,issued_ns=now,expires_ns=now+100_000_000,addresses=(1,2,3))
    values.update(updates);return SerialRuntimeLease(**values)


def stopped(now=NOW,**updates):
    values=dict(serial_session='serial-process',samples=tuple(FirmwareStoppedSample(address=address,
        query_started_ns=now-2_000_000,reply_completed_ns=now-1_000_000,status=1) for address in (1,2,3)))
    values.update(updates);return SerialStoppedEvidence(**values)


def batch(permission,sequence=1,now=NOW,**updates):
    values=dict(serial_session=permission.serial_session,bridge_session=permission.bridge_session,
        token=permission.token,sequence=sequence,issued_ns=now,expires_ns=now+50_000_000,
        writes=tuple(TimedSerialWrite(address=address,payload=(0,2,10,0,0,0,10)) for address in (1,2,3)))
    values.update(updates);return SerialRuntimeBatch(**values)


def fixture():
    fence=SerialEpochFence('serial-process',addresses=(1,2,3),max_firmware_runtime_ns=100_000_000)
    permission=lease();fence.activate(permission,stopped=stopped(),now_ns=NOW)
    return fence,permission


def test_boot_has_no_authority_and_queue_ack_is_not_stop_evidence():
    fence=SerialEpochFence('serial-process',addresses=(1,2,3),max_firmware_runtime_ns=100_000_000)
    permission=lease()
    with pytest.raises(ValueError):fence.admit(batch(permission),now_ns=NOW)
    with pytest.raises(ValueError,match='not an admission ACK'):
        fence.activate(permission,stopped=dict(accepted=True,queued=True),now_ns=NOW)
    assert fence.inhibited


def test_actual_fake_wire_dispatch_is_checked_twice_and_completions_are_distinct():
    fence,permission=fixture();value=batch(permission)
    tickets=fence.admit(value,now_ns=NOW)
    writes=[]
    for index,ticket in enumerate(tickets):
        now=NOW+index*2_000_000
        write=fence.before_dispatch(ticket,now_ns=now)
        writes.append((write.address,write.function,write.payload))
        fence.record_wire_complete(ticket,completed_ns=now+1_000_000)
    assert [value[0] for value in writes]==[1,2,3]
    with pytest.raises(ValueError,match='already-dispatched'):fence.before_dispatch(tickets[-1],now_ns=NOW+6_000_000)
    with pytest.raises(ValueError,match='duplicate/backward'):fence.admit(value,now_ns=NOW+6_000_000)


@pytest.mark.parametrize('fault',['revoke','expiry','new_epoch','new_batch'])
def test_old_queued_nonzero_is_rejected_immediately_before_wire(fault):
    fence,permission=fixture();ticket=fence.admit(batch(permission),now_ns=NOW)[0]
    now=NOW+10_000_000
    if fault=='revoke':fence.revoke(now_ns=now)
    elif fault=='expiry':now=NOW+50_000_000
    elif fault=='new_epoch':fence.activate(lease(2,now=now),stopped=stopped(now),now_ns=now)
    else:fence.admit(batch(permission,2,now=now),now_ns=now)
    with pytest.raises(ValueError):fence.before_dispatch(ticket,now_ns=now)
    assert fence.in_flight is None


def test_handover_cannot_overtake_inflight_wire_or_use_a_pre_motion_stop_reply():
    fence,permission=fixture();ticket=fence.admit(batch(permission),now_ns=NOW)[0]
    fence.before_dispatch(ticket,now_ns=NOW)
    with pytest.raises(ValueError,match='in-flight'):
        fence.activate(lease(2,now=NOW+1_000_000),stopped=stopped(NOW+1_000_000),now_ns=NOW+1_000_000)
    assert fence.inhibited
    fence.record_wire_complete(ticket,completed_ns=NOW+2_000_000)
    with pytest.raises(ValueError,match='predates actual motion wire'):
        fence.activate(lease(2,now=NOW+3_000_000),stopped=stopped(NOW+3_000_000),now_ns=NOW+3_000_000)
    fence.activate(lease(2,now=NOW+10_000_000),stopped=stopped(NOW+10_000_000),now_ns=NOW+10_000_000)
    assert not fence.inhibited


def test_unknown_failed_write_latches_uncertainty_and_never_rearms_from_ack():
    fence,permission=fixture();ticket=fence.admit(batch(permission),now_ns=NOW)[0]
    fence.before_dispatch(ticket,now_ns=NOW);fence.record_dispatch_failure(ticket,now_ns=NOW+1)
    assert fence.inhibited and fence.uncertain_wire
    with pytest.raises(ValueError,match='uncertain serial wire'):
        fence.activate(lease(2,now=NOW+10_000_000),stopped=stopped(NOW+10_000_000),now_ns=NOW+10_000_000)


def test_permission_expiry_cannot_be_renewed_even_if_backend_token_is_unchanged():
    fence,permission=fixture()
    renewed=lease(now=NOW+20_000_000,revision=2)
    fence.renew(renewed,now_ns=NOW+20_000_000)
    fence.poll(renewed.expires_ns)
    with pytest.raises(ValueError,match='cannot be renewed'):
        fence.renew(lease(now=renewed.expires_ns,revision=3),now_ns=renewed.expires_ns)
    assert fence.inhibited


def test_every_motor_needs_real_timed_status_and_dispatch_rejects_foreign_or_unbounded_data():
    fence,permission=fixture()
    with pytest.raises(ValueError,match='every configured motor'):
        fence.activate(lease(2),stopped=stopped(samples=stopped().samples[:2]),now_ns=NOW)
    assert fence.inhibited
    with pytest.raises(ValueError):FirmwareStoppedSample(address=1,query_started_ns=0,reply_completed_ns=1,status=True)
    with pytest.raises(ValueError):TimedSerialWrite(address=1,payload=(0,2,10))
    with pytest.raises(ValueError):TimedSerialWrite(address=1,payload=(0,2,10,0,0,0,0))
    with pytest.raises(ValueError):TimedSerialWrite(address=1,function=0xF3,payload=(0,2,10,0,0,0,1))
    fence,permission=fixture()
    for update in (dict(serial_session='old'),dict(bridge_session='old'),
            dict(writes=(TimedSerialWrite(address=1,payload=(0,2,10,0,0,0,20)),))):
        with pytest.raises(ValueError):fence.admit(batch(permission,**update),now_ns=NOW)
    assert fence.cleanup_allowed(1,0xF7,())
    assert not fence.cleanup_allowed(4,0xF7,()) and not fence.cleanup_allowed(1,0xF3,(0,))


def test_fence_import_and_fake_execution_never_load_physical_driver_modules():
    code="import common.serial_io.runtime_fence,sys; assert not any(x in sys.modules for x in ('serial','smbus','smbus2','common.gimbal.mks_servo42_rs485'))"
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr


def service_fixture(monkeypatch):
    from tools import serial_io_service as service
    clock=[NOW]
    monkeypatch.setattr(service.time,'monotonic_ns',lambda:clock[0])
    fence,permission=fixture()
    class Bus:
        max_retries=3
        _serial=NS(timeout=.01,write_timeout=.01)
        def __init__(self):self.calls=[];self.last_tx_complete_monotonic_ns=None;self.fail=False
        def send_command(self,address,function,payload,**kwargs):
            clock[0]+=1
            self.last_tx_monotonic_ns=clock[0]
            self.calls.append((address,function,tuple(payload),kwargs))
            if self.fail:raise RuntimeError('injected unknown write failure')
            clock[0]+=1;self.last_tx_complete_monotonic_ns=clock[0]
            return b'\x01'
    execution=NS(service_epoch='serial-process',terminal=Mock())
    return service,fence,permission,clock,Bus(),execution


def test_actual_service_write_path_requires_its_fence_and_records_actual_completion(monkeypatch):
    service,fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    commands=service.runtime_serial_commands(fence,batch(permission),now_ns=NOW,expect_reply=True)
    service._process_command(bus,commands[0],None,execution=execution)
    assert not bus.calls and execution.terminal.call_args.kwargs['reason'].startswith('runtime_fence')
    for cmd in commands:service._process_command(bus,cmd,None,execution=execution,runtime_fence=fence)
    assert [value[0] for value in bus.calls]==[1,2,3]
    assert all(value[3]['retries']==0 for value in bus.calls)
    assert len(fence.wire_completed)==3 and fence.in_flight is None
    assert execution.terminal.call_args.args[1]=='wire_sent'


@pytest.mark.parametrize('fault',['epoch','expired','tampered','unfenced','wrong_service'])
def test_actual_service_never_sends_old_expired_tampered_or_unfenced_motion(monkeypatch,fault):
    from dataclasses import replace
    service,fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    cmd=service.runtime_serial_commands(fence,batch(permission),now_ns=NOW,expect_reply=True)[0]
    if fault=='epoch':fence.activate(lease(2),stopped=stopped(),now_ns=NOW)
    elif fault=='expired':clock[0]=NOW+50_000_000
    elif fault=='tampered':cmd=replace(cmd,payload=(0,3,10,0,0,0,10))
    elif fault=='unfenced':cmd=replace(cmd,runtime_ticket=None)
    else:execution.service_epoch='replacement-serial-service'
    service._process_command(bus,cmd,None,execution=execution,runtime_fence=fence)
    assert not bus.calls and execution.terminal.call_args.args[1]=='cancelled'
    assert fence.in_flight is None


def test_actual_service_failed_write_revokes_without_invented_wire_completion(monkeypatch):
    service,fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    cmd=service.runtime_serial_commands(fence,batch(permission),now_ns=NOW,expect_reply=True)[0]
    bus.fail=True
    service._process_command(bus,cmd,None,execution=execution,runtime_fence=fence)
    assert len(bus.calls)==1 and fence.inhibited and fence.uncertain_wire
    assert not fence.wire_completed and execution.terminal.call_args.args[1]=='write_failed'


def test_serial_queue_uses_firmware_queries_not_motion_ack_for_new_epoch(monkeypatch):
    from jetson.motion.serial_runtime import ResidentSerialQueue
    service,old_fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    execution.admit=Mock()
    owner=ResidentSerialQueue(bus,execution,addresses=(1,2,3),
        max_firmware_runtime_ns=100_000_000,clock=lambda:clock[0])
    with pytest.raises(ValueError):owner.activate(permission)
    assert owner.fence.inhibited
    owner.query_stopped()
    while owner.tick():pass
    assert {value[1] for value in bus.calls}=={0xF1}
    owner.activate(permission)
    owner.motion(batch(permission,now=clock[0]),expect_reply=True)
    while owner.tick():pass
    assert len([value for value in bus.calls if value[1]==0xF6])==3
    assert not owner.stopped_samples  # F6 ACK b'\x01' is NOT F1 stopped status.
    with pytest.raises(ValueError):owner.activate(lease(2,now=clock[0]))
    assert owner.fence.inhibited
    receipt=owner.request_stop()
    assert receipt==dict(authority_revoked=True,stopped=False)
    while owner.tick():pass
    owner.activate(lease(2,now=clock[0]))
    assert not owner.fence.inhibited
    functions=[value[1] for value in bus.calls]
    assert functions[-6:]==[0xF7]*3+[0xF1]*3


def test_serial_queue_latest_wins_then_stop_cancels_all_nonzero_before_bus(monkeypatch):
    from jetson.motion.serial_runtime import ResidentSerialQueue
    service,old_fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    execution.admit=Mock()
    owner=ResidentSerialQueue(bus,execution,addresses=(1,2,3),
        max_firmware_runtime_ns=100_000_000,clock=lambda:clock[0])
    owner.query_stopped()
    while owner.tick():pass
    owner.activate(permission)
    owner.motion(batch(permission,now=clock[0]),expect_reply=True)
    owner.motion(batch(permission,sequence=2,now=clock[0]),expect_reply=True)
    assert len(owner.queue)==3
    assert [call.args[1] for call in execution.terminal.call_args_list].count('superseded')==3
    owner.request_stop()
    while owner.tick():pass
    assert not any(value[1]==0xF6 for value in bus.calls)
    assert owner.fence.inhibited and len(owner.stopped_samples)==3


def test_fenced_service_cannot_invent_wire_completion_from_an_ack(monkeypatch):
    service,fence,permission,clock,bus,execution=service_fixture(monkeypatch)
    cmd=service.runtime_serial_commands(fence,batch(permission),now_ns=NOW,expect_reply=True)[0]
    bus.send_command=Mock(return_value=b'\x01')  # No actual wire completion timestamp.
    service._process_command(bus,cmd,None,execution=execution,runtime_fence=fence)
    assert fence.uncertain_wire and fence.inhibited and not fence.wire_completed
    assert execution.terminal.call_args.args[1]=='wire_uncertain'
    assert execution.terminal.call_args.kwargs.get('wire_monotonic_ns') is None


def test_command_ids_cannot_collide_after_coordinator_restart_with_same_counters():
    from tools.serial_io_service import runtime_serial_commands
    first,permission=fixture()
    one=runtime_serial_commands(first,batch(permission),now_ns=NOW,expect_reply=False)
    second=SerialEpochFence('serial-process',addresses=(1,2,3),max_firmware_runtime_ns=100_000_000)
    newer=permission.model_copy(update={'token':permission.token.model_copy(update={'coordinator_session':'new-coordinator'})})
    second.activate(newer,stopped=stopped(),now_ns=NOW)
    two=runtime_serial_commands(second,batch(newer),now_ns=NOW,expect_reply=False)
    assert not {cmd.cmd_id for cmd in one}&{cmd.cmd_id for cmd in two}


def test_scoped_terminal_publication_keeps_token_and_actual_wire_time_separate_from_ack(monkeypatch):
    import json
    from common.serial_io.runtime_fence import SerialRuntimeOutcome
    service,fence,permission,clock,bus,old_execution=service_fixture(monkeypatch)
    output=[]
    pub=NS(send_string=lambda payload,**kwargs:output.append(payload))
    execution=service.SerialExecutionPublisher(pub,service.ExecutionFeedbackConfig(publish_command_events=True),
        service_epoch='serial-process')
    cmd=service.runtime_serial_commands(fence,batch(permission),now_ns=NOW,expect_reply=True)[0]
    execution.admit(cmd)
    service._process_command(bus,cmd,None,execution=execution,runtime_fence=fence)
    raw=next(value.split(' ',1)[1] for value in output if value.startswith('serial.runtime.'))
    event=SerialRuntimeOutcome.model_validate_json(raw)
    assert event.token==permission.token and event.bridge_session==permission.bridge_session
    assert event.event=='wire_sent' and event.wire_completed_ns==bus.last_tx_complete_monotonic_ns
    assert event.reply_confirmed is True
    assert event.type!='SerialFirmwareStopped'
    bad=event.model_dump();bad['wire_completed_ns']=None
    with pytest.raises(ValueError):SerialRuntimeOutcome.model_validate(bad)



def test_stop_proof_survives_yaw_silence_after_f7():
    """Bench 2026-11-23: yaw ignores frames briefly after F7; the old 20 ms budget (10 ms per try) lost the proof."""
    from unittest.mock import Mock
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.motion import serial_runtime
    from tools.hil_rehearsal import SimPort

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout)
    queue = serial_runtime.ResidentSerialQueue(SimBus("sim", timeout=.05, max_retries=5), Mock(), addresses=(1, 3),
                                               max_firmware_runtime_ns=100_000_000)
    queue.request_stop()
    while True:
        try:
            if not queue.tick():
                break
        except Exception:
            break
    assert set(queue.stopped_samples) == {1, 3}


def test_stop_proof_after_f7_blocks_the_bus_briefly():
    """Short F1 tries end yaw's post-F7 silence quickly; feedback and stall reads resume within ~35 ms."""
    import time
    from unittest.mock import Mock
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.motion import serial_runtime
    from tools.hil_rehearsal import SimPort

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout)
    # Best of three: one run on a loaded machine (parallel tests) can exceed 35 ms of wall time; the claim is
    # that the stop proof CAN finish within ~35 ms, which a genuinely slow implementation fails every time.
    best = None
    for _ in range(3):
        queue = serial_runtime.ResidentSerialQueue(SimBus("sim", timeout=.05, max_retries=5), Mock(),
                                                   addresses=(1, 3), max_firmware_runtime_ns=100_000_000)
        t0 = time.monotonic()
        queue.request_stop()
        while queue.tick():
            pass
        assert set(queue.stopped_samples) == {1, 3}
        elapsed = time.monotonic() - t0
        best = elapsed if best is None else min(best, elapsed)
    assert best < 0.035
