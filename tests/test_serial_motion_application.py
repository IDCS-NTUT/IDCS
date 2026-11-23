"""All real-scope peers are protocol fakes; no serial/device/service owner."""
import subprocess
import sys

import pytest

from common.serial_io.runtime_fence import SerialRuntimeOutcome
from jetson.motion.backends import MotionApplication,SimulatedBackend
from jetson.motion.bridge import ResidentMotionBridge
from jetson.motion.serial_application import SerialMotionApplication
from tests.test_resident_motion import token,command
from tests.test_serial_runtime_fence import batch,lease,NOW


class ProtocolFakeBackend(SimulatedBackend):
    kind='real'
    def __init__(self):
        super().__init__();self.ledgers=[]
    def apply(self,cmd,now_ns):
        value=batch(lease(token=cmd.token),now=now_ns,sequence=cmd.intent.sequence)
        ledger=SerialMotionApplication(cmd,value,addresses=(1,2,3));self.ledgers.append(ledger)
        return ledger.submission


def fixture():
    backend=ProtocolFakeBackend();bridge=ResidentMotionBridge();tok=token(backend='real')
    bridge.switch(tok,backend,now_ns=NOW,real_permit_until_ns=NOW+100_000_000)
    return bridge,backend,tok


def outcome(ledger,address,**updates):
    value=ledger.batch
    fields=dict(serial_session=value.serial_session,requested_serial_session=value.serial_session,
        bridge_session=value.bridge_session,token=value.token,batch_sequence=value.sequence,
        command_id=ledger.command_ids[address],address=address,event='wire_sent',
        event_monotonic_ns=NOW+address*1_000_000,wire_completed_ns=NOW+address*1_000_000,
        reply_confirmed=False)
    fields.update(updates);return SerialRuntimeOutcome(**fields)


def complete(ledger,now_ns=NOW+10_000_000):
    result=None
    for address in (1,2,3):result=ledger.observe(outcome(ledger,address),now_ns=now_ns)
    return result


def test_queue_acceptance_and_firmware_ack_are_not_applied_activity():
    bridge,backend,tok=fixture()
    result=bridge.apply(command(tok),now_ns=NOW)
    assert result.accepted and not result.applied and 'queued' in result.reason
    ledger=backend.ledgers[-1]
    assert not bridge.sample(now_ns=NOW+1_000_000).state.control_activity.applied
    assert ledger.observe(outcome(ledger,1,reply_confirmed=True),now_ns=NOW+1_000_000) is None
    assert ledger.observe(outcome(ledger,2,reply_confirmed=True),now_ns=NOW+2_000_000) is None
    evidence=ledger.observe(outcome(ledger,3),now_ns=NOW+3_000_000)
    assert evidence.completed_ns==NOW+3_000_000
    assert bridge.confirm_application(evidence,now_ns=NOW+4_000_000).applied
    state=bridge.sample(now_ns=NOW+4_000_000).state.control_activity
    assert state.applied and state.backend=='gimbal' and state.intent_sequence==1
    assert not bridge.confirm_application(evidence,now_ns=NOW+5_000_000).accepted
    assert not bridge.sample(now_ns=NOW+51_000_000).state.control_activity.applied


def test_stop_or_new_submission_cannot_be_undone_by_old_completion():
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW)
    first=backend.ledgers[-1];evidence=complete(first)
    bridge.apply(command(tok,now=NOW+10_000_000,sequence=2),now_ns=NOW+10_000_000)
    assert not bridge.confirm_application(evidence,now_ns=NOW+10_000_000).accepted
    current=backend.ledgers[-1]
    bridge.stop(NOW+11_000_000)
    assert not bridge.confirm_application(MotionApplication(current.submission,NOW+11_000_000),now_ns=NOW+12_000_000).accepted
    assert not bridge.sample(now_ns=NOW+12_000_000).state.control_activity.applied


@pytest.mark.parametrize('case',['future','expired','permission_expired'])
def test_late_future_or_unpermitted_actual_wire_does_not_count_as_current_application(case):
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW)
    evidence=complete(backend.ledgers[-1]);now=NOW+10_000_000
    if case=='future':evidence=MotionApplication(evidence.submission,now+1)
    elif case=='expired':now=NOW+50_000_000
    else:bridge.real_permit_until_ns=now
    assert not bridge.confirm_application(evidence,now_ns=now).accepted
    assert bridge.pending_application is None and not bridge.sample(now_ns=now).state.control_activity.applied


@pytest.mark.parametrize('fault',['wire_uncertain','write_failed','superseded','foreign_service','bad_cid'])
def test_partial_or_failed_serial_batch_never_creates_completion(fault):
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW);ledger=backend.ledgers[-1]
    first=outcome(ledger,1)
    assert ledger.observe(first,now_ns=NOW+10_000_000) is None
    assert ledger.observe(first,now_ns=NOW+10_000_000) is None  # duplicate cannot fill another motor
    changes={'event':fault} if fault in ('wire_uncertain','write_failed','superseded') else {}
    if fault=='foreign_service':changes.update(event='wire_uncertain',serial_session='old-serial')
    if fault=='bad_cid':changes['command_id']='other-command'
    assert ledger.observe(outcome(ledger,2,**changes),now_ns=NOW+10_000_000) is None
    assert ledger.observe(outcome(ledger,3),now_ns=NOW+10_000_000) is None
    assert ledger.fault and not ledger.completed
    assert not bridge.reject_application(ledger.submission,ledger.fault,now_ns=NOW+10_000_000).accepted
    assert bridge.fault and not bridge.sample(now_ns=NOW+10_000_000).state.control_activity.applied


def test_foreign_epoch_or_queue_ack_is_not_a_typed_wire_receipt():
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW);ledger=backend.ledgers[-1]
    foreign=outcome(ledger,1,token=tok.model_copy(update={'backend_epoch':2}))
    assert ledger.observe(foreign,now_ns=NOW+10_000_000) is None and not ledger.receipts
    with pytest.raises(ValueError,match='typed'):ledger.observe(dict(accepted=True,queued=True),now_ns=NOW)
    with pytest.raises(ValueError,match='every configured'):
        SerialMotionApplication(command(tok),ledger.batch,addresses=(1,2))


def test_real_backend_cannot_use_legacy_synchronous_none_as_application_proof():
    class LegacyFake(ProtocolFakeBackend):
        def apply(self,cmd,now_ns):return None
    bridge=ResidentMotionBridge();tok=token(backend='real')
    bridge.switch(tok,LegacyFake(),now_ns=NOW,real_permit_until_ns=NOW+100_000_000)
    receipt=bridge.apply(command(tok),now_ns=NOW)
    assert not receipt.accepted and not receipt.applied and bridge.fault


def test_receipt_contract_import_does_not_load_physical_driver():
    code="""import sys
from jetson.motion.serial_application import SerialMotionApplication
assert 'serial' not in sys.modules and 'common.gimbal.mks_servo42_rs485' not in sys.modules
"""
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr


def test_in_time_write_with_late_confirmation_is_dropped_without_stop():
    """Rehearsal 2026-11-23: the wire write was valid; only the bridge's confirmation came after validity."""
    from jetson.motion.bridge import CONFIRMED_LATE
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW)
    evidence=complete(backend.ledgers[-1])
    receipt=bridge.confirm_application(evidence,now_ns=NOW+50_000_000)
    assert not receipt.accepted and receipt.reason==CONFIRMED_LATE
    assert bridge.pending_application is None and bridge.fault is None


def test_batch_cancelled_before_the_wire_is_dropped_without_fault():
    bridge,backend,tok=fixture();bridge.apply(command(tok),now_ns=NOW)
    ledger=backend.ledgers[-1]
    cancelled=outcome(ledger,1).model_copy(update={'event':'cancelled','wire_completed_ns':None})
    assert ledger.observe(cancelled,now_ns=NOW+5_000_000) is None
    assert ledger.dropped and ledger.fault is None
