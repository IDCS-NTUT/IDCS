import pytest
from tests.test_resident_hil import fixture,enter,move,physical,transition
from tools import rs485_first_contact as diagnostic
from tests.test_rs485_first_contact import FakeChannel,reply


@pytest.mark.parametrize('value',[0,1,2,128,255])
def test_read_only_stall_wire_unsigned_status_and_no_recovery_write(value):
    channel=FakeChannel();original=channel.write
    def write(frame,deadline):
        original(frame,deadline);channel.pending=reply(frame[1],frame[2],value)
    channel.write=write
    owner=diagnostic.ReadOnlyDiagnostic(channel,diagnostic.DEFAULT_ADDRESSES,clock=lambda:channel.now)
    record=owner.dispatch(1,0x3E,deadline_ns=1_000_000)
    assert diagnostic.read_frame(1,0x3E)==bytes.fromhex('fa013e39')
    assert record['value']==value and record['valid']==(value==0)
    assert all(frame[2]==0x3E for frame in channel.writes)
    with pytest.raises(ValueError):owner.dispatch(1,0x3D,deadline_ns=2_000_000)


@pytest.mark.parametrize('address',[1,2,3])
@pytest.mark.parametrize('fault',['stall','missing','invalid','stop_failure'])
def test_stall_poll_stops_all_axes_latches_FAULT_and_never_auto_rearms(monkeypatch,address,fault):
    # F6: the first command already moves the motors, which the stop-failure case needs;
    # under F5 the first 150 ms are the null-move hold. Stall handling is actuation-independent.
    f=fixture(monkeypatch,actuation='f6_timed')
    try:
        enter(f);move(f)
        original=f.bus.send_command
        def injected(a,function,payload,**kwargs):
            if fault=='stop_failure' and function==0xF7 and a==address:
                f.bus.calls.append((a,function,tuple(payload)))
                raise OSError('F7 stop failed')
            data=original(a,function,payload,**kwargs)
            if a==address and function==0x3E:
                return b'' if fault=='missing' else b'\x02' if fault=='invalid' else b'\x01'
            return data
        f.bus.send_command=injected
        f.serial.query_feedback();f.peer.pump();f.bridge.poll(f.now[0])
        assert 'stall' in f.serial.fault
        assert f.serial.runtime.fence.inhibited and f.serial.grant.grant_id in f.serial.revoked
        assert f.bridge.hil_state=='fault' and f.bridge.inhibited
        assert {a for a,func,d in f.bus.calls if func==0xF7}=={1,2,3}
        if fault=='stop_failure':assert not f.serial.status()['stopped']
        else:assert not f.bus.moving
        assert f.bridge.bridge.backend.kind=='real'
        # Clear physical flag and provide fresh panel/clock; neither is recovery.
        f.bus.send_command=original
        for _ in range(3):
            physical(f);f.peer.pump();f.bridge.poll(f.now[0])
        assert f.serial.fault and f.bridge.hil_state=='fault'
        with pytest.raises(ValueError):f.serial.authorize(f.grant[0].grant_id)
        assert all(func not in (0x88,0x9D,0x3D,0x90,0x91,0x94) for a,func,d in f.bus.calls)
    finally:f.transaction.close()


def test_stale_stall_status_revokes_before_another_motion_write(monkeypatch):
    f=fixture(monkeypatch)
    try:
        enter(f);move(f)
        writes=sum(func==0xF6 for _,func,_ in f.bus.calls)
        f.serial.stall_samples={a:(f.now[0]-f.grant[0].envelope.feedback_max_age_ns-1,0) for a in (1,2,3)}
        f.serial.tick();f.peer.pump();f.bridge.poll(f.now[0])
        assert 'stall status missing/stale' in f.serial.fault
        assert sum(func==0xF6 for _,func,_ in f.bus.calls)==writes
        assert f.bridge.hil_state=='fault'
    finally:f.transaction.close()
