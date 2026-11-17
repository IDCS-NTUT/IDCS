from dataclasses import replace
import json
import os
import select
import threading
import time
from unittest.mock import Mock
import pytest
from common.gimbal.endstop_calibration import (CalibrationAxis,CalibrationBounds,CalibrationFault,
    CalibrationWire,EndstopCalibration,with_calibrated_envelope)
from tests.test_rs485_first_contact import pty_port
from tools.rs485_first_contact import exclusive_port


def axes(pitch=False):
    return tuple(CalibrationAxis(role,addr,sign,100,500,16384,1.,0.) for role,addr,sign in
        ([('pitch_a',2,1),('pitch_b',3,-1)] if pitch else [('yaw',1,1)]))


def bounds(**changes):
    b=CalibrationBounds(step_counts=10,backoff_counts=5,margin_counts=8,distance_cap_counts=100,
        max_steps=20,speed_rpm=1,acceleration=2,duration_ns=10_000_000_000,
        step_timeout_ns=50_000_000,reply_timeout_ns=1_000_000,stop_timeout_ns=10_000_000,pitch_skew_counts=5)
    return replace(b,**changes)


class FakeWire:
    def __init__(self,ax,fault=None):
        self.now=0;self.axes={a.address:a for a in ax};self.positions={a.address:0 for a in ax}
        self.stalled=set();self.calls=[];self.fault=fault;self.enabled=set();self.did_move=False
    def request(self,a,f,d,deadline):
        assert self.now<deadline
        self.calls.append((a,f,tuple(d)));self.now+=100_000
        if self.fault=='late':self.now=deadline+1
        if self.fault=='missing' and f==0x3E:return b''
        if (self.fault=='F3' or self.fault=='trip_F3' and self.did_move and a==2) and f==0xF3 and not d[0]:return b'\x00'
        if (self.fault=='io' or self.fault=='io_second' and a==3) and f==0xF4:raise OSError('broken wire')
        if f==0xF3:
            if d[0]:self.enabled.add(a)
            else:self.enabled.discard(a)
            return b'\x01'
        if f==0x83:
            assert len(d)==3 and d[-1]==0
            return b'\x02'
        if f==0x3D:self.stalled.discard(a);return b'\x01'
        if f==0x3E:return bytes((int(a in self.stalled),))
        if f==0x31:
            v=999999 if self.fault=='distance' and self.did_move else self.positions[a]
            if self.fault=='skew' and self.did_move and a==3:v+=20
            return v.to_bytes(6,'big',signed=True)
        if f==0xF1:return b'\x04' if self.fault=='timeout' else b'\x01'
        if f==0xF4:
            assert a in self.enabled
            self.did_move=True
            delta=int.from_bytes(bytes(d[-4:]),'big',signed=True)
            target=self.positions[a]+delta
            if self.fault in ('no_trip','timeout'):self.positions[a]=target
            elif self.fault=='backoff' and self.stalled==set() and delta*self.axes[a].sign>0 and self.positions[a]*self.axes[a].sign==-30:
                self.stalled.add(a)
            else:
                if abs(target)>=30:self.stalled.add(a)
                self.positions[a]=max(-30,min(30,target))
            return b'\x01'
        raise AssertionError('forbidden opcode')


def procedure(ax=None,b=None,fault=None,authorize=lambda request:True):
    ax=ax or axes();wire=FakeWire(ax,fault)
    proc=EndstopCalibration(wire,ax,b or bounds(),authorize=authorize,clock=lambda:wire.now)
    return proc,wire


@pytest.mark.parametrize('pitch',[False,True])
def test_both_ends_backoff_store_inner_envelope_per_step_authorization(tmp_path,pitch):
    requests=[]
    def authorize(request):requests.append(request);return True
    proc,wire=procedure(axes(pitch),authorize=authorize)
    output=tmp_path/'new.json';r=proc.run(output)
    assert not wire.enabled and r['hardware_qualified'] is False
    assert json.loads(output.read_text())==r
    assert all(v['min_counts']==-22 and v['max_counts']==22 for v in r['limits'].values())
    assert sum(v['phase']=='backoff step' for v in requests)==2
    assert all(v['supported_load_required'] for v in requests)
    assert all(f not in (0x88,0x9D,0x90,0x91,0x92,0x94,0xF7) for a,f,d in wire.calls)
    # Either pitch trip disables both members before another F4.
    for i,(a,f,d) in enumerate(wire.calls):
        if f==0x3D:
            for addr in wire.axes:
                assert [d for aa,ff,d in wire.calls[:i] if aa==addr and ff==0xF3][-1]==(0,)
    assert {a for a,f,d in wire.calls if f==0xF3}==set(wire.axes)
    with pytest.raises(CalibrationFault,match='single-use'):proc.run(tmp_path/'retry')


@pytest.mark.parametrize('fault,match', [('missing','missing'),('timeout','timeout'),('no_trip','cap'),
    ('distance','distance'),('skew','divergence'),('io','broken'),('late','STOP UNCONFIRMED'),('backoff','backoff')])
def test_faults_stop_both_pitch_and_do_not_persist_or_rearm(tmp_path,fault,match):
    proc,wire=procedure(axes(True),fault=fault)
    output=tmp_path/'never.json'
    with pytest.raises(CalibrationFault,match=match):proc.run(output)
    assert not output.exists() and proc.fault and not wire.enabled
    assert {a for a,f,d in wire.calls[-2:] if f==0xF3 and d==(0,)}=={2,3}
    with pytest.raises(CalibrationFault,match='single-use'):proc.run(output)


def test_failed_F3_attempts_every_member_no_enable_and_stop_unconfirmed(tmp_path):
    proc,wire=procedure(axes(True),fault='F3')
    with pytest.raises(CalibrationFault,match='STOP UNCONFIRMED'):proc.run(tmp_path/'none')
    assert {a for a,f,d in wire.calls}=={2,3}
    assert all(f==0xF3 and d==(0,) for a,f,d in wire.calls)
    assert proc.stop_errors


@pytest.mark.parametrize('phase',['bench','reduced','enable approach','approach step','clear stall','enable backoff','backoff step','store'])
def test_each_phase_denial_prevents_its_write(tmp_path,phase):
    requests=[]
    def authorize(r):requests.append(r);return not r['phase'].startswith(phase)
    proc,wire=procedure(authorize=authorize)
    with pytest.raises(CalibrationFault,match='authorization denied'):proc.run(tmp_path/'none')
    assert not (tmp_path/'none').exists()
    assert not wire.enabled
    if phase=='bench':assert not wire.calls


def test_hard_timeout_after_user_hook_does_not_enable(tmp_path):
    proc,wire=procedure()
    def authorize(r):
        if r['phase']=='enable approach':wire.now=proc.deadline
        return True
    proc.authorize=authorize
    with pytest.raises(CalibrationFault,match='hard calibration timeout'):proc.run(tmp_path/'none')
    assert all(not (f==0xF3 and d==(1,)) for a,f,d in wire.calls)


def test_pitch_must_be_pair_and_limits_explicit():
    with pytest.raises(ValueError):procedure(axes(True)[:1])
    for kwargs in [dict(speed_rpm=6),dict(step_counts=257),dict(duration_ns=121_000_000_000),
            dict(distance_cap_counts=0),dict(reply_timeout_ns=True),dict(margin_counts=1)]:
        with pytest.raises(ValueError):bounds(**kwargs)
    with pytest.raises(ValueError):replace(axes()[0],current_ma=500)


def test_existing_artifact_never_overwritten_or_bus_touched(tmp_path):
    proc,wire=procedure();out=tmp_path/'keep';out.write_text('original')
    with pytest.raises(FileExistsError):proc.run(out)
    assert out.read_text()=='original' and not wire.calls


def test_calibration_proposal_matches_axis_transform_and_narrows_envelope(tmp_path):
    from tests.test_resident_hil import envelope
    yaw,_=procedure();pitch,_=procedure(axes(True))
    records=[yaw.run(tmp_path/'yaw'),pitch.run(tmp_path/'pitch')]
    result=with_calibrated_envelope(envelope(),records)
    assert result.yaw_min>envelope().yaw_min and result.yaw_max<envelope().yaw_max
    assert result.pitch_min>envelope().pitch_min and result.pitch_max<envelope().pitch_max
    records[0]['limits']['yaw']['min_counts']-=1
    with pytest.raises(ValueError,match='digest'):with_calibrated_envelope(envelope(),records)


def test_wire_rejects_homing_and_arbitrary_writes_before_channel_access():
    channel=Mock();wire=CalibrationWire(channel)
    for f in [0x88,0x9D,0x90,0x91,0x92,0x94,0xF6,0xF7]:
        with pytest.raises(ValueError):wire.request(1,f,(),10**30)
    assert not channel.mock_calls


def test_calibration_codec_actual_private_pty_bytes(pty_port):
    master,name,probe=pty_port;done=threading.Event();errors=[];calls=[]
    def serve():
        pending=b''
        try:
            while not done.is_set():
                if not select.select([master],[],[],.01)[0]:continue
                pending+=os.read(master,128)
                while len(pending)>=3:
                    f=pending[2];n={0xF3:5,0x83:7,0xF4:11,0x31:4,0x3E:4,0x3D:4}[f]
                    if len(pending)<n:break
                    raw,pending=pending[:n],pending[n:];calls.append(raw)
                    assert raw[-1]==sum(raw[:-1])&255
                    data=(-19).to_bytes(6,'big',signed=True) if f==0x31 else bytes((0 if f==0x3E else 2 if f==0x83 else 1,))
                    reply=bytes((0xFB,raw[1],f))+data
                    os.write(master,reply+bytes((sum(reply)&255,)))
        except BaseException as exc:errors.append(exc)
    with exclusive_port(name,probe=probe) as channel:
        responder=threading.Thread(target=serve);responder.start()
        try:
            wire=CalibrationWire(channel)
            for f,d in [(0xF3,(0,)),(0x83,(0,100,0)),(0xF4,(0,1,2,0,0,0,10)),(0x3E,()),(0x31,()),(0x3D,())]:
                assert wire.request(1,f,d,time.monotonic_ns()+30_000_000)
            assert wire.events[-2]['rx_hex'].startswith('fb0131')
        finally:done.set();responder.join(1)
    assert len(calls)==6 and not errors and not responder.is_alive()


@pytest.mark.parametrize('fault',['trip_F3','io_second'])
def test_partial_coupled_write_or_F3_failure_during_approach_aborts_pair(tmp_path,fault):
    proc,wire=procedure(axes(True),fault=fault)
    with pytest.raises(CalibrationFault,match='STOP UNCONFIRMED' if fault=='trip_F3' else 'broken wire'):
        proc.run(tmp_path/'never')
    assert not (tmp_path/'never').exists()
    assert wire.calls[-2:]==[(2,0xF3,(0,)),(3,0xF3,(0,))]
    assert not any(f==0x3D for _,f,_ in wire.calls)
    if fault=='trip_F3':
        assert proc.stop_errors and 2 in wire.enabled
    else:assert not wire.enabled


@pytest.mark.parametrize('mode',['silent','corrupt','wrong_address','wrong_function','extra','truncated'])
def test_calibration_wire_bad_replies_fail_closed(mode):
    from tests.test_rs485_first_contact import FakeChannel,reply
    channel=FakeChannel();original=channel.write
    def write(frame,deadline):
        original(frame,deadline)
        raw=reply(1,0x3E,0)
        if mode=='silent':raw=b''
        if mode=='corrupt':raw=raw[:-1]+bytes((raw[-1]^1,))
        if mode=='wrong_address':raw=reply(2,0x3E,0)
        if mode=='wrong_function':raw=reply(1,0xF1,1)
        if mode=='extra':raw*=2
        if mode=='truncated':raw=raw[:-1]
        channel.pending=raw
    channel.write=write
    wire=CalibrationWire(channel,clock=lambda:channel.now)
    with pytest.raises(CalibrationFault):wire.request(1,0x3E,(),1_000_000)
    assert not wire.events[0]['valid']
