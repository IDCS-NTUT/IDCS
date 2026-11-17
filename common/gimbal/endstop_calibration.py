"""Offline-qualified end-stop procedure, injected byte channel only.

No port opener, CLI, startup, runtime attachment or firmware homing. A future
bench owner must supply an exclusive deadline-aware channel and per-step user
approvals. F3 0 releases torque: the load must be independently supported.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import time


@dataclass(frozen=True)
class CalibrationAxis:
    role: str
    address: int
    sign: int
    current_ma: int
    normal_current_ma: int
    counts_per_rev: int
    gear_ratio: float
    zero_rad: float

    def __post_init__(self):
        if self.role not in ('yaw','pitch_a','pitch_b') or type(self.address) is not int or not 1<=self.address<=247:
            raise ValueError('explicit individual axis required')
        if type(self.sign) is not int or self.sign not in (-1,1):raise ValueError('axis sign required')
        if (type(self.current_ma) is not int or type(self.normal_current_ma) is not int
                or not 1<=self.current_ma<self.normal_current_ma<=5200 or self.current_ma>3000):
            raise ValueError('reduced bench-approved current required')
        if type(self.counts_per_rev) is not int or self.counts_per_rev!=16384:
            raise ValueError('MKS F4/31 encoder uses 16384 counts/rev')
        if not math.isfinite(self.gear_ratio) or self.gear_ratio<=0 or not math.isfinite(self.zero_rad):
            raise ValueError('finite measured coordinate transform required')


@dataclass(frozen=True)
class CalibrationBounds:
    step_counts: int
    backoff_counts: int
    margin_counts: int
    distance_cap_counts: int
    max_steps: int
    speed_rpm: int
    acceleration: int
    duration_ns: int
    step_timeout_ns: int
    reply_timeout_ns: int
    stop_timeout_ns: int
    pitch_skew_counts: int

    def __post_init__(self):
        if any(type(v) is not int or v<=0 for v in asdict(self).values()):
            raise ValueError('all bounds must be positive explicit integers')
        if not (self.step_counts<=256 and self.backoff_counts<=2048
                and self.step_counts<=self.distance_cap_counts<=16384
                and self.backoff_counts<=self.distance_cap_counts
                and self.margin_counts>=self.backoff_counts
                and self.max_steps<=256 and self.speed_rpm<=5 and self.acceleration<=255
                and self.duration_ns<=120_000_000_000
                and self.reply_timeout_ns<=self.step_timeout_ns<=self.duration_ns
                and self.reply_timeout_ns<=self.stop_timeout_ns<=1_000_000_000):
            raise ValueError('calibration exceeds conservative software ceilings')


class CalibrationFault(RuntimeError):
    pass


class CalibrationWire:
    """Strict small codec on an injected deadline-aware byte channel.

    channel is the PortChannel contract; construction never opens a port.
    No arbitrary opcode API is exposed by the procedure. 3D clearing is an
    authorized maintenance step and never part of read-only diagnostics.
    """
    def __init__(self,channel,*,clock=time.monotonic_ns):
        self.channel=channel;self.clock=clock;self.events=[]

    def request(self,address,function,payload,deadline_ns):
        payload=bytes(payload)
        valid=(function in (0x31,0x3E,0x3D,0xF1) and not payload
            or function==0xF3 and payload in (b'\x00',b'\x01')
            or function==0x83 and len(payload)==3 and payload[-1]==0
            or function==0xF4 and len(payload)==7)
        if type(address) is not int or not 1<=address<=247 or not valid:
            raise ValueError('calibration opcode/payload rejected')
        record=dict(address=address,function=function,payload=payload.hex(),started_ns=self.clock(),
            deadline_ns=deadline_ns,rx_hex='',valid=False)
        self.events.append(record)
        raw=bytearray()
        try:
            if self.clock()>=deadline_ns:raise TimeoutError('request deadline')
            if self.channel.drain():raise CalibrationFault('unsolicited/stale bytes')
            frame=bytes((0xFA,address,function))+payload
            self.channel.write(frame+bytes((sum(frame)&255,)),deadline_ns)
            length=6 if function==0x31 else 1
            # Bounded exact reply plus immediate trailing-byte check. The MKS
            # protocol has no nonce; late duplicates remain a bench timing gate.
            while self.clock()<deadline_ns:
                chunk=self.channel.read(deadline_ns)
                if not chunk:break
                raw.extend(chunk)
                if len(raw)>64:raise CalibrationFault('oversized reply')
                if len(raw)>=length+4:
                    raw.extend(self.channel.drain())
                    break
            length=6 if function==0x31 else 1
            if (len(raw)!=length+4 or raw[:3]!=bytes((0xFB,address,function))
                    or sum(raw[:-1])&255!=raw[-1]):raise CalibrationFault('missing/corrupt/mismatched reply')
            if self.clock()>deadline_ns:raise TimeoutError('late reply')
            data=bytes(raw[3:-1]);record['valid']=True
            return data
        finally:
            record['rx_hex']=raw.hex();record['finished_ns']=self.clock()


class EndstopCalibration:
    """Single-use bounded procedure. Every mutating phase requires fresh approval.

    authorize receives a reviewable dict (phase, axes, exact commands, deadline,
    supported_load_required). Only literal True approves. Emergency F3 0 is
    pre-authorized by the initial bench gate and never waits for another prompt.
    """
    def __init__(self,wire,axes,bounds,*,authorize,clock=time.monotonic_ns):
        self.axes=tuple(axes);self.bounds=bounds;self.wire=wire;self.authorize=authorize;self.clock=clock
        roles={a.role for a in self.axes}
        if (len(roles)!=len(self.axes) or roles not in ({'yaw'},{'pitch_a','pitch_b'})
                or len({a.address for a in self.axes})!=len(self.axes)):
            raise ValueError('yaw alone or coupled pitch A/B required')
        if bounds.stop_timeout_ns<len(self.axes)*bounds.reply_timeout_ns:
            raise ValueError('stop budget must cover every member')
        self.operation_deadline=None
        self.used=False;self.armed=False;self.fault=None;self.stop_errors=[];self.hits={};self.requests=[]

    def _gate(self,phase,commands):
        request=dict(sequence=len(self.requests)+1,phase=phase,axes=[asdict(a) for a in self.axes],
            commands=[dict(address=a,function=f,payload=bytes(d).hex()) for a,f,d in commands],
            deadline_ns=self.deadline,bounds=asdict(self.bounds),supported_load_required=True)
        self.requests.append(request)
        if self.authorize(request) is not True:raise CalibrationFault('per-step user authorization denied: '+phase)
        self._time()

    def _time(self):
        if self.clock()>=self.deadline:raise CalibrationFault('hard calibration timeout')

    def _request(self,a,f,d=(),*,stop=False):
        if not stop:self._time()
        deadline=(self.stop_deadline if stop else min(self.deadline,self.operation_deadline or self.deadline,self.clock()+self.bounds.reply_timeout_ns))
        if self.clock()>=deadline:raise CalibrationFault('stop budget expired' if stop else
            'step timeout' if self.operation_deadline is not None else 'reply deadline')
        data=self.wire.request(a,f,d,deadline)
        if self.clock()>deadline:raise CalibrationFault('wire exceeded deadline')
        if f==0x31:
            if len(data)!=6:raise CalibrationFault('invalid encoder')
            return int.from_bytes(data,'big',signed=True)
        if len(data)!=1:raise CalibrationFault('missing reply')
        value=data[0]
        accepted=(value in (0,1) if f==0x3E else value in (1,2,3,4) if f==0xF1 else value==2 if f==0x83
                  else value in (1,2) if f==0xF4 else value==1)
        if not accepted:raise CalibrationFault('invalid/rejected reply '+hex(f))
        return value

    def _mutate(self,phase,function,payloads):
        commands=[(a.address,function,d) for a,d in zip(self.axes,payloads)]
        self._gate(phase,commands)
        for a,f,d in commands:self._request(a,f,d)

    def _stop(self):
        # Attempt every member even when one reply fails. Each has its own
        # bounded slot; no retry, no F7 or firmware homing fallback.
        self.stop_deadline=self.clock()+self.bounds.stop_timeout_ns
        errors=[]
        for axis in self.axes:
            try:
                deadline=min(self.stop_deadline,self.clock()+self.bounds.reply_timeout_ns)
                if self.clock()>=deadline:raise CalibrationFault('F3 stop deadline exhausted')
                data=self.wire.request(axis.address,0xF3,(0,),deadline)
                if data!=b'\x01' or self.clock()>deadline:raise CalibrationFault('F3 disable unconfirmed')
            except Exception as exc:errors.append(f'{axis.role}: {exc}')
        self.stop_errors.extend(errors)
        if errors:raise CalibrationFault('STOP UNCONFIRMED: '+'; '.join(errors))

    def _positions(self):
        return {a.role:self._request(a.address,0x31) for a in self.axes}

    def _stall(self):
        # Poll members until the first trip; either pitch motor stops both.
        return any(self._request(a.address,0x3E) for a in self.axes)

    def _check_distance(self,positions,start,commanded):
        b=self.bounds
        deltas=[(positions[a.role]-start[a.role])*a.sign for a in self.axes]
        if any(abs(v)>b.distance_cap_counts for v in deltas) or commanded>b.distance_cap_counts:
            raise CalibrationFault('distance cap exceeded')
        if len(deltas)==2 and abs(deltas[0]-deltas[1])>b.pitch_skew_counts:
            raise CalibrationFault('pitch A/B divergence')

    def _move(self,direction,counts,phase,start,commanded,*,trip_allowed):
        b=self.bounds
        if commanded+counts>b.distance_cap_counts:raise CalibrationFault('command distance cap')
        until=min(self.deadline,self.clock()+b.step_timeout_ns)
        self.operation_deadline=until
        self._mutate(phase,0xF4,[b.speed_rpm.to_bytes(2,'big')+bytes((b.acceleration,))+
            (direction*a.sign*counts).to_bytes(4,'big',signed=True) for a in self.axes])
        # Finite poll count also bounds a faulty/non-advancing injected clock.
        for _ in range(256):
            self._time()
            if self.clock()>=until:raise CalibrationFault('step timeout')
            trip=self._stall()
            if trip:
                self._stop()
            positions=self._positions();self._check_distance(positions,start,commanded+counts)
            if trip:
                self.operation_deadline=None
                if not trip_allowed:raise CalibrationFault('stall during backoff')
                return True
            stopped=[self._request(a.address,0xF1) for a in self.axes]
            if all(v==1 for v in stopped):
                self.operation_deadline=None
                return False
        raise CalibrationFault('poll count exhausted')

    def _seek(self,direction):
        b=self.bounds;start=self._positions();commanded=0
        if self._stall():raise CalibrationFault('pre-existing stall needs separate recovery')
        self._mutate('enable approach',0xF3,[(1,)]*len(self.axes))
        for _ in range(b.max_steps):
            trip=self._move(direction,b.step_counts,'approach step',start,commanded,trip_allowed=True)
            commanded+=b.step_counts
            if trip:
                hit=self._positions()
                self._mutate('clear stall for backoff',0x3D,[()]*len(self.axes))
                if self._stall():raise CalibrationFault('stall did not clear')
                self._mutate('enable backoff',0xF3,[(1,)]*len(self.axes))
                self._move(-direction,b.backoff_counts,'backoff step',hit,0,trip_allowed=False)
                self._stop()
                after=self._positions()
                if any((after[a.role]-hit[a.role])*a.sign*direction>=0 for a in self.axes):
                    raise CalibrationFault('backoff direction/no movement')
                return hit
        raise CalibrationFault('maximum approach steps without trip')

    def run(self,output):
        if self.used:raise CalibrationFault('single-use procedure; no automatic rearm')
        self.used=True;self.deadline=self.clock()+self.bounds.duration_ns
        output=Path(output)
        if output.exists():raise FileExistsError(output)
        try:
            self._gate('bench support, wiring, all motors answer, F3 release safe, emergency stop authorized',
                [(a.address,0xF3,(0,)) for a in self.axes])
            self.armed=True;self._stop()
            self._mutate('reduced current, volatile only',0x83,
                [a.current_ma.to_bytes(2,'big')+b'\x00' for a in self.axes])
            self.hits['negative']=self._seek(-1)
            self.hits['positive']=self._seek(1)
            limits={};angles=[]
            for a in self.axes:
                lo=self.hits['negative'][a.role]*a.sign+self.bounds.margin_counts
                hi=self.hits['positive'][a.role]*a.sign-self.bounds.margin_counts
                if lo>=hi:raise CalibrationFault('no usable envelope inside margin')
                scale=2*math.pi/(a.counts_per_rev*a.gear_ratio)
                limits[a.role]=dict(min_counts=lo,max_counts=hi,min_rad=lo*scale-a.zero_rad,max_rad=hi*scale-a.zero_rad)
                angles.append((limits[a.role]['min_rad'],limits[a.role]['max_rad']))
            lower=max(v[0] for v in angles);upper=min(v[1] for v in angles)
            if lower>=upper:raise CalibrationFault('coupled envelope intersection empty')
            self._gate('store reviewed calibration and inner software envelope',[])
            record=dict(schema='idcs.endstop-calibration.v1',hardware_qualified=False,
                axes=[asdict(a) for a in self.axes],bounds=asdict(self.bounds),hits=self.hits,limits=limits,
                software_envelope=dict(axis='yaw' if len(self.axes)==1 else 'pitch',min_rad=lower,max_rad=upper),
                requests=self.requests,wire_events=getattr(self.wire,'events',[]),finished_ns=self.clock())
            digest=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
            record['digest']=digest
            with output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
            return record
        except Exception as exc:
            self.fault=str(exc)
            if self.armed and not self.stop_errors:
                try:self._stop()
                except Exception as stop_exc:self.fault+='; '+str(stop_exc)
            raise CalibrationFault(self.fault) from exc


def with_calibrated_envelope(envelope,records):
    """Pure proposal builder; never writes config or grants a HilGrant.

    Apply both reviewed yaw and coupled-pitch records together. The caller must
    separately qualify and seal this changed envelope/calibration digest.
    """
    from common.resident_hil import HilEnvelope
    if len(records)!=2:raise ValueError('yaw and coupled-pitch calibrations required')
    updates={};seen=set()
    for record in records:
        source=dict(record);digest=source.pop('digest')
        if hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()!=digest:
            raise ValueError('calibration digest mismatch')
        for axis in record['axes']:
            existing=next((a for a in envelope.axes if a.address==axis['address']),None)
            if (existing is None or existing.axis!=('yaw' if axis['role']=='yaw' else 'pitch')
                    or existing.feedback_sign!=axis['sign']
                    or existing.counts_per_rev!=axis['counts_per_rev'] or existing.gear_ratio!=axis['gear_ratio']
                    or existing.zero_rad!=axis['zero_rad']):raise ValueError('coordinate transform mismatch')
        value=record['software_envelope'];axis=value['axis']
        if axis not in ('yaw','pitch') or axis in seen:raise ValueError('distinct yaw and pitch required')
        roles={a['role'] for a in record['axes']}
        if roles!=({'yaw'} if axis=='yaw' else {'pitch_a','pitch_b'}):raise ValueError('coupled pitch required')
        seen.add(axis)
        updates[axis+'_min']=max(value['min_rad'],getattr(envelope,axis+'_min'))
        updates[axis+'_max']=min(value['max_rad'],getattr(envelope,axis+'_max'))
    return HilEnvelope.model_validate(dict(envelope.model_dump(),**updates))
