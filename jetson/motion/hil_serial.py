"""Opt-in single-owner serial composition using the existing queue and codec.

This module has no implicit startup, enable/init, GPIO, homing or calibration
writes. Its bus factory is called only by an explicitly scoped authorization.
All methods execute on the sole serial thread. The service wrapper owns I/O.
"""
from common import hil_timing, soft_check
from common.blackbox import BlackBox
from collections import deque
import glob
import math
import os
import time
import uuid

RS485_GLOB = '/dev/ttyCH341USB*'
REPLUG_CHECK_NS = 250_000_000


def resolve_rs485_port(configured):
    """The configured port if present, else the present CH340 adapter. A replug while the old port is still
    open gives the adapter the next number (ttyCH341USB1; bench 2026-11-25), so a fixed name went stale."""
    if os.path.exists(configured):return configured
    present=sorted(glob.glob(RS485_GLOB))
    return present[0] if present else configured


def bus_replaced(bus):
    """True when the device behind the open port is gone (unplugged/replugged): its node no longer exists
    under the configured name or any CH340 name."""
    ser=getattr(bus,'_serial',None);port=getattr(ser,'port',None)
    if ser is None or port is None:return False  # in-memory/simulated buses
    try:held=os.fstat(ser.fileno()).st_rdev
    except (OSError,ValueError,AttributeError):return True
    present=set()
    for path in {port,*glob.glob(RS485_GLOB)}:
        try:present.add(os.stat(path).st_rdev)
        except OSError:pass
    return held not in present

from common.gimbal.feedback import StepAnchor
from common.serial_io.runtime_fence import SerialRuntimeOutcome
from jetson.motion.serial_runtime import ResidentSerialQueue
from tools.serial_io_service import SerialExecutionPublisher, ExecutionFeedbackConfig, SerialCommand, _func_to_byte


YAW_ADDRESS = 1  # gimbal.yaw_addr (configs/base/gimbal.yaml); the grant's envelope is used when one is present
YAW_HOME_STEPS = ('release', 'set_home')
YAW_REZERO_TOLERANCE_COUNTS = 8


class HilSerialOwner:
    STOP_REPROVE_NS=50_000_000  # stop-status re-proof rounds at most this often (stop())
    # Position-jump guard (user 2026-12-02, after the yaw spins of the demonstration and 2026-11-30 12:23: the
    # published yaw position moved 3.46 rad in one 13 ms sample). Tracking never moved more than 0.041 rad between
    # two published samples (flight recorder, 3 sessions); the stage tops out near 0.5 rad/s commanded. A published
    # step above BASE + RATE x dt (dt capped) is a reading/driver event, not motion: motors stop, evidence is kept.
    JUMP_BASE_RAD=0.30
    JUMP_RATE_RAD_S=1.5
    JUMP_DT_CAP_S=1.0

    def __init__(self, *, capable, bus_factory, grant_reader, boot_id, clock, session=None, blackbox=None):
        if capable is not True:raise ValueError('resident HIL capability is disabled')
        self.bus_factory=bus_factory;self.grant_reader=grant_reader;self.boot_id=boot_id;self.clock=clock
        self.session=session or uuid.uuid4().hex
        self.blackbox=blackbox if blackbox is not None else BlackBox('serial')
        self._last_read={};self.position_jump=None
        self.runtime=None;self.grant=None;self.revoked=set();self.anchor=StepAnchor()
        self.feedback={};self.steps={};self.outcomes=deque(maxlen=64);self.fault=None;self._agreed_ns={}
        self.stop_requested_ns=None
        self.stall_samples={}
        self.last_feedback_round=-1
        self.paused=False;self.pause_started_ns=None
        self._bus=None;self._replug_checked_ns=0
        self.yaw_released=False  # yaw home step 1 done: enable refused until step 2 (set home)
        from common.resident_hil import panel_test_passed
        self.panel_test_passed=lambda:panel_test_passed(self.boot_id)

    def _drop_bus(self,reason):
        """Close a port whose adapter was unplugged/replugged and forget everything learned through it; the next
        authorize (operator Enable) opens the present adapter like a first enable (stop proof, feedback)."""
        bus,self._bus=self._bus,None
        try:
            if bus is not None and hasattr(bus,'close'):bus.close()
        except (OSError,ValueError):pass
        self.runtime=None;self.feedback={};self.steps={};self.stall_samples={};self._agreed_ns={};self._last_read={}
        self.anchor=StepAnchor();self.last_feedback_round=-1;self.paused=False;self.pause_started_ns=None
        self.stop_requested_ns=None
        self.fault=reason
        print(f'[serial] {reason}',flush=True)

    def _grant(self,token=None):
        grant=self.grant_reader()
        grant.check(boot_id=self.boot_id,coordinator_session=grant.coordinator_session,
            bridge_session=grant.bridge_session,serial_session=self.session,now_ns=self.clock(),token=token)
        if grant.grant_id in self.revoked:raise ValueError('bench grant was revoked')
        from common.resident_hil import check_grant_timing;check_grant_timing(grant)
        if self.grant is not None and grant!=self.grant:
            # Soft mode (user 2026-11-24): the panel test is the only authorization until power-down; every
            # enable issues a fresh internal grant, adopted here instead of refused.
            if soft_check.strict():raise ValueError('bench grant changed during serial session')
            self.grant=grant
        return grant

    def authorize(self,grant_id):
        if self.yaw_released:
            raise ValueError('yaw is released for homing: Operations > Yaw home > Set yaw home here first')
        if self.runtime is not None and bus_replaced(self._bus):
            self._drop_bus('RS485 adapter replugged/lost: reopening on enable')
        if self.runtime is not None:
            candidate=self.grant_reader()
            if candidate!=self.grant and not soft_check.strict():
                candidate.check(boot_id=self.boot_id,coordinator_session=candidate.coordinator_session,
                    bridge_session=candidate.bridge_session,serial_session=self.session,now_ns=self.clock())
                self.grant=candidate;self.fault=None
            elif candidate!=self.grant:
                old=self.grant
                candidate.check(boot_id=self.boot_id,coordinator_session=candidate.coordinator_session,
                    bridge_session=candidate.bridge_session,serial_session=self.session,now_ns=self.clock())
                if (candidate.grant_id in self.revoked or candidate.grant_id==old.grant_id
                        or candidate.envelope!=old.envelope or candidate.calibration_digest!=old.calibration_digest
                        or not self.status()['stopped']):
                    raise ValueError('fresh compatible grant and confirmed stop required')
                self.grant=candidate;self.fault=None
        grant=self._grant()
        if grant.grant_id!=grant_id:raise ValueError('grant ID differs')
        if self.runtime is not None:
            # Soft mode: re-enabling under the same grant clears the previous stop's fault (the stop proof below
            # still gates motion); before, only a serial restart did (user 2026-11-24: no agent in the loop).
            if not soft_check.strict():self.fault=None
            self.runtime.stopped_samples.clear();self.runtime.query_stopped();self.query_feedback()
            return self.status()
        # Sole lazy physical boundary. Tests inject an in-memory fake bus.
        bus=self.bus_factory()
        self._bus=bus
        try:bus.tap=self.blackbox.bus_tap  # raw frames into the black box ring (RS485Bus.tap)
        except AttributeError:pass
        if self.fault and self.fault.startswith('RS485 adapter replugged'):self.fault=None  # only our own
        owner=self
        class Outcomes:
            def send_string(self,payload,**kwargs):
                if payload.startswith('serial.runtime.'):
                    # Validated once and kept serialised: status() runs after every bus step (threaded serve),
                    # and re-dumping 64 models each time cost ~1.5 ms per transaction (rehearsal 2026-11-23).
                    owner.outcomes.append(SerialRuntimeOutcome.model_validate_json(payload.split(' ',1)[1]).model_dump(mode='json'))
        execution=SerialExecutionPublisher(Outcomes(),ExecutionFeedbackConfig(publish_command_events=True),
            service_epoch=self.session)
        self.runtime=ResidentSerialQueue(bus,execution,addresses=grant.envelope.addresses,
            max_firmware_runtime_ns=grant.envelope.runtime_ms*1_000_000,clock=self.clock)
        original=self.runtime.status_result
        def result(cmd,reply,**times):
            original(cmd,reply,**times)
            self._feedback_result(cmd,reply,**times)
        self.runtime.status_result=result
        self.grant=grant
        self._free_unused_pitch_motors(bus)
        self.runtime.query_stopped();self.query_feedback()
        return self.status()

    UNUSED_PITCH_ADDRESSES=(2,)  # pitch A; B (3) carries pitch alone (user 2026-11-24)

    def disable_at_start(self,addresses):
        """Soft mode, serial owner start (= Jetson boot): pitch motors outside the configured envelope are disabled
        (F3 00) and read back (3AH). Pitch A powers up ENABLED and, coupled, fights B (user, event 2026-11-27:
        'set the pitch A driver to disabled on boot'). Temporary bus, closed again; never fatal."""
        if soft_check.strict() or not addresses:return {}
        result={}
        try:bus=self.bus_factory()
        except Exception as exc:  # noqa: BLE001 - no adapter at boot must not stop the service
            print(f'[serial] boot: could not open the bus to disable {list(addresses)}: {exc!r}',flush=True);return {}
        try:
            for address in addresses:
                try:
                    bus.send_command(address,0xF3,(0x00,),response_expected=True,expected_response_len=1,retries=2)
                    state=bytes(bus.send_command(address,0x3A,(),response_expected=True,expected_response_len=1,retries=2))
                    result[address]='disabled' if state==b'\x00' else f'still enabled ({state.hex()})'
                    if address==2:self._check_pitch_a_en(bus)  # pitch A
                except Exception as exc:  # noqa: BLE001 - a missing motor must not stop the service
                    result[address]=f'error {exc!r}'
            print(f'[serial] boot: unused pitch motors {result}',flush=True)
        finally:
            try:
                if hasattr(bus,'close'):bus.close()
            except (OSError,ValueError):pass
        return result

    def _check_pitch_a_en(self,bus):
        """Pitch A's En level is the user's setting on its display (00 active low: de-energized at power-up). Read it
        (47H) at every serial owner start and warn if it changed -- the boot F3 00 above still frees the shaft, but a
        driver power-cycle without the Jetson would leave A energized against B. Read only; never written here."""
        from common.gimbal.mks_servo42_rs485 import PARAM_EN_INDEX,PITCH_A_ADDRESS,PITCH_A_EN_LEVEL
        try:
            params=bytes(bus.send_command(PITCH_A_ADDRESS,0x47,(),response_expected=True,expected_response_len=34,retries=2))
        except Exception as exc:  # noqa: BLE001 - a read failure must not stop the service
            print(f'[serial] boot: pitch A parameters unreadable: {exc!r}',flush=True);return None
        if len(params)!=34:return None
        level=params[PARAM_EN_INDEX]
        if level!=PITCH_A_EN_LEVEL:
            soft_check.check('pitch_a_en',f'pitch A En level {level:02x}, expected {PITCH_A_EN_LEVEL:02x} (active low, '
                             'set on its display): it would power up energized and fight pitch B')
        else:
            print('[serial] boot: pitch A En level 00 (active low, user setting) confirmed',flush=True)
        return level

    def _free_unused_pitch_motors(self,bus):
        """Soft mode: disable (F3H 00, shaft free) every pitch motor that is not in the grant. Pitch A stayed powered
        and coupled from a 11-23 hold-share 'on', holding its own position against B through every HIL run on 11-24
        (pitch 0.07 of 0.20 rad/s, 14.6 deg hold wobble); free, B alone reached 0.18-0.22 rad/s."""
        if soft_check.strict():return
        used=set(self.grant.envelope.addresses)
        for address in self.UNUSED_PITCH_ADDRESSES:
            if address in used:continue
            try:
                reply=bus.send_command(address,0xF3,(0x00,),response_expected=True,expected_response_len=1,retries=2)
                print(f'[serial] unused pitch motor {address} disabled (shaft free), status {reply.hex()}',flush=True)
            except Exception as exc:  # noqa: BLE001 - a missing/unanswering motor must not block the session
                soft_check.check('free_pitch',f'could not disable unused pitch motor {address}: {exc!r}')

    def _feedback_result(self,cmd,reply,*,reply_valid,query_started_ns,reply_completed_ns,wire_completed_ns):
        func=_func_to_byte(cmd.func)
        if func==0x3E:
            if (not reply_valid or reply not in (b'\x00',b'\x01')
                    or not all(type(v) is int for v in (query_started_ns,wire_completed_ns,reply_completed_ns))
                    or not query_started_ns<=wire_completed_ns<=reply_completed_ns<=self.clock()):
                self.stall_samples.pop(cmd.addr,None)
                soft_check.check('stall_status','stall status missing/invalid');return
            self.stall_samples[cmd.addr]=(query_started_ns,int(reply[0]))
            if reply==b'\x01':soft_check.check('stall',f'motor stall address {cmd.addr}')
            return
        if func not in (0x31,0x33):return
        if not reply_valid or not query_started_ns<=reply_completed_ns:
            self.feedback.pop(cmd.addr,None);self.steps.pop(cmd.addr,None);return
        count=int.from_bytes(reply,'big',signed=True)
        if func==0x33:
            axis=next(a for a in self.grant.envelope.axes if a.address==cmd.addr)
            count=round(count*axis.counts_per_rev/axis.steps_per_rev)
            self.steps[cmd.addr]=(count,query_started_ns)
            anchored=self.anchor.observe_steps(cmd.addr,count)
            # Publish position from the anchored step count at once (every round), not only after the encoder
            # read (every other round): per-axis feedback reached 100 ms age (rehearsal 2026-11-23). The encoder
            # agreement check still runs on each encoder read; it needs a recent pass to publish from steps.
            agreed=self._agreed_ns.get(cmd.addr)
            follower=cmd.addr==self._pitch_follower()  # step count only, no encoder agreement (soft dual pitch)
            if (anchored is not None and (follower or agreed is not None
                    and 0<=query_started_ns-agreed<=self.AGREEMENT_MAX_AGE_NS)):
                scale=2*math.pi/(axis.counts_per_rev*axis.gear_ratio)*axis.feedback_sign
                position=anchored*scale-axis.zero_rad;stamp=query_started_ns
                previous=self.feedback.get(cmd.addr)
                rate=0. if previous is None else ((position-previous[1])*1e9/(stamp-previous[0])
                    if stamp>previous[0] else previous[2])
                self._publish_position(cmd.addr,stamp,position,rate)
        else:
            # Anchoring is numeric only; never writes a motor reference.
            # Soft mode: anchor without the F1 stop proof; yaw's driver reports 0x03 permanently (encoder not
            # calibrated, bench 2026-11-24) and never got an anchor, so no yaw feedback and no enable.
            if (self.runtime.fence.inhibited and cmd.addr not in self.feedback
                    and (cmd.addr in self.runtime.stopped_samples or not soft_check.strict())):
                self.anchor.observe_encoder(cmd.addr,count)
            step=self.steps.get(cmd.addr)
            if step is None:return
            anchored=self.anchor.observe_steps(cmd.addr,step[0])
            if anchored is None:return
            axis=next(a for a in self.grant.envelope.axes if a.address==cmd.addr)
            scale=2*math.pi/(axis.counts_per_rev*axis.gear_ratio)*axis.feedback_sign
            encoder=count*scale-axis.zero_rad;position=anchored*scale-axis.zero_rad
            if abs(encoder-position)>self.grant.envelope.agreement_rad:
                if soft_check.strict():
                    self.fault='encoder/step disagreement';self.revoke(self.fault);return
                soft_check.check('encoder_step',f'encoder/step disagreement address {cmd.addr}: '
                    f'{(encoder-position)*1000:.1f} mrad')
            self._agreed_ns[cmd.addr]=query_started_ns
            # Query start is the conservative age bound, never publication time.
            stamp=min(step[1],query_started_ns)
            previous=self.feedback.get(cmd.addr)
            rate=0. if previous is None else ((position-previous[1])*1e9/(stamp-previous[0])
                if stamp>previous[0] else previous[2])
            self._publish_position(cmd.addr,stamp,position,rate)

    def _publish_position(self,address,stamp,position,rate):
        """Publish one position reading and judge it: a step no stage can make between two samples stops HIL."""
        self.blackbox.record('read',addr=address,stamp_ns=stamp,pos=round(position,5))
        last=self._last_read.get(address);self._last_read[address]=(stamp,position)
        self.feedback[address]=(stamp,position,rate)
        if last is None or stamp<=last[0] or self.stop_requested_ns is not None or self.yaw_released:return
        dt=(stamp-last[0])/1e9;step=position-last[1]
        if abs(step)>self.JUMP_BASE_RAD+self.JUMP_RATE_RAD_S*min(dt,self.JUMP_DT_CAP_S):
            self._position_jump(address,step,dt)

    def _position_jump(self,address,step,dt):
        axes=getattr(getattr(self.grant,'envelope',None),'axes',())
        axis=next((a.axis for a in axes if a.address==address),f'address {address}')
        message=(f'{axis} position jumped {step:+.2f} rad in {dt*1000:.0f} ms, more than any stage can move: '
                 f'motors stopped, black box saved')
        path=self.blackbox.dump(message,address=address,axis=axis,step_rad=step,dt_s=dt)
        self.position_jump=dict(address=address,axis=axis,step_rad=round(step,4),dt_s=round(dt,4),
            wall_ns=time.time_ns(),monotonic_ns=self.clock(),black_box=path,message=message)
        print(f'[serial] {message} ({path})',flush=True)
        self.revoke(message)

    @property
    def AGREEMENT_MAX_AGE_NS(self):return hil_timing.tuning().ns('agreement_max_age_ms')

    def query_feedback(self):
        # Stall status and step counts every round; the encoder (agreement check) on alternate rounds, so rounds
        # are shorter and each axis's position refreshes more often (rehearsal 2026-11-23). Stall status stays
        # every round: it must be <=100 ms old while moving.
        # Step counts every round; stall status and the encoder every Nth round, staggered (user 2026-11-24:
        # 50 Hz motor writes; at 256000 baud 7 transactions per 20 ms round did not fit, ~5 do).
        tun=hil_timing.tuning()
        n=self._round_index=getattr(self,'_round_index',-1)+1
        # Strict mode keeps the qualified pattern: stall status every round, the encoder every 2nd.
        stall_every,encoder_every,encoder_phase=((1,2,0) if soft_check.strict() else
            (max(1,int(tun.stall_read_every)),max(1,int(tun.encoder_read_every)),max(1,int(tun.encoder_read_every))//2))
        functions=[('0x33',4)]
        # Until every motor has feedback (after authorize/restart), read everything each round as before.
        starting=any(address not in self.feedback for address in self.grant.envelope.addresses)
        follower=self._pitch_follower()
        if starting or n%stall_every==0:functions.insert(0,('0x3E',1))
        if starting or n%encoder_every==encoder_phase:functions.append(('0x31',6))
        self._full_round=('0x31',6) in functions
        # Soft mode: one immediate retry per feedback read. Without it one lost reply left that axis's pose unread
        # until the next round, past feedback_max_age_ms (100 ms): every miss on a lossy link held the controller
        # and forced a re-arm (pitch B at 3-5 % reply loss, bench 2026-11-30). A miss costs the 10 ms timeout plus
        # one ~3 ms read; the safety limit itself is unchanged.
        retry=0 if soft_check.strict() else 1
        for address in self.grant.envelope.addresses:
            own=functions
            if address==follower and not starting:
                # Soft dual pitch: the follower (A) mirrors B by step count only -- step count every 2nd round,
                # no stall/encoder reads (bus load slowed yaw with three motors, bench 2026-11-24).
                own=[('0x33',4)] if n%2==0 else []
            for function,length in own:
                cmd=SerialCommand(cmd_id=f'hil-pose:{address}:{function}:{self.clock()}',
                    func=function,addr=address,payload=(),expect_reply=True,expected_len=length,
                    priority='normal',target='gimbal',timeout_ms=10,retry=retry)
                self.runtime.execution.admit(cmd);self.runtime.queue.append(cmd)

    def _check_stall_fresh(self):
        now=self.clock()
        if (set(self.stall_samples)!=set(self.grant.envelope.addresses) or any(
                value!=0 or not 0<=now-stamp<=self.grant.envelope.feedback_max_age_ns
                for stamp,value in self.stall_samples.values())):
            if soft_check.strict():
                self.revoke('stall status missing/stale')
                raise ValueError(self.fault)
            soft_check.check('stall_fresh','stall status missing/stale or a motor reports stall')

    def activate(self,lease):
        self._grant(lease.token)
        if self.fault and self.runtime is not None and not soft_check.strict():
            # Soft mode: a fresh permit activation clears a previous stop's fault text (nothing latches).
            soft_check.check('serial_fault_cleared',f'activation clears serial fault: {self.fault}');self.fault=None
        if self.runtime is None or self.fault:raise ValueError('serial owner is unavailable/faulted')
        if lease.bridge_session!=self.grant.bridge_session:raise ValueError('bridge identity differs')
        self._check_stall_fresh()
        self.runtime.activate(lease);self.stop_requested_ns=None

    def renew(self,lease):
        self._grant(lease.token)
        self.runtime.renew(lease)

    def motion(self,batch):
        self._grant(batch.token)
        if self.fault or self.paused:raise ValueError('serial fault/panel pause inhibits motion')
        self._check_stall_fresh()
        # Soft mode: motion goes out in one reply-less 0xFC frame (serial_runtime._tick_frame).
        self.runtime.motion(batch,expect_reply=soft_check.strict() or not hil_timing.tuning().motion_multi_frame)

    def pause(self,hold_only=False):
        """hold_only: the bridge has sent only hold targets (zero rate) since the last stop proof, so the
        motors are commanded to stay put; queued commands are cancelled and the stop is proven by F1 reads
        without an F7 (yaw's post-F7 silence staled feedback right after HIL READY, rehearsal 2026-11-23).
        Otherwise F7 as before."""
        self._grant()
        self.paused=True;self.pause_started_ns=self.clock()
        if hold_only:self.runtime.interrupt_motion(f7=False)
        else:self.runtime.interrupt_motion()
        return self.status()

    def resume(self):
        self._grant()
        if not self.paused or self.fault or self.runtime.fence.inhibited or not self.status()['stopped']:
            raise ValueError('panel resume needs a live lease and independently confirmed stop')
        self.paused=False;self.pause_started_ns=None

    def stop(self):
        self.paused=False;self.pause_started_ns=None
        if self.runtime is not None:
            if self.stop_requested_ns is None:
                requested=self.clock();result=self.runtime.request_stop()
                # A standing proof (no motion since) dates the stop from that proof.
                self.stop_requested_ns=result.get('proof_ns') or requested
            elif (not self.status()['stopped']
                    and not any(_func_to_byte(c.func)==0xF1 for c in self.runtime.queue)
                    and self.clock()-(getattr(self,'_reprove_ns',None) or -self.STOP_REPROVE_NS)>=self.STOP_REPROVE_NS):
                # Re-prove with fresh F1 reads. Waiting for an empty queue never happened in practice: the
                # 20 ms feedback rounds (~36 ms of reads) keep it busy, so the 200 ms proof from prepare
                # expired before the first permit ('activation stop unconfirmed', rehearsal 2026-11-23).
                # At most every STOP_REPROVE_NS: a motor that keeps reporting moving (0x04 is no stop proof since
                # 2026-11-30) would otherwise get a status round on every owner tick.
                self._reprove_ns=self.clock()
                self.runtime.query_stopped()
        return self.status()

    def _pitch_follower(self):
        """Soft-mode dual pitch: the follower motor (A, address 2) when the grant has two pitch motors."""
        if soft_check.strict():return None
        pitch=[a.address for a in self.grant.envelope.axes if a.axis=='pitch']
        return 2 if len(pitch)==2 and 2 in pitch else None

    def release(self,address):
        """Soft mode only: disable then re-enable one pitch motor (F3H 00 / 01, ~100 ms) to release stored
        strain against the other pitch motor (bench 2026-11-23); the driver then holds where it settled."""
        if soft_check.strict():raise ValueError('follower release is soft-mode only')
        if self.runtime is None:raise ValueError('serial owner not authorized')
        axes={a.address:a for a in self.grant.envelope.axes}
        if address not in axes or axes[address].axis!='pitch':raise ValueError('release is for a pitch motor only')
        bus=self.runtime.bus
        bus.send_command(address,0xF3,(0x00,),response_expected=True,expected_response_len=1,retries=1)
        time.sleep(0.1)
        bus.send_command(address,0xF3,(0x01,),response_expected=True,expected_response_len=1,retries=1)
        print(f'[serial] pitch follower {address} released (F3 00, 100 ms, F3 01)',flush=True)
        return self.status()

    def yaw_home(self,step):
        """Operator yaw home from the panel (user 2026-11-26: "it should be an easy operation").

        release:  F3 00 on yaw only -> the camera turns freely by hand (pitch untouched). Enable is refused
                  until set_home.
        set_home: 92H on yaw at the current pose (yaw home; travel limits count from here), F3 01, and the
                  encoder must read ~0. 92H also re-aligns the driver's F5 position frame with its encoder; a
                  shaft turned while de-energized (or a stall) leaves them apart (bench 2026-11-26: ~66 deg motor,
                  HIL drove yaw away on a hold). The serial session then forgets its learned positions and the
                  next Enable opens the bus like a first enable (stop proof, F5 null check).
        Soft mode only, after the guided panel check this boot, never while HIL motion is admitted. No motion.
        """
        if step not in YAW_HOME_STEPS:raise ValueError('yaw home step must be release or set_home')
        if soft_check.strict():raise ValueError('yaw home is a soft-mode (panel check) operation')
        if not self.panel_test_passed():raise ValueError('run the guided panel check first')
        runtime=self.runtime
        if runtime is not None and runtime.fence.lease is not None and not runtime.fence.inhibited:
            raise ValueError('HIL motion is admitted: revoke HIL first')
        address=YAW_ADDRESS
        if self.grant is not None:
            yaw=[a.address for a in self.grant.envelope.axes if a.axis=='yaw']
            if len(yaw)!=1:raise ValueError('the grant has no single yaw motor')
            address=yaw[0]
        temporary=runtime is None
        bus=self.bus_factory() if temporary else runtime.bus
        def ack(func,payload,what):
            reply=bus.send_command(address,func,payload,response_expected=True,expected_response_len=1,retries=2)
            if bytes(reply)!=b'\x01':raise ValueError(f'yaw {what} not acknowledged ({bytes(reply).hex()})')
        try:
            if step=='release':
                ack(0xF3,(0x00,),'de-energize')
                self.yaw_released=True
                print(f'[serial] yaw {address} released (F3 00): turn the camera to home by hand',flush=True)
            else:
                ack(0x92,(),'set zero (92H)')
                time.sleep(0.2)
                ack(0xF3,(0x01,),'energize')
                raw=bus.send_command(address,0x31,(),response_expected=True,expected_response_len=6,retries=2)
                counts=int.from_bytes(bytes(raw),'big',signed=True)
                if abs(counts)>YAW_REZERO_TOLERANCE_COUNTS:
                    raise ValueError(f'yaw encoder reads {counts} counts after 92H (expected ~0)')
                self.yaw_released=False
                print(f'[serial] yaw {address} home set here (92H, F3 01, encoder {counts})',flush=True)
        finally:
            if temporary:
                try:
                    if hasattr(bus,'close'):bus.close()
                except (OSError,ValueError):pass
        if step=='set_home' and not temporary:
            # Every learned yaw position/anchor is in the old frame: drop the session's bus state (no fault);
            # the next Enable reopens it like a first enable.
            self._drop_bus('yaw home set: the next Enable starts fresh');self.fault=None
        return self.status()

    def pitch_level(self):
        """Operations > Pitch level (IMU), soft mode (user 2026-11-30): read the pitch motor's encoder (31H) so the
        operator agent can make pitch 0 = level by the stage IMU (runtime_menu.pitch_level). No motion and no driver
        write; the offset is applied to the envelope's pitch zero at the next panel grant. The serial session then
        forgets its learned positions (old frame), so the next Enable opens the bus like a first enable."""
        if soft_check.strict():raise ValueError('pitch level is a soft-mode (panel check) operation')
        if not self.panel_test_passed():raise ValueError('run the guided panel check first')
        runtime=self.runtime
        if runtime is not None and runtime.fence.lease is not None and not runtime.fence.inhibited:
            raise ValueError('HIL motion is admitted: revoke HIL first')
        grant=self.grant
        if grant is None:
            from common.resident_hil import PanelTestGrantReader
            grant=PanelTestGrantReader()()
        axes=[a for a in grant.envelope.axes if a.axis=='pitch']
        if not axes:raise ValueError('the grant has no pitch motor')
        axis=axes[-1]  # B carries pitch alone; with two, the last listed is the driving motor
        temporary=runtime is None
        bus=self.bus_factory() if temporary else runtime.bus
        try:
            raw=bus.send_command(axis.address,0x31,(),response_expected=True,expected_response_len=6,retries=2)
            counts=int.from_bytes(bytes(raw),'big',signed=True)
        finally:
            if temporary:
                try:
                    if hasattr(bus,'close'):bus.close()
                except (OSError,ValueError):pass
        scale=2*math.pi/(axis.counts_per_rev*axis.gear_ratio)*axis.feedback_sign
        # The reading before any zero offset; the agent adds the envelope file's own zero.
        self.pitch_level_raw=dict(address=axis.address,counts=counts,raw_rad=counts*scale,grant_zero_rad=axis.zero_rad)
        print(f'[serial] pitch level read: address {axis.address} encoder {counts} ({counts*scale:+.4f} rad raw)',flush=True)
        if not temporary:self._drop_bus('pitch level set: the next Enable starts fresh');self.fault=None
        return self.status()

    def revoke(self,reason='operator revoked HIL'):
        if self.grant is not None and soft_check.strict():self.revoked.add(self.grant.grant_id)
        if self.fault is None:self.fault=reason
        return self.stop()

    def tick(self):
        if self.runtime is None:return
        now=self.clock()
        if now-self._replug_checked_ns>=REPLUG_CHECK_NS:
            self._replug_checked_ns=now
            if bus_replaced(self._bus):
                # Writing into a dead handle only timed out forever (bench 2026-11-25); hold with a clear reason.
                self._drop_bus('RS485 adapter replugged/lost: Enable again to reopen');return
        try:
            if self.stop_requested_ns is None:self._grant()
            fence=self.runtime.fence
            if fence.lease is not None and self.clock()>=fence.lease.expires_ns and self.stop_requested_ns is None:
                if soft_check.strict():raise ValueError('serial permit expired')
                # Soft mode: an expired permit (disarmed, no renewals) holds the motors; the next permit
                # re-activates. Revoking dropped the whole session at every disarm (bench 2026-11-24).
                soft_check.check('permit_expired','serial permit expired -> motors held');self.stop()
        except (OSError,ValueError) as exc:self.revoke(str(exc))
        # Stall freshness gates motion; while paused (manual/FIRE CTRL change) motion() refuses anyway and
        # re-checks it, so a pause's F7 bus block must not revoke the session (rehearsal 2026-11-23).
        if self.runtime.fence.lease is not None and not self.runtime.fence.inhibited and not self.fault and not self.paused:
            try:self._check_stall_fresh()
            except ValueError:pass
        try:self.runtime.tick()
        except Exception as exc:
            self.revoke('serial dispatch fault: '+str(exc));return
        if self.runtime.fence.uncertain_wire and self.stop_requested_ns is None:
            self.revoke('uncertain serial wire')
        # A feedback round every 20 ms unless one is still queued: waiting for an empty queue let stop-proof
        # reads (re-queued while yaw is silent after F7) starve feedback past 100 ms (rehearsal 2026-11-23).
        if (self.clock()-self.last_feedback_round>=hil_timing.tuning().ns('feedback_round_ms')
                and not any(c.func in ('0x3E','0x33','0x31') for c in self.runtime.queue)):
            self.query_feedback();self.last_feedback_round=self.clock()
        self._keep_stop_proof_fresh()

    def _keep_stop_proof_fresh(self,refresh_ns=None):
        if refresh_ns is None:refresh_ns=hil_timing.tuning().ns('stop_proof_refresh_ms')
        """While stopped and not activated, keep the F1 stop proof young (status reads only). The first
        permit re-checks the stop before activating; re-proving on demand behind queued feedback reads
        outlived the permit's 100 ms window (rehearsal 2026-11-23)."""
        runtime=self.runtime
        # Stopped before activation, or paused (resume needs a proof newer than the pause).
        if runtime is None:return
        if not (self.paused or (self.stop_requested_ns is not None and runtime.fence.lease is None)):return
        if any(_func_to_byte(c.func)==0xF1 for c in runtime.queue):return
        now=self.clock();samples=runtime.stopped_samples
        if (set(samples)!=set(runtime.fence.addresses)
                or any(now-v.query_started_ns>refresh_ns for v in samples.values())):
            runtime.query_stopped()

    def status(self):
        now=self.clock();runtime=self.runtime;stopped=False
        if runtime is not None:
            fence=runtime.fence;samples=runtime.stopped_samples
            # No timer assumption; every F1 query must follow the stop request
            # and each possible actual motion write. Uncertain wire stays latched.
            requested=self.stop_requested_ns if self.stop_requested_ns is not None else self.pause_started_ns
            stopped=(requested is not None and not fence.uncertain_wire and fence.in_flight is None
                and set(samples)==fence.addresses and all(
                    s.query_started_ns>=requested and s.query_started_ns>fence.wire_completed.get(a,-1)
                    and 0<=now-s.query_started_ns<=hil_timing.limits().ns('stop_proof_valid_ms') and s.reply_completed_ns<=now
                    for a,s in samples.items()))
        return dict(serial_session=self.session,boot_id=self.boot_id,real_capable=True,
            opened=runtime is not None,inhibited=runtime is None or runtime.fence.inhibited,
            yaw_released=self.yaw_released,pitch_level_raw=getattr(self,'pitch_level_raw',None),
            position_jump=self.position_jump,
            black_box=dict(dumps=self.blackbox.dumps,last=self.blackbox.last_path,error=self.blackbox.last_error),
            paused=self.paused,
            fault=self.fault,stopped=stopped,stop_requested_ns=self.stop_requested_ns,
            uncertain=runtime is not None and runtime.fence.uncertain_wire,
            stall_samples={str(k):list(v) for k,v in self.stall_samples.items()},
            feedback={str(k):list(v) for k,v in self.feedback.items()},
            f1_last={} if runtime is None else {str(k):v for k,v in getattr(runtime,'f1_last',{}).items()},
            outcomes=list(self.outcomes),
            grant_id=None if self.grant is None else self.grant.grant_id)
