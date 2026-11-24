"""Resident renderer session. No PID, plant integration or motor interface.

One SimCamera/context serves all scenes. Only epoch-matching, clock-qualified
Jetson pose may move it. Each frame shows the mount at ``now - pose_delay``,
interpolated between two received samples and stamped with that time; never
extrapolated (a frame with no later sample yet is held). SIM truth remains available solely through the existing
camera's explicit scoring/test APIs, never an operational controller input.
"""
from __future__ import annotations

from collections import OrderedDict,Counter,deque
import math
import os

from common.source_frame_ids import SourceFrameIds
from common.sim_score import ScoreResetHandler


def pose_age_bounds(pose, *, pc_now_ns,received_pc_ns=None):
    return mapped_age_bounds((pose.state.pan_sample_monotonic_ns,pose.state.tilt_sample_monotonic_ns),
        pose.clock_mapping,pc_now_ns=pc_now_ns,max_age_ns=100_000_000,received_pc_ns=received_pc_ns)


def mapped_age_bounds(samples,mapping,*,pc_now_ns,max_age_ns,received_pc_ns=None):
    if mapping is None:raise ValueError('pose clock mapping unavailable')
    origin=mapping.observed_jetson_ns
    fraction=mapping.max_drift_ppm/1e6
    span=max(abs(pc_now_ns-origin-mapping.offset_min_ns),
        abs(pc_now_ns-origin-mapping.offset_max_ns),*(abs(t-origin) for t in samples))
    drift=math.ceil(span*fraction/(1-fraction))
    earliest_origin=origin+mapping.offset_min_ns-drift
    latest_origin=origin+mapping.offset_max_ns+drift
    if received_pc_ns is not None:
        # Both the mapping and samples arrived in this message. Their events
        # necessarily precede application receipt, even when an offset interval
        # straddles that instant. Intersect with that ACTUAL causal upper bound;
        # never shift its oldest endpoint, pick a midpoint or relax max age.
        if (type(received_pc_ns) is not int or not 0<=received_pc_ns<=pc_now_ns
                or earliest_origin>received_pc_ns):
            raise ValueError('pose clock mapping inconsistent with receipt')
        latest_origin=min(latest_origin,received_pc_ns)
    if pc_now_ns<latest_origin or pc_now_ns-earliest_origin>150_000_000:
        raise ValueError('pose clock mapping stale/future')
    earliest=min(samples)+mapping.offset_min_ns-drift
    latest=max(samples)+mapping.offset_max_ns+drift
    if received_pc_ns is not None:
        if max(samples)+mapping.offset_min_ns-drift>received_pc_ns:
            raise ValueError('pose samples inconsistent with receipt')
        latest=min(latest,received_pc_ns)
    if latest>pc_now_ns or pc_now_ns-earliest>max_age_ns:
        raise ValueError('pose samples stale/future')
    return pc_now_ns-latest,pc_now_ns-earliest


# Render delay behind the newest pose: above the 5 ms SIM pose period plus its
# arrival jitter, so a frame instant almost always has a sample on each side.
# 12 ms held 3% of frames live; the newest sample's age reached p99 12.7, max
# 15-18 ms at render instants (release 67, bursty Jetson publication).
POSE_DELAY_NS=18_000_000


class ResidentSimRenderer:
    def __init__(self,camera,scenes,*,pose_delay_ns=POSE_DELAY_NS,real_capable=False,hil_pose_delay_ns=None):
        self.real_capable=real_capable
        if camera.get_plant_model_info()['mode']!='ideal':
            raise ValueError('resident renderer must not own a motion plant')
        self.camera=camera
        self.scenes=scenes
        self.token=None
        self.selection=None
        self.prepared=None
        self.committed_request=None
        self.render_inhibited=True
        self.receipts=OrderedDict()
        self.frame_ids=SourceFrameIds()
        self.last_pose=None
        self.last_pose_ns=-1
        self.last_pose_received_ns=None
        # (PC-clock sample time, pan, tilt) of the current epoch's poses.
        if not 0<=pose_delay_ns<=50_000_000:raise ValueError('pose delay must be 0..50 ms')
        self.pose_delay_ns=int(pose_delay_ns)
        # SIM HIL: poses come from motor-feedback rounds (20-47 ms apart, rehearsal 2026-11-24), not the 5 ms
        # simulated plant, so 18 ms left most frame instants unbracketed and held (~3 fps, capture-age fault).
        if hil_pose_delay_ns is None:
            from common import hil_timing
            hil_pose_delay_ns=hil_timing.tuning().ns('sim_hil_pose_delay_ms')
        if not 0<=hil_pose_delay_ns<=100_000_000:raise ValueError('HIL pose delay must be 0..100 ms')
        self.hil_pose_delay_ns=int(hil_pose_delay_ns)
        self.pose_samples=deque(maxlen=256)
        self.last_source_ns=-1
        self.last_rendered_frame=None
        self.pose_reason='pose unavailable'
        self.video_holds=Counter()
        self.startup_warmup=None
        self.header_sender_status=None
        self.encoder_status=None
        self.loop_timing=dict(render_count=0,last_render_ns=0,max_render_ns=0,last_write_ns=0,max_write_ns=0)
        self.score_handler=None
        self.score_frames=OrderedDict()
        self.last_feedback_frame=-1
        self.last_feedback_ns=None
        self.last_score_epoch=-1

    def handle(self,command,*,now_ns):
        if command.token is not None and command.token.backend=='real' and not self.real_capable:
            raise ValueError('resident HIL renderer capability is OFF')
        key=(command.request_id,command.phase)
        if key in self.receipts:
            body,reply=self.receipts[key]
            if body!=command:raise ValueError('request ID/body mismatch')
            return reply
        if command.phase=='prepare':
            if self.prepared is not None and self.prepared[0].request_id!=command.request_id:
                raise ValueError('another renderer preparation pending')
            scene=None
            if command.selection.source=='sim':
                if command.selection.scene not in self.scenes:raise ValueError('scene not configured')
                if (self.selection is None or self.selection.source!='sim'
                        or self.selection.scene!=command.selection.scene):
                    scene=self.camera.prepare_scene(self.scenes[command.selection.scene])
            self.prepared=(command,scene)
        elif command.phase=='commit':
            if (self.prepared is None or self.prepared[0].request_id!=command.request_id
                    or self.prepared[0].token!=command.token):
                raise ValueError('matching renderer preparation required')
            proposal,scene=self.prepared
            if scene is not None:self.camera.apply_scene(scene)
            old,new=self.selection,proposal.selection
            # A YOLO<->ROI change on the same SIM session, scene and motion
            # backend does not move the camera: keep the last qualified pose
            # (its freshness bound still applies) instead of withholding video
            # until a new-epoch pose arrives (~100 ms gap at every processing
            # switch, study18/19). Any other change resets as before.
            keep_pose=(old is not None and self.token is not None and self.last_pose is not None
                and self.token.source_session==command.token.source_session and scene is None
                and old.source==new.source=='sim'
                and (old.scene,old.backend,old.execution)==(new.scene,new.backend,new.execution))
            self.selection=proposal.selection
            if self.token is None or self.token.source_session!=command.token.source_session:
                self.score_handler=None
                self.last_score_epoch=-1
            self.token=command.token
            self.committed_request=command.request_id
            self.render_inhibited=False
            self.prepared=None
            self.last_rendered_frame=None
            if keep_pose:
                self.pose_reason='processing change; previous pose retained'
            else:
                self.last_pose=None
                self.last_pose_ns=-1
                self.last_pose_received_ns=None
                self.pose_samples.clear()
                self.pose_reason='waiting for current-epoch pose'
            self.score_frames.clear();self.last_feedback_frame=-1;self.last_feedback_ns=None
            if self.selection.backend=='disabled':
                self.camera.apply_cam_state(pan=0.,tilt=0.,pan_rate=0.,tilt_rate=0.)
        elif command.phase=='abort':
            if self.prepared is not None and self.prepared[0].request_id==command.request_id:self.prepared=None
            if self.committed_request==command.request_id:
                self.render_inhibited=True
                self.pose_reason='committed render aborted'
        elif command.phase=='stop':
            self.render_inhibited=True
            self.pose_reason='renderer stopped'
        elif command.phase!='status':
            raise ValueError('renderer cannot grant motion permission')
        reply=dict(ok=True,owner='renderer',pid=os.getpid(),phase=command.phase,
            request_id=command.request_id,token=None if self.token is None else self.token.model_dump(),
            selection=None if self.selection is None else self.selection.model_dump(),
            prepared=None if self.prepared is None else self.prepared[0].token.model_dump(),
            frames=self.frame_ids.frames_sent,scene_generation=self.camera.scene_generation,
            pose_reason=self.pose_reason,local_plant=False,video_holds=dict(self.video_holds),
            pose_delay_ns=self.current_pose_delay_ns(),
            render_inhibited=self.render_inhibited,
            planner_evidence=getattr(self.camera,"planner_evidence_status",lambda:None)(),
            uplink_encoder=None if self.encoder_status is None else dict(self.encoder_status),
            startup_warmup=self.startup_warmup,loop_timing=dict(self.loop_timing),
            # Loopback-only scoring for tools.swarm_intent_trial (per-intent outcomes).
            swarm_stats=(self.camera.get_planner_eval_stats() if self.selection is not None
                         and self.selection.scene=='swarm' else None),
            uplink_headers=None if self.header_sender_status is None else dict(self.header_sender_status))
        if self.real_capable:
            reply['use_jetson_cam_state']=self.selection is not None and self.selection.backend=='real'
        if command.phase!='status':
            self.receipts[key]=(command,reply)
            while len(self.receipts)>128:self.receipts.popitem(last=False)
        return reply

    def clear_score(self,raw):
        if (self.token is None or self.selection.source!='sim' or self.selection.scene!='swarm'
                or self.selection.backend!='simulated' or not self.camera.planner_eval_enabled()):
            return dict(type='SimScoreResetReply',ok=False,message='score reset requires software Swarm scene')
        if self.score_handler is None:
            self.score_handler=ScoreResetHandler(self.token.source_session,self.camera)
        reply=self.score_handler.handle(raw)
        if reply.get('ok') and reply['epoch']>self.last_score_epoch:
            self.last_score_epoch=reply['epoch']
            self.score_frames.clear();self.last_feedback_frame=-1;self.last_feedback_ns=None
        return reply

    def scene_telemetry(self,frame_id,source_time_ns):
        """Called for an actual rendered frame, not on a status/relay timer."""
        from common.runtime_telemetry import RuntimeSceneTelemetry
        from common.sim_score import SwarmScore
        if (self.token is None or self.selection.source!='sim'
                or (frame_id,source_time_ns)!=self.last_rendered_frame):return None
        score=None
        if self.selection.scene=='swarm':
            stats=self.camera.get_planner_eval_stats()
            if stats is not None:
                score=SwarmScore.model_validate({key:value for key,value in stats.items()
                    if key not in ('breach_radius_m','outcomes')})
        return RuntimeSceneTelemetry(token=self.token,frame_id=frame_id,source_time_ns=source_time_ns,
            scene=self.selection.scene,score=score)

    def seed_truth(self,frame_id,source_time_ns):
        """The target boxes on the frame just rendered, for a test's seed and scoring only.

        Published on a loopback-only channel to tools.roi_live_trial, which
        places one jittered seed box from it (the operator's eye) and scores
        the live error, and to tools.swarm_track_probe, which scores track
        retention per Swarm drone (``ids``). It never reaches the Jetson or a
        tracker update.
        """
        if (self.token is None or self.selection is None or self.selection.source!='sim'
                or self.selection.scene not in ('single','fast','swarm')
                or (frame_id,source_time_ns)!=self.last_rendered_frame):return None
        snapshot=self.camera.build_ground_truth_snapshot(frame_id,source_time_ns)
        pose=self.camera.get_pose()
        # scene_frame and pose re-render this exact image offline (tools/roi_bench.py render --from-trace).
        return dict(type='sim_seed_truth_v1',source_session=self.token.source_session,frame_id=frame_id,
            source_time_ns=source_time_ns,scene=self.selection.scene,scene_frame=self.camera._frame_id,
            pose=[pose['pan'],pose['tilt']],boxes=[[t.box.x,t.box.y,t.box.w,t.box.h] for t in snapshot.tracks],
            ids=[t.track_id for t in snapshot.tracks])

    def feedback(self,envelope,*,now_ns):
        """Read-only visual results enter scoring only, never mount control."""
        frame=envelope.snapshot.frame
        cached=self.score_frames.get(frame.frame_id)
        if (envelope.token!=self.token or self.selection.source!='sim' or self.selection.scene!='swarm'
                or not frame.source_identity_verified or frame.source_clock_domain!='pc_monotonic'
                or cached is None or cached[0]!=frame.source_time_ns
                or not 0<=now_ns-frame.source_time_ns<=250_000_000
                or frame.frame_id<=self.last_feedback_frame):return False
        reset=self.last_feedback_ns is not None and frame.source_time_ns-self.last_feedback_ns>100_000_000
        self.last_feedback_frame=frame.frame_id;self.last_feedback_ns=frame.source_time_ns
        return self.camera.apply_score_sample(envelope.snapshot,cached[1],reset_dwell=reset)

    def pose(self,pose,*,now_ns,received_ns=None):
        """Qualify one pose; ``received_ns`` is its socket receipt (default ``now_ns``)."""
        received_ns=now_ns if received_ns is None else received_ns
        if self.render_inhibited or pose.token!=self.token:return False
        try:pose_age_bounds(pose,pc_now_ns=now_ns,received_pc_ns=received_ns)
        except ValueError as exc:
            self.pose_reason=str(exc)
            return False
        state=pose.state
        if pose.token.backend=='real' and state.hardware_available is not True:
            self.pose_reason='physical feedback unavailable';return False
        sampled=min(state.pan_sample_monotonic_ns,state.tilt_sample_monotonic_ns)
        if sampled<=self.last_pose_ns:return False
        if state.state_monotonic_ns is None or state.state_monotonic_ns<sampled:return False
        self.last_pose_ns=sampled
        self.last_pose_received_ns=received_ns
        self.last_pose=pose
        # This host's time of the sample: receipt minus the exact Jetson-clock
        # interval from sample to publication; only LAN delay (~1 ms) remains.
        local_ns=received_ns-(state.state_monotonic_ns-sampled)
        if not self.pose_samples or local_ns>self.pose_samples[-1][0]:
            self.pose_samples.append((local_ns,float(state.pan),float(state.tilt)))
        self.pose_reason='qualified'
        return True

    def current_pose_delay_ns(self):
        real=self.selection is not None and self.selection.backend=='real'
        # A calculated render pose (every 5 ms, jetson.motion.render_model) needs only the software-SIM delay.
        modelled=self.last_pose is not None and self.last_pose.modelled
        return self.hil_pose_delay_ns if real and not modelled else self.pose_delay_ns

    def pose_at(self,t_ns):
        """(pan, tilt, pan_rate, tilt_rate) between the two samples around ``t_ns``; None if not bracketed."""
        samples=self.pose_samples
        if len(samples)<2 or not samples[0][0]<=t_ns<=samples[-1][0]:return None
        later=samples[-1]
        for earlier in reversed(samples):  # the frame instant is near the newest samples
            if earlier[0]<=t_ns:break
            later=earlier
        (t0,pan0,tilt0),(t1,pan1,tilt1)=earlier,later
        if t1==t0:return pan0,tilt0,0.,0.
        dt=(t1-t0)/1e9
        dpan=math.atan2(math.sin(pan1-pan0),math.cos(pan1-pan0))
        f=(t_ns-t0)/(t1-t0)
        return pan0+f*dpan,tilt0+f*(tilt1-tilt0),dpan/dt,(tilt1-tilt0)/dt

    def frame(self,*,now_ns):
        if self.render_inhibited or self.selection is None or self.selection.source!='sim':return None
        # The frame shows, and is stamped with, an instant pose_delay ago.
        source_ns=now_ns-self.current_pose_delay_ns()
        if self.selection.backend!='disabled':
            if self.last_pose is None:
                self.video_holds['pose unavailable']+=1
                return None
            try:pose_age_bounds(self.last_pose,pc_now_ns=now_ns,received_pc_ns=self.last_pose_received_ns)
            except ValueError as exc:
                self.pose_reason=str(exc)
                self.video_holds[self.pose_reason]+=1
                return None
            pose=self.pose_at(source_ns)
            if pose is None:
                self.video_holds['pose not bracketing frame time']+=1
                return None
            pan,tilt,pan_rate,tilt_rate=pose
            self.camera.apply_cam_state(pan=pan,tilt=tilt,pan_rate=pan_rate,tilt_rate=tilt_rate)
        if source_ns<=self.last_source_ns:
            self.video_holds['source time not advanced']+=1
            return None
        ok,image=self.camera.next_frame()
        if not ok:raise RuntimeError('renderer failed')
        self.last_source_ns=source_ns
        frame_id=self.frame_ids.next()
        self.last_rendered_frame=(frame_id,source_ns)
        if self.selection.scene=='swarm':
            activity=None if self.last_pose is None else self.last_pose.state.control_activity
            applied=(activity is not None and activity.applied and activity.mode=='live'
                and activity.reason in ('tracking','coasting'))
            if applied:
                try:mapped_age_bounds((activity.created_monotonic_ns,),self.last_pose.clock_mapping,
                    pc_now_ns=now_ns,max_age_ns=50_000_000,received_pc_ns=self.last_pose_received_ns)
                except ValueError:applied=False
            self.score_frames[frame_id]=(source_ns,self.camera.capture_score_sample(tracking_applied=applied))
            while len(self.score_frames)>256:self.score_frames.popitem(last=False)
        return frame_id,source_ns,image
