"""Resident renderer session. No PID, plant integration or motor interface.

One SimCamera/context serves all scenes. Only epoch-matching, clock-qualified
Jetson pose may move it. SIM truth remains available solely through the existing
camera's explicit scoring/test APIs, never an operational controller input.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import os

from common.source_frame_ids import SourceFrameIds
from common.sim_score import ScoreResetHandler


def pose_age_bounds(pose, *, pc_now_ns):
    mapping=pose.clock_mapping
    if mapping is None:raise ValueError('pose clock mapping unavailable')
    origin=mapping.observed_jetson_ns
    samples=(pose.state.pan_sample_monotonic_ns,pose.state.tilt_sample_monotonic_ns)
    fraction=mapping.max_drift_ppm/1e6
    span=max(abs(pc_now_ns-origin-mapping.offset_min_ns),
        abs(pc_now_ns-origin-mapping.offset_max_ns),*(abs(t-origin) for t in samples))
    drift=math.ceil(span*fraction/(1-fraction))
    earliest_origin=origin+mapping.offset_min_ns-drift
    latest_origin=origin+mapping.offset_max_ns+drift
    if pc_now_ns<latest_origin or pc_now_ns-earliest_origin>150_000_000:
        raise ValueError('pose clock mapping stale/future')
    earliest=min(samples)+mapping.offset_min_ns-drift
    latest=max(samples)+mapping.offset_max_ns+drift
    if latest>pc_now_ns or pc_now_ns-earliest>100_000_000:
        raise ValueError('pose samples stale/future')
    return pc_now_ns-latest,pc_now_ns-earliest


class ResidentSimRenderer:
    def __init__(self,camera,scenes):
        if camera.get_plant_model_info()['mode']!='ideal':
            raise ValueError('resident renderer must not own a motion plant')
        self.camera=camera
        self.scenes=scenes
        self.token=None
        self.selection=None
        self.prepared=None
        self.receipts=OrderedDict()
        self.frame_ids=SourceFrameIds()
        self.last_pose=None
        self.last_pose_ns=-1
        self.last_source_ns=-1
        self.pose_reason='pose unavailable'
        self.score_handler=None

    def handle(self,command,*,now_ns):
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
            self.selection=proposal.selection
            if self.token is None or self.token.source_session!=command.token.source_session:
                self.score_handler=None
            self.token=command.token
            self.prepared=None
            self.last_pose=None
            self.last_pose_ns=-1
            self.pose_reason='waiting for current-epoch pose'
            if self.selection.backend=='disabled':
                self.camera.apply_cam_state(pan=0.,tilt=0.,pan_rate=0.,tilt_rate=0.)
        elif command.phase=='abort':
            if self.prepared is not None and self.prepared[0].request_id==command.request_id:self.prepared=None
        elif command.phase not in ('status','stop'):
            raise ValueError('renderer cannot grant motion permission')
        reply=dict(ok=True,owner='renderer',pid=os.getpid(),phase=command.phase,
            request_id=command.request_id,token=None if self.token is None else self.token.model_dump(),
            prepared=None if self.prepared is None else self.prepared[0].token.model_dump(),
            frames=self.frame_ids.frames_sent,scene_generation=self.camera.scene_generation,
            pose_reason=self.pose_reason,local_plant=False)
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
        return self.score_handler.handle(raw)

    def pose(self,pose,*,now_ns):
        if pose.token!=self.token:return False
        try:pose_age_bounds(pose,pc_now_ns=now_ns)
        except ValueError as exc:
            self.pose_reason=str(exc)
            return False
        sampled=min(pose.state.pan_sample_monotonic_ns,pose.state.tilt_sample_monotonic_ns)
        if sampled<=self.last_pose_ns:return False
        self.last_pose_ns=sampled
        self.last_pose=pose
        state=pose.state
        self.camera.apply_cam_state(pan=state.pan,tilt=state.tilt,
            pan_rate=state.pan_rate,tilt_rate=state.tilt_rate)
        self.pose_reason='qualified'
        return True

    def frame(self,*,now_ns):
        if self.selection is None or self.selection.source!='sim':return None
        if self.selection.backend!='disabled':
            if self.last_pose is None:return None
            try:pose_age_bounds(self.last_pose,pc_now_ns=now_ns)
            except ValueError as exc:
                self.pose_reason=str(exc)
                return None
        if now_ns<=self.last_source_ns:raise ValueError('render source clock did not advance')
        ok,image=self.camera.next_frame()
        if not ok:raise RuntimeError('renderer failed')
        self.last_source_ns=now_ns
        return self.frame_ids.next(),now_ns,image
