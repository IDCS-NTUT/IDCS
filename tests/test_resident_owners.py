"""Resident owner contracts plus bounded, private two-process software IPC."""
from dataclasses import asdict
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import pytest
import zmq
from common.config import load_config_bundle,resolve_config_paths
from common.control import ControlConfig
from common.runtime_ipc import OwnerCommand,loopback_endpoint,permit_lease_ns
from common.runtime_state import MotionPose,RuntimeSelection,RuntimeToken
from common.runtime_telemetry import RuntimeControlTelemetry
from common.schemas import ManualControlState
from jetson.control.resident import ResidentControlProfile
from jetson.control.resident_runtime import SoftwareControllerOwner
from jetson.motion.runtime import SoftwareMotionOwner
from tools.verify_normal_camera_software import run_replay


def prepare(owner,profile=None,epoch=1):
    profile=profile or ResidentControlProfile()
    token=RuntimeToken(coordinator_session='coordinator',source_session='camera',source_generation=1,
        tracking_revision=epoch-1,backend_epoch=epoch,backend='simulated',profile_digest=profile.digest)
    command=OwnerCommand(request_id=str(uuid.uuid4()),phase='prepare',token=token,
        selection=RuntimeSelection(source='camera',backend='simulated',execution='active'),profile=asdict(profile))
    owner.handle(command,now_ns=100)
    return command


def test_prepare_does_not_activate_and_duplicate_commit_cannot_rearm():
    bridge=SoftwareMotionOwner();command=prepare(bridge)
    assert bridge.bridge.token is None
    commit=OwnerCommand(request_id=command.request_id,phase='commit',token=command.token)
    result=bridge.handle(commit,now_ns=101)
    bridge.handle(OwnerCommand(request_id='stop',phase='stop'),now_ns=102)
    assert bridge.handle(commit,now_ns=103)==result
    assert bridge.bridge.gate.stopped
    assert bridge.bridge.token.backend_epoch==1
    assert bridge.bridge.backend.kind=='simulated'


def test_controller_rejects_mismatched_profile_and_wrong_camera_clock():
    config=load_config_bundle(resolve_config_paths('configs/base')).mutable_copy()
    owner=SoftwareControllerOwner(ControlConfig.from_raw_config(config,(1280,720)))
    command=prepare(owner)
    assert owner.session is None and owner.inhibited
    bad=command.model_copy(update={'request_id':'other','profile':asdict(ResidentControlProfile(source_clock='pc_monotonic'))})
    owner.handle(OwnerCommand(request_id=command.request_id,phase='abort'),now_ns=101)
    with pytest.raises(ValueError,match='sensor-local'):owner.handle(bad,now_ns=102)
    assert owner.session is None


@pytest.mark.parametrize('endpoint',['tcp://0.0.0.0:2','tcp://192.168.0.5:3','ipc:///tmp/control'])
def test_software_control_interface_cannot_bind_physical_network(endpoint):
    with pytest.raises(ValueError,match='loopback'):loopback_endpoint(endpoint)


def test_replay_reports_pid_and_ff_without_safety_violations():
    pid=run_replay(feedforward_scale=0.)
    ff=run_replay(feedforward_scale=.5)
    assert pid['passed'] and ff['passed']
    assert pid['ticks']==ff['ticks']==600
    assert ff['tracking_error_p95_rad']<pid['tracking_error_p95_rad']
    assert ff['ff_valid_ticks']>400


def test_two_real_processes_keep_owners_across_profile_transition(tmp_path):
    # These are actual OS processes and ZMQ sockets, but all inputs and outputs
    # are private loopback fixtures. No service, camera, GPU or motor owner.
    endpoints=[]
    for _ in range(8):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));endpoints.append('tcp://127.0.0.1:'+str(sock.getsockname()[1]))
    bridge_rpc,controller_rpc,intents,pose_endpoint,panel_endpoint,source_endpoint,telemetry_endpoint,record_endpoint=endpoints
    context=zmq.Context();sockets=[];children=[];logs=[]
    root=Path(__file__).resolve().parents[1]
    def rpc(endpoint,command,seconds=3):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            sock=context.socket(zmq.REQ);sock.setsockopt(zmq.LINGER,0)
            sock.setsockopt(zmq.SNDTIMEO,300);sock.setsockopt(zmq.RCVTIMEO,300)
            sock.connect(endpoint)
            try:
                sock.send_string(command.model_dump_json());reply=sock.recv_json()
                assert reply['ok'],reply
                return reply
            except zmq.Again:pass
            finally:sock.close(0)
        raise AssertionError('owner RPC deadline '+endpoint)
    def status(endpoint,seconds=3):
        return rpc(endpoint,OwnerCommand(request_id=str(uuid.uuid4()),phase='status'),seconds)
    try:
        specifications=[('jetson.motion.runtime',['--commands',bridge_rpc,'--intents',intents,'--pose',pose_endpoint]),
            ('jetson.control.resident_runtime',['--commands',controller_rpc,'--intents',intents,'--pose',pose_endpoint,
                '--panel',panel_endpoint,'--snapshots',source_endpoint,
                '--telemetry-bind',telemetry_endpoint,'--record-bind',record_endpoint])]
        for index,(module,args) in enumerate(specifications):
            log=(tmp_path/f'owner-{index}.log').open('w',encoding='utf-8');logs.append(log)
            # 60 s is only a cap; the test terminates both owners when it is done. A fixed 9 s let the owners exit
            # mid-test on a loaded machine ('owner RPC deadline').
            children.append(subprocess.Popen([sys.executable,'-m',module,*args,'--duration-s','60'],
                cwd=root,stdout=log,stderr=subprocess.STDOUT))
        # First contact waits for process start-up (imports take > 3 s on a loaded machine); not under test.
        before=[status(bridge_rpc,20),status(controller_rpc,20)]
        source=context.socket(zmq.PUB);source.setsockopt(zmq.LINGER,0);source.bind(source_endpoint);sockets.append(source)
        panel=context.socket(zmq.PUSH);panel.setsockopt(zmq.LINGER,0);panel.connect(panel_endpoint);sockets.append(panel)
        pose=context.socket(zmq.SUB);pose.setsockopt(zmq.LINGER,0);pose.setsockopt(zmq.SUBSCRIBE,b'')
        pose.connect(pose_endpoint);sockets.append(pose)
        channels=[]
        for endpoint in (telemetry_endpoint,record_endpoint):
            subscriber=context.socket(zmq.SUB);subscriber.setsockopt(zmq.LINGER,0)
            subscriber.setsockopt(zmq.RCVHWM,32);subscriber.setsockopt(zmq.SUBSCRIBE,b'')
            subscriber.connect(endpoint);sockets.append(subscriber);channels.append(subscriber)
        telemetry_seen={index:set() for index in range(2)}
        current_pose=None;max_yaw=0.;seen=0
        for epoch in (1,2):
            profile=ResidentControlProfile(feedforward_scale=0. if epoch==1 else .5)
            token=RuntimeToken(coordinator_session='ipc-test',source_session='camera',source_generation=1,
                tracking_revision=0,backend_epoch=epoch,backend='simulated',profile_digest=profile.digest)
            request=str(uuid.uuid4())
            command=OwnerCommand(request_id=request,phase='prepare',token=token,
                selection=RuntimeSelection(source='camera',backend='simulated',execution='active'),profile=asdict(profile))
            for endpoint in (bridge_rpc,controller_rpc):rpc(endpoint,command)
            for endpoint in (bridge_rpc,controller_rpc):rpc(endpoint,OwnerCommand(request_id=request,phase='commit',token=token))
            end=time.monotonic()+.8
            frame_id=0
            while time.monotonic()<end:
                now=time.monotonic_ns();frame_id+=1
                # The production lease for a simulated backend (300 ms); a hard-coded 100 ms lapsed whenever one
                # loop iteration took longer on a loaded machine.
                rpc(bridge_rpc,OwnerCommand(request_id=str(uuid.uuid4()),phase='permit',
                    token=token,issued_ns=now,expires_ns=now+permit_lease_ns('simulated')))
                now=time.monotonic_ns()
                message=dict(type='PerceptionSnapshot',version=2,sequence=frame_id,
                    frame=dict(tracker_session='camera',frame_id=frame_id,source_time_ns=now-10_000_000,
                        received_time_ns=now-5_000_000,observed_time_ns=now-2_000_000,
                        source_clock_domain='jetson_monotonic',receive_clock_domain='jetson_monotonic',
                        observation_clock_domain='jetson_monotonic',source_identity_verified=True,width=1280,height=720),
                    tracks=[dict(track_id=1,class_id='drone',confidence=1.,missed_frames=0,
                        box=dict(x=.53,y=.44,w=.06,h=.06))],
                    selection=dict(track_id=1,source_frame_id=frame_id,applied_frame_id=frame_id,
                        selected_time_ns=now,selection_clock_domain='jetson_monotonic',policy='fixture'))
                source.send_json(dict(type='RuntimePerception',version=1,token=token.model_dump(),snapshot=message))
                panel.send_string(ManualControlState(src_ts_ms=0,source='private-test',active=False,
                    emergency=False,control_cmd_enabled=True,control_cmd_valid=True,joystick_raw=(0,0),
                    joystick_rate_cmd=(0.,0.)).model_dump_json())
                for _ in range(16):
                    try:current_pose=MotionPose.model_validate_json(pose.recv(zmq.NOBLOCK))
                    except zmq.Again:break
                    max_yaw=max(max_yaw,current_pose.state.pan)
                    assert current_pose.state.hardware_available is False
                    seen+=1
                for index,subscriber in enumerate(channels):
                    for _ in range(16):
                        try:sample=RuntimeControlTelemetry.model_validate_json(subscriber.recv(zmq.NOBLOCK))
                        except zmq.Again:break
                        if sample.token==token:
                            telemetry_seen[index].add(epoch)
                            assert sample.diagnostics.created_monotonic_ns==sample.observation.created_monotonic_ns
                            assert sample.clock_domain=='jetson_monotonic' and sample.clock_reason=='same_host'
                time.sleep(.02)
        assert seen>25 and max_yaw>.01
        after=[status(bridge_rpc),status(controller_rpc)]
        assert [item['pid'] for item in before]==[item['pid'] for item in after]
        assert all(item['token']['backend_epoch']==2 for item in after)
        assert all(epochs=={1,2} for epochs in telemetry_seen.values())
        for endpoint in (controller_rpc,bridge_rpc):rpc(endpoint,OwnerCommand(request_id='final-stop',phase='stop'))
    finally:
        for sock in sockets:sock.close(0)
        context.term()
        for child in children:
            if child.poll() is None:child.terminate()  # SIGTERM: the owners' clean shutdown path
        for child in children:
            try:child.wait(timeout=12)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        for log in logs:log.close()
    for index,child in enumerate(children):
        assert child.returncode==0,(tmp_path/f'owner-{index}.log').read_text()
