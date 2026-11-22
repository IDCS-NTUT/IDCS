"""Permanent live graph policy; exercise builders and dynamic ROI transitions."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from common.live_queue_policy import assert_live_queue_policy
from common.return_rtp import receiver_head,sender_tail
from common.uplink_rtp import uplink_receiver_head
from jetson.deepstream.pipeline import _pipeline_description
from jetson.deepstream.resident_roi import ResidentRoiPipeline

ROOT=Path(__file__).resolve().parents[1]


def function(path,name,namespace):
    tree=ast.parse((ROOT/path).read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


@pytest.mark.parametrize('resident',[False,True])
@pytest.mark.parametrize('newest',[False,True])
@pytest.mark.parametrize('camera',[False,True])
@pytest.mark.parametrize('roi',[False,True])
def test_every_live_deepstream_variant(resident,newest,camera,roi):
    if newest and not resident:return
    text=_pipeline_description(input_file=None,live_argus=camera,rtp_input_port=5000,
        argus_sensor_id=0,argus_sensor_mode=2,argus_width=1280,argus_height=720,
        argus_fps=60,nvinfer_config=Path('fixture.txt'),paced=False,tracker='nvdcf',
        gpu_osd=True,return_h264=True,return_udp_host='127.0.0.1',return_udp_port=5002,
        return_h264_file=None,seamless_roi=roi,resident_sources=resident,
        resident_no_camera=not camera,resident_sim_decoded_queue_buffers=1,
        resident_newest_frame=newest)
    assert_live_queue_policy(text)
    for name in (('rtp_packets','return_wire') if resident or not camera else ('return_wire',)):
        assert f'idcsresyncqueue name={name} mode=rtp' in text
    assert 'queue name=latest_tracker' in text and 'queue name=latest_infer' in text


def test_pc_uplink_and_pc_pi_return_builders_use_permanent_contract():
    from pc.video_writer import build_uplink_pipeline,ENCODER_CANDIDATES
    for encoder in ENCODER_CANDIDATES:
        text=build_uplink_pipeline(w=1280,h=720,fps=60,br=8000,host='127.0.0.1',port=5000,
            pre_encode_caps=encoder['pre_encode_caps'],encoder_chain=encoder['encoder_chain'])
        assert_live_queue_policy(text)
        assert 'idcsresyncqueue name=uplink_send mode=au' in text
    pc=function(Path('pc/ui.py'),'return_pipeline_description',{})
    pi=function(Path('rpi/display/video.py'),'receiver_description',dict(receiver_head=receiver_head))
    assert_live_queue_policy(pc(5002,20,'avdec_h264 name=return_decoder max-threads=1'))
    assert_live_queue_policy(pi(port=5002,jitter_ms=20))
    for feedback in (None,'127.0.0.1'):
        assert 'idcsresyncqueue name=return_packets mode=rtp' in receiver_head(5002,20,feedback_host=feedback)
    assert 'port=5001' in uplink_receiver_head(5000,feedback_host='127.0.0.1')


@pytest.mark.parametrize('newest',[False,True])
@pytest.mark.parametrize('latest',[False,True])
@pytest.mark.parametrize('mode',['yolo','roi'])
def test_no_processing_transition_restores_blocking_roi_queue(newest,latest,mode):
    calls=[]
    p=ResidentRoiPipeline.__new__(ResidentRoiPipeline)
    p.newest_frame=newest;p.yolo_latest=latest
    p.owner=NS(set_property=lambda key,value:calls.append((key,value)))
    p.queue_policy(mode)
    assert dict(calls)=={'max-size-buffers':1,'leaky':2}


@pytest.mark.parametrize('bad',[
    'queue max-size-buffers=1 ! fakesink',
    'queue max-size-buffers=2 leaky=downstream ! fakesink',
    'queue max-size-buffers=10 leaky=downstream ! fakesink',
    'appsrc block=false ! fakesink',
    'avdec_h264 ! videoconvert ! queue max-size-buffers=1 leaky=downstream ! fakesink'])
def test_guard_rejects_nonleaky_or_unprotected_live_admission(bad):
    with pytest.raises(AssertionError):assert_live_queue_policy(bad)


def test_live_source_literals_cannot_add_an_unaudited_blocking_queue():
    paths=('pc/video_writer.py','pc/ui.py','common/uplink_rtp.py','common/return_rtp.py',
           'jetson/deepstream/pipeline.py','jetson/deepstream/resident_ingest.py',
           'jetson/visual_lock/live_trial.py','rpi/display/video.py')
    import re
    replay=('demux.video_0 ! queue max-size-buffers=2 ! h264parse ! ',
            'queue name=source_queue max-size-buffers=2 ! mux.sink_0 ')
    for path in paths:
        tree=ast.parse((ROOT/path).read_text())
        offpath=set()
        if path=='pc/video_writer.py':
            branch=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CAPTURE_BRANCH' for t in n.targets))
            offpath={id(n) for n in ast.walk(branch)}
        if path=='jetson/deepstream/pipeline.py':
            source_if=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                and isinstance(n.test,ast.Name) and n.test.id=='live_argus')
            # The explicit input-file replay else branch has separate FIFO rules.
            for statement in source_if.orelse[0].orelse:
                offpath.update(id(n) for n in ast.walk(statement))
        if path=='jetson/deepstream/pipeline.py':
            for branch in ast.walk(tree):
                if (isinstance(branch,ast.If) and isinstance(branch.test,ast.Compare)
                    and isinstance(branch.test.left,ast.Name) and branch.test.left.id=='input_file'
                    and any(isinstance(op,ast.IsNot) for op in branch.test.ops)):
                    for statement in branch.body:offpath.update(id(n) for n in ast.walk(statement))
        for call in ast.walk(tree):
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                and isinstance(call.func.value,ast.Name) and call.func.value.id=='re'
                and call.func.attr in ('sub','subn')):
                offpath.update(id(n) for n in ast.walk(call.args[0]))
        for node in ast.walk(tree):
            if not isinstance(node,ast.Constant) or not isinstance(node.value,str) or id(node) in offpath:continue
            if id(node) in offpath:continue
            for queue in re.finditer(r'(?<![\w])queue\s+(?=[\w-]+=)([^!)]*)',node.value):
                props=queue.group(1)
                assert 'leaky=downstream' in props and re.search(r'max-size-buffers=1(?:\s|$)',props),(path,node.lineno,queue.group(0))
    # Dynamic construction must set the equivalent GObject properties.
    tree=ast.parse((ROOT/'jetson/deepstream/roi_pipeline.py').read_text())
    activate=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='activate')
    sets={tuple(a.value for a in n.args) for n in ast.walk(activate)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='set_property'
        and all(isinstance(a,ast.Constant) for a in n.args)}
    assert ('leaky',2) in sets and ('max-size-buffers',1) in sets


def test_encoded_gst_queue_is_forbidden_even_if_it_would_be_leaky():
    with pytest.raises(AssertionError,match='encoded hop'):
        assert_live_queue_policy('h264parse ! queue max-size-buffers=1 leaky=downstream ! rtph264pay')


@pytest.mark.parametrize('source',['camera','sim'])
@pytest.mark.parametrize('overlay',[False,True])
def test_isolated_live_roi_tool_uses_the_same_encoded_and_raw_policy(source,overlay):
    from jetson.visual_lock.live_trial import pipeline_description
    text=pipeline_description(5000,['127.0.0.1'],5002,60,source=source,overlay_queue=overlay)
    assert_live_queue_policy(text)
    if source=='sim':assert 'idcsresyncqueue name=rtp_packets mode=rtp' in text


def test_new_video_queue_factories_require_explicit_policy_coverage():
    import re
    approved={'pc/video_writer.py','pc/ui.py','common/uplink_rtp.py','common/return_rtp.py',
        'jetson/deepstream/pipeline.py','jetson/deepstream/resident_ingest.py',
        'jetson/deepstream/roi_pipeline.py','jetson/visual_lock/live_trial.py',
        'rpi/display/video.py','rpi/display/recording.py',
        # Bench-only latency measurement: keeps every frame (see the policy test below).
        'jetson/tools/imu_frame_latency.py'}
    for directory in ('pc','jetson','rpi','common'):
        for path in (ROOT/directory).rglob('*.py'):
            tree=ast.parse(path.read_text())
            for node in ast.walk(tree):
                literal=(isinstance(node,ast.Constant) and isinstance(node.value,str)
                    and re.search(r'(?<![\w])(?:queue|queue2|multiqueue|appsrc|appsink)\s+(?=[\w-]+=)',node.value))
                factory=(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                    and node.func.attr=='make' and node.args and isinstance(node.args[0],ast.Constant)
                    and node.args[0].value in ('queue','queue2','multiqueue','appsrc','appsink'))
                if literal or factory:
                    assert path.relative_to(ROOT).as_posix() in approved,(path,node.lineno)


def test_file_replay_keeps_its_deterministic_fifo_policy(tmp_path):
    text=_pipeline_description(input_file=tmp_path/'fixture.mp4',live_argus=False,rtp_input_port=None,
        argus_sensor_id=0,argus_sensor_mode=2,argus_width=1280,argus_height=720,argus_fps=60,
        nvinfer_config=Path('fixture.txt'),paced=False,tracker='nvdcf',gpu_osd=True,
        return_h264=True,return_udp_host=None,return_udp_port=None,return_h264_file=None,seamless_roi=True)
    assert 'latest_infer' not in text and 'latest_tracker' not in text and 'return_raw' not in text
    assert 'queue name=roi_owner max-size-buffers=2' in text


def test_imu_latency_tool_appsink_keeps_every_frame_bounded():
    """Bench latency measurement (not a live path): no dropped frames (gaps would corrupt the motion
    signal), bounded at 8 buffers, not clock-synced (arrival time is what is measured)."""
    text=(ROOT/'jetson/tools/imu_frame_latency.py').read_text()
    assert 'appsink name=sink emit-signals=true max-buffers=8 drop=false sync=false' in text
