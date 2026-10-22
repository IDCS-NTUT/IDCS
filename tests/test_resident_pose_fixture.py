"""Pure geometry/owner-fence checks before any native loop canary."""
from types import SimpleNamespace
import math

import pytest

from tools.resident_pose_fixture import projected_box,target_angles,seed_box


def geometry():
    return SimpleNamespace(width=1280,height=720,cx_px=640.,cy_px=360.,
        fx_px=600.,fy_px=500.,yaw_sign=1.,pitch_sign=1.)


def test_exact_camera_alignment_centres_the_texture_without_a_second_integrator():
    control=geometry();yaw,pitch=target_angles(60)
    x,y,w,h=projected_box(60,control,yaw,pitch)
    assert (x+w/2,y+h/2)==pytest.approx((.5,.5))
    assert (w*1280,h*720)==pytest.approx((80,100))


def test_image_error_matches_existing_pinhole_control_geometry():
    control=geometry();yaw,pitch=target_angles(120)
    x,y,w,h=projected_box(120,control,.02,.01)
    assert math.atan(((x+w/2)*1280-640)/600)==pytest.approx(yaw-.02)
    assert math.atan(((y+h/2)*720-360)/500)==pytest.approx(pitch-.01)


def test_texture_world_motion_is_deterministic_and_independent_of_camera_motion():
    expected=target_angles(90)
    projected_box(90,geometry(),.3,.1)
    assert target_angles(90)==expected
    assert target_angles(91)!=expected


def test_seed_is_exact_integer_pixel_geometry_not_normalized_v2_coordinates():
    import uuid
    from common.visual_roi_seed import VisualRoiSeed
    from common.source_frame_ids import SourceFrameIds
    origin_ns=1_790_000_000_000_000_000
    ids=SourceFrameIds(start_time_ns=origin_ns)
    wire_id=ids.next();local_id=wire_id-origin_ns//1000
    seed=VisualRoiSeed(str(uuid.uuid4()),'test',wire_id,123,'pc_monotonic',*seed_box(local_id,geometry()))
    assert VisualRoiSeed.from_mapping(seed.as_message())==seed
    assert seed.w==80 and seed.h==100 and local_id==1


def test_fixture_guard_recognizes_actual_pose_fixture_process(tmp_path,monkeypatch):
    from tools.run_visual_lock_trial_guard import video_owners
    monkeypatch.setattr('os.getpid',lambda:111)
    monkeypatch.setattr('os.getppid',lambda:110)
    owner=tmp_path/'112';owner.mkdir()
    (owner/'cmdline').write_bytes(b'python3\0-m\0tools.resident_pose_fixture\0--duration-s\040\0')
    assert video_owners('pc',proc=tmp_path)==[dict(pid=112,module='tools.resident_pose_fixture')]


def test_native_exercise_never_starts_a_subprocess_after_gpu_initialization():
    import ast
    import inspect
    from tools.resident_pose_loop import exercise_pose_loop
    tree=ast.parse(inspect.getsource(exercise_pose_loop))
    assert not any(isinstance(node,ast.Attribute) and node.attr in ('Popen','start')
        and isinstance(node.value,ast.Name) and node.value.id in ('subprocess','prepared_owners')
        for node in ast.walk(tree))


@pytest.mark.parametrize('now,start,expected',[(10.,None,False),(9.9,10.,False),
    (10.,10.,True),(14.9,10.,True),(15.,10.,False)])
def test_fake_panel_permit_obeys_both_test_window_edges(now,start,expected):
    from tools.resident_pose_loop import automatic_window
    assert automatic_window(now,start) is expected
