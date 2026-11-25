from types import SimpleNamespace
from tools.verify_resident_ingest import inject_canary_region


def test_fixture_registers_full_detector_box_and_inference_done():
    coords=SimpleNamespace();rect=SimpleNamespace()
    obj=SimpleNamespace(rect_params=rect,detector_bbox_info=SimpleNamespace(org_bbox_coords=coords))
    registered=[]
    pyds=SimpleNamespace(nvds_acquire_obj_meta_from_pool=lambda batch:obj,
        nvds_add_obj_meta_to_frame=lambda frame,object,parent:registered.append(object))
    frame=SimpleNamespace(bInferDone=False)
    inject_canary_region(pyds,None,frame,3)
    assert frame.bInferDone and obj.class_id==3 and obj.object_id==(1<<64)-1
    assert (rect.left,rect.top,rect.width,rect.height)==(coords.left,coords.top,coords.width,coords.height)
    inject_canary_region(pyds,None,frame,None)
    assert not frame.bInferDone and registered==[obj]


def test_textured_roi_fixture_seed_is_inside_the_exact_moving_patch():
    from tools.resident_uplink_fixture import seed_geometry,target_left
    positions=set()
    for frame_id in range(1,3000,7):
        left=target_left(frame_id);x,y,w,h=seed_geometry(frame_id)
        assert left<=x and x+w<=left+100 and 280<=y and y+h<=400
        assert w>=12 and h>=12
        positions.add(left)
    assert len(positions)>100


def test_sim_decoder_outputs_without_dpb_hold(monkeypatch):
    monkeypatch.delenv('IDCS_PC_HOST_SELECTION', raising=False)  # PC shells export it; the fixture has no selection file
    # 2026-11-25: the laptop's VA H.264 (High, max_dec_frame_buffering=2) was held two frames by
    # nvv4l2decoder (34 ms vs 7.5 ms with disable-dpb); PC encoders send no B-frames.
    from jetson.deepstream.resident_ingest import resident_source_description
    text = resident_source_description('nvarguscamerasrc ! queue ! mux.sink_0 ', width=1280, height=720, port=5000)
    sim = text[text.index('name=sim_ingest'):]
    decoder = sim[sim.index('nvv4l2decoder'):sim.index('!', sim.index('nvv4l2decoder'))]
    assert 'disable-dpb=1' in decoder
