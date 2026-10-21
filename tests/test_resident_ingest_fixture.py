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
