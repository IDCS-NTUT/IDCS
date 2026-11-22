from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from jetson.deepstream.source_branches import NativeSourceBranches


def setup():
    camera,sim,selector=Mock(),Mock(),Mock()
    pipeline=NS(get_by_name=lambda key:dict(camera_ingest=camera,sim_ingest=sim,source_selector=selector).get(key),current_state='playing')
    gst=NS(State=NS(PLAYING='playing',NULL='null'),StateChangeReturn=NS(FAILURE='failure'),
        MessageType=NS(ERROR='error',EOS='eos'),PadProbeType=NS(EVENT_DOWNSTREAM='event'),
        EventType=NS(EOS='eos'),PadProbeReturn=NS(DROP='drop',OK='ok'))
    fault=Mock();owner=NativeSourceBranches(pipeline,gst,on_fault=fault)
    return owner,camera,sim,fault


def message(branch,kind='error'):
    return NS(type=kind,src=NS(has_as_ancestor=lambda parent:parent is branch),
        parse_error=lambda:('injected error','details'))


def test_locked_startup_failure_is_local_and_does_not_prevent_other_input():
    owner,camera,sim,fault=setup()
    camera.set_locked_state.assert_called_once_with(True)
    sim.set_locked_state.assert_called_once_with(True)
    camera.set_state.return_value='failure'
    owner.start()
    sim.set_state.assert_called_once_with('playing')
    assert set(owner.status()['faults'])=={'camera'}
    fault.assert_called_once_with('camera','input branch PLAYING failed')
    with pytest.raises(RuntimeError):owner.start()


def test_input_error_quarantines_only_its_bin_and_shared_error_stays_fatal():
    owner,camera,sim,fault=setup();owner.start()
    assert owner.handle_message(message(camera))
    camera.set_state.assert_called_once_with('playing')
    sim.set_state.assert_called_once_with('playing')
    assert not owner.handle_message(message(object()))
    assert not owner.handle_message(message(camera,'warning'))
    assert owner.status()['faults']=={'camera':'injected error: details'}
    fault.assert_called_once_with('camera','injected error: details')
    with pytest.raises(RuntimeError,match='stop shared selector'):owner.close()
    owner.pipeline.current_state='null';owner.close()
    camera.set_state.assert_called_with('null')
    sim.set_state.assert_called_with('null')
    assert owner.status()['closed']


def test_native_bin_eos_is_unavailable_not_a_shared_pipeline_eos():
    owner,camera,sim,fault=setup()
    assert owner.handle_message(message(sim,'eos'))
    assert owner.status()['faults']=={'sim':'input branch EOS'}
    assert not camera.set_state.called


def test_input_eos_is_dropped_before_it_can_retire_shared_mux():
    owner,camera,sim,fault=setup()
    assert owner._event(None,NS(get_event=lambda:NS(type='eos')),'camera')=='drop'
    fault.assert_called_once_with('camera','input branch EOS')
    assert owner._event(None,NS(get_event=lambda:NS(type='caps')),'sim')=='ok'
    assert not camera.set_state.called and not sim.set_state.called


def test_missing_bins_refuse_isolation_not_silent_global_error_suppression():
    with pytest.raises(ValueError,match='bins missing'):
        NativeSourceBranches(NS(get_by_name=lambda name:None),None,on_fault=Mock())


def test_native_canary_cannot_require_camera_to_prove_camera_absence():
    from tools.verify_resident_pipeline import canary_phases
    assert canary_phases(True,True)==tuple(('sim',mode) for mode in ('yolo','roi','yolo','roi','yolo'))
    assert {source for source,mode in canary_phases(True)}=={'sim','camera'}
    with pytest.raises(ValueError,match='PC RTP'):canary_phases(False,True)


def test_whole_graph_shutdown_releases_startup_locks_before_parent_null():
    owner,camera,sim,fault=setup()
    owner.prepare_shutdown()
    camera.set_locked_state.assert_called_with(False)
    sim.set_locked_state.assert_called_with(False)
    assert owner.status()['closed']
    # No individual NULL transition against the still-live selector.
    assert not camera.set_state.called and not sim.set_state.called
    with pytest.raises(RuntimeError,match='already started/closed'):
        owner.start()
