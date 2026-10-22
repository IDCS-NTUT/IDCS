from pathlib import Path
from unittest.mock import Mock

import pytest

from tools.verify_resident_startup import camera_bindings


def bindings(tmp_path):
    return dict(owner='tcp://127.0.0.1:15994',snapshots='tcp://127.0.0.1:15993',
        mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995',
        ready_file=str(tmp_path/'ready.json'),test_session='private-test')


def test_camera_bindings_are_explicit_and_private(tmp_path):
    value=bindings(tmp_path)
    assert camera_bindings(value)==value
    value['owner']='tcp://192.168.0.5:15994'
    with pytest.raises(ValueError):camera_bindings(value)
    value=bindings(tmp_path);value['hardware']=True
    with pytest.raises(ValueError):camera_bindings(value)
    value=bindings(tmp_path);value['ready_file']='relative.json'
    with pytest.raises(ValueError):camera_bindings(value)


def test_registered_return_fixture_is_explicit_boolean_and_has_matching_receipts(tmp_path):
    from tools.verify_resident_startup import registered_return_proof
    value=dict(bindings(tmp_path),registered_return=True)
    assert camera_bindings(value)==value
    value['registered_return']='true'
    with pytest.raises(ValueError):camera_bindings(value)
    route=dict(ok=True,owner='return_route',owner_session='session',peer_session='peer',sequence=1,
        receiver=dict(host='127.0.0.1',rtp_port=15997,report_port=15999),fault=None)
    proof=registered_return_proof(dict(coordinator_session='session'),dict(receipt=route,error=None),dict(return_route=route))
    assert proof['native']['receiver']['host']=='127.0.0.1'
    for change in (dict(peer_session='foreign'),dict(receiver=None),dict(owner_session='foreign')):
        with pytest.raises(AssertionError):registered_return_proof(dict(coordinator_session='session'),
            dict(receipt=route,error=None),dict(return_route=dict(route,**change)))


def test_services_fixture_owns_cpu_child_and_fresh_readiness_once(tmp_path,monkeypatch):
    import tools.resident_services_fixture as module
    child=Mock();child.poll.return_value=None;child.wait.return_value=0
    popen=Mock(return_value=child);monkeypatch.setattr(module.subprocess,'Popen',popen)
    fixture=module.CameraServicesFixture(tmp_path,owner='tcp://127.0.0.1:15994',
        snapshots='tcp://127.0.0.1:15993',mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995')
    try:
        assert popen.call_args.args[0][1:3]==['-m','tools.verify_resident_startup']
        fixture.ready(123,456)
        with pytest.raises(FileExistsError):fixture.ready(123,456)
        fixture.child_output.mkdir();(fixture.child_output/'result.json').write_text('{"passed":true}')
        assert fixture.result()=={'passed':True}
    finally:fixture.close()
    child.terminate.assert_not_called();child.wait.assert_called_once_with(3)
    assert fixture.log.closed


@pytest.mark.parametrize('exitcode',[0,-11])
def test_final_report_requires_natural_exit_and_never_triggers_termination(tmp_path,monkeypatch,exitcode):
    import tools.resident_services_fixture as module
    child=Mock();child.poll.return_value=None;child.wait.return_value=exitcode
    monkeypatch.setattr(module.subprocess,'Popen',Mock(return_value=child))
    fixture=module.CameraServicesFixture(tmp_path,owner='tcp://127.0.0.1:15994',
        snapshots='tcp://127.0.0.1:15993',mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995')
    fixture.child_output.mkdir();(fixture.child_output/'result.json').write_text('{"passed":true}')
    if exitcode:
        with pytest.raises(RuntimeError,match='exit -11'):fixture.result()
        with pytest.raises(RuntimeError,match='exit -11'):fixture.close()
    else:
        assert fixture.result()['passed'];fixture.close()
    child.terminate.assert_not_called();child.wait.assert_called_once_with(3)
    assert fixture.log.closed


def test_cancellation_without_a_final_result_still_stops_owned_child(tmp_path,monkeypatch):
    import tools.resident_services_fixture as module
    child=Mock();child.poll.return_value=None;child.wait.return_value=0
    monkeypatch.setattr(module.subprocess,'Popen',Mock(return_value=child))
    fixture=module.CameraServicesFixture(tmp_path,owner='tcp://127.0.0.1:15994',
        snapshots='tcp://127.0.0.1:15993',mode='tcp://127.0.0.1:15989',roi='tcp://127.0.0.1:15995')
    fixture.close()
    child.terminate.assert_called_once();child.wait.assert_called_once_with(15)


def test_recording_validation_requires_actual_closed_shadow_samples(tmp_path):
    import gzip
    import json
    from tests.test_resident_motion import token,command
    from tools.verify_resident_startup import validate_camera_recordings
    tok=token(backend='disabled');motion=command(tok,mode='shadow',yaw_rate_rad_s=0.,pitch_rate_rad_s=0.)
    row=dict(rx_ns=1_001_000_000,wall_ns=1,stream='intent',topic=None,msg=motion.model_dump())
    for host in ('jetson','pc'):
        folder=tmp_path/(host+'-recordings')/'fixture';folder.mkdir(parents=True)
        with gzip.open(folder/'segment-000001.jsonl.gz','wt') as stream:
            for index in range(5):
                row['msg']['intent']['sequence']=index+1;row['rx_ns']=1_001_000_000+index
                stream.write(json.dumps(row)+'\n')
    result=validate_camera_recordings(tmp_path,tok.model_dump())
    assert result['jetson']['messages']==result['pc']['messages']==5
    row['msg']['intent']['mode']='live'
    with gzip.open(tmp_path/'pc-recordings/fixture/segment-000001.jsonl.gz','wt') as stream:
        stream.write(json.dumps(row)+'\n')
    with pytest.raises(AssertionError,match='scope/authority/time'):validate_camera_recordings(tmp_path,tok.model_dump())
