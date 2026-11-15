import json
import pytest
from tools.flight_log import iter_records
from tools.flight_recorder import RecorderConfig,StreamSpec
from tools.resident_recorder import RecordingCommand,RecordingSessions


def owner(tmp_path):
    return RecordingSessions(RecorderConfig(tmp_path/'recordings',60.,10**9,
        (StreamSpec('perception','tcp://127.0.0.1:1'),)))


def test_session_changes_do_not_replace_owner_or_overwrite_within_same_second(tmp_path):
    recorder=owner(tmp_path)
    assert not recorder.status()['recording'] and not recorder.config.root.exists()
    start=RecordingCommand(request_id='start',on=True,expected_revision=0)
    first=recorder.command(start)
    assert recorder.append('perception',None,{'frame':1},now_ns=1_000_000_000,wall_ns=1)
    stopped=recorder.command(RecordingCommand(request_id='stop',on=False,expected_revision=1))
    assert not stopped['recording']
    assert not recorder.append('perception',None,{'frame':2},now_ns=2_000_000_000,wall_ns=2)
    assert recorder.command(start)==first  # Replay cannot silently re-arm recording.
    assert not recorder.status()['recording']
    second=recorder.command(RecordingCommand(request_id='start2',on=True,expected_revision=2))
    assert first['session']!=second['session']
    recorder.append('perception',None,{'frame':3},now_ns=3_000_000_000,wall_ns=3)
    recorder.close()
    from pathlib import Path
    assert [r['msg']['frame'] for r in iter_records(Path(first['session']))]==[1]
    assert [r['msg']['frame'] for r in iter_records(Path(second['session']))]==[3]


def test_status_binds_actual_recorder_pid_and_current_query_without_starting(tmp_path):
    import os
    recorder=owner(tmp_path)
    first=recorder.command(RecordingCommand(request_id='query1'))
    second=recorder.command(RecordingCommand(request_id='query2'))
    assert first['pid']==second['pid']==os.getpid()
    assert first['request_id']=='query1' and second['request_id']=='query2'
    assert not second['recording'] and not recorder.config.root.exists()


def test_stale_recording_commands_cannot_modify_active_session(tmp_path):
    recorder=owner(tmp_path)
    recorder.command(RecordingCommand(request_id='a',on=True,expected_revision=0))
    with pytest.raises(ValueError,match='revision'):
        recorder.command(RecordingCommand(request_id='b',on=False,expected_revision=0))
    with pytest.raises(ValueError,match='body mismatch'):
        recorder.command(RecordingCommand(request_id='a',on=False,expected_revision=1))
    assert recorder.status()['recording']
    recorder.close()


def test_disk_fault_does_not_hide_revision_or_prevent_explicit_recovery(tmp_path,monkeypatch):
    recorder=owner(tmp_path)
    recorder.command(RecordingCommand(request_id='a',on=True,expected_revision=0))
    failed_session=recorder.session
    def disk_full(*args,**kwargs):raise OSError('fixture disk full')
    monkeypatch.setattr(recorder.writer,'write',disk_full)
    assert not recorder.append('perception',None,{},now_ns=1,wall_ns=1)
    status=recorder.command(RecordingCommand(request_id='query'))
    assert status['ok'] and not status['healthy'] and status['revision']==1
    assert not status['recording'] and 'disk full' in status['error']
    stopped=recorder.command(RecordingCommand(request_id='stop',on=False,expected_revision=1))
    assert stopped['ok'] and not stopped['healthy'] and not stopped['recording']
    restarted=recorder.command(RecordingCommand(request_id='restart',on=True,expected_revision=2))
    assert restarted['ok'] and restarted['healthy'] and restarted['recording']
    assert recorder.session!=failed_session and restarted['error'] is None
    assert recorder.append('perception',None,{},now_ns=2,wall_ns=2)
    recorder.close()


def test_failed_session_creation_remains_visible_and_does_not_advance_revision(tmp_path,monkeypatch):
    recorder=owner(tmp_path)
    from pathlib import Path
    original=Path.mkdir
    def fail_root(path,*args,**kwargs):
        if path==recorder.config.root:raise OSError('fixture unavailable storage')
        return original(path,*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path,'mkdir',fail_root)
        with pytest.raises(OSError):
            recorder.command(RecordingCommand(request_id='failed',on=True,expected_revision=0))
    assert not recorder.status()['healthy'] and recorder.status()['revision']==0
    assert not recorder.status()['recording']
    assert recorder.command(RecordingCommand(request_id='retry',on=True,expected_revision=0))['healthy']
    recorder.close()


@pytest.mark.parametrize('scene',['single','fast','swarm'])
def test_rendered_scene_identity_survives_recording_roundtrip(tmp_path,scene):
    from tests.test_resident_sim import renderer,commit,posed
    render=renderer();render.scenes['fast']={}
    token=commit(render,1,scene=scene)
    posed(render,token,1_000_000_000,2_010_000_000)
    frame_id,stamp,_=render.frame(now_ns=2_011_000_000)
    message=render.scene_telemetry(frame_id,stamp)
    assert message.scene==scene
    recorder=owner(tmp_path)
    recorder.command(RecordingCommand(request_id='scene-start',on=True,expected_revision=0))
    path=recorder.session
    assert recorder.append('scene',None,message.model_dump(mode='json'),now_ns=3_000_000_000,wall_ns=1)
    recorder.close()
    records=list(iter_records(path))
    assert records[0]['msg']['scene']==scene
    assert records[0]['msg']['frame_id']==frame_id
    assert records[0]['msg']['token']['source_session']==token.source_session
