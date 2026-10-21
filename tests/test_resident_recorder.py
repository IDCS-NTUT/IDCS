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


def test_stale_recording_commands_cannot_modify_active_session(tmp_path):
    recorder=owner(tmp_path)
    recorder.command(RecordingCommand(request_id='a',on=True,expected_revision=0))
    with pytest.raises(ValueError,match='revision'):
        recorder.command(RecordingCommand(request_id='b',on=False,expected_revision=0))
    with pytest.raises(ValueError,match='body mismatch'):
        recorder.command(RecordingCommand(request_id='a',on=False,expected_revision=1))
    assert recorder.status()['recording']
    recorder.close()
