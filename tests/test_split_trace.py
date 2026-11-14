import json
import threading
from types import SimpleNamespace

import pytest

from jetson.deepstream.frame_trace import FrameTrace
from jetson.deepstream.split_trace import metadata_scope, nal_types
from jetson.deepstream.runtime import _frame_trace_split


def test_metadata_startup_without_selection_keeps_callback_and_lock_working(tmp_path, monkeypatch):
    from jetson.deepstream import pipeline

    trace = FrameTrace(tmp_path / 'startup-trace', max_frames=100, queue_size=32)
    owner = SimpleNamespace(stats=SimpleNamespace(frame_trace=trace, split_trace=True),
        session=SimpleNamespace(selection=None, applying=False, fault=None),
        metadata_lock=threading.RLock())
    owner.stats.resident_ingest = owner
    calls = []
    def metadata_impl(pad, info, data):
        assert owner.metadata_lock._is_owned()
        calls.append('metadata/config tick')
        return 'ok'
    monkeypatch.setattr(pipeline, '_metadata_probe_impl', metadata_impl)
    try:
        result = pipeline._metadata_probe(None, SimpleNamespace(get_buffer=lambda: None),
            (None, owner.stats))
        assert result == 'ok' and calls == ['metadata/config tick']
        # The first source reset also runs before session.selection is bound.
        with metadata_scope(owner, 'source_reset'):
            assert owner.metadata_lock._is_owned()
        assert owner._trace_metadata_holder is None
    finally:
        trace.close()
    rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
    events = [r for r in rows if r['type'].startswith('metadata_lock_')]
    assert [r['type'] for r in events] == [
        'metadata_lock_wait', 'metadata_lock_acquire', 'metadata_lock_release'] * 2
    assert all(r['source'] is None for r in events)


def test_waiter_records_actual_holder_and_release_on_exception(tmp_path):
    trace = FrameTrace(tmp_path / 'trace', max_frames=100, queue_size=32)
    owner = SimpleNamespace(stats=SimpleNamespace(frame_trace=trace, split_trace=True),
        session=SimpleNamespace(selection=SimpleNamespace(source='sim')),
        metadata_lock=threading.RLock())
    entered = threading.Event()
    done = threading.Event()
    def waiter():
        entered.set()
        with metadata_scope(owner, 'metadata_probe', pts_ns=7):
            done.set()
    with metadata_scope(owner, 'source_reset'):
        worker = threading.Thread(target=waiter)
        worker.start()
        assert entered.wait(2)
        # Wait deterministically for the emitted wait event, without assuming
        # that the worker acquires the mutex when scheduled.
        import time
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if trace.path.exists() and 'metadata_lock_wait' in trace.path.read_text() and 'metadata_probe' in trace.path.read_text():
                break
            time.sleep(.001)
        assert not done.is_set()
    worker.join(2)
    assert done.is_set() and not worker.is_alive()
    with pytest.raises(ValueError):
        with metadata_scope(owner, 'throwing'):
            raise ValueError('fixture')
    assert owner._trace_metadata_holder is None
    trace.close()
    rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
    wait = next(r for r in rows if r.get('type') == 'metadata_lock_wait' and r['callback'] == 'metadata_probe')
    acquired = next(r for r in rows if r.get('type') == 'metadata_lock_acquire' and r['callback'] == 'metadata_probe')
    release = next(r for r in rows if r.get('type') == 'metadata_lock_release' and r['callback'] == 'source_reset')
    assert wait['holder']['callback'] == 'source_reset'
    assert wait['pts_ns'] == 7 and wait['source'] == 'sim'
    assert wait['monotonic_ns'] < release['monotonic_ns'] < acquired['monotonic_ns']


def test_split_opt_in_and_nal_headers_only():
    assert not _frame_trace_split({})
    assert _frame_trace_split({'frame_trace': {'enabled': True, 'split': True}})
    with pytest.raises(ValueError):
        _frame_trace_split({'frame_trace': {'split': True}})
    with pytest.raises(ValueError):
        _frame_trace_split({'frame_trace': {'enabled': True, 'split': 1}})
    assert nal_types(b'\0\0\0\1\x67abc\0\0\1\x68def\0\0\0\1\x65ghi') == [7, 8, 5]


def test_nal_header_search_handles_long_payload_and_incomplete_start_codes():
    payload=b'\x12'*300_000
    assert nal_types(b'\0\0\1\x67'+payload+b'\0\0\0\1\x68'+payload+b'\0\0\1')==[7,8]
    assert nal_types(b'\0\0\1\0\0\1\x65')==[0]
    assert nal_types(b'\0\0')==[]
