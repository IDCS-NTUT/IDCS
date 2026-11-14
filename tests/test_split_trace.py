import json
import threading
from types import SimpleNamespace

import pytest

from jetson.deepstream.frame_trace import FrameTrace
from jetson.deepstream.split_trace import metadata_scope, nal_types
from jetson.deepstream.runtime import _frame_trace_split


@pytest.mark.parametrize('early', [False, True])
def test_metadata_startup_without_selection_keeps_callback_and_lock_working(tmp_path, monkeypatch, early):
    from jetson.deepstream import pipeline

    trace = FrameTrace(tmp_path / 'startup-trace', max_frames=100, queue_size=32)
    owner = SimpleNamespace(stats=SimpleNamespace(frame_trace=trace, split_trace=True),
        session=SimpleNamespace(selection=None, applying=False, fault=None),
        metadata_lock=threading.RLock())
    owner.stats.resident_ingest = owner
    calls = []
    def metadata_impl(pad, info, data, *, control_before_display=False):
        assert owner.metadata_lock._is_owned()
        assert control_before_display is early
        calls.append('metadata/config tick')
        return 'ok'
    monkeypatch.setattr(pipeline, '_metadata_probe_impl', metadata_impl)
    try:
        result = pipeline._metadata_probe(None, SimpleNamespace(get_buffer=lambda: None),
            (None, owner.stats), control_before_display=early)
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


def test_minimal_lock_ring_bounds_holder_and_exception(tmp_path):
    from jetson.deepstream.split_trace import LockTrace
    trace = LockTrace(tmp_path/'lock.jsonl', capacity=2, start_thread=False)
    owner = SimpleNamespace(stats=SimpleNamespace(lock_trace=trace, split_trace=True),
        session=SimpleNamespace(selection=None), metadata_lock=threading.RLock())
    with metadata_scope(owner, 'source_reset'):
        with pytest.raises(ValueError):
            with metadata_scope(owner, 'metadata_probe', pts_ns=123):
                raise ValueError('fixture')
    rows=list(trace.ring)
    assert len(rows)==2 and rows[0]['holder']['callback']=='source_reset'
    assert rows[0]['pts_ns']==123 and rows[0]['source'] is None
    assert rows[0]['monotonic_ns']<=rows[0]['acquired_ns']<=rows[0]['released_ns']
    assert owner._trace_metadata_holder is None
    trace.event('clock', 1);trace.event('clock', 2)
    assert len(trace.ring)==2 and trace.ring[0]['monotonic_ns']==1
    trace.close()


def test_minimal_ring_flushes_with_native_clock_without_frame_probes(tmp_path):
    from jetson.deepstream.split_trace import LockTrace
    trace=LockTrace(tmp_path/'minimal.jsonl')
    trace.event('native_clock', 1, after_ns=2)
    trace.close()
    rows=[json.loads(s) for s in trace.path.read_text().splitlines()]
    assert any(r['type']=='native_clock' and r['after_ns']==2 for r in rows)
    # Split setup must not attach measurement callbacks to native tasks.
    import inspect
    from jetson.deepstream import pipeline
    source=inspect.getsource(pipeline)
    assert 'trace_tracker_entry' not in source
    assert 'trace_tracker_input' not in source
    assert 'attach_decode_trace(pipeline' not in source


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_existing_detector_callback_records_boundary_without_changing_outcome(tmp_path, monkeypatch, enabled, failure):
    from jetson.deepstream import pipeline
    from jetson.deepstream.split_trace import LockTrace
    trace = LockTrace(tmp_path/'callbacks.jsonl', start_thread=False)
    stats = SimpleNamespace(split_trace=enabled, lock_trace=trace)
    buffer = SimpleNamespace(pts=321)
    info = SimpleNamespace(get_buffer=lambda: buffer)
    calls = []
    def original(pad, got_info, data):
        calls.append((pad, got_info.get_buffer(), data))
        if failure:
            raise ValueError('unchanged failure')
        return 'unchanged return'
    monkeypatch.setattr(pipeline, '_detector_probe_impl', original)
    data = (None, stats)
    if failure:
        with pytest.raises(ValueError, match='unchanged failure'):
            pipeline._detector_probe('pad', info, data)
    else:
        assert pipeline._detector_probe('pad', info, data) == 'unchanged return'
    assert calls == [('pad', buffer, data)]
    rows = list(trace.ring)
    assert len(rows) == int(enabled)
    if rows:
        assert rows[0]['callback'] == 'detector_metadata' and rows[0]['pts_ns'] == 321
        assert rows[0]['monotonic_ns'] <= rows[0]['released_ns']


@pytest.mark.parametrize('enabled', [False, True])
def test_camera_callback_keeps_exact_sensor_frame_and_pts(tmp_path, enabled):
    from jetson.deepstream.pipeline import _argus_sensor_probe
    from jetson.deepstream.argus_sensor_meta import SensorFrame, SensorFrameIndex
    from jetson.deepstream.split_trace import LockTrace
    trace = LockTrace(tmp_path/'camera.jsonl', start_thread=False)
    frame = SensorFrame(9, 123456789)
    buffer = SimpleNamespace(pts=22)
    reader = SimpleNamespace(read=lambda b: frame if b is buffer else None)
    index = SensorFrameIndex()
    gst = SimpleNamespace(PadProbeReturn=SimpleNamespace(OK='ok'))
    assert _argus_sensor_probe(None, SimpleNamespace(get_buffer=lambda: buffer),
        (gst, reader, index, trace if enabled else None)) == 'ok'
    assert index.pop(22) is frame
    rows = list(trace.ring)
    assert len(rows) == int(enabled)
    if rows:
        assert rows[0]['callback'] == 'camera_metadata' and rows[0]['pts_ns'] == 22


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('skipped', [False, True])
def test_gpu_guard_stays_fail_closed_with_callback_measurement(tmp_path, enabled, skipped):
    from collections import Counter
    from jetson.deepstream.roi_pipeline import RoiPipeline
    from jetson.deepstream.split_trace import LockTrace
    trace = LockTrace(tmp_path/'gpu.jsonl', start_thread=False)
    wire = RoiPipeline.__new__(RoiPipeline)
    wire.metadata_data = (None, SimpleNamespace(split_trace=enabled, lock_trace=trace))
    wire.gst = SimpleNamespace(PadProbeReturn=SimpleNamespace(OK='ok', DROP='drop'))
    wire.roi = SimpleNamespace(counts=Counter())
    wire.frames_lock = threading.Lock()
    wire.frames = {17: (None, skipped)}
    faults = []
    wire.fault = faults.append
    result = wire.gpu_entry(None, SimpleNamespace(get_buffer=lambda: SimpleNamespace(pts=17)), 'tracker')
    assert result == ('drop' if skipped else 'ok')
    assert wire.roi.counts['tracker_input_buffers'] == 1
    assert bool(faults) is skipped
    rows = list(trace.ring)
    assert len(rows) == int(enabled)
    if rows:
        assert rows[0]['callback'] == 'gpu_entry_tracker' and rows[0]['pts_ns'] == 17
