"""CPU-only recorder contracts with real Gst EOS, sparse IDRs and faults."""
import time
from pathlib import Path

import pytest

gi = pytest.importorskip('gi')
gi.require_version('Gst', '1.0')
from gi.repository import Gst
from rpi.display.recording import ReturnRecorder

Gst.init(None)


def fixture(tmp_path, *, empty=False):
    from common.encoded_queue import register
    register()
    for factory in ['openh264enc', 'splitmuxsink', 'matroskamux', 'h264parse']:
        if Gst.ElementFactory.find(factory) is None:
            pytest.skip(factory + ' unavailable for CPU contract')
    source = ('appsrc is-live=true caps="video/x-h264,stream-format=byte-stream,alignment=au,width=128,height=96,framerate=30/1"'
              if empty else 'videotestsrc is-live=true ! video/x-raw,format=I420,width=128,height=96,framerate=30/1 ! openh264enc complexity=low multi-thread=1 gop-size=90 bitrate=100000 ! h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au')
    pipeline = Gst.parse_launch(source + ' ! tee name=t allow-not-linked=true t. ! queue ! identity name=display ! fakesink sync=false')
    recorder = ReturnRecorder(pipeline, pipeline.get_by_name('t'), tmp_path,
                              segment_s=1, budget_bytes=100_000_000, gst=Gst)
    return pipeline, recorder


def pump(pipeline, recorder, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        message = pipeline.get_bus().timed_pop(10 * Gst.MSECOND)
        if message is not None:
            handled = recorder.handle_message(message)
            if message.type == Gst.MessageType.ERROR and not handled:
                pytest.fail(str(message.parse_error()))
        recorder.service(time.monotonic())
        if until():
            return True
    return until()


def displayed(pipeline):
    return pipeline.get_by_name('display').get_property('stats').get_value('num-buffers')


def test_sparse_idr_fragment_ack_and_repeated_start(tmp_path):
    pipeline, recorder = fixture(tmp_path)
    try:
        recorder.set_recording(True)
        assert pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
        pump(pipeline, recorder, 3.5)
        assert recorder.active['opened'] or recorder.last_files
        recorder.begin_close()
        assert pump(pipeline, recorder, 5, until=lambda: recorder.finish_close(time.monotonic()))
        assert recorder.last_files and recorder.last_error is None
        first = set(tmp_path.glob('*-return.mkv'))
        assert len(first) >= 2 and all(p.stat().st_size > 0 for p in first)
        recorder.set_recording(True)
        pump(pipeline, recorder, 2.5)
        recorder.begin_close()
        assert pump(pipeline, recorder, 5, until=lambda: recorder.finish_close(time.monotonic()))
        assert len(set(tmp_path.glob('*-return.mkv')) - first) >= 1
        assert recorder.recordings == 2 and recorder.last_error is None
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)


def test_late_attach_first_gop_stop_finalizes_without_parent_transition(tmp_path):
    pipeline, recorder = fixture(tmp_path)
    try:
        pipeline.set_state(Gst.State.PLAYING)
        pump(pipeline, recorder, .5)
        recorder.set_recording(True)
        assert pump(pipeline, recorder, 5,
                    until=lambda: recorder.active['pending'].mailbox.counts.get('admitted', 0) >= 15)
        b = recorder.active
        assert b['pending'].mailbox.counts['keyframes'] == 1
        before = displayed(pipeline)
        recorder.begin_close()
        assert pump(pipeline, recorder, 3, until=lambda: recorder.finish_close(time.monotonic()))
        assert recorder.last_files and recorder.last_error is None
        pump(pipeline, recorder, .3)
        assert displayed(pipeline) >= before + 8
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)


def test_empty_stop_has_no_finalized_or_orphan_file(tmp_path):
    pipeline, recorder = fixture(tmp_path, empty=True)
    try:
        recorder.set_recording(True)
        pipeline.set_state(Gst.State.PLAYING)
        pump(pipeline, recorder, .1)
        recorder.begin_close()
        assert pump(pipeline, recorder, 2, until=lambda: recorder.finish_close(time.monotonic()))
        assert recorder.last_files == [] and list(tmp_path.iterdir()) == []
        assert recorder.last_error is None
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)


def test_slow_native_record_consumer_preserves_display(tmp_path):
    pipeline, recorder = fixture(tmp_path)
    try:
        recorder.set_recording(True)
        b = recorder.active
        # Native identity simulates a blocked storage consumer after the native
        # mailbox. The display branch has no Python per-buffer callbacks.
        pending = b['pending']
        downstream = pending.get_static_pad('src').get_peer().get_parent_element()
        pending.unlink(downstream)
        slow = Gst.ElementFactory.make('identity')
        slow.set_property('sleep-time', 150000)
        b['bin'].add(slow)
        assert pending.link(slow) and slow.link(downstream)
        pipeline.set_state(Gst.State.PLAYING)
        pump(pipeline, recorder, 3)
        counts = pending.mailbox.counts
        assert counts['overruns'] > 0 and counts['resyncs'] > 0
        assert displayed(pipeline) >= 75
        recorder.begin_close()
        assert pump(pipeline, recorder, 5, until=lambda: recorder.finish_close(time.monotonic()))
        assert recorder.last_error is None
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)


@pytest.mark.skipif(not Path('/dev/full').exists(), reason='Linux ENOSPC fixture')
def test_storage_error_stops_only_recording_branch(tmp_path):
    pipeline, recorder = fixture(tmp_path)
    try:
        recorder.set_recording(True)
        b = recorder.active
        (tmp_path / (b['prefix'] + '00000-return.mkv')).symlink_to('/dev/full')
        pipeline.set_state(Gst.State.PLAYING)
        assert pump(pipeline, recorder, 5, until=lambda: recorder.last_error is not None)
        assert not recorder.recording
        before = displayed(pipeline)
        pump(pipeline, recorder, 1)
        assert displayed(pipeline) >= before + 20
        assert recorder.finish_close(time.monotonic())
        # The failed fragment is never reported as recorded. Under load the next 1 s fragment can finish
        # before the error is handled; a complete later fragment may be listed (a real file), never a missing one.
        failed = str(tmp_path / (b['prefix'] + '00000-return.mkv'))
        assert failed not in recorder.last_files
        assert all(Path(f).is_file() and not Path(f).is_symlink() and Path(f).stat().st_size
                   for f in recorder.last_files)
        recorder.set_recording(True)
        assert not recorder.recording  # fault latched until request is cleared
        recorder.set_recording(False)
        recorder.set_recording(True)
        assert recorder.recording and recorder.last_error is None
        assert pump(pipeline, recorder, 5,
                    until=lambda: recorder.active['pending'].mailbox.counts.get('admitted', 0) >= 30)
        recorder.begin_close()
        assert pump(pipeline, recorder, 5, until=lambda: recorder.finish_close(time.monotonic()))
        assert recorder.last_files and recorder.last_error is None
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)


def test_missing_oldest_close_ack_bounds_finalizer_tracking(tmp_path):
    pipeline, recorder = fixture(tmp_path)
    original = recorder.handle_message
    discarded = []
    def omit_first_close(message):
        structure = message.get_structure()
        if (message.type == Gst.MessageType.ELEMENT and structure is not None
                and structure.get_name() == 'splitmuxsink-fragment-closed'
                and not discarded):
            discarded.append(structure.get_value('location'))
            return True
        return original(message)
    recorder.handle_message = omit_first_close
    try:
        recorder.set_recording(True)
        pipeline.set_state(Gst.State.PLAYING)
        assert pump(pipeline, recorder, 8, until=lambda: recorder.last_error is not None)
        assert discarded and not recorder.recording
        assert 'progress deadline' in recorder.last_error
        before = displayed(pipeline)
        pump(pipeline, recorder, 1)
        assert displayed(pipeline) >= before + 20
        assert recorder.finish_close(time.monotonic())
        recorder.set_recording(True)
        assert not recorder.recording
    finally:
        recorder.close()
        pipeline.set_state(Gst.State.NULL)
