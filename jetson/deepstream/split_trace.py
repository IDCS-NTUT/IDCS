"""Opt-in measurement of native pad pushes and Python metadata ownership.

The built-in stats tracer timestamps pushes in C, before Python/GIL entry.
No native camera lifecycle, negotiation or lock ordering is changed here.
"""
import os
import atexit
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

_native_writer = None


class LockTrace:
    """GIL-protected bounded ring; producers only append, worker does all I/O.

    No pad probes are installed. Lock records originate in production callbacks
    that already own the GIL. deque append/popleft are atomic on CPython.
    """
    def __init__(self, path, *, capacity=8192, start_thread=True):
        if capacity < 1:
            raise ValueError('positive ring capacity required')
        self.path = Path(path)
        self.ring = deque(maxlen=capacity)
        self._stop = threading.Event()
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._write, name='lock-trace-jsonl', daemon=True)
            self._thread.start()

    def event(self, kind, timestamp_ns, **fields):
        self.ring.append(dict(type=kind, monotonic_ns=timestamp_ns, **fields))

    def _write(self):
        import json
        from common.bounded_diagnostics import RotatingDiagnostic
        sink = RotatingDiagnostic(self.path, max_bytes=16*1024**2, files=4)
        self.event('lock_trace_start', time.monotonic_ns(), pid=os.getpid())
        while not self._stop.is_set() or self.ring:
            try:
                record = self.ring.popleft()
            except IndexError:
                self._stop.wait(.05)
                continue
            sink.write((json.dumps(record, separators=(',', ':'))+'\n').encode(), whole_record=True)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)


def close_native_trace():
    global _native_writer
    if _native_writer is not None:
        fd, child = _native_writer
        _native_writer = None
        os.close(fd)
        # Gst owns a second FILE descriptor until its shutdown. Keep draining
        # that descriptor too; its eventual EOF ends this helper naturally.
        try:
            child.wait(timeout=.1)
        except subprocess.TimeoutExpired:
            pass


def guard_native_trace(Gst):
    from common.bounded_diagnostics import MIN_FREE_BYTES
    if _native_writer is not None:
        _, child = _native_writer
        if child.poll() is not None or shutil.disk_usage(_native_path.parent).free < MIN_FREE_BYTES:
            Gst.debug_set_active(False)
            return False
    return True


def configure_native_trace(path):
    """Called before loading GI/pyds, never on check-only validation paths."""
    path = Path(str(path) + '.native.log')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each process gets a new file, preserving every previous start.
    path = path.with_name(path.name + '.' + str(os.getpid()) + '.' + str(time.monotonic_ns()))
    global _native_writer, _native_path
    if _native_writer is not None:
        raise RuntimeError('native trace already configured')
    read_fd, write_fd = os.pipe()
    try:
        child = subprocess.Popen([sys.executable, '-m', 'common.bounded_diagnostics',
            '--fd', str(read_fd), '--path', str(path)], pass_fds=(read_fd,))
    except BaseException:
        os.close(write_fd)
        raise
    finally:
        os.close(read_fd)
    _native_writer, _native_path = (write_fd, child), path
    atexit.register(close_native_trace)
    os.environ.update(GST_TRACERS='stats', GST_DEBUG_NO_COLOR='1',
        GST_DEBUG='GST_TRACER:7',
        GST_DEBUG_FILE='/proc/self/fd/' + str(write_fd))
    return path


def calibrate(Gst, trace):
    category = next(c for c in Gst.debug_get_all_categories() if c.get_name() == 'GST_TRACER')
    for _ in range(5):
        before = time.monotonic_ns()
        Gst.debug_log_literal(category, Gst.DebugLevel.TRACE, __file__, 'calibrate', 0,
                             None, 'IDCS_NATIVE_CLOCK before_ns=' + str(before))
        trace.event('native_clock', before, after_ns=time.monotonic_ns())


@contextmanager
def production_callback_scope(trace, callback, pts_ns):
    """Time an existing production callback; never install an extra pad probe."""
    before = time.monotonic_ns()
    try:
        yield
    finally:
        trace.event('production_callback', before, callback=callback,
                    pts_ns=pts_ns, released_ns=time.monotonic_ns())


@contextmanager
def metadata_scope(owner, callback, *, pts_ns=None):
    """Wrap the existing RLock; events never acquire the frame-correlation lock."""
    trace = getattr(owner.stats, 'lock_trace', None) or getattr(owner.stats, 'frame_trace', None)
    if trace is None or not getattr(owner.stats, 'split_trace', False):
        with owner.metadata_lock:
            yield
        return
    thread = threading.get_native_id()
    selection = owner.session.selection
    context = dict(callback=callback, thread=thread, thread_name=threading.current_thread().name,
                   source=None if selection is None else selection.source, pts_ns=pts_ns)
    if isinstance(trace, LockTrace):
        wait = time.monotonic_ns()
        holder = getattr(owner, '_trace_metadata_holder', None)
        with owner.metadata_lock:
            acquired = time.monotonic_ns()
            previous = getattr(owner, '_trace_metadata_holder', None)
            owner._trace_metadata_holder = context
            try:
                yield
            finally:
                released = time.monotonic_ns()
                owner._trace_metadata_holder = previous
                trace.ring.append(dict(type='metadata_lock', monotonic_ns=wait,
                    acquired_ns=acquired, released_ns=released, holder=holder, **context))
        return
    trace.event('metadata_lock_wait', time.monotonic_ns(),
                holder=getattr(owner, '_trace_metadata_holder', None), **context)
    with owner.metadata_lock:
        previous = getattr(owner, '_trace_metadata_holder', None)
        owner._trace_metadata_holder = context
        trace.event('metadata_lock_acquire', time.monotonic_ns(), **context)
        try:
            yield
        finally:
            trace.event('metadata_lock_release', time.monotonic_ns(), **context)
            owner._trace_metadata_holder = previous


def nal_types(data):
    """Annex-B NAL headers only; no payload or image is retained."""
    result = []
    i = 0
    while True:
        # Search the AU in C rather than running Python once per payload byte.
        # Startup/discontinuity diagnostics must not monopolize the GIL while
        # the resident's status/permit loops and packet admission need it.
        i = data.find(b'\x00\x00\x01', i)
        if i < 0 or i + 3 >= len(data):
            break
        result.append(data[i+3] & 31)
        i += 4
    return result


def attach_decode_trace(pipeline, Gst, trace):
    """Bounded per-stream startup observation; no events/queries sent upstream."""
    for name, pads in [('sim_parse', ('sink', 'src')), ('decoder', ('sink', 'src'))]:
        element = pipeline.get_by_name(name)
        if element is None:
            continue
        for pad_name in pads:
            pad = element.get_static_pad(pad_name)
            state = {'buffers': 0}
            def probe(pad, info, state=state, name=name, pad_name=pad_name):
                now = time.monotonic_ns()
                event = info.get_event() if info.type & Gst.PadProbeType.EVENT_DOWNSTREAM else None
                if event is not None:
                    if event.type == Gst.EventType.STREAM_START:
                        state['buffers'] = 0
                    if event.type in (Gst.EventType.CAPS, Gst.EventType.STREAM_START,
                                      Gst.EventType.SEGMENT, Gst.EventType.FLUSH_STOP):
                        structure = event.get_structure()
                        trace.event('decode_event', now, element=name, pad=pad_name,
                            event=event.type.value_nick,
                            detail=None if structure is None else structure.to_string())
                buffer = info.get_buffer() if info.type & Gst.PadProbeType.BUFFER else None
                if buffer is not None:
                    if buffer.has_flags(Gst.BufferFlags.DISCONT):
                        state['buffers'] = 0
                    state['buffers'] += 1
                    if state['buffers'] <= 64:
                        types = None
                        if name == 'sim_parse':
                            # At most 64 AUs per discontinuity; only small integer
                            # NAL types leave the callback, never H.264 contents.
                            types = nal_types(buffer.extract_dup(0, buffer.get_size()))
                        caps = pad.get_current_caps()
                        trace.event('decode_buffer', now, element=name, pad=pad_name,
                            count=state['buffers'], pts_ns=int(buffer.pts), size=buffer.get_size(),
                            flags=int(buffer.get_flags()), nal_types=types,
                            caps=None if caps is None else caps.to_string())
                return Gst.PadProbeReturn.OK
            pad.add_probe(Gst.PadProbeType.BUFFER | Gst.PadProbeType.EVENT_DOWNSTREAM, probe)


def decode_snapshot(pipeline):
    result = {}
    for name in ('sim_ingest', 'sim_parse', 'decoder', 'sim_queue'):
        element = pipeline.get_by_name(name)
        if element is None:
            continue
        change, current, pending = element.get_state(0)
        row = dict(change=change.value_nick, current=current.value_nick, pending=pending.value_nick)
        for pad_name in ('sink', 'src'):
            pad = element.get_static_pad(pad_name)
            if pad is not None:
                caps = pad.get_current_caps()
                row[pad_name + '_caps'] = None if caps is None else caps.to_string()
        result[name] = row
    return result
