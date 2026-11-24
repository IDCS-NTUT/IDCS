"""Asynchronous, independently playable native splitmux return recordings.

Only encoded video is tapped; display decoding and source identity are untouched.
Splitmux owns keyframe boundaries, timestamps and finalization. The existing
native AU mailbox isolates a blocked storage consumer and fences lost references;
a plain leaky queue cannot provide that encoded recovery contract.
"""
from __future__ import annotations

import time
import uuid
from collections import deque
from pathlib import Path

SUFFIX = "-return.mkv"


def prune(directory: Path, budget_bytes: int, reserve_bytes: int, *, exclude=()) -> list[Path]:
    """Prune oldest closed regular recordings; never unlink an owned fragment."""
    excluded = {Path(p) for p in exclude}
    files = sorted((p for p in directory.glob("*" + SUFFIX)
                    if p.is_file() and not p.is_symlink()), key=lambda p: p.stat().st_mtime)
    sizes = {p: p.stat().st_size for p in files}
    deleted = []
    for oldest in files:
        if sum(sizes.values()) + reserve_bytes <= budget_bytes:
            break
        if oldest in excluded:
            continue
        oldest.unlink(missing_ok=True)
        sizes.pop(oldest)
        deleted.append(oldest)
    return deleted


class ReturnRecorder:
    """One native splitmux session; retire only after EOS/fragment acknowledgements.

    UI calls service/set_recording and dispatches bus messages. No Python buffer
    probes, timestamp rewriting, per-segment branches or fixed finalize sleeps.
    Closing owns its bin until NULL is confirmed; no replacement can stack on a
    stuck storage owner. A fault latches until the recording request is cleared.
    """

    FINALIZE_S = 5.0
    MAX_OPEN_FRAGMENTS = 3

    def __init__(self, pipeline, tee, directory: Path, *, segment_s: int,
                 budget_bytes: int, gst) -> None:
        self.gst, self.pipeline, self.tee = gst, pipeline, tee
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.segment_s, self.budget_bytes = int(segment_s), int(budget_bytes)
        self.reserve_bytes = int(self.segment_s * 20e6 / 8)
        self.active = None
        self._closing = []
        self._retired_sources = deque(maxlen=8)
        self._wanted = self._failed = False
        self.recording_start = None
        self.deleted = self.recordings = 0
        self.last_files: list[str] = []
        self.last_error = None
        self.incomplete: list[str] = []

    @property
    def recording(self) -> bool:
        return self.active is not None

    def _protected(self):
        # A file can be created before its opened bus message is dispatched.
        # Protect every owned path until its explicit fragment-closed receipt.
        return {p for b in [self.active, *self._closing] if b is not None
                for p in self.directory.glob(b['prefix'] + '*' + SUFFIX)
                if self._fragment_index(b, p) > b['closed_upto']
                and self._fragment_index(b, p) not in b['closed_later']}

    @staticmethod
    def _fragment_index(b, path):
        return int(Path(path).name[len(b['prefix']):-len(SUFFIX)])

    def _prune(self, reserve=0):
        try:
            self.deleted += len(prune(self.directory, self.budget_bytes, reserve,
                                      exclude=self._protected()))
        except OSError as exc:
            self.last_error = f'recording retention: {exc}'

    def set_recording(self, wanted: bool) -> None:
        self._wanted = bool(wanted)
        if not wanted:
            self._failed = False
            if self.active is not None:
                self._detach(self.active)
        self.service(time.monotonic())

    @staticmethod
    def _children(element, gst):
        children = deque(maxlen=16)
        iterator = element.iterate_recurse()
        while True:
            result, child = iterator.next()
            if result == gst.IteratorResult.OK:
                children.append(child)
            elif result == gst.IteratorResult.RESYNC:
                iterator.resync()
            else:
                return children

    def _attach(self):
        gst = self.gst
        self.last_error = None  # a new operator-requested attempt owns its faults
        self._prune(self.reserve_bytes)
        prefix = time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:12] + '-'
        branch = gst.Bin.new(None)
        branch.set_property('message-forward', True)
        # Own dynamic ASYNC_DONE transitions even after an earlier storage error;
        # the parent pipeline can retain FAILURE while its display keeps playing.
        branch.set_property('async-handling', True)
        from common.encoded_queue import register
        register()
        parse = gst.ElementFactory.make('h264parse')
        parse.set_property('config-interval', -1)
        caps = gst.ElementFactory.make('capsfilter')
        caps.set_property('caps', gst.Caps.from_string(
            'video/x-h264,stream-format=byte-stream,alignment=au'))
        pending = gst.ElementFactory.make('idcsresyncqueue')
        container_parse = gst.ElementFactory.make('h264parse')
        split = gst.ElementFactory.make('splitmuxsink')
        # Configure before requesting/linking pads: late muxer changes can
        # replace an already linked internal muxer on some Gst versions.
        for key, value in {
            'async-finalize': True, 'muxer-factory': 'matroskamux',
            'muxer-properties': gst.Structure.new_from_string(
                'properties,offset-to-zero=(boolean)true'),
            'sink-properties': gst.Structure.new_from_string(
                'properties,async=(boolean)false'),
            'max-size-time': self.segment_s * gst.SECOND, 'max-size-bytes': 0,
            'send-keyframe-requests': True, 'message-forward': True,
            'location': str(self.directory / (prefix + '%05d' + SUFFIX)),
        }.items():
            split.set_property(key, value)
        elements = (parse, caps, pending, container_parse, split)
        for element in elements:
            branch.add(element)
        for upstream, downstream in zip(elements, elements[1:]):
            if not upstream.link(downstream):
                raise RuntimeError('recording branch failed to link')
        branch.add_pad(gst.GhostPad.new('sink', parse.get_static_pad('sink')))
        b = dict(bin=branch, split=split, pending=pending, pad=None, prefix=prefix,
                 opened=set(), closed_upto=-1, closed_later=set(), current=None,
                 progress=time.monotonic(),
                 eos=False, stopping=False, null_done=False, null_error=None,
                 empty=False, error=None, sources={branch, *elements}, sinks=deque(maxlen=8),
                 dynamic=self._children(split, gst), handlers=[])
        for signal in ('sink-added', 'muxer-added'):
            b['handlers'].append(split.connect(signal,
                lambda _split, element, owned: owned.append(element), b['dynamic']))
        self.pipeline.add(branch)
        try:
            if not branch.sync_state_with_parent():
                raise RuntimeError('recording branch failed to start')
            b['pad'] = self.tee.request_pad_simple('src_%u')
            if b['pad'].link(branch.get_static_pad('sink')) != gst.PadLinkReturn.OK:
                raise RuntimeError('recording tee failed to link')
        except BaseException:
            self.active = b
            self._fault(b, 'recording attachment failed')
            raise
        self.recording_start = prefix[:-1]
        self.recordings += 1
        return b

    def _detach(self, b):
        if b in self._closing:
            return
        if b['pad'] is not None:
            b['pad'].unlink(b['bin'].get_static_pad('sink'))
            self.tee.release_request_pad(b['pad'])
            b['pad'] = None
        self.active = None
        self.recording_start = None
        b['deadline'] = time.monotonic() + self.FINALIZE_S
        self._closing.append(b)
        # Serialized EOS is queued natively behind the last admitted AU; this
        # call does not wait for a blocked disk or downstream finalizer.
        if not b['bin'].get_static_pad('sink').send_event(self.gst.Event.new_eos()):
            b['error'] = self.last_error = 'recording EOS was rejected'
            self._failed = True

    def _fault(self, b, reason):
        b['error'] = self.last_error = reason
        self._failed = True
        self._detach(b)

    def handle_message(self, message) -> bool:
        gst = self.gst
        structure = message.get_structure()
        if (message.type == gst.MessageType.ELEMENT and structure is not None
                and structure.get_name() == 'GstBinForwarded'):
            forwarded = structure.get_value('message')
            return self.handle_message(forwarded) if forwarded is not None else False
        if any(message.src in sources for sources in self._retired_sources):
            return True  # delayed bus receipts from an already stopped owner
        for b in [self.active, *self._closing]:
            if b is None:
                continue
            if message.type == gst.MessageType.EOS and message.src == b['split']:
                b['eos'] = True
                return True
            owned = (message.src in b['sources'] or message.src in b['sinks']
                     or message.src in b['dynamic']
                     or message.src.has_as_ancestor(b['bin']))
            if not owned:
                continue
            if message.type == gst.MessageType.ERROR:
                b['sources'].add(message.src)
                error, debug = message.parse_error()
                self._fault(b, f'{error.message} ({debug})')
                return True
            if (message.type == gst.MessageType.ELEMENT and message.src == b['split']
                    and structure is not None):
                name = structure.get_name()
                if name not in ('splitmuxsink-fragment-opened', 'splitmuxsink-fragment-closed'):
                    continue
                path = structure.get_value('location')
                if path is None:
                    self._fault(b, 'recording fragment receipt has no path')
                    return True
                sink = structure.get_value('sink')
                if sink is not None and sink not in b['sinks']:
                    b['sinks'].append(sink)
                b['current'] = path
                if name.endswith('-opened'):
                    b['opened'].add(path)
                else:
                    b['opened'].discard(path)
                    b['closed_later'].add(self._fragment_index(b, path))
                    while b['closed_upto'] + 1 in b['closed_later']:
                        b['closed_upto'] += 1
                        b['closed_later'].remove(b['closed_upto'])
                    b['progress'] = time.monotonic()
                    try:
                        if Path(path).is_file() and Path(path).stat().st_size:
                            self.last_files = (self.last_files + [path])[-8:]
                    except OSError as exc:
                        self._fault(b, f'recording fragment inspection: {exc}')
                    self._prune(self.reserve_bytes if self.recording else 0)
                return True
        return False

    def _stop_async(self, b):
        b['stopping'] = True
        # One lifecycle callback, never a streaming buffer callback. Keep the
        # owner until the actual NULL result; do not conceal a stuck finalizer.
        def stop(element, _data):
            try:
                if element.set_state(self.gst.State.NULL) == self.gst.StateChangeReturn.FAILURE:
                    b['null_error'] = 'recording bin failed to stop'
            except Exception as exc:
                b['null_error'] = repr(exc)
            finally:
                for handler in b['handlers']:
                    b['split'].disconnect(handler)
                b['handlers'].clear()
                b['null_done'] = True
        b['bin'].call_async(stop, None)

    def service(self, now: float) -> None:
        if self.active is not None:
            b = self.active
            if (len(b['opened']) > self.MAX_OPEN_FRAGMENTS
                    or len(b['closed_later']) > self.MAX_OPEN_FRAGMENTS
                    or now - b['progress'] > self.segment_s + self.FINALIZE_S):
                self._fault(b, 'recording fragment progress deadline exceeded')
        for b in list(self._closing):
            if not b['stopping']:
                # No buffers admitted is a proven empty session, even if the
                # muxer opened a zero-byte placeholder while processing EOS.
                b['empty'] = b['pending'].mailbox.counts.get('admitted', 0) == 0
                complete = b['eos'] and not b['opened']
                if not (complete or b['empty'] or b['error']):
                    if now < b['deadline']:
                        continue
                    b['error'] = self.last_error = 'recording finalization deadline exceeded'
                    self._failed = True
                    self.incomplete = (self.incomplete + sorted(b['opened']))[-8:]
                self._stop_async(b)
            if b['null_error']:
                self.last_error = b['null_error']
            if (b['null_done'] and not b['null_error']
                    and b['bin'].get_state(0)[1] == self.gst.State.NULL):
                self._retired_sources.append(b['sources'] | set(b['sinks']) | set(b['dynamic']))
                self.pipeline.remove(b['bin'])
                if b['empty']:
                    for path in self.directory.glob(b['prefix'] + '*' + SUFFIX):
                        try:
                            # Proven zero admitted AUs: a muxer may have written only
                            # its header. Remove this owned placeholder after NULL.
                            if path.is_file() and not path.is_symlink():
                                path.unlink()
                            # Its fragment-closed receipt may have arrived first (async finalize writes a
                            # header-only file): never report a deleted placeholder as a finished recording.
                            self.last_files = [f for f in self.last_files if Path(f) != path]
                        except OSError as exc:
                            self.last_error = f'empty recording cleanup: {exc}'
                self._closing.remove(b)
                self._prune()
        if self._wanted and not self._failed and self.active is None and not self._closing:
            try:
                self.active = self._attach()
            except Exception as exc:
                self.last_error = f'recording start: {exc}'
                self._failed = True

    def begin_close(self) -> None:
        self._wanted = False
        if self.active is not None:
            self._detach(self.active)

    def finish_close(self, now: float) -> bool:
        self.service(now)
        return self.active is None and not self._closing

    def close(self) -> None:
        """Shutdown only: drain real bus receipts with a bounded deadline."""
        self.begin_close()
        owner = self.pipeline
        while owner.get_parent() is not None:
            owner = owner.get_parent()
        bus = owner.get_bus()
        deadline = time.monotonic() + self.FINALIZE_S + 1.0
        while not self.finish_close(time.monotonic()) and time.monotonic() < deadline:
            message = bus.timed_pop(20 * self.gst.MSECOND)
            if message is not None:
                self.handle_message(message)
        if self._closing:
            self.last_error = 'recording shutdown still owns unfinished storage'

    def report(self) -> dict:
        active = self.active
        return dict(recording=self.recording, directory=str(self.directory),
                    current=active['current'] if active else None, started=self.recording_start,
                    buffers=active['pending'].mailbox.counts.get('emitted', 0) if active else 0,
                    recordings=self.recordings, last_files=self.last_files,
                    pruned=self.deleted, budget_bytes=self.budget_bytes,
                    finalizing=len(self._closing), error=self.last_error,
                    incomplete=self.incomplete)
