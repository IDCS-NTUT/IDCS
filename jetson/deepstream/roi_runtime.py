"""Single-native-owner ROI adapter for the normal DeepStream source.

No devices are opened here. Idle/selecting frames retain detector overlap.
The router drains earlier frames only for a pending/locked box. The single
native worker creates, uses and closes tracker/cache resources. RGBA callbacks
retain their buffer and wait for that worker while a workflow is attached.
"""
from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from queue import Full, Queue

from common.perception import NormalizedBoxV2, PerceptionSnapshotV2
from common.visual_roi_seed import VisualRoiRelease, VisualRoiSeed, VisualRoiSelect, VisualRoiMode
from jetson.visual_lock.acquisition import acquire_cached
from jetson.visual_lock.frame_cache import ExactFrameCache
from jetson.visual_lock.managed import BoundedLog, QueuedBoundedLog, evidence_directory
from jetson.visual_lock.session import VisualLockSession


def on_native_owner(method):
    @wraps(method)
    def dispatch(self, *args, **kwargs):
        if self.native_owner is not None and self.native_ident != threading.get_ident():
            return self.native_owner.submit(
                self._native_call, method, args, kwargs, self.generation).result()
        return method(self, *args, **kwargs)
    return dispatch


def native_factory(build: Path):
    """Validate release libraries without creating a VPI instance or EGL owner."""
    library = build / "libidcs_visual_lock.so"
    surface = build / "libidcs_visual_lock_live_surface.so"
    if not library.is_file() or not surface.is_file():
        raise RuntimeError(f"ROI unavailable: release native libraries missing under {build}")
    lib = ctypes.CDLL(str(library.resolve()))
    lib.vl_abi_version.restype = ctypes.c_int
    if lib.vl_abi_version() != 4:
        raise RuntimeError("ROI unavailable: visual-lock ABI4 required")
    from jetson.visual_lock.live_surface import BorrowedBackend, NVMMBorrower
    borrower = NVMMBorrower(surface)
    # Resolve the clone ABI before advertising capability.
    for name in ("vll_clone", "vll_clone_image", "vll_clone_release"):
        getattr(borrower.lib, name)
    return borrower, lambda w, h: BorrowedBackend(library, w, h)


# Native per-stage timings for each lock (tracker.cpp IDCS_VPI_PROFILE, about
# 350 bytes per profiled frame, ~7.5 MB per hour of tracking) go to vpi-profile.jsonl in
# the lock's evidence folder while all profiles in this source's root total
# less than this. A lock already profiling keeps writing. 0 disables.
NATIVE_PROFILE_BUDGET_BYTES = 128_000_000
# Profiled frames sync every VPI stream at each stage and so lose the stream
# overlap; profiling 1 frame in 10 keeps the other frames' timing honest.
NATIVE_PROFILE_EVERY = 10


def seed_box(request, width, height, scale=1.0):
    """The operator's box as a normalized seed, grown ``scale`` x about its centre and kept inside the frame
    (deepstream.roi_seed_box_scale; offline A/B 2026-11-28: x1.5 held more frames, no false frames)."""
    w, h = min(request.w * scale, width), min(request.h * scale, height)
    x = min(max(request.x + request.w / 2 - w / 2, 0.0), width - w)
    y = min(max(request.y + request.h / 2 - h / 2, 0.0), height - h)
    return NormalizedBoxV2(x=x / width, y=y / height, w=w / width, h=h / height)


class RoiRuntime:
    def __init__(self, source, tracker_session, *, build, evidence_root,
                 factory=native_factory, clock=time.monotonic,
                 native_profile_budget_bytes=NATIVE_PROFILE_BUDGET_BYTES, min_points=8, seed_box_scale=1.0):
        self.source, self.tracker_session = source, tracker_session
        self.min_points, self.seed_box_scale = int(min_points), float(seed_box_scale)
        self.native_profile_budget_bytes = native_profile_budget_bytes
        self.build = Path(build)
        self.clock = clock
        self.commands, self.messages = Queue(maxsize=8), Queue(maxsize=128)
        self.cache = ExactFrameCache(capacity=16)
        self.pending = self.active = None
        self.acquiring = None
        self.current_frame_id = None
        self.terminal = {"request_id": None, "reason": None, "generation": 0}
        self.lease_result = dict(lease_selection_id=None, lease_accepted=None,
                                 lease_reason=None, lease_window_generation=0)
        self._reset = False
        self._overflow = False
        self.barrier_requested = threading.Event()
        self.draining = threading.Event()
        self.native_idle = threading.Event()
        self.native_idle.set()
        self.abort_reason = None
        self.selecting = None
        # One generation covers admission through complete graph restoration.
        # Controls can cross this boundary in the queue; seeds/native jobs cannot.
        self.generation = 0
        self.managed_window = False
        self.retirement_requested = False
        self.probe_state = None
        self.selection_started_s = self.selection_seen_s = 0.0
        self.expired_selection = None
        self.session = None
        self.prepare_on_select = False
        self.selection_prepare_ms = 0.0
        self.selection_resources_ready = False
        self.borrower = None
        self.evidence_root = Path(evidence_root)
        self.logs = {}
        self.output = None
        self.counts = Counter()
        self.probe_status = dict(roi_probes_active=False, roi_identity_probes_active=False,
            roi_probe_transition=None, roi_owner_present=False, roi_identity_history_frames=0)
        self.timings = deque(maxlen=600)
        self.pipeline_timings = deque(maxlen=600)
        self.frame_pipeline_ms = 0.0
        self.frame_work_ms = self.vpi_ms = 0.0
        self.skipped_before = 0  # queued images the resident worker sampled away before this one
        self.selector_pause_ms = 0.0
        self.yolo_skipped = False
        self.last_verified_s = None
        self.sequence = 0
        self.sequence_lock = threading.Lock()
        self.error = None
        self.recovery_pending = False
        self.owner_ident = None
        self.native_owner = None
        self.native_ident = None
        try:
            self.borrower, self.backend_factory = factory(Path(build))
        except Exception as exc:
            self.error = str(exc)
        self.capable = self.borrower is not None
        self.explicit_modes = False
        self.processing_mode = 'yolo'
        self.mode_revision = 0
        self.mode_result = {}
        self._mode_commands = deque(maxlen=128)
        self.lock_epoch = 0

    @property
    def owns_selection(self):
        return self.active is not None or self.pending is not None or self.acquiring is not None

    @property
    def cache_enabled(self):
        if not self.capable or self.owns_selection or self.abort_reason is not None:
            return False
        return self.lease_live

    @property
    def lease_live(self):
        if self.selecting is None:
            return False
        # Only the Pi's 100 ms renewal bounds a selection (500 ms heartbeat):
        # no absolute deadline; the operator takes as long as needed. An established lock tolerates 2 s: 11 of 14
        # archived 'ROI lease expired' ends (to 2026-11-24) cut running locks, two after 18 min of tracking, when the
        # Pi briefly stopped renewing (video/panel hiccup). Seeds/catch-up keep 0.5 s (their frame must be fresh).
        limit = 2.0 if self.active is not None else .5
        return 0 <= self.clock()-self.selection_seen_s <= limit

    def start_native_owner(self):
        # No worker exists on the idle path. Buffer callbacks wait for their
        # native call, keeping the GstBuffer/surface alive until it completes.
        if self.native_owner is None:
            self.native_owner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="roi-native")

    def _native_call(self, method, args, kwargs, generation):
        if not self.matches_generation(generation):
            return None
        self.native_ident = threading.get_ident()
        return method(self, *args, **kwargs)

    def submit_native(self, action):
        self.start_native_owner()
        return self.native_owner.submit(
            self._native_call, lambda _: action(), (), {}, self.generation)

    def matches_generation(self, generation):
        if generation is None or generation == self.generation:
            return True
        self.counts["stale_window_events"] += 1
        return False

    def finish_window(self):
        """Called only after worker shutdown and ordinary graph restoration."""
        if self.owns_selection or self.selecting is not None:
            raise RuntimeError("ROI window restored before selection retirement")
        self.generation += 1
        self.retirement_requested = False
        self.draining.clear()
        if self.recovery_pending:
            self.recovery_pending = False
            self.error = None
            self.capable = self.borrower is not None
            self.counts["metadata_recoveries"] += 1
            print(f"[deepstream.roi] metadata recovery complete generation={self.generation}", flush=True)

    def stop_native_owner(self):
        if self.native_owner is not None:
            self.native_owner.shutdown(wait=True)
            self.native_owner = None
            self.native_ident = None

    def fault(self, reason, *, recoverable=False):
        if recoverable:
            self.counts["metadata_faults"] += 1
        # Retry only after a complete graph/native retirement. Destructor and
        # graph/transport faults remain disabled: their resources are uncertain.
        self.recovery_pending = (recoverable and self.counts["metadata_faults"] < 3
                                 and (self.capable or self.recovery_pending))
        if recoverable and self.counts["metadata_faults"] >= 3:
            reason = f"{reason}; ROI disabled after 3 metadata faults"
        self.error = reason
        self.terminal = dict(self.terminal, reason=reason)
        self.capable = False
        self.counts["faults"] += 1
        self.abort(reason)
        print(f"[deepstream.roi] {reason}; YOLO remains available", flush=True)

    def abort(self, reason):
        # Signal only: native teardown and state cancellation belong to the
        # native owner, including when metadata is delayed or in flight.
        self.abort_reason = reason
        self.barrier_requested.clear()

    @on_native_owner
    def _abort_on_owner(self):
        if self.abort_reason is None:
            return False
        reason = self.abort_reason
        self._cancel(reason)
        if self.session is not None or self.cache._frames or self.logs or self.output is not None:
            self._close_lock()
        self._reset = False
        self._retire_seeds(reason)
        self.abort_reason = None
        return True

    @on_native_owner
    def service(self):
        """Timer work, serialized with native calls even when video stops."""
        if self._abort_on_owner():
            return
        if self.draining.is_set():
            return
        self.begin_frame(allow_seed=False, count_frame=False)
        if self.selecting is not None and not self.lease_live:
            self._cancel("ROI lease expired")
        if self._reset:
            self._close_lock()
            self._reset = False
        if not self.owns_selection and not self.cache_enabled:
            self.expire_cache()

    def enqueue(self, message, *, generation=None):
        try:
            kind = message.get("type")
            cls = {"visual_roi_release_v1": VisualRoiRelease,
                   "visual_roi_select_v1": VisualRoiSelect,
                   "visual_roi_mode_v1": VisualRoiMode}.get(kind, VisualRoiSeed)
            command = cls.from_mapping(message)
            if isinstance(command, VisualRoiSelect):
                # Removal can outlast the bounded command queue. Coalesce
                # adjacent renewals without crossing a release/cancel/seed.
                with self.commands.mutex:
                    if self.commands.queue and self.commands.queue[-1][0] == command:
                        self.commands.queue[-1] = (command, self.clock(), None)
                        return
            self.commands.put_nowait((command, self.clock(),
                (self.generation if generation is None else generation)
                if isinstance(command, VisualRoiSeed) else None))
            if isinstance(command, VisualRoiSeed):
                self.barrier_requested.set()
        except Full:
            # A lost release cancels all authority at the next frame boundary.
            self._overflow = True
            self.counts["command_overflow"] += 1
            if isinstance(command, VisualRoiSelect):
                self._refuse_select(command, "ROI command queue overflow; retry selection")
        except (ValueError, TypeError, AttributeError):
            self.counts["invalid_commands"] += 1

    def _notify(self, request, accepted, reason, *, generation=None):
        # Refusal is request-scoped. A seed has no selection ID on the wire;
        # never infer authority to retire the current lease from its arrival.
        if not accepted and self.matches_generation(generation) and not self.owns_selection:
            self.terminal = dict(request_id=request.request_id,
                                 selection_id=None, reason=reason, generation=self.generation)
        try:
            self.messages.put_nowait(dict(type="visual_roi_result_v1",
                request_id=request.request_id, frame_id=request.frame_id,
                accepted=accepted, reason=reason))
        except Full:
            self.counts["messages_dropped"] += 1

    def _cancel(self, reason, *, allow_reselect=False):
        request = self.active or self.acquiring or (self.pending[0] if self.pending else None)
        ended = request is not None or self.selecting is not None
        if self.managed_window and (request is not None or self.selecting is not None):
            # Close admission at cancellation, before GLib notices an empty
            # window. Later controls remain ordered/coalesced for its successor.
            self.retirement_requested = True
        # Store the terminal before dropping ownership; readers on other
        # threads must never observe an unexplained ownership exit.
        if request is not None or self.selecting is not None:
            self.terminal = dict(request_id=None if request is None else request.request_id,
                                 selection_id=self.selecting, reason=reason, generation=self.generation)
            print(f"[deepstream.roi] lease ended id={self.selecting} generation={self.generation} "
                  f"request={None if request is None else request.request_id} reason={reason}", flush=True)
        if request is not None:
            self._notify(request, False, reason)
        self.active = self.pending = None
        self.acquiring = None
        if self.selecting is not None:
            self.expired_selection = None if allow_reselect else self.selecting
        self.selecting = None
        self._reset = True
        if ended:
            self._publish_terminal()

    def _publish_terminal(self):
        try:
            self.messages.put_nowait(self.source_status())
        except Full:
            self.counts["messages_dropped"] += 1

    def _refuse_select(self, request, reason):
        self.counts["leases_refused"] += 1
        self.lease_result = dict(lease_selection_id=request.selection_id, lease_accepted=False,
                                 lease_reason=reason, lease_window_generation=self.generation)
        self.terminal = dict(request_id=None, selection_id=request.selection_id,
                             reason=reason, generation=self.generation)
        self._publish_terminal()
        print(f"[deepstream.roi] lease refused id={request.selection_id} "
              f"generation={self.generation} reason={reason}", flush=True)

    @on_native_owner
    def begin_frame(self, *, allow_seed=True, count_frame=True, through_frame=None):
        """Decide routing; retire a cancelled payload before reopening YOLO."""
        # Checked on the worker, not just at submission on GLib/Gst. Calls
        # already queued at the start of removal cannot consume the next lease.
        if self.draining.is_set() or self.retirement_requested:
            return False
        if self.abort_reason is not None:
            if self.native_owner is not None:
                self._abort_on_owner()
            return False
        if self._overflow:
            self._cancel("ROI command queue overflow")
            self._overflow = False
        while True:
            # Do not let a seed arriving after the router's drain decision
            # activate on an undrained frame. Leave it in order for the next
            # boundary, where barrier_requested engages the full drain.
            with self.commands.mutex:
                if not self.commands.queue:
                    break
                if self.draining.is_set() or self.retirement_requested:
                    break
                request, received_s, generation = self.commands.queue[0]
                expired_seed=(self.explicit_modes and not self.managed_window
                    and isinstance(request,VisualRoiSeed) and self.clock()-received_s>.5)
                if isinstance(request,VisualRoiSeed) and not expired_seed:
                    if not allow_seed:break
                    # Return video is intentionally independent of the ROI
                    # worker. A displayed image can be queued behind older
                    # images here; do not acquire/refuse it on an earlier one.
                    # Missing/dropped images still fail the exact cache lookup
                    # once their source frame is reached. No FIFO substitution.
                    if (through_frame is not None
                            and request.tracker_session==through_frame.tracker_session
                            and request.frame_id>through_frame.frame_id):break
                superseded = (self.managed_window and self.selecting is not None
                    and not self.owns_selection and isinstance(request, VisualRoiSelect)
                    and request.enabled and request.tracker_session == self.tracker_session
                    and request.selection_id not in (self.selecting, self.expired_selection))
                if not superseded:
                    self.commands.queue.popleft()
                    self.commands.not_full.notify()
            if superseded:
                self._cancel("ROI selection superseded")
                break
            current = self.active or self.acquiring or (self.pending[0] if self.pending else None)
            if expired_seed:
                self._notify(request,False,'exact source frame absent or stale',generation=generation)
                continue
            if isinstance(request, VisualRoiMode):
                duplicate = request.command_id in self._mode_commands
                accepted = (not duplicate and request.tracker_session == self.tracker_session
                    and request.expected_revision == self.mode_revision
                    and (request.mode == 'yolo' or self.capable))
                if not duplicate:
                    self._mode_commands.append(request.command_id)
                    self.mode_result = dict(mode_command_id=request.command_id, mode_accepted=accepted,
                        mode_reason='processing mode applied' if accepted else 'stale session/revision or unavailable ROI')
                if accepted:
                    self._cancel('processing mode changed')
                    self._close_lock()
                    self.processing_mode = request.mode
                    self.mode_revision += 1
                continue
            if self.explicit_modes and self.processing_mode != 'roi':
                if isinstance(request, VisualRoiSeed):
                    self._notify(request, False, 'select ROI processing mode first')
                elif isinstance(request, VisualRoiSelect) and request.enabled:
                    self._refuse_select(request, 'select ROI processing mode first')
                continue
            if isinstance(request, VisualRoiSelect):
                if request.tracker_session != self.tracker_session:
                    self._refuse_select(request, "source session mismatch")
                    continue
                if self.owns_selection and request.selection_id != self.selecting:
                    self._refuse_select(request, "ROI is already locked or awaiting a seed")
                    continue
                if not request.enabled:
                    if self.selecting == request.selection_id:
                        self._cancel("operator cancelled ROI lease")
                elif self.capable and request.selection_id != self.expired_selection:
                    admitted = self.selecting != request.selection_id
                    if self.selecting != request.selection_id:
                        self.selecting = request.selection_id
                        self.selection_started_s = received_s
                        self.counts["leases_admitted"] += 1
                        self.lease_result = dict(lease_selection_id=request.selection_id,
                            lease_accepted=True, lease_reason="ROI lease admitted",
                            lease_window_generation=self.generation)
                        print(f"[deepstream.roi] lease admitted id={request.selection_id} "
                              f"generation={self.generation} age_ms={(self.clock()-received_s)*1000:.1f}", flush=True)
                    self.selection_seen_s = received_s
                    if admitted:
                        self._publish_terminal()
                elif request.enabled:
                    self._refuse_select(request,
                        self.error or "ROI lease retired; open Select box again")
            elif isinstance(request, VisualRoiRelease):
                if (current is not None and request.request_id == current.request_id
                        and request.tracker_session == current.tracker_session):
                    self._cancel("operator released visual lock", allow_reselect=True)
            elif not self.matches_generation(generation):
                self._notify(request, False, "ROI identity history retired; open Select box again",
                             generation=generation)
            elif not self.capable:
                self._notify(request, False, self.error or "ROI unavailable")
            elif self.owns_selection:
                self._notify(request, False, "ROI is already locked or awaiting a seed")
            elif request.tracker_session != self.tracker_session:
                self._notify(request, False, "source session mismatch")
            elif not self.cache_enabled:
                self._notify(request, False, "exact frame cache was not selecting; open Select box again")
            else:
                self.pending = (request, received_s)
        with self.commands.mutex:
            if any(isinstance(item[0], VisualRoiSeed) for item in self.commands.queue):
                self.barrier_requested.set()
            else:
                self.barrier_requested.clear()
        if self.selecting is not None and not self.lease_live:
            self._cancel("ROI lease expired")
        if self._reset and self.native_owner is not None:
            self._close_lock()
            self._reset = False
        self.yolo_skipped = self.owns_selection or self.explicit_modes and self.processing_mode == 'roi'
        if count_frame:
            self.counts["yolo_skipped" if self.yolo_skipped else "yolo_frames"] += 1
        return self.yolo_skipped

    @on_native_owner
    def _close_lock(self):
        # One failed destructor must not strand the rest of the resources or
        # escape into the ordinary metadata/pipeline owner. Never retry an
        # uncertain native destructor from a different thread.
        self.selection_resources_ready = False
        errors = []
        def cleanup(action):
            try:
                action()
            except Exception as exc:
                errors.append(str(exc))
        session, self.session = self.session, None
        if session is not None:
            cleanup(session.close)
        while self.cache._frames:
            cleanup(self.cache._evict)
        summary = {}
        for name, log in self.logs.items():
            cleanup(lambda: summary.update({name: log.report()}))
            cleanup(log.close)
        if self.output is not None:
            cleanup(lambda: (self.output / "report.json").write_text(json.dumps(dict(
                logs=summary, terminal=self.terminal, counts=self.counts)) + "\n", encoding="utf-8"))
        self.logs, self.output = {}, None
        if errors:
            self.recovery_pending = False
            self.error = "ROI cleanup fault: " + "; ".join(errors)
            self.capable = False
            self.terminal = dict(self.terminal, reason=self.error)
            self.counts["cleanup_faults"] += 1
            print(f"[deepstream.roi] {self.error}; YOLO remains available", flush=True)

    @on_native_owner
    def expire_cache(self, *, generation=None):
        """Native-owner task also expires caches when video has stopped."""
        if not self.matches_generation(generation):
            return
        if self.owns_selection or self.cache_enabled:
            return
        if self.owner_ident is not None and self.owner_ident != threading.get_ident():
            raise RuntimeError("ROI cache cleanup moved off its frame owner")
        if self.selecting is not None:
            self._cancel("ROI lease expired")
            self.counts["selection_timeouts"] += 1
        self._close_lock()
        self._reset = False

    def _arm_native_profile(self):
        """Point the next tracker's stage profile at this lock's folder, within budget."""
        used = sum(p.stat().st_size for p in self.evidence_root.glob("session-*/vpi-profile.jsonl"))
        if 0 < self.native_profile_budget_bytes and used < self.native_profile_budget_bytes:
            os.environ["IDCS_VPI_PROFILE"] = str(self.output / "vpi-profile.jsonl")
            os.environ["IDCS_VPI_PROFILE_EVERY"] = str(NATIVE_PROFILE_EVERY)
        else:
            os.environ.pop("IDCS_VPI_PROFILE", None)
            os.environ.pop("IDCS_VPI_PROFILE_EVERY", None)

    def _prepare_lock(self, frame, *, allocate_backend=False):
        """Prepare evidence and optional unseeded resources on the ROI owner.

        Directory scans, log startup and cold VPI allocation can exceed the
        frame gap budget. Resident newest-frame selection does this before
        caching any selectable image, rather than after its explicit seed.
        """
        if self.session is not None:
            return
        self.output = evidence_directory(self.evidence_root)
        self.output.mkdir()
        for name, filename, limit in (("frames", "frames.jsonl", 32_000_000),
                ("acquisitions", "roi-acquisitions.jsonl", 8_000_000)):
            writer = QueuedBoundedLog if name == 'frames' else BoundedLog
            self.logs[name] = writer(self.output / filename, limit)
        self._arm_native_profile()
        from jetson.visual_lock.litetrack_backend import tracker_mode
        # IDCS_ROI_TRACKER=litetrack swaps the proposer and accept rule (default: NvDCF + flow, unchanged).
        backend_factory, lock_factory, gates = tracker_mode(self.backend_factory, self.min_points)
        self.session = VisualLockSession(backend_factory, gates=gates, seed_output=self.output,
                                         lock_factory=lock_factory)
        self.lock_epoch += 1
        self.session.lock.track_id = (1 << 60) + self.lock_epoch * 1024
        self.session.seed_diagnostics.max_writes = 64
        if allocate_backend:
            self.session.prepare(frame.width, frame.height)
        self.selection_resources_ready = True

    @on_native_owner
    def rebind_source(self, source, tracker_session, processing_mode):
        """Retire source-scoped resources on the existing native owner only.

        The resident worker serializes this with image work. It preserves the
        borrower/context, but never carries a selection or cached pixels into
        a different logical source session.
        """
        if source not in ('camera','sim') or processing_mode not in ('yolo','roi'):
            raise ValueError('invalid ROI source or processing mode')
        if not isinstance(tracker_session,str) or not tracker_session:
            raise ValueError('ROI source session required')
        if self.owner_ident is not None and self.owner_ident!=threading.get_ident():
            raise RuntimeError('ROI source retirement moved off its frame owner')
        if processing_mode=='roi' and not self.capable:
            raise RuntimeError(self.error or 'ROI unavailable')
        cleanup_faults=self.counts['cleanup_faults']
        self._cancel('source session changed')
        self._close_lock()
        self._retire_seeds('source session changed; select a new exact frame')
        if self.counts['cleanup_faults']!=cleanup_faults:
            raise RuntimeError(self.error)
        # Every queued command belongs to the outgoing logical session. Seeds
        # were explicitly refused above; old mode/lease controls cannot rearm.
        with self.commands.mutex:
            self.commands.queue.clear()
            self.commands.not_full.notify_all()
        self.generation+=1
        self.mode_revision+=1
        self.source,self.tracker_session=source,tracker_session
        if self.evidence_root.name in ('camera','sim'):
            self.evidence_root=self.evidence_root.parent/source  # evidence follows the live source
        self.processing_mode=processing_mode
        self.mode_result={}
        self._reset=self._overflow=self.retirement_requested=False
        self.abort_reason=None
        self.barrier_requested.clear()
        self.draining.clear()
        self.current_frame_id=self.last_verified_s=None
        self.yolo_skipped=processing_mode=='roi'
        self.counts['source_retirements']+=1

    @on_native_owner
    def retire(self, *, generation=None):
        """Release resources on their worker before removing the drained graph."""
        if not self.matches_generation(generation):
            return
        if self.owner_ident is not None and self.owner_ident != threading.get_ident():
            raise RuntimeError("ROI retirement moved off its frame owner")
        if self.owns_selection:
            raise RuntimeError("ROI retirement attempted during a lock")
        if self.selecting is not None:
            self._cancel("ROI window retired")
        self._close_lock()
        self._reset = False
        self.owner_ident = None
        self._retire_seeds("ROI identity history retired; open Select box again", generation=generation)

    def _retire_seeds(self, reason, *, generation=None):
        # Video can stop with an unconsumed heartbeat/seed in the router queue.
        # Keep control intent for the next lifecycle, but an old-window seed
        # must neither hold probes forever nor acquire from a new lease/cache.
        if not self.matches_generation(generation):
            return
        with self.commands.mutex:
            seeds = [item[0] for item in self.commands.queue
                     if isinstance(item[0], VisualRoiSeed) and item[2] == self.generation]
            controls = [item for item in self.commands.queue
                        if not isinstance(item[0], VisualRoiSeed) or item[2] != self.generation]
            self.commands.queue.clear()
            self.commands.queue.extend(controls)
            self.commands.not_full.notify_all()
        if any(isinstance(item[0], VisualRoiSeed) for item in controls):
            self.barrier_requested.set()
        else:
            self.barrier_requested.clear()
        for request in seeds:
            self._notify(request, False, reason, generation=generation)

    @on_native_owner
    def process(self, frame, buffer, *, decoded_pts_ns=None, owned_image=None):
        """Return a VPI Output or None. YOLO decisions belong to the caller."""
        if self.draining.is_set():
            return None
        # Ordinary metadata still advertises exact identity/capability, but no
        # cache/native/timing work belongs to the idle path.
        if (not self.cache_enabled and not self.owns_selection and not self._reset
                and self.abort_reason is None and self.selecting is None
                and not self.cache._frames):
            expected_domain = "jetson_monotonic" if self.source == "camera" else "pc_monotonic"
            if (frame is not None and frame.source_identity_verified
                    and frame.tracker_session == self.tracker_session
                    and frame.source_clock_domain == expected_domain
                    and (frame.width, frame.height) == (1280, 720)):
                self.last_verified_s = self.clock()
                self.current_frame_id = frame.frame_id
            return None
        started = time.perf_counter_ns()
        if self.owner_ident is None:
            self.owner_ident = threading.get_ident()
        elif self.owner_ident != threading.get_ident():
            raise RuntimeError("ROI native work moved off its frame owner")
        self.vpi_ms = 0.0
        result = None
        self.native_idle.clear()
        try:
            if self._abort_on_owner():
                return None
            if self._reset:
                self._close_lock()
                self._reset = False
            if self.retirement_requested:
                return None
            if not self.capable:
                return None
            expected_domain = "jetson_monotonic" if self.source == "camera" else "pc_monotonic"
            if frame is None and not self.owns_selection:
                # Graph attachment can expose an ordinary in-flight frame whose
                # source header is unavailable. It grants no cache/seed authority,
                # but must not tombstone a new editor before its first exact frame.
                self.counts["selecting_identity_misses"] += 1
                return None
            if (frame is None or not frame.source_identity_verified
                    or frame.tracker_session != self.tracker_session
                    or frame.source_clock_domain != expected_domain
                    or (frame.width, frame.height) != (1280, 720)):
                self._cancel("verified source frame unavailable")
                self._close_lock()
                return None
            self.last_verified_s = self.clock()
            self.current_frame_id = frame.frame_id
            if not self.cache_enabled and not self.owns_selection:
                self.expire_cache()
                return None
            if self.active is None:
                if self.prepare_on_select and self.cache_enabled and self.session is None:
                    prepare_started = time.perf_counter_ns()
                    self._prepare_lock(frame, allocate_backend=True)
                    self.counts["selection_preparations"] += 1
                    self.selection_prepare_ms = (time.perf_counter_ns()-prepare_started)/1e6
                    # This image predates cold preparation. Retire it; the
                    # one-slot worker will cache fresh real images next.
                    self.counts["preparation_frames_retired"] += 1
                    return None
                self.cache.add(frame, owned_image if owned_image is not None else self.borrower.clone(buffer),
                               decoded_pts_ns=decoded_pts_ns)
                self.counts["cache_copies"] += 1
                if self.pending is not None:
                    request, received_s = self.pending
                    self.acquiring = request
                    self.pending = None
                    replay = self.cache.replay_from(request)
                    if self.clock() - received_s > .5 or replay is None:
                        self._cancel("exact source frame absent or stale")
                        self._close_lock()
                        return None
                    self._prepare_lock(frame)
                    # Visual IDs cannot collide with YOLO IDs or a previous ROI
                    # lock: controller PID/estimator histories key on identity.
                    box = seed_box(request, frame.width, frame.height, self.seed_box_scale)
                    # Every cached image, not 75 ms steps: a fast target moves too far
                    # between sampled frames (ROI bench, 2026-11-04).
                    acquisition = acquire_cached(self.session, replay, box)
                    self.counts["vpi_seed_steps"] += len(acquisition.steps)
                    result = acquisition.result
                    self.vpi_ms = sum(step.processing_ms for step in acquisition.steps)
                    self.logs["acquisitions"].write(json.dumps(dict(request=request.as_message(),
                        accepted=acquisition.accepted, reason=acquisition.reason,
                        gates=asdict(self.session.lock.gates),
                        steps=acquisition.audit(self.cache.decoded_pts))) + "\n")
                    self.logs["acquisitions"].flush()
                    if acquisition.accepted:
                        self._notify(request, True, acquisition.reason)
                        self.active = request
                        self.acquiring = None
                    else:
                        self._cancel(acquisition.reason)
                    self.cache.clear()
            else:
                from contextlib import nullcontext
                with (nullcontext(owned_image) if owned_image is not None else self.borrower.borrow(buffer)) as image:
                    result = self.session.update(frame, image)
                self.counts["vpi_updates"] += 1
                self.vpi_ms = result.processing_ms
                if result.decision.state == "lost":
                    self._cancel(result.decision.reason)
            if self._abort_on_owner():
                return None
            if result is not None:
                self.logs["frames"].write(json.dumps(dict(
                    frame=frame.model_dump(mode="json"), state=result.decision.state,
                    reason=result.decision.reason, box=result.decision.box,
                    selected=result.snapshot.selection is not None, vpi_ms=self.vpi_ms,
                    yolo_skipped=self.yolo_skipped, skipped_before=self.skipped_before,
                    frame_work_ms=(time.perf_counter_ns()-started)/1e6)) + "\n")
                if self.active is None:
                    self._close_lock()
            return result
        except Exception as exc:
            # Native and evidence failures withdraw capability, never the video owner.
            self.error = f"ROI unavailable: {exc}"
            self.capable = False
            print(f"[deepstream.roi] {self.error}; YOLO remains available", flush=True)
            self._cancel(self.error)
            self._close_lock()
            return None
        finally:
            # Covers early returns (including withdrawn capability) as well
            # as an unexpected empty acquisition/update. Never leave a client
            # owning a request whose frame could not produce an ROI result.
            if result is None and self.owns_selection:
                self._cancel(self.error or "ROI frame produced no visual lock result")
                self._close_lock()
            self.frame_work_ms = (time.perf_counter_ns()-started)/1e6
            self.timings.append((self.frame_work_ms, self.vpi_ms, self.yolo_skipped))
            self.native_idle.set()

    def snapshot(self, frame, result):
        # Acquisition can fail on a historical catch-up image. Never publish it
        # as current geometry, nor inherit detector selection on a skipped frame.
        if (self.abort_reason is None and result is not None and result.snapshot.frame == frame
                and (result.snapshot.selection is None or self.owns_selection)):
            return result.snapshot.model_copy(update={"sequence": frame.frame_id})
        return PerceptionSnapshotV2(sequence=frame.frame_id, frame=frame)

    def status(self):
        probes = self.probe_status if self.probe_state is None else self.probe_state()
        return dict(**probes, roi_window_generation=self.generation,
            processing_mode=self.processing_mode, mode_revision=self.mode_revision, **self.mode_result,
            roi_window_retiring=self.retirement_requested,
            roi_selection_id=self.selecting,
            roi_capable=self.capable, roi_error=self.error,
            roi_active=self.owns_selection and self.abort_reason is None,
            roi_request_id=None if self.active is None or self.abort_reason is not None else self.active.request_id,
            frame_work_ms=self.frame_pipeline_ms, roi_frame_work_ms=self.frame_work_ms, vpi_ms=self.vpi_ms,
            selector_pause_ms=self.selector_pause_ms,
            roi_timing_scope="ROI workflow only; no idle ROI frame/packet callbacks",
            yolo_skipped=self.yolo_skipped, roi_counts=dict(self.counts),
            roi_cache_enabled=self.cache_enabled, roi_cache_frames=len(self.cache._frames),
            roi_prepare_on_select=self.prepare_on_select,
            roi_selection_prepare_ms=self.selection_prepare_ms,
            roi_selection_resources_ready=self.selection_resources_ready,
            roi_cache_capacity=self.cache.capacity, roi_cache_rgba_bytes=16*1280*720*4)

    def next_status_sequence(self):
        with self.sequence_lock:
            self.sequence += 1
            return self.sequence

    def source_status(self):
        sequence = self.next_status_sequence()
        ready = (self.capable and self.last_verified_s is not None
                 and 0 <= self.clock()-self.last_verified_s <= .25)
        cancelling = self.active or self.acquiring or (self.pending[0] if self.pending else None)
        terminal = (dict(request_id=cancelling.request_id, selection_id=self.selecting,
                         reason=self.abort_reason)
                    if cancelling is not None and self.abort_reason is not None else self.terminal)
        return dict(type="visual_roi_status_v1", source_mode=self.source,
            tracker_session=self.tracker_session, sequence=sequence,
            source_ready=ready, control_disabled=False, managed_mode=self.source,
            selection_owner="visual_lock" if (self.explicit_modes and self.processing_mode == 'roi'
                or self.owns_selection and self.abort_reason is None) else "detector",
            active_request_id=None if self.active is None or self.abort_reason is not None else self.active.request_id,
            roi_frame_id=self.current_frame_id,
            terminal_request_id=terminal["request_id"], reason=terminal["reason"],
            terminal_selection_id=terminal.get("selection_id"),
            terminal_window_generation=terminal.get("generation", self.generation),
            **self.lease_result,
            **self.status())

    @on_native_owner
    def close(self):
        """Must run on the native owner before the queue and EGL display stop."""
        if self.owner_ident is not None and self.owner_ident != threading.get_ident():
            raise RuntimeError("ROI teardown moved off its frame owner")
        self.abort("runtime stopped")
        self._abort_on_owner()
        self.owner_ident = None
