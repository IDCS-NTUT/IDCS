"""Latest-only, out-of-probe learned target-selection service.

DeepStream pad probes must never wait for model lifecycle, range estimation, or
policy inference.  This service owns those operations in a separate CPU
process.  The probe submits compact metadata snapshots and applies only the
most recent completed result for matching NvDCF IDs while it remains fresh.
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import queue
import time
import threading
from contextlib import nullcontext

import zmq
from common.zmq_keepalive import keepalive_context
from pathlib import Path
from typing import Any, Mapping, Sequence

from common.live_config import runtime_bundle
from common.operator_commands import OperatorSelection, parse_selection
from common.target_authority import SelectionReceiver
from common.perception import PerceptionSnapshotV2, TargetSelectionV2
from jetson.deepstream.target_selection import (
    DeepStreamTargetSelector,
    _class_labels,
    normalize_snapshot_class_labels,
)
from jetson.deepstream.range_guard import KnownSizeRangeGuard


OPERATOR_LOCK_POLICY = "operator_lock"
# The worker decides on about one frame in six (10 Hz, latest only). When its
# latest decision selects nothing, keep the previous planner choice while that
# track is still present and the choice is this recent: one unlucky sampled
# frame otherwise blanked ~100 ms of selection (SIM Swarm 2026-11-10: tracks
# present but nothing selected on 21% of frames; replay 393 -> 149 frames with
# per-frame ranges for the worker, 0.5 s carry).
PLANNER_CARRY_S = 0.5
# Silence removes the applied lock, but preserves Operator mode (no planner
# fallback). The last target classes are kept; the agent persists them.
OPERATOR_STALE_S = 2.0


def _put_latest(target: Any, value: object) -> None:
    while True:
        try:
            target.put_nowait(value)
            return
        except queue.Full:
            try:
                target.get_nowait()
            except queue.Empty:
                return


def _worker(config_snapshot: Mapping[str, Any], config_digest: str, requests: Any, results: Any,
            roi_gate=None) -> None:
    mount_pose = None
    try:
        config = copy.deepcopy(config_snapshot)
        learned = config.setdefault("swarm_eval", {}).setdefault("learned_model", {})
        # The service itself provides scheduling; avoid another nested worker.
        learned["async_worker"] = False
        selector = DeepStreamTargetSelector(config)
        # Mount pose for the flight-intent model (read-only pose subscriber).
        if (config.get("swarm_eval", {}).get("intent_model") or {}).get("enabled"):
            from jetson.deepstream.mount_pose import MountPoseHistory
            mount_pose = MountPoseHistory(str(config["net"]["zmq_gimbal_state"]))
        intent_log = {"frames": 0, "posed": 0, "next_s": time.monotonic() + 10.0}
        rate_hz = float(learned.get("max_update_rate_hz") or 10.0)
        interval_s = 1.0 / max(rate_hz, 0.1)
        next_run_s = 0.0
        pending: Mapping[str, Any] | None = None
        _put_latest(results, {"type": "ready", "config_digest": config_digest})
        while True:
            # Pose reception is independent of GPU policy work. ROI may pause
            # policy for minutes; it must not leave this SUB at its high-water
            # mark and then drain an unbounded backlog inside the ROI gate.
            if mount_pose is not None:
                mount_pose.poll(max_messages=256)
            timeout_s = max(0.0, next_run_s - time.monotonic()) if pending is not None else None
            if mount_pose is not None:
                timeout_s = min(.05, timeout_s) if timeout_s is not None else .05
            try:
                incoming = requests.get(timeout=timeout_s)
            except queue.Empty:
                incoming = None
            if incoming is None and pending is None:
                continue
            if incoming is None:
                snapshot = pending
                pending = None
            else:
                if incoming.get("type") == "stop":
                    return
                pending = incoming
                # Coalesce every queued frame before executing a policy update.
                while True:
                    try:
                        newer = requests.get_nowait()
                    except queue.Empty:
                        break
                    if newer.get("type") == "stop":
                        return
                    pending = newer
                if time.monotonic() < next_run_s:
                    continue
                snapshot = pending
                pending = None
            if snapshot is None:
                continue
            # The parent waits for this bounded critical section before VPI
            # acquisition. Pending pre-ROI jobs cannot consume GPU time later.
            with roi_gate[1] if roi_gate is not None else nullcontext():
                if roi_gate is not None and (roi_gate[0].is_set()
                        or snapshot.get("roi_epoch", 0) != roi_gate[2].value):
                    continue
                source = PerceptionSnapshotV2.model_validate(snapshot["snapshot"])
                requested_digest = snapshot.get("config_digest", config_digest)
                if requested_digest != config_digest:
                    try:
                        updated = copy.deepcopy(snapshot["config"])
                        updated.setdefault("swarm_eval", {}).setdefault("learned_model", {})["async_worker"] = False
                        selector.reconfigure(updated)
                        config_digest = requested_digest
                    except (ValueError, TypeError, KeyError) as exc:
                        _put_latest(results, {"type": "error", "message": str(exc),
                                              "config_digest": config_digest})
                        continue
                operator = snapshot.get("operator") or {}
                selector.bind_source_session(source.frame.tracker_session)
                selector.set_operator(target_classes=operator.get("target_classes"),
                                      lock_track_id=operator.get("lock_track_id"))
                intent_pose = None
                if mount_pose is not None:
                    intent_pose = mount_pose.pose_at(source.frame.source_time_ns, source.frame.source_clock_domain)
                planner_started_ns = time.monotonic_ns()
                selected = selector.select_snapshot(source, now_s=time.monotonic(), intent_pose=intent_pose,
                                                    range_qualified=bool(snapshot.get("range_qualified")))
                planner_finished_ns = time.monotonic_ns()
                if mount_pose is not None:
                    # Evidence that the intent model runs live: journal every 10 s.
                    intent_log["frames"] += 1
                    intent_log["posed"] += intent_pose is not None
                    if time.monotonic() >= intent_log["next_s"]:
                        planner = getattr(selector, "_planner", None)
                        print("[intent] " + json.dumps(dict(
                            frames=intent_log["frames"], posed=intent_log["posed"],
                            tracks=len(getattr(planner, "latest_intent", {}) or {}),
                            stats=dict(getattr(planner, "intent_stats", {}) or {}),
                            selection_commitment=dict(getattr(getattr(planner, "_commitment", None),
                                                              "stats", {}) or {}))), flush=True)
                        intent_log.update(frames=0, posed=0, next_s=time.monotonic() + 10.0)
            _put_latest(
                results,
                {
                    "type": "result",
                    "config_digest": config_digest,
                    "roi_epoch": snapshot.get("roi_epoch", 0),
                    "snapshot": selected.model_dump(mode="json"),
                    # These are child-process monotonic timestamps.  The parent
                    # attaches them to this immutable source frame when it
                    # receives the result; they measure the actual planner job,
                    # not queueing or result polling.
                    "frame_id": source.frame.frame_id,
                    "planner_job_start": planner_started_ns,
                    "planner_job_end": planner_finished_ns,
                },
            )
            next_run_s = time.monotonic() + interval_s
    except Exception as exc:
        _put_latest(results, {"type": "error", "message": str(exc)})
    finally:
        if mount_pose is not None:
            mount_pose.close()


def _apply_completed_snapshot(
    current: PerceptionSnapshotV2,
    completed: PerceptionSnapshotV2,
    *,
    lock_track_id: int | None = None,
    target_classes: Sequence[str] | None = None,
    selection_mode: str = "planner",
) -> tuple[PerceptionSnapshotV2, bool]:
    """Apply an older decision only where tracker identity is still present.

    The operator's lock wins on the frame it applies to while the locked
    track is present; a planner choice of a class the operator no longer
    targets is dropped until the worker catches up.
    """

    current_track_ids = {track.track_id for track in current.tracks}
    visible_track_ids = {track.track_id for track in current.tracks
                         if track.missed_frames == 0 and track.confidence > 0}
    if selection_mode == "operator" and lock_track_id not in visible_track_ids:
        return current.model_copy(update={"selection": None}), False
    if lock_track_id is not None and lock_track_id in visible_track_ids:
        frame = current.frame
        locked = TargetSelectionV2(
            track_id=lock_track_id, source_frame_id=frame.frame_id, applied_frame_id=frame.frame_id,
            selected_time_ns=time.monotonic_ns(), selection_clock_domain=frame.observation_clock_domain,
            policy=OPERATOR_LOCK_POLICY,
        )
        payload = current.model_dump(mode="json")
        payload.update({
            "assessments": [item.model_dump(mode="json") for item in completed.assessments
                            if item.track_id in current_track_ids],
            "selection": locked.model_dump(mode="json"),
        })
        return PerceptionSnapshotV2.model_validate(payload), True
    assessments = tuple(
        item for item in completed.assessments
        if item.track_id in current_track_ids
    )
    classes = {track.track_id: track.class_id.strip().lower() for track in current.tracks}
    wanted = None if target_classes is None else {str(c).strip().lower() for c in target_classes}
    selection = None
    if (
        completed.selection is not None
        and completed.selection.track_id in current_track_ids
        and (wanted is None or classes[completed.selection.track_id] in wanted)
    ):
        selection = completed.selection.model_copy(update={
            "applied_frame_id": current.frame.frame_id,
        })
    payload = current.model_dump(mode="json")
    payload.update({
        "assessments": [item.model_dump(mode="json") for item in assessments],
        "selection": None if selection is None else selection.model_dump(mode="json"),
    })
    return PerceptionSnapshotV2.model_validate(payload), selection is not None


def _result_is_fresh(
    current: PerceptionSnapshotV2,
    completed: PerceptionSnapshotV2,
    *,
    received_ns: int | None,
    now_ns: int,
    max_age_ns: int,
) -> bool:
    """Require both bounded local reuse and comparable, ordered source frames."""
    source = completed.frame
    frame = current.frame
    if received_ns is None or not 0 <= now_ns - received_ns <= max_age_ns:
        return False
    if not frame.tracker_session or frame.tracker_session != source.tracker_session:
        return False
    if (frame.observation_clock_domain != source.observation_clock_domain
            or frame.source_clock_domain != source.source_clock_domain):
        return False
    return (
        frame.frame_id >= source.frame_id
        and frame.source_time_ns >= source.source_time_ns
        and 0 <= frame.observed_time_ns - source.observed_time_ns <= max_age_ns
    )


class AsyncDeepStreamTargetSelector:
    """Non-blocking bridge used exclusively by the DeepStream metadata probe."""

    def __init__(self, config_paths: Sequence[Path], *, operator_endpoint: str | None = None,
                 initial_bundle=None, enable_roi_pause=False, frame_trace=None) -> None:
        bundle = (runtime_bundle(config_paths, required_sections=("swarm_eval",))
                  if initial_bundle is None else initial_bundle)
        self._operator_ctx: zmq.Context | None = None
        self._operator_sub: zmq.Socket | None = None
        self._operator: OperatorSelection | None = None
        self._operator_s: float | None = None
        self._selection_receiver = SelectionReceiver()
        self._frame_trace = frame_trace
        self._session_lock=threading.RLock()
        self._source='camera'
        self.operator_locked_frames = 0
        self.carried = 0
        self._planner_carry = None  # (tracker session, selection, chosen at s)
        if operator_endpoint:
            self._operator_ctx = keepalive_context()
            self._operator_sub = self._operator_ctx.socket(zmq.SUB)
            self._operator_sub.setsockopt(zmq.CONFLATE, 1)
            self._operator_sub.setsockopt(zmq.LINGER, 0)
            self._operator_sub.setsockopt_string(zmq.SUBSCRIBE, "")
            self._operator_sub.connect(operator_endpoint)
        learned = bundle.data.get("swarm_eval", {}).get("learned_model", {})
        max_age_ms = float(learned.get("max_result_age_ms", 150.0))
        if not math.isfinite(max_age_ms) or max_age_ms < 0:
            raise ValueError("swarm_eval.learned_model.max_result_age_ms must be finite and nonnegative")
        self._max_result_age_ns = int(max_age_ms * 1_000_000)
        self._ctx = mp.get_context("spawn")
        self._requests = self._ctx.Queue(maxsize=1)
        self._results = self._ctx.Queue(maxsize=1)
        self._roi_gate = ((self._ctx.Event(), self._ctx.Lock(), self._ctx.Value("Q", 0))
                          if enable_roi_pause else None)
        self._latest: Mapping[str, Any] | None = None
        self._latest_received_ns: int | None = None
        self._labels = _class_labels(bundle.data)
        self._range_guard = KnownSizeRangeGuard(bundle.data, self._labels)
        self._config_digest = bundle.digest
        self._config = bundle.mutable_copy()
        self._worker_config_digest = bundle.digest
        self._error: str | None = None
        self.submitted = 0
        self.applied = 0
        self._process = self._ctx.Process(
            target=_worker,
            args=(bundle.mutable_copy(), bundle.digest, self._requests, self._results)
                 + ((self._roi_gate,) if self._roi_gate is not None else ()),
            daemon=True,
        )
        self._process.start()

    def _worker_fault(self):
        process = getattr(self, '_process', None)
        if process is not None and not process.is_alive():
            return f"selection worker exited (exitcode={process.exitcode})"
        return None

    def pause_for_roi(self):
        fault = self._worker_fault()
        if fault is not None:
            raise RuntimeError(fault)
        gate = self._roi_gate
        if gate is None or gate[0].is_set():
            return
        gate[0].set()
        if not gate[1].acquire(timeout=.5):
            raise RuntimeError("detector selection did not quiesce before ROI")
        try:
            gate[2].value += 1
            self._latest = self._latest_received_ns = None
        finally:
            gate[1].release()

    def resume_from_roi(self):
        gate = self._roi_gate
        if gate is not None and gate[0].is_set():
            gate[0].clear()
            self._latest = self._latest_received_ns = None

    def _roi_epoch(self):
        gate = getattr(self, "_roi_gate", None)
        return 0 if gate is None else gate[2].value

    def reset_source(self,source,*,processing_mode='yolo'):
        """Called behind the native input barrier, never from the GPU worker.

        Pending jobs retain their old gate epoch. The child's first new-session
        frame clears policy history without unloading its inference engine.
        Operator sockets remain exclusively owned by the metadata thread.
        """
        self._planner_carry=None
        if source not in ('camera','sim') or processing_mode not in ('yolo','roi'):
            raise ValueError('invalid selection source/mode')
        if self._roi_gate is None:raise RuntimeError('resident source reset needs worker fencing')
        with self._session_lock:
            self.pause_for_roi()
            # Even if already paused for ROI, retire the former source epoch.
            self._roi_gate[2].value+=1
            self._source=source
            self._latest=self._latest_received_ns=None
            self._operator=self._operator_s=None
            self._range_guard=KnownSizeRangeGuard(self._config,self._labels)
            if processing_mode=='yolo':self.resume_from_roi()

    def reconfigure(self, config: Mapping[str, Any], config_digest: str) -> None:
        """Probe safe point; each queued frame carries the desired revision.

        Coalescing frames cannot lose a config update. Results from the older
        revision are discarded until the worker acknowledges this revision.
        """
        self.apply_settings(self.prepare_settings(config, config_digest))

    def prepare_settings(self, config: Mapping[str, Any], config_digest: str):
        """Pure policy construction; may run on the preparation worker."""
        from common.control import ControlConfig
        ControlConfig.from_raw_config(config, (1280, 720))
        guard = KnownSizeRangeGuard(config, self._labels)
        return copy.deepcopy(config), guard, config_digest

    def apply_settings(self, prepared):
        """Metadata-probe safe point: only swap prepared policy references."""
        self._config, self._range_guard, self._config_digest = prepared
        self._latest = None
        self._latest_received_ns = None

    def submit_and_apply_snapshot(
        self,
        snapshot: PerceptionSnapshotV2,
    ) -> PerceptionSnapshotV2:
        with getattr(self,'_session_lock',nullcontext()):
            return self._submit_snapshot(snapshot)

    def _submit_snapshot(self,snapshot):
        # Semantic labels are immediate and deterministic; expensive policy
        # work remains in the latest-only service process.
        current = normalize_snapshot_class_labels(snapshot, self._labels)
        fault = self._worker_fault()
        if fault is not None:
            self._error = fault
            self._latest = self._latest_received_ns = self._planner_carry = None
            return current.model_copy(update={"selection": None})
        now_s = time.monotonic()
        lock, classes = self._poll_operator()
        # Range is qualified here on every frame (the worker sees one in six);
        # the worker uses these ranges, and the published copy below reuses
        # this frame's qualification.
        trace = getattr(self, '_frame_trace', None)  # tests build selectors without __init__
        if trace is not None:trace.mark_frame('range_guard_entry',time.monotonic_ns(),current.frame.frame_id)
        qualified = self._range_guard.apply(current, now_s=now_s)
        if trace is not None:trace.mark_frame('range_guard_exit',time.monotonic_ns(),current.frame.frame_id)
        _put_latest(self._requests, {
            "roi_epoch": self._roi_epoch(),
            "config": self._config, "config_digest": self._config_digest,
            "snapshot": qualified.model_dump(mode="json"), "range_qualified": True,
            "operator": {"lock_track_id": lock, "target_classes": None if classes is None else list(classes)},
        })
        self.submitted += 1
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                break
            if (result.get("type") == "result"
                    and result.get("roi_epoch", 0) == self._roi_epoch()
                    and result.get("config_digest", self._config_digest) == self._config_digest):
                trace = getattr(self, "_frame_trace", None)
                if trace is not None and isinstance(result.get("frame_id"), int):
                    trace.mark_frame("planner_job_start", int(result["planner_job_start"]), result["frame_id"])
                    trace.mark_frame("planner_job_end", int(result["planner_job_end"]), result["frame_id"])
                self._worker_config_digest = result.get("config_digest", self._config_digest)
                self._latest = result
                self._latest_received_ns = time.monotonic_ns()
                self._error = None
            elif result.get("type") == "error":
                self._error = str(result.get("message"))
                self._latest = None
                self._latest_received_ns = None
        result = self._latest
        completed = current
        if result is not None:
            candidate = PerceptionSnapshotV2.model_validate(result["snapshot"])
            if _result_is_fresh(current, candidate, received_ns=self._latest_received_ns,
                                now_ns=time.monotonic_ns(), max_age_ns=self._max_result_age_ns):
                completed = candidate
            else:
                self._latest = None
                self._latest_received_ns = None
                result = None
        if self._operator_sub is not None and self._operator is None:
            # An agent may have persisted Operator mode. Wait for its first
            # authority message rather than briefly tracking a planner choice.
            return self._range_guard.apply(
                current.model_copy(update={"selection": None}), now_s=now_s)
        operator_mode = self._operator is not None and self._operator.selection_mode == "operator"
        source=getattr(self,'_source','camera')
        foreign_source = self._operator is not None and self._operator.source != source
        if result is None and lock is None and not operator_mode and not foreign_source:
            return self._carry_planner_choice(self._range_guard.apply(current, now_s=now_s), classes, now_s)
        applied, selected = _apply_completed_snapshot(current, completed, lock_track_id=lock,
                                                      target_classes=classes,
                                                      selection_mode="operator" if operator_mode or foreign_source else "planner")
        if foreign_source:
            applied = applied.model_copy(update={"selection": None})
            selected = False
        if operator_mode:
            applied = self._selection_receiver.apply(applied, source,
                current.frame.tracker_session or "", time.monotonic())
            selected = applied.selection is not None
        if selected:
            self.applied += 1
            if applied.selection is not None and applied.selection.policy == OPERATOR_LOCK_POLICY:
                self.operator_locked_frames += 1
        # Worker assessments can predate this video frame. Requalify range on
        # the actual published track box, while keeping worker threat/rank.
        applied = self._range_guard.apply(applied, now_s=now_s)
        if operator_mode or foreign_source:
            return applied
        return self._carry_planner_choice(applied, classes, now_s)

    def _carry_planner_choice(self, applied, classes, now_s):
        """Record a planner choice; re-apply the last one when the worker's latest selects nothing."""
        selection = applied.selection
        session = applied.frame.tracker_session
        if selection is not None:
            if selection.policy != OPERATOR_LOCK_POLICY:
                self._planner_carry = (session, selection, now_s)
            else:
                self._planner_carry = None
            return applied
        carry = getattr(self, "_planner_carry", None)
        if carry is None or carry[0] != session or now_s - carry[2] > PLANNER_CARRY_S:
            return applied
        wanted = None if classes is None else {str(c).strip().lower() for c in classes}
        track = next((t for t in applied.tracks if t.track_id == carry[1].track_id), None)
        if track is None or (wanted is not None and track.class_id.strip().lower() not in wanted):
            return applied
        self.carried += 1
        return applied.model_copy(update={"selection": carry[1].model_copy(update={
            "applied_frame_id": applied.frame.frame_id})})

    def _poll_operator(self) -> tuple[int | None, tuple[str, ...] | None]:
        """(lock, target classes) from the operator agent; lock None when it is silent."""
        if self._operator_sub is None:
            return None, None
        try:
            raw = self._operator_sub.recv(zmq.NOBLOCK)
        except zmq.Again:
            raw = None
        if raw is not None:
            selection = parse_selection(raw)
            if selection is not None:
                now = time.monotonic()
                if self._selection_receiver.receive(raw, now):
                    self._operator = selection
                    self._operator_s = now
        if self._operator is None:
            return None, None
        fresh = self._operator_s is not None and time.monotonic() - self._operator_s <= OPERATOR_STALE_S
        classes = self._operator.target_classes or None
        return (self._operator.lock_track_id if fresh else None), classes

    def report(self) -> dict[str, int | bool | str | None]:
        return {
            "enabled": True,
            "mode": "latest_only_service",
            "config_digest": self._config_digest,
            "selection_config_digest": self._worker_config_digest,
            "submitted": self.submitted,
            "applied": self.applied,
            "worker_alive": self._process.is_alive(),
            "error": self._worker_fault() or self._error,
            "operator_connected": self._operator is not None,
            "operator_target_classes": None if self._operator is None else list(self._operator.target_classes),
            "operator_locked_frames": self.operator_locked_frames,
            "carried": self.carried,
        }

    def close(self) -> None:
        _put_latest(self._requests, {"type": "stop"})
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        # Nothing reads these any more: do not wait at exit to flush them.
        for q in (self._requests, self._results):
            q.cancel_join_thread()
            q.close()
        if self._operator_ctx is not None:
            self._operator_ctx.destroy(linger=0)
