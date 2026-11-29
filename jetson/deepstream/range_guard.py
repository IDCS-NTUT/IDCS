"""Per-track known-size range qualification for current V2 video frames.

This is deliberately independent of controller authority. A held value is
bounded, source-session scoped, and never refreshed by a suspect box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from common.camera import CameraIntrinsics
from common.perception import PerceptionSnapshotV2
from common.ranging import KnownSizeRangingConfig, estimate_normalized_distance


@dataclass(frozen=True)
class RangeGuardPolicy:
    hold_s: float = 0.25
    # A coasting track (YOLO missed it, NvDCF holds it) keeps its last
    # measured range this long: the published coast lasts up to
    # deepstream.shadow_tracks.max_age_frames (120 = 2 s at 60 fps). Without
    # range the rules call a drone benign and the planner cannot engage it
    # (15% of SIM Swarm frames had tracks but no selection, 2026-11-10). The
    # held range ages over the coast; aim follows the box bearing, not range.
    coast_hold_s: float = 2.0
    # After the accepted range expires, this many consecutive detections that
    # agree with each other, and keep the accepted box's aspect ratio (a real
    # range change scales width and height together; partial obstruction
    # does not), replace it. One odd box still cannot. Without this a drone
    # re-detected at a new range was never ranged again.
    requalify_detections: float = 3.0
    edge_margin_px: float = 2.0
    jump_slack_fraction: float = 0.10
    max_fractional_change_per_s: float = 1.0

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RangeGuardPolicy":
        camera = config.get("camera", {})
        ranging = camera.get("known_size_ranging", {}) if isinstance(camera, Mapping) else {}
        raw = ranging.get("quality", {}) if isinstance(ranging, Mapping) else {}
        if not isinstance(raw, Mapping):
            raise ValueError("camera.known_size_ranging.quality must be a mapping")
        values = {}
        for name in ("hold_s", "coast_hold_s", "requalify_detections", "edge_margin_px",
                     "jump_slack_fraction", "max_fractional_change_per_s"):
            try:
                value = float(raw.get(name, getattr(cls, name)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"camera.known_size_ranging.quality.{name} must be numeric") from exc
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"camera.known_size_ranging.quality.{name} must be finite and nonnegative")
            values[name] = value
        return cls(**values)


@dataclass(frozen=True)
class _QualifiedSample:
    class_id: str
    distance_m: float
    source: str
    accepted_s: float
    aspect: float = 0.0  # box width/height (pixels) when measured


_RANGE_FIELDS = ("distance_m", "distance_src", "distance_quality", "distance_age_ms")


class KnownSizeRangeGuard:
    def __init__(self, config: Mapping[str, Any], labels: Mapping[str, str]) -> None:
        self._config = config
        self._labels = labels
        self.ranging = KnownSizeRangingConfig.from_raw_config(config)
        self.policy = RangeGuardPolicy.from_config(config)
        self._frame_size: tuple[int, int] | None = None
        self._source: tuple[str, str | None] | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._samples: dict[int, _QualifiedSample] = {}
        self._rejected: dict[int, list[tuple[float, float]]] = {}  # consecutive rejected (distance, aspect)
        self._last_now_s: float | None = None
        # The async selector qualifies a frame before submitting it and again
        # on the published copy: the second pass reuses the first (one frame,
        # one piece of evidence).
        self._frame_key: tuple | None = None
        self._frame_ranges: dict[int, dict] = {}

    def _reset_if_source_changed(self, snapshot: PerceptionSnapshotV2, now_s: float) -> None:
        frame = snapshot.frame
        frame_size = (frame.width, frame.height)
        source = (frame.source_clock_domain, frame.tracker_session)
        if (frame_size != self._frame_size or source != self._source or
                (self._last_now_s is not None and now_s < self._last_now_s)):
            self._samples.clear()
            self._rejected.clear()
            from common.camera import intrinsics_for_source
            # SIM frames (PC clock) range with the SIM renderer's camera; camera frames with the real one (2026-11-29).
            self._intrinsics = intrinsics_for_source(self._config, frame_size,
                                                     sim=frame.source_clock_domain == "pc_monotonic")
            self._frame_size = frame_size
            self._source = source
        self._last_now_s = now_s

    @staticmethod
    def _with_ranges(snapshot: PerceptionSnapshotV2, ranges: dict[int, dict]) -> PerceptionSnapshotV2:
        """``snapshot`` with exactly the given range fields (other assessment fields kept)."""
        assessments = {item.track_id: item.model_dump(mode="json", exclude_none=True) for item in snapshot.assessments}
        live_ids = {track.track_id for track in snapshot.tracks}
        out = []
        for track_id in live_ids:
            values = assessments.get(track_id, {"track_id": track_id})
            for field in _RANGE_FIELDS:
                values.pop(field, None)
            values.update(ranges.get(track_id, {}))
            if len(values) > 1:
                out.append(values)
        payload = snapshot.model_dump(mode="json")
        payload["assessments"] = out
        return PerceptionSnapshotV2.model_validate(payload)

    def _touches_edge(self, box: Any, frame_size: tuple[int, int]) -> bool:
        width, height = frame_size
        margin = self.policy.edge_margin_px
        return (box.x * width <= margin or box.y * height <= margin or
                (1.0 - box.x - box.w) * width <= margin or
                (1.0 - box.y - box.h) * height <= margin)

    def apply(self, snapshot: PerceptionSnapshotV2, *, now_s: float) -> PerceptionSnapshotV2:
        """Replace stale range fields with measured, briefly held, or no range."""

        if not math.isfinite(now_s) or now_s < 0.0:
            raise ValueError("range guard now_s must be finite and nonnegative")
        if not self.ranging.enabled:
            return snapshot
        self._reset_if_source_changed(snapshot, now_s)
        assert self._intrinsics is not None and self._frame_size is not None
        frame_key = (now_s, snapshot.frame.tracker_session, snapshot.frame.frame_id, snapshot.frame.source_time_ns,
                     tuple((t.track_id, t.missed_frames, t.box.x, t.box.y, t.box.w, t.box.h) for t in snapshot.tracks))
        if frame_key == self._frame_key:
            return self._with_ranges(snapshot, self._frame_ranges)
        assessments = {
            item.track_id: item.model_dump(mode="json", exclude_none=True)
            for item in snapshot.assessments
        }
        for track in snapshot.tracks:
            values = assessments.get(track.track_id, {"track_id": track.track_id})
            for field in ("distance_m", "distance_src", "distance_quality", "distance_age_ms"):
                values.pop(field, None)
            previous = self._samples.get(track.track_id)
            if previous is not None and previous.class_id != track.class_id:
                previous = None
                self._samples.pop(track.track_id, None)
            candidate = None
            aspect = (track.box.w * self._frame_size[0]) / max(track.box.h * self._frame_size[1], 1e-9)
            if track.missed_frames == 0 and not self._touches_edge(track.box, self._frame_size):
                candidate = estimate_normalized_distance(
                    class_id=track.class_id,
                    width_norm=track.box.w,
                    height_norm=track.box.h,
                    frame_size=self._frame_size,
                    label_map=self._labels,
                    intrinsics=self._intrinsics,
                    config=self.ranging,
                )
            if candidate is not None and previous is not None:
                # Do not let an indefinitely occluded but still tracked box
                # become acceptable solely because wall time has passed.
                elapsed = min(max(0.0, now_s - previous.accepted_s), self.policy.hold_s)
                permitted = (self.policy.jump_slack_fraction +
                             self.policy.max_fractional_change_per_s * elapsed)
                if abs(candidate.distance_m / previous.distance_m - 1.0) > permitted:
                    rejected = self._rejected.setdefault(track.track_id, [])
                    rejected.append((candidate.distance_m, aspect))
                    del rejected[:-int(self.policy.requalify_detections)]
                    expired = now_s - previous.accepted_s > self.policy.hold_s
                    distances = [d for d, _ in rejected]
                    slack = self.policy.jump_slack_fraction
                    agree = (len(rejected) >= self.policy.requalify_detections
                             and max(distances) / min(distances) - 1.0 <= slack
                             and previous.aspect > 0
                             and all(abs(a / previous.aspect - 1.0) <= slack for _, a in rejected))
                    if not (expired and agree):
                        candidate = None
            if candidate is not None:
                self._rejected.pop(track.track_id, None)
                previous = _QualifiedSample(track.class_id, candidate.distance_m,
                                            candidate.source, now_s, aspect)
                self._samples[track.track_id] = previous
                values.update(distance_m=previous.distance_m, distance_src=previous.source,
                              distance_quality="measured", distance_age_ms=0.0)
            elif previous is not None and 0.0 <= now_s - previous.accepted_s <= (
                    self.policy.coast_hold_s if track.missed_frames > 0 else self.policy.hold_s):
                values.update(distance_m=previous.distance_m, distance_src=previous.source,
                              distance_quality="held",
                              distance_age_ms=(now_s - previous.accepted_s) * 1000.0)
            if len(values) > 1:
                assessments[track.track_id] = values
            else:
                assessments.pop(track.track_id, None)
        live_ids = {track.track_id for track in snapshot.tracks}
        assessments = {track_id: item for track_id, item in assessments.items() if track_id in live_ids}
        self._frame_key = frame_key
        self._frame_ranges = {track_id: {k: item[k] for k in _RANGE_FIELDS if k in item}
                              for track_id, item in assessments.items()}
        # Keep an expired sample only while its track is still present; it
        # remains a continuity reference but never becomes a held range again.
        self._samples = {track_id: item for track_id, item in self._samples.items()
                         if track_id in live_ids}
        self._rejected = {track_id: item for track_id, item in self._rejected.items() if track_id in live_ids}
        payload = snapshot.model_dump(mode="json")
        payload["assessments"] = list(assessments.values())
        return PerceptionSnapshotV2.model_validate(payload)
