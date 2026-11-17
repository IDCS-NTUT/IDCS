"""Bounded detector-evidence publication gate; never consumes truth or control."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CoastEvidence:
    birth: int
    confirmed: int = 0
    last_confidence: float | None = None


def allow_coast(*, confirmed, age, last_confidence, missed):
    """d_N3_cap3; first NvDCF publication has age 3 (probationAge=2)."""
    cap = 3 if age < 15 or last_confidence is None or last_confidence < .4 else 120
    return confirmed >= 3 and missed <= cap


class CoastingPublicationFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = {}
        self.previous_frame = None

    def update(self, observations, frame_id):
        # Repeated/out-of-order frames cannot accumulate detector evidence.
        if self.previous_frame is not None and frame_id <= self.previous_frame:
            self.reset()
        current = {}
        for o in observations:
            if o.track_id is None:
                continue
            old = self.history.get(o.track_id, CoastEvidence(frame_id))
            current[o.track_id] = CoastEvidence(old.birth,
                min(3, old.confirmed + int(o.detector_matched)),
                o.confidence if o.detector_matched else old.last_confidence)
        # Absent IDs are forgotten; size is bounded by the current metadata batch.
        self.history = current
        self.previous_frame = frame_id

    def age(self, track_id):
        return self.previous_frame - self.history[track_id].birth + 3

    def keep(self, track_id, missed):
        e = self.history[track_id]
        return allow_coast(confirmed=e.confirmed, age=self.age(track_id),
            last_confidence=e.last_confidence, missed=missed)
