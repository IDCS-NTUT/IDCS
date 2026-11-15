"""Pure step-to-encoder anchoring shared by physical bridges; no device I/O."""
class StepAnchor:
    """Place the step count in the encoder's absolute frame.

    The motor's step count (0x33, "pulses received") starts wherever the motor
    last left it and does not follow firmware-internal moves (F4 relative
    moves, homing), so its absolute value drifts away from the axis position;
    on 2026-09-28 it read 30 rad from the encoder after a night of probes and
    the envelope limits blocked every command. Position is the encoder reading
    at anchoring plus the step change since: fast step-count feedback, absolute
    reference from the encoder.
    """

    def __init__(self) -> None:
        self._offset: dict[int, int] = {}
        self._last_steps: dict[int, int] = {}

    def observe_steps(self, addr: int, step_counts: int) -> int | None:
        """Anchored position in encoder counts, or None until anchored."""
        self._last_steps[addr] = step_counts
        offset = self._offset.get(addr)
        return None if offset is None else step_counts + offset

    def observe_encoder(self, addr: int, encoder_counts: int) -> bool:
        """Anchor ``addr`` on its first encoder reading after a step reading."""
        if addr in self._offset or addr not in self._last_steps:
            return False
        self._offset[addr] = encoder_counts - self._last_steps[addr]
        return True
