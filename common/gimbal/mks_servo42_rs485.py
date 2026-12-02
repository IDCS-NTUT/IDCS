"""RS485 driver for MKS SERVO42D/57D_RS485 controllers in SR_CLOSE mode.

This module implements the minimal serial protocol pieces needed to talk to the
MKS SERVO42D/57D_RS485 boards over the RS485 bus described in the controller
manual included with the project. It covers the following commands:

- F1: status query
- F3: enable/disable motor
- F6: speed mode control
- FD: position mode control
- F5: absolute motion by axis (encoder counts), updatable while running
- F7: emergency stop
- 0x98: heartbeat protection time
- 0x31: read encoder "addition" (multi-turn) value

Frames are encoded as ``0xFA [addr] [func] [data...] [crc]`` for writes and
responses are expected as ``0xFB [addr] [func] [data...] [crc]``. The CRC is the
8-bit sum of all prior bytes in the frame (masked with ``0xFF``). The default
baudrate is 38,400 to match the qualified CH341 deployment and the motors'
persisted UART selector. RS485-level conversion happens in external hardware,
so no pyserial RS485 mode configuration is required here.
"""

from __future__ import annotations

import math
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Tuple

import serial


logger = logging.getLogger(__name__)


def _wrapped_delta(angle_now: float, angle_prev: float) -> float:
    return math.atan2(math.sin(angle_now - angle_prev), math.cos(angle_now - angle_prev))


MASTER_START = 0xFA
SLAVE_START = 0xFB
MULTI_COMMAND_START = 0xFC
DEFAULT_BAUDRATE = 256000  # drivers set to 256000 (8AH 07) on 2026-11-24 (user); 115200 (06) since 2026-11-22

# Pitch A's En level (85H) is the user's own setting, made on its display (2026-11-29: 00 = active low, so the
# unused, shaft-coupled pitch A powers up de-energized instead of fighting B). Software never rewrites it: no 85H,
# write-all (46H) or factory reset (3FH) to pitch A, to its group address (8DH 0x50, shared with B) or to broadcast.
USER_OWNED_EN_ADDRESSES = frozenset({0x00, 0x02, 0x50})
EN_OVERWRITING_FUNCS = frozenset({0x3F, 0x46, 0x85})
PITCH_A_ADDRESS = 0x02
PITCH_A_EN_LEVEL = 0x00          # active low (EN pin unconnected -> de-energized at power-up)
PARAM_EN_INDEX = 5               # En level in the 47H parameter block (manual 5.7.2, frame byte 9)


class UserOwnedSettingError(ValueError):
    """A command that would overwrite a driver setting the user owns on the driver display."""


def refuse_user_owned_write(addr: int, func: int) -> None:
    if (int(func) & 0xFF) in EN_OVERWRITING_FUNCS and (int(addr) & 0xFF) in USER_OWNED_EN_ADDRESSES:
        raise UserOwnedSettingError(
            f"refusing {int(func) & 0xFF:02X}H to address {int(addr) & 0xFF:#04x}: pitch A's En level is the "
            "user's setting (set on its display), software never rewrites it")


# The measured F6 speed model lives in common.gimbal.f6_speed (no serial
# import) so the simulated mount can use it; re-exported for existing callers.
from common.gimbal.f6_speed import (  # noqa: E402,F401
    encode_speed_level_payload, encode_speed_payload,
    F6_MAX_LEVEL,
    F6_MEASURED_MICROSTEPS_PER_S,
    F6_TABLE_MICROSTEPS_PER_REV,
    _f6_level_microsteps_per_s,
    f6_level_for_rate,
    f6_level_speed_rad_s,
    min_f6_speed_rad_s,
)


class RS485Error(Exception):
    """Base exception for RS485 communication failures."""


class RS485CRCError(RS485Error):
    """Raised when a CRC mismatch is detected."""


class RS485FramingError(RS485Error):
    """Raised when framing or addressing is incorrect."""


@dataclass
class RS485Bus:
    """Thin wrapper around a ``pyserial.Serial`` port for MKS controllers."""

    port: str
    baudrate: int = DEFAULT_BAUDRATE
    timeout: float = 0.1
    max_retries: int = 1
    last_tx_monotonic_ns: Optional[int] = field(default=None, init=False)
    last_tx_complete_monotonic_ns: Optional[int] = field(default=None, init=False)
    # Black box hook (common.blackbox): tap(direction, addr, func, data, note) for every frame on the wire --
    # 'tx' as sent, 'rx' as received, 'rxerr' for a failed reply with whatever was read. A tap that raises is
    # dropped; recording must never break a bus transaction.
    tap: Optional[Callable[..., None]] = field(default=None, init=False, repr=False, compare=False)

    def _tap(self, direction: str, addr: Optional[int], func: int, data: bytes, note: Optional[str] = None) -> None:
        tap = self.tap
        if tap is None:
            return
        try:
            tap(direction, addr, func, bytes(data), note)
        except Exception:  # noqa: BLE001
            self.tap = None
            logger.warning("RS485 tap raised; black box tap removed", exc_info=True)

    def __post_init__(self) -> None:
        self._serial = serial.Serial(
            self.port,
            self.baudrate,
            timeout=self.timeout,
            write_timeout=self.timeout,
        )

    def __enter__(self) -> "RS485Bus":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying serial port."""

        if self._serial and self._serial.is_open:
            self._serial.close()

    @staticmethod
    def _crc8(frame_bytes: Iterable[int]) -> int:
        return sum(frame_bytes) & 0xFF

    def _read_exact(self, size: int, *, deadline: Optional[float] = None) -> bytes:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("RS485 response deadline expired")
        data = self._serial.read(size)
        if len(data) != size:
            raise TimeoutError(f"Timeout while reading {size} bytes from RS485 port")
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("RS485 response deadline expired")
        return data

    def _read_frame(
        self,
        expected_data_len: Optional[int] = None,
        *,
        expected_addr: Optional[int] = None,
        expected_func: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> bytes:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("RS485 response deadline expired")
            start = self._serial.read(1)
            if not start:
                raise TimeoutError("Timeout waiting for RS485 response start byte")
            if start[0] != SLAVE_START:
                continue
            addr = self._read_exact(1, deadline=deadline)[0]
            func = self._read_exact(1, deadline=deadline)[0]
            while addr == SLAVE_START:
                addr = func
                func = self._read_exact(1, deadline=deadline)[0]
            if expected_addr is not None and addr != expected_addr:
                continue
            if expected_func is not None and func != expected_func:
                continue
            payload = bytearray([SLAVE_START, addr, func])
            break

        # Either read a known payload length (+CRC) or drain until timeout.
        if expected_data_len is None:
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("RS485 response deadline expired")
                chunk = self._serial.read(1)
                if not chunk:
                    break
                payload.extend(chunk)
            if len(payload) < 4:
                raise RS485FramingError("Incomplete RS485 frame received")
            return bytes(payload)

        remaining = expected_data_len + 1  # payload + CRC
        payload.extend(self._read_exact(remaining, deadline=deadline))
        return bytes(payload)

    def send_command(
        self,
        addr: int,
        func: int,
        data: Optional[Iterable[int]] = None,
        *,
        response_expected: bool = True,
        expected_response_len: Optional[int] = None,
        retries: Optional[int] = None,
    ) -> bytes:
        """Send a command frame and optionally wait for a response.

        Args:
            addr: Slave address (0-255).
            func: Function code (e.g., 0xF3, 0xF6).
            data: Optional data payload.
            response_expected: If False, skip waiting for a reply (broadcast or
                group writes).
            expected_response_len: Expected number of response data bytes; if
                provided, the response will be read to that length before CRC.
            retries: Optional override for retry attempts on timeout/CRC/framing
                errors. If None, uses ``self.max_retries``.

        Returns:
            The data bytes from the response (without framing/CRC).
        """

        refuse_user_owned_write(addr, func)
        attempts = (retries if retries is not None else self.max_retries) + 1
        self.last_tx_monotonic_ns = None
        self.last_tx_complete_monotonic_ns = None
        for attempt in range(1, attempts + 1):
            resp = None
            try:
                self._serial.reset_input_buffer()
                payload = bytearray()
                if data:
                    payload.extend(int(b) & 0xFF for b in data)
                frame_wo_crc = (
                    bytearray([MASTER_START, addr & 0xFF, func & 0xFF]) + payload
                )
                crc = self._crc8(frame_wo_crc)
                frame = frame_wo_crc + bytes([crc])
                self.last_tx_monotonic_ns = time.monotonic_ns()
                self._serial.write(frame)
                self._serial.flush()
                self.last_tx_complete_monotonic_ns = time.monotonic_ns()
                self._tap("tx", addr & 0xFF, func & 0xFF, frame)

                if not response_expected:
                    return b""

                read_timeout = self._serial.timeout
                if read_timeout is None:
                    read_timeout = self.timeout
                deadline = time.monotonic() + max(float(read_timeout), 0.0)
                resp = self._read_frame(
                    expected_response_len,
                    expected_addr=addr & 0xFF,
                    expected_func=func & 0xFF,
                    deadline=deadline,
                )
                if self._crc8(resp[:-1]) != resp[-1]:
                    raise RS485CRCError("CRC mismatch on RS485 response")
                self._tap("rx", addr & 0xFF, func & 0xFF, resp)

                return bytes(resp[3:-1])
            except (TimeoutError, RS485Error) as exc:
                resp_hex = None
                if resp is not None:
                    resp_hex = " ".join(f"0x{b:02x}" for b in resp)
                self._tap("rxerr", addr & 0xFF, func & 0xFF, resp or b"", f"{type(exc).__name__}: {exc}")
                logger.warning(
                    "RS485 command failed (attempt %d/%d) addr=0x%02X func=0x%02X data=%s expect_reply=%s resp=%s: %s",
                    attempt,
                    attempts,
                    addr & 0xFF,
                    func & 0xFF,
                    list(payload) if 'payload' in locals() else [],
                    response_expected,
                    resp_hex,
                    exc,
                )
                if attempt == attempts:
                    raise
                self._serial.reset_input_buffer()
                self._serial.reset_output_buffer()
        raise RuntimeError("send_command exhausted retries without returning")

    def send_multi_command_frame(
        self,
        commands: Iterable[Tuple[int, int, Iterable[int]]],
    ) -> None:
        """Send an FC multi-command frame containing up to 5 command slots.

        Frame format follows firmware manual section 12.3:
        - Byte1: 0xFC
        - Bytes2-51: five 10-byte command slots
            - slot byte0: addr
            - slot byte1: func
            - slot byte2..9: data bytes (zero-padded)
        - Byte52: CRC8 (sum of prior bytes & 0xFF)

        Args:
            commands: Iterable of ``(addr, func, data_bytes)`` tuples. Up to 5
                commands are included; remaining slots are zero-filled.
        """

        command_list = list(commands)
        if not command_list:
            return
        if len(command_list) > 5:
            raise ValueError("send_multi_command_frame accepts at most 5 commands")

        for addr, func, _ in command_list:
            refuse_user_owned_write(addr, func)
        frame_wo_crc = bytearray([MULTI_COMMAND_START])
        for addr, func, data in command_list:
            payload = [int(b) & 0xFF for b in data]
            if len(payload) > 8:
                raise ValueError(
                    f"multi-command slot data length must be <= 8 bytes (got {len(payload)})"
                )
            slot = bytearray([int(addr) & 0xFF, int(func) & 0xFF])
            slot.extend(payload)
            if len(slot) < 10:
                slot.extend([0x00] * (10 - len(slot)))
            frame_wo_crc.extend(slot)

        remaining_slots = 5 - len(command_list)
        if remaining_slots > 0:
            frame_wo_crc.extend([0x00] * (remaining_slots * 10))

        crc = self._crc8(frame_wo_crc)
        frame = frame_wo_crc + bytes([crc])

        self.last_tx_monotonic_ns = None
        self.last_tx_complete_monotonic_ns = None
        self._serial.reset_input_buffer()
        self.last_tx_monotonic_ns = time.monotonic_ns()
        self._serial.write(frame)
        self._serial.flush()
        self.last_tx_complete_monotonic_ns = time.monotonic_ns()
        self._tap("tx", None, MULTI_COMMAND_START, frame)


@dataclass
class MksServo42Axis:
    """High-level abstraction for a single MKS SERVO42D/57D_RS485 axis.

    Write commands default to using ``group_addr`` when provided (no response
    expected per manual), while all reads and diagnostics use ``addr`` so a
    reply is returned. ``use_group_writes`` can be toggled per instance or per
    call to force individual addressing during bring-up. With the motor
    "Respond" parameter set to ``0``, ``respond_on_writes`` should remain False
    so write commands return immediately without waiting for acknowledgements.
    """

    bus: RS485Bus
    addr: int
    group_addr: Optional[int] = None
    counts_per_rev: int = 0x4000
    gear_ratio: float = 1.0
    use_group_writes: bool = True
    respond_on_writes: bool = False

    def _select_write_addr(self, use_group: Optional[bool]) -> Tuple[int, bool]:
        """Choose the address for write commands and whether to expect a reply."""

        if use_group is None:
            use_group = self.use_group_writes
        if use_group and self.group_addr is not None:
            return self.group_addr, False
        return self.addr, self.respond_on_writes

    def enable(self, on: bool, *, use_group: Optional[bool] = None) -> None:
        """Enable or disable the motor using command F3."""

        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(
            addr, 0xF3, [0x01 if on else 0x00], response_expected=expect_reply
        )

    def status(self) -> int:
        """Query status using command F1 and return the status byte."""

        data = self.bus.send_command(self.addr, 0xF1, expected_response_len=1)
        if not data:
            raise RS485FramingError("No status data returned")
        return data[0]

    def emergency_stop(self, *, use_group: Optional[bool] = None) -> None:
        """Send emergency stop (command F7)."""

        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(addr, 0xF7, [], response_expected=expect_reply)

    def zero_axis(self, *, use_group: Optional[bool] = None) -> None:
        """Set the current axis position to zero (manual function 0x92, page 26)."""

        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(addr, 0x92, [], response_expected=expect_reply)

    def read_axis_counts(self) -> int:
        """Read the 48-bit encoder addition value (command 0x31)."""

        data = self.bus.send_command(self.addr, 0x31, expected_response_len=6)
        if len(data) != 6:
            raise RS485FramingError(
                f"Expected 6 bytes for encoder value, received {len(data)}"
            )
        return int.from_bytes(data, byteorder="big", signed=True)

    def read_angle_rad(self) -> float:
        """Convert encoder counts to axis angle in radians."""

        counts = self.read_axis_counts()
        motor_revs = counts / float(self.counts_per_rev)
        axis_revs = motor_revs / self.gear_ratio
        return axis_revs * 2.0 * math.pi

    def write_all_parameters(self, params: Iterable[int]) -> int:
        """Write all configuration parameters (manual §5.9 command ``0x46``).

        The controller expects a contiguous block of parameter bytes covering
        Byte4–Byte37. The response is a single status byte where ``1`` denotes
        success and ``0`` denotes failure.

        Args:
            params: Iterable of exactly 34 parameter bytes corresponding to the
                "Write all configuration parameters" payload.

        Returns:
            Status byte returned by the controller (``1`` on success). When the
            motor ``Respond`` parameter is set to ``0`` (no replies for write
            commands), ``1`` is returned optimistically after the command is
            sent.
        """

        payload = [int(b) & 0xFF for b in params]
        if len(payload) != 34:
            raise ValueError(
                "write_all_parameters expects 34 bytes (Byte4 through Byte37)"
            )
        expect_reply = self.respond_on_writes
        data = self.bus.send_command(
            self.addr,
            0x46,
            payload,
            response_expected=expect_reply,
            expected_response_len=1 if expect_reply else None,
        )
        if not expect_reply:
            return 1
        if not data:
            raise RS485FramingError("No status byte returned for write_all_parameters")
        return data[0]

    def read_all_parameters(self) -> bytes:
        """Read all configuration parameters (manual §5.9 command ``0x47``)."""

        data = self.bus.send_command(
            self.addr, 0x47, expected_response_len=34
        )
        if len(data) != 34:
            raise RS485FramingError(
                f"Expected 34 parameter bytes, received {len(data)}"
            )
        return data

    _encode_speed_level_payload = staticmethod(encode_speed_level_payload)
    _encode_speed_payload = staticmethod(encode_speed_payload)

    @staticmethod
    def quantized_speed_rad_s(omega_rad_s, gear_ratio, max_rate_rad_s=None):
        return f6_level_speed_rad_s(f6_level_for_rate(omega_rad_s, gear_ratio, max_rate_rad_s), gear_ratio)

    @staticmethod
    def _encode_position_payload(
        omega_rad_s: float,
        acc: int,
        gear_ratio: float,
        rel_pulses: int,
    ) -> Tuple[int, int, int, int, int, int, int]:
        """Pack the FD payload for relative pulse motion."""

        motor_rpm = omega_rad_s * 60.0 / (2.0 * math.pi) * gear_ratio
        direction_bit = 0x01 if rel_pulses < 0 else 0x00
        speed_value = int(min(max(abs(motor_rpm), 0), 3000))
        acc_byte = int(min(max(acc, 0), 255))
        pulse_value = int(min(max(abs(int(rel_pulses)), 0), 0xFFFFFFFF))
        byte4 = (direction_bit << 7) | ((speed_value >> 8) & 0x0F)
        byte5 = speed_value & 0xFF
        pulse_bytes = pulse_value.to_bytes(4, byteorder="big", signed=False)
        return byte4, byte5, acc_byte, pulse_bytes[0], pulse_bytes[1], pulse_bytes[2], pulse_bytes[3]

    def command_speed(
        self, omega_rad_s: float, acc: int = 10, *, use_group: Optional[bool] = None
    ) -> None:
        """Command the motor in speed mode (F6) using a rad/s setpoint."""

        byte4, byte5, acc_byte = self._encode_speed_payload(
            omega_rad_s, acc, self.gear_ratio
        )
        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(
            addr, 0xF6, [byte4, byte5, acc_byte], response_expected=expect_reply
        )

    def command_position_relative(
        self,
        rel_pulses: int,
        omega_rad_s: float,
        acc: int = 10,
        *,
        use_group: Optional[bool] = None,
    ) -> None:
        """Command the motor in position mode (FD) using a relative pulse move."""

        byte4, byte5, acc_byte, p1, p2, p3, p4 = self._encode_position_payload(
            omega_rad_s,
            acc,
            self.gear_ratio,
            rel_pulses,
        )
        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(
            addr,
            0xFD,
            [byte4, byte5, acc_byte, p1, p2, p3, p4],
            response_expected=expect_reply,
        )

    @staticmethod
    def _encode_relative_axis_payload(rel_counts: int, speed_rpm: int, acc: int) -> list[int]:
        """F4: move by ``rel_counts`` encoder counts (16384/rev), signed; offset-free."""

        speed = int(min(max(int(speed_rpm), 1), 3000))
        rel = int(max(min(int(rel_counts), 0x7FFFFFFF), -0x80000000))
        return [(speed >> 8) & 0xFF, speed & 0xFF, int(min(max(acc, 0), 255)),
                *rel.to_bytes(4, "big", signed=True)]

    @staticmethod
    def _encode_absolute_axis_payload(
        target_counts: int, speed_rpm: int, acc: int
    ) -> Tuple[int, int, int, int, int, int, int]:
        """Pack the F5 payload: uint16 speed, acc, int32 absolute axis counts.

        Speed 0 is the F5 stop command, so a move requires 1-3000 RPM. Values
        are rejected rather than clamped: a silently altered target could
        move the motor somewhere the caller did not intend.
        """

        if isinstance(speed_rpm, bool) or not isinstance(speed_rpm, int):
            raise TypeError("speed_rpm must be an int")
        if not 1 <= speed_rpm <= 3000:
            raise ValueError("F5 move speed must be 1-3000 RPM")
        if isinstance(acc, bool) or not isinstance(acc, int) or not 0 <= acc <= 255:
            raise ValueError("acc must be an int in 0-255")
        if isinstance(target_counts, bool) or not isinstance(target_counts, int):
            raise TypeError("target_counts must be an int")
        if not -(2**31) <= target_counts < 2**31:
            raise ValueError("F5 target_counts must fit int32")
        axis = target_counts.to_bytes(4, byteorder="big", signed=True)
        return (speed_rpm >> 8) & 0xFF, speed_rpm & 0xFF, acc, axis[0], axis[1], axis[2], axis[3]

    @staticmethod
    def _encode_absolute_axis_stop_payload(acc: int) -> Tuple[int, int, int, int, int, int, int]:
        """Pack the F5 stop payload; acc 0 stops immediately, otherwise decelerates."""

        if isinstance(acc, bool) or not isinstance(acc, int) or not 0 <= acc <= 255:
            raise ValueError("acc must be an int in 0-255")
        return 0, 0, acc, 0, 0, 0, 0

    @staticmethod
    def _encode_heartbeat_payload(timeout_ms: int) -> Tuple[int, int, int, int]:
        """Pack the 0x98 payload; the firmware stops the motor if no command
        arrives within ``timeout_ms`` (0 disables the protection)."""

        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
            raise TypeError("timeout_ms must be an int")
        if not 0 <= timeout_ms <= 0xFFFFFFFF:
            raise ValueError("timeout_ms must fit uint32")
        return tuple(timeout_ms.to_bytes(4, byteorder="big", signed=False))

    def command_absolute_axis(
        self,
        target_counts: int,
        speed_rpm: int,
        acc: int = 10,
        *,
        use_group: Optional[bool] = None,
    ) -> None:
        """Move to an absolute multi-turn encoder position (F5).

        A new F5 may replace the target and speed while a move is running.
        """

        payload = self._encode_absolute_axis_payload(target_counts, speed_rpm, acc)
        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(addr, 0xF5, payload, response_expected=expect_reply)

    def stop_absolute_axis(self, acc: int = 0, *, use_group: Optional[bool] = None) -> None:
        """Stop an F5 move; ``acc=0`` stops immediately."""

        payload = self._encode_absolute_axis_stop_payload(acc)
        addr, expect_reply = self._select_write_addr(use_group)
        self.bus.send_command(addr, 0xF5, payload, response_expected=expect_reply)

    def set_heartbeat_timeout_ms(self, timeout_ms: int) -> None:
        """Configure firmware heartbeat protection (0x98) and require success."""

        payload = self._encode_heartbeat_payload(timeout_ms)
        data = self.bus.send_command(self.addr, 0x98, payload, expected_response_len=1)
        if data != b"\x01":
            raise RS485Error(f"Heartbeat configuration failed: status={data!r}")


@dataclass
class PitchAxisGroup:
    """Dual-motor pitch axis abstraction.

    Commands are always sent to motor A and motor B individually so each motor
    can receive a distinct direction bit. This avoids relying on controller
    ``Dir`` configuration for mirrored motion and enables deterministic
    software-defined command direction per motor.
    """

    bus: RS485Bus
    group_addr: int
    motor_a: MksServo42Axis
    motor_b: MksServo42Axis
    authority: str = "a"
    motor_a_sign: float = 1.0
    motor_b_sign: float = -1.0
    sync_enabled: bool = True

    def __post_init__(self) -> None:
        if self.authority not in {"a", "b"}:
            raise ValueError("authority must be 'a' or 'b'")
        if self.motor_a_sign == 0.0 or self.motor_b_sign == 0.0:
            raise ValueError("motor direction signs must be non-zero")
        self.set_synchronization_enabled(self.sync_enabled)

    @property
    def authority_axis(self) -> MksServo42Axis:
        return self.motor_a if self.authority == "a" else self.motor_b

    def command_speed(self, omega_rad_s: float, acc: int = 10) -> None:
        """Command both pitch motors with software-defined mirrored directions."""

        self.motor_a.command_speed(self.motor_a_sign * omega_rad_s, acc=acc, use_group=False)
        self.motor_b.command_speed(self.motor_b_sign * omega_rad_s, acc=acc, use_group=False)
        if self.sync_enabled:
            self.bus.send_command(0x00, 0x4B, [], response_expected=False, retries=0)

    def command_position_relative(self, rel_pulses: int, omega_rad_s: float, acc: int = 10) -> None:
        """Command both pitch motors with mirrored relative pulse motion."""

        self.motor_a.command_position_relative(
            int(self.motor_a_sign * rel_pulses),
            omega_rad_s,
            acc=acc,
            use_group=False,
        )
        self.motor_b.command_position_relative(
            int(self.motor_b_sign * rel_pulses),
            omega_rad_s,
            acc=acc,
            use_group=False,
        )
        if self.sync_enabled:
            self.bus.send_command(0x00, 0x4B, [], response_expected=False, retries=0)

    def set_synchronization_enabled(self, enabled: bool) -> None:
        """Enable/disable manual 12.4 synchronization-mark mode on pitch motors."""

        value = 0x01 if enabled else 0x00
        self.bus.send_command(self.motor_a.addr, 0x4A, [value], response_expected=False, retries=0)
        self.bus.send_command(self.motor_b.addr, 0x4A, [value], response_expected=False, retries=0)
        self.sync_enabled = bool(enabled)

    def enable(self, on: bool) -> None:
        """Enable/disable both motors via individual addresses."""

        self.motor_a.enable(on, use_group=False)
        self.motor_b.enable(on, use_group=False)

    def emergency_stop(self) -> None:
        """Estop both motors via individual addresses."""

        self.motor_a.emergency_stop(use_group=False)
        self.motor_b.emergency_stop(use_group=False)

    def zero_axis(self) -> None:
        """Zero both pitch motors at their current position (function 0x92)."""

        self.motor_a.zero_axis(use_group=False)
        self.motor_b.zero_axis(use_group=False)

    def read_angle_rad(self) -> float:
        """Return the authoritative pitch angle in radians."""

        return self.authority_axis.read_angle_rad()

    def read_secondary_angle_rad(self) -> Optional[float]:
        """Optionally return the non-authority encoder for diagnostics."""

        secondary = self.motor_b if self.authority == "a" else self.motor_a
        try:
            return secondary.read_angle_rad()
        except Exception:  # noqa: BLE001
            logger.debug("Secondary pitch encoder read failed", exc_info=True)
            return None

class GimbalInterface:
    """Hardware interface for a two-axis MKS-driven gimbal.

    Wraps a yaw axis (single motor) and a pitch axis (single or grouped) and
    translates ControlCmd pan/tilt rate requests into speed-mode F6 commands.
    Provides encoder-derived pan/tilt angles and simple rate estimates by
    differencing successive samples, with optional secondary pitch encoder
    reads exposed for diagnostics.
    """

    def __init__(
        self,
        yaw_axis: MksServo42Axis,
        pitch_axis: MksServo42Axis | PitchAxisGroup,
        *,
        max_rate_rad_s: float = 10.0,
        yaw_accel_byte: int = 10,
        pitch_accel_byte: int = 10,
    ) -> None:
        self.yaw_axis = yaw_axis
        self.pitch_axis = pitch_axis
        self.max_rate_rad_s = max_rate_rad_s
        self.yaw_accel_byte = int(min(max(yaw_accel_byte, 0), 255))
        self.pitch_accel_byte = int(min(max(pitch_accel_byte, 0), 255))
        self._last_sample: Optional[GimbalSample] = None

    def _clamp_rate(self, rate: float) -> float:
        return max(min(rate, self.max_rate_rad_s), -self.max_rate_rad_s)

    def apply_rate_commands(
        self,
        pan_rate_cmd: float,
        tilt_rate_cmd: float,
        *,
        yaw_accel_byte: Optional[int] = None,
        pitch_accel_byte: Optional[int] = None,
    ) -> None:
        """Map pan/tilt rate commands (rad/s) to motor speed commands."""

        pan_rate = self._clamp_rate(pan_rate_cmd)
        tilt_rate = self._clamp_rate(tilt_rate_cmd)

        yaw_acc = int(
            min(max(yaw_accel_byte if yaw_accel_byte is not None else self.yaw_accel_byte, 0), 255)
        )
        pitch_acc = int(
            min(
                max(pitch_accel_byte if pitch_accel_byte is not None else self.pitch_accel_byte, 0),
                255,
            )
        )

        self.yaw_axis.command_speed(pan_rate, acc=yaw_acc)
        self.pitch_axis.command_speed(tilt_rate, acc=pitch_acc)

    def stop(self) -> None:
        """Issue a soft stop to both axes."""

        self.yaw_axis.command_speed(0.0)
        self.pitch_axis.command_speed(0.0)

    def zero_axes(self) -> None:
        """Set the current position of both axes to zero (function 0x92)."""

        if hasattr(self.yaw_axis, "zero_axis"):
            self.yaw_axis.zero_axis()
        if hasattr(self.pitch_axis, "zero_axis"):
            self.pitch_axis.zero_axis()

    def emergency_stop(self) -> None:
        """Emergency stop both axes."""

        self.yaw_axis.emergency_stop()
        self.pitch_axis.emergency_stop()

    def read_angles_rad(self) -> Tuple[float, float]:
        """Return the current pan and tilt angles in radians."""

        pan = self.yaw_axis.read_angle_rad()
        tilt = self.pitch_axis.read_angle_rad()
        return pan, tilt

    def read_pitch_secondary_angle_rad(self) -> Optional[float]:
        """Return the non-authority pitch encoder if available."""

        if hasattr(self.pitch_axis, "read_secondary_angle_rad"):
            return self.pitch_axis.read_secondary_angle_rad()
        return None

    def sample_state(self) -> "GimbalSample":
        """Capture a telemetry sample including optional rate estimates."""

        now = time.monotonic()
        pan, tilt = self.read_angles_rad()
        secondary = self.read_pitch_secondary_angle_rad()

        pan_rate = tilt_rate = None
        if self._last_sample is not None:
            dt = now - self._last_sample.timestamp
            if dt > 0:
                pan_rate = _wrapped_delta(pan, self._last_sample.pan_rad) / dt
                tilt_rate = _wrapped_delta(tilt, self._last_sample.tilt_rad) / dt

        sample = GimbalSample(
            timestamp=now,
            pan_rad=pan,
            tilt_rad=tilt,
            pan_rate_rad_s=pan_rate,
            tilt_rate_rad_s=tilt_rate,
            secondary_pitch_rad=secondary,
        )
        self._last_sample = sample
        return sample


@dataclass
class GimbalSample:
    """Telemetry snapshot of gimbal angles and estimated rates."""

    timestamp: float = field(default_factory=time.monotonic)
    pan_rad: float = 0.0
    tilt_rad: float = 0.0
    pan_rate_rad_s: Optional[float] = None
    tilt_rate_rad_s: Optional[float] = None
    secondary_pitch_rad: Optional[float] = None
