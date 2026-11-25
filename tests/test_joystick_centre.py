"""Joystick rest-point capture (bench 2026-11-25: the rest point wandered 106..128 counts, 22 off crept yaw)."""
import inspect
import sys
import types

sys.modules.setdefault("smbus", types.SimpleNamespace(SMBus=object))  # Pi-only module (as test_input_hints)

from rpi.manual_control import JoystickCentre, map_value_to_rate  # noqa: E402


def feed(centre, raw, start, seconds, *, adapt=True, step=0.05, jitter=0):
    t, moved = start, False
    while t <= start + seconds + 1e-9:
        x = raw[0] + (jitter if int(round(t / step)) % 2 else 0)
        moved = centre.update((x, raw[1]), t, adapt=adapt) or moved
        t += step
    return t, moved


def test_still_rest_point_is_adopted_and_zeroes_the_drift():
    c = JoystickCentre()
    assert map_value_to_rate(106, deadzone=20, max_rad_s=1.0, center=c.x) < -0.1  # the bench creep
    _, moved = feed(c, (106, 110), 0.0, 1.2)
    assert moved and (round(c.x), round(c.y)) == (106, 110)
    assert map_value_to_rate(106, deadzone=20, max_rad_s=1.0, center=c.x) == 0.0
    assert map_value_to_rate(110, deadzone=20, max_rad_s=1.0, center=c.y) == 0.0
    # deflection is measured from the new centre
    assert map_value_to_rate(106 + 40, deadzone=20, max_rad_s=1.0, center=c.x) > 0.3


def test_not_adopted_while_the_stick_can_command_motion():
    c = JoystickCentre()
    _, moved = feed(c, (106, 110), 0.0, 3.0, adapt=False)
    assert not moved and (c.x, c.y) == (128.0, 128.0)


def test_moving_or_far_deflections_are_never_adopted():
    c = JoystickCentre()
    _, moved = feed(c, (110, 128), 0.0, 3.0, jitter=6)        # a thumb on the stick, not a rest
    assert not moved
    _, moved = feed(c, (128 - 77, 128), 10.0, 3.0)             # menu push (>= 0.6 of full scale)
    assert not moved and c.x == 128.0
    _, moved = feed(c, (128 + 33, 128), 20.0, 3.0)             # beyond max_offset
    assert not moved and c.x == 128.0


def test_needs_a_full_still_window_and_restarts_after_motion_use():
    c = JoystickCentre()
    t, moved = feed(c, (106, 110), 0.0, 0.5)
    assert not moved
    c.update((106, 110), t, adapt=False)                       # MANUAL on: window discarded
    _, moved = feed(c, (106, 110), t + 0.05, 0.5)
    assert not moved and c.x == 128.0


def test_runtime_adapts_only_when_the_physical_stick_is_not_commanding():
    import rpi.runtime_control as rc
    src = inspect.getsource(rc)
    assert 'physical_stick_in_use = bool(merged.manual and not merged.status["in_control"])' in src
    assert 'adapt=note is None and not physical_stick_in_use' in src
    assert 'center=stick_centre.x' in src and 'center=stick_centre.y' in src
