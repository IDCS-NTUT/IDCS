"""The PC draws the Pi's picture with the Pi's renderer; long lines wrap, never cut."""
import sys
import types

sys.modules.setdefault("smbus", types.SimpleNamespace(SMBus=object))

import cairo  # noqa: E402
import pytest  # noqa: E402

from rpi.display.render import FaultLine, StatusBar, _wrap, render  # noqa: E402

LONG = "RUNTIME: bridge refused permit: stale, uncommitted or inhibited coordinator permit: " \
       "permit not allowed for this selection (+1) - CLICK TO ACK"


def probe(font=13.0):
    cr = cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1))
    cr.select_font_face("sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    cr.set_font_size(font)
    return cr


def test_wrap_keeps_every_word_within_the_width():
    cr = probe()
    lines = _wrap(cr, LONG, 500)
    assert len(lines) > 1 and " ".join(lines) == LONG
    assert all(cr.text_extents(line).x_advance <= 500 for line in lines)
    tight = _wrap(cr, LONG, 120, max_lines=2)
    assert len(tight) == 2 and tight[-1].endswith("…")  # said, not silently cut


def test_long_fault_and_alert_stay_inside_the_frame():
    images = render(1280, 720, bar=None, alerts=["EMERGENCY STOP", LONG], menu=None,
                    fault=FaultLine(LONG, "ack"), fault_lit=True)
    fault, alert = images
    assert fault.width <= 1280 - 150 and fault.height > 20  # two lines, not one cut line
    assert alert.y >= fault.y + fault.height  # stacked under the fault line
    assert alert.width <= 1280


def test_pc_redraws_the_published_pi_picture():
    from rpi.display.hints import HintContext
    from rpi.display.menu_link import VIEW_TYPE, parse_view, view_payload
    screen = dict(mode="E-STOP", fields=["SIM fast ROI", "REC OFF"], alerts=["EMERGENCY STOP"],
                  fire_state="fire off", safety_state="E-stop ON")
    faults = dict(lamp="ack", count=1, unacknowledged=1, banner="MODE LOST - CLICK: RESTORE")
    remote = parse_view(dict(view_payload(None, notice="Saved", faults=faults, screen=screen,
                                          hints=HintContext(panel=True, estop=True)), type=VIEW_TYPE))
    assert remote.screen == dict(screen, fields=tuple(screen["fields"]), alerts=tuple(screen["alerts"]))
    pi = render(1280, 720, bar=StatusBar(screen["mode"], tuple(screen["fields"])), alerts=["EMERGENCY STOP"],
                menu=None, notice="Saved", fire_state="fire off", safety_state="E-stop ON",
                fault=FaultLine(faults["banner"], "ack"), fault_lit=True)
    pc = render(1280, 720, bar=StatusBar(remote.screen["mode"], remote.screen["fields"]),
                alerts=list(remote.screen["alerts"]), menu=None, notice=remote.notice,
                fire_state=remote.screen["fire_state"], safety_state=remote.screen["safety_state"],
                fault=FaultLine(remote.faults["banner"], "ack"), fault_lit=True)
    assert [(i.x, i.y, i.width, i.height, i.data) for i in pi] == [(i.x, i.y, i.width, i.height, i.data) for i in pc]
    assert parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE)).screen is None  # older display
    bad = dict(view_payload(None, notice=None, screen=screen), type=VIEW_TYPE)
    bad["screen"]["alerts"] = "EMERGENCY STOP"
    with pytest.raises(ValueError, match="screen"):
        parse_view(bad)
