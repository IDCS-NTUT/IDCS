"""The Pi fault board on the PC window: the same banner and the red light.

The Pi display owns the faults (rpi.display.faults); its menu view carries the
banner and the panel red light's state (rpi.display.menu_link ``faults``).
This draws them where the Pi draws its alert, with a red dot that blinks with
the panel light (1 s on / 1 s off) while something is unacknowledged and
stays lit while an acknowledged fault is still present (no relay here, so
no need for the panel's sparse flash). K on the PC acknowledges (as the
joystick click does), so the banner's "CLICK" (and "CLICK: <fix>") names K
here. While a release installs (``maintenance``) the banner says so in amber, with no dot:
inputs are locked and nothing can be acknowledged.
"""
from __future__ import annotations

from typing import Mapping

import cv2

from common import ui_style as ui_theme
from pc.ui_text import text as ui_text, text_size as ui_text_size

ACK_PERIOD_S = 2.0  # as rpi.panel_indicators.FaultLamp


def lamp_lit(lamp: str, now_s: float) -> bool:
    if lamp == "ack":
        return now_s % ACK_PERIOD_S < ACK_PERIOD_S / 2
    return lamp == "active"


def banner_text(faults: Mapping) -> str | None:
    banner = faults.get("banner")
    if not banner:
        return None
    return str(banner).replace(" - CLICK TO ACK", " - K TO ACK").replace(" - CLICK: ", " - K: ")


def draw_fault_banner(frame, faults: Mapping | None, now_s: float) -> bool:
    """Draw the Pi's top fault; True when something was drawn."""
    maintenance = bool(faults and faults.get("maintenance"))
    if not faults or (faults.get("lamp") == "clear" and not maintenance):
        return False
    text = banner_text(faults)
    if text is None:
        return False
    h, w = frame.shape[:2]
    s = ui_theme.scale_for(h)
    size = ui_theme.pixel_size(ui_theme.TEXT_PX, h)
    unacked = faults.get("lamp") == "ack"
    max_width = w - 160 * s
    text_w = min(ui_text_size(text, size, True)[0][0], max_width)
    radius = max(4, round(7 * s))
    x = (w - text_w) / 2 + radius
    y = 64 * s + size
    colour = ui_theme.bgr(ui_theme.RED if unacked else ui_theme.AMBER)
    ui_text(frame, text, (x, y), ui_theme.bgr(ui_theme.AMBER if maintenance else ui_theme.WHITE), size=size,
            bold=True, background=True, max_width=max_width)
    if maintenance:
        return True
    centre = (round(x - 3 * radius), round(y - size / 3))
    cv2.circle(frame, centre, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
    if lamp_lit(str(faults.get("lamp")), now_s):
        cv2.circle(frame, centre, radius, colour, -1, cv2.LINE_AA)
    else:
        cv2.circle(frame, centre, radius, colour, 1, cv2.LINE_AA)
    return True
