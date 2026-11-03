"""The Pi fault board on the PC window, worded for the PC.

The Pi display owns the faults (rpi.display.faults); its menu view carries the
banner and the panel red light's state (rpi.display.menu_link ``faults``).
The PC draws them with the Pi's own renderer (rpi.display.render.FaultLine),
so both screens show the same line and the same dot blinking with the panel
light. K on the PC acknowledges (as the joystick click does), so the banner's
"CLICK" (and "CLICK: <fix>") names K here. While a release installs
(``maintenance``) the line is amber with no dot: inputs are locked.
"""
from __future__ import annotations

from typing import Mapping

from rpi.display.render import FaultLine, lamp_lit  # noqa: F401  (lamp_lit: the PC blink phase)


def banner_text(faults: Mapping) -> str | None:
    banner = faults.get("banner")
    if not banner:
        return None
    return str(banner).replace(" - CLICK TO ACK", " - K TO ACK").replace(" - CLICK: ", " - K: ")


def fault_line(faults: Mapping | None) -> FaultLine | None:
    """The line to draw, or None when there is nothing to show."""
    if not faults:
        return None
    text = banner_text(faults)
    maintenance = bool(faults.get("maintenance"))
    if text is None or (faults.get("lamp") == "clear" and not maintenance):
        return None
    return FaultLine(text, str(faults.get("lamp")), maintenance=maintenance)
