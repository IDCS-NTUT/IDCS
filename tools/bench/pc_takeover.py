"""Scripted PC panel takeover (bench tools).

The Pi grants the PC panel control only when the PC switches equal its current physical ones (bumpless handoff,
user decision 2026-11-23). Scripts used to request control with MANUAL/FIRE CTRL off; with the physical FIRE
CTRL on, control was never granted and the physical panel kept deciding (bench 2026-11-25: SIM HIL stayed
'HIL READY', nothing armed). take_over() mirrors the reported physical switches, waits for the Pi to confirm
in_control, and returns; from then on only the PC switches count, so the script can drive (incl. the
FIRE CTRL OFF->ON arming edge) whatever the physical switches are.
"""
import time


def take_over(view, state, timeout_s=8.0):
    """view(): latest MenuLinkClient.visible() result (or None); state: the dict the sender thread sends."""
    end = time.monotonic() + timeout_s; reason = 'no panel feedback from the Pi'
    while time.monotonic() < end:
        v = view(); panel = None if v is None else getattr(v, 'panel', None)
        if panel:
            remote = panel.get('remote') or {}
            if remote.get('in_control'):
                return _held(view, panel)
            state.update(control=True, manual=bool(panel.get('manual')), auto=bool(panel.get('auto')),
                         safety=bool(panel.get('safety')), fire=False, joystick=(0.0, 0.0))
            reason = remote.get('reason') or reason
        time.sleep(0.1)
    raise RuntimeError(f'PC panel takeover not granted: {reason}')


def _held(view, panel, hold_s=1.0):
    """The grant must hold: another PC panel sender (the PC UI's panel window) makes it flicker (bench 2026-11-25:
    SIM HIL rehearsal ran with idcs-ui up -- control dropped ~8x/s, nothing armed, results meaningless)."""
    end = time.monotonic() + hold_s
    while time.monotonic() < end:
        v = view(); p = None if v is None else getattr(v, 'panel', None)
        if p and not (p.get('remote') or {}).get('in_control'):
            raise RuntimeError('PC panel control does not hold: another PC panel sender is active -- stop the PC UI '
                               '(systemctl --user stop idcs-ui) or swap it (tools/bench/ui_rec.sh start)')
        panel = p or panel
        time.sleep(0.05)
    return panel
