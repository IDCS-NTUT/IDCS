"""Operations > Power (user, event 2026-11-27: "menu item to shut down or restart"). No real power commands."""
import subprocess
import sys
import types
from types import SimpleNamespace as NS

sys.modules.setdefault("smbus", types.SimpleNamespace(SMBus=object))

from rpi.display.repair_hub import RepairHub  # noqa: E402
from tools.resident_repair import RepairPolicy, RepairService  # noqa: E402


def service(system, fail_first=False):
    ran = []

    def run(argv):
        ran.append(list(argv))
        if fail_first and len(ran) == 1:
            raise subprocess.CalledProcessError(1, argv)
        return ''
    policy = RepairPolicy.from_mapping(dict(host='h', systemctl=system, watch=[], restart=[]))
    return RepairService(policy, run=run), ran


def test_jetson_uses_sudo_and_the_desktop_user_falls_back_to_sudo():
    svc, ran = service('system')
    assert svc.power('poweroff', delay_s=0)['ok'] and ran == [['sudo', '-n', 'systemctl', 'poweroff']]
    svc, ran = service('user', fail_first=True)
    svc.power('reboot', delay_s=0)
    assert ran == [['systemctl', 'reboot'], ['sudo', '-n', 'systemctl', 'reboot']]   # never 'systemctl --user'


def test_only_reboot_and_poweroff_and_the_request_is_routed():
    svc, ran = service('system')
    assert not svc.power('halt-now', delay_s=0)['ok'] and ran == []
    reply = svc.handle(dict(type='repair_power_v1', action='reboot'))
    assert reply['ok'] and reply['delay_s'] > 0        # answered first, carried out later


def test_hub_runs_the_pi_locally_and_refuses_absent_helpers():
    svc, ran = service('user')
    hub = RepairHub(local=svc)
    _, error = hub.power('pi', 'poweroff', delay_s=0)
    assert error is None and ran == [['systemctl', 'poweroff']]
    _, error = hub.power('jetson', 'poweroff')
    assert 'not connected' in error


def test_display_revokes_hil_then_jetson_pc_and_the_pi_last():
    from rpi.operator_display import OperatorDisplay
    calls = []
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.repair_hub = NS(power=lambda host, action, delay_s=None: calls.append((host, action, delay_s)) or ('id', None))
    display._send = lambda command: calls.append(('agent', command.command, None))
    display.status = NS(show_notice=lambda text, now, duration=4.0: calls.append(('notice', text, None)))
    display._power('poweroff')
    assert calls[0] == ('agent', 'hil_revoke', None)
    assert calls[1:4] == [('jetson', 'poweroff', None), ('pc', 'poweroff', None), ('pi', 'poweroff', 10.0)]
    calls.clear(); display._power('reboot')
    assert [c[0] for c in calls] == ['agent', 'jetson', 'pi', 'notice']   # restart keeps the PC on


def test_menu_has_the_power_page():
    source = open('rpi/operator_display.py').read()
    assert "Page('Power'" in source and "power('reboot')" in source and "power('poweroff')" in source
    assert 'hil_check=self._start_panel_check, power=self._power' in source
