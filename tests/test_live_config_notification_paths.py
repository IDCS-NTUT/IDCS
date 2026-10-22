"""Private IPC endpoint/fallback checks; no hosts, services, GPU or hardware."""
import os
from pathlib import Path
import stat

import pytest

from common.live_config import command_endpoint,update_endpoint
from tests.test_live_config import controller_settings,settle,wait_until,write_overlay


@pytest.mark.skipif(os.name!='posix',reason='actual Unix socket paths qualified on Linux')
def test_long_config_namespace_has_private_stable_short_ipc_endpoints(tmp_path,monkeypatch):
    import zmq
    root=tmp_path/('long-config-namespace-'*8)
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(root/'live.yaml'))
    update=update_endpoint();command=command_endpoint()
    assert update==update_endpoint() and update.startswith('ipc://') and command.startswith('ipc://')
    update_path=Path(update[6:]);command_path=Path(command[6:])
    assert len(os.fsencode(str(update_path)))<=100 and update_path.parent==command_path.parent
    info=update_path.parent.lstat()
    assert stat.S_IMODE(info.st_mode)==0o700 and info.st_uid==os.getuid()
    context=zmq.Context();pub=context.socket(zmq.PUB);rep=context.socket(zmq.REP)
    try:
        pub.bind(update);rep.bind(command)
    finally:pub.close(0);rep.close(0);context.term()
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(root/'different/live.yaml'))
    assert update_endpoint()!=update


@pytest.mark.parametrize('failure',['transport','unsafe_path'])
def test_notification_transport_failure_is_visible_and_durable_polling_still_applies(tmp_path,monkeypatch,failure):
    import common.live_config as live
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    def unavailable():
        if failure=='unsafe_path':raise live.ConfigError('injected unsafe socket directory')
        return 'ipc:///'+('x'*500)
    monkeypatch.setattr(live,'update_endpoint',unavailable)
    applied=[];settings=controller_settings(applied.append)
    try:
        settings.subscribe()
        wait_until(lambda:settings._notification_error is not None and settings._sub is None and settings._ctx is None)
        assert settings._worker.is_alive() and settings._sub is None and settings._ctx is None
        old=settings.bundle.data['controller']['yaw_kp']
        write_overlay(dict(controller=dict(yaw_kp=float(old)+.1)))
        assert settle(settings,engaged=False)
        assert applied and settings.status()['config_error'] is None
        assert settings.status()['config_notification_error']
    finally:settings.close()


def test_short_config_namespaces_keep_existing_endpoint_contract(tmp_path,monkeypatch):
    # A literal short namespace avoids depending on pytest's potentially long
    # output path. Endpoint construction does not create short-path sockets.
    monkeypatch.setenv('IDCS_LIVE_CONFIG','/tmp/idcs-endpoint-contract/live.yaml')
    if os.name=='posix':
        assert update_endpoint()=='ipc:///tmp/idcs-endpoint-contract/config-update.sock'
        assert command_endpoint()=='ipc:///tmp/idcs-endpoint-contract/config-command.sock'
