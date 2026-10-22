"""Config presence is reporting only; fake process trees, no signals/devices."""
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from common.config import ConfigError,resolve_config_paths
from common.config_presence import presence,process_identity,valid_owner
from common.live_config import ConfigAgent,LiveSettings,runtime_bundle,supports_hot

ROOT=Path(__file__).resolve().parents[1]
NOW=10_000_000_000


def test_presence_requires_current_matching_process_and_local_monotonic_progress():
    valid=Mock(return_value=True);receipt=dict(updated_monotonic_ns=NOW,process_owner={})
    assert presence(receipt,module='fake',root=ROOT,now_ns=NOW,owner_check=valid)=='active'
    for stamp in (NOW+1,NOW-3_000_000_001,True,None):
        assert presence(dict(receipt,updated_monotonic_ns=stamp),module='fake',root=ROOT,now_ns=NOW,owner_check=valid)=='unknown'
    assert presence(receipt,module='fake',root=ROOT,now_ns=NOW,owner_check=lambda *a,**k:False)=='unknown'
    assert process_identity(True) is None and process_identity(-1) is None
    for bad in (None,[],True):
        assert presence(bad,module='fake',root=ROOT,now_ns=NOW)=='unknown'


@pytest.mark.skipif(os.name!='posix',reason='fake /proc symlink integration qualified on Linux')
def test_pid_reuse_source_or_module_mismatch_cannot_reuse_a_receipt(tmp_path):
    proc=tmp_path/'proc';entry=proc/'123';entry.mkdir(parents=True)
    boot=proc/'sys/kernel/random';boot.mkdir(parents=True);(boot/'boot_id').write_text('fake-boot')
    source=tmp_path/'source';source.mkdir();(entry/'cwd').symlink_to(source,target_is_directory=True)
    (entry/'stat').write_text('123 (fixture worker) S '+'0 '*18+'456\n')
    (entry/'cmdline').write_bytes(b'python\0-m\0fixture.module\0')
    owner=dict(process_identity(123,proc=proc),module='fixture.module',source_root=str(source))
    assert valid_owner(owner,module='fixture.module',root=source,proc=proc)
    assert not valid_owner(owner,module='different.module',root=source,proc=proc)
    assert not valid_owner(owner,module='fixture.module',root=tmp_path,proc=proc)
    (entry/'stat').write_text('123 (fixture worker) S '+'0 '*18+'457\n')
    assert not valid_owner(owner,module='fixture.module',root=source,proc=proc)


def agent(tmp_path,host='pc',**kwargs):
    return ConfigAgent(ROOT,host,run=Mock(side_effect=AssertionError('no service actions')),
        active=lambda:frozenset(),topology='resident',path=tmp_path/'live.yaml',result_wait_s=0,**kwargs)


def test_unknown_presence_is_not_inactive_or_false_application(tmp_path):
    service=agent(tmp_path)
    result=service.handle(dict(action='set',actor='fixture',key='video.active_profile',value='720p30'))
    assert result['ok'] and result['units']
    assert {value['state'] for value in result['units'].values()}=={'presence_unknown'}
    service.run.assert_not_called()


def test_known_resident_consumers_require_cohort_restart_not_legacy_restart(tmp_path):
    service=agent(tmp_path)
    service.status=Mock(return_value={unit:dict(presence='active') for unit in service.stacks})
    result=service.handle(dict(action='set',actor='fixture',key='video.active_profile',value='720p30'))
    assert result['ok'] and {value['state'] for value in result['units'].values()}=={'restart_required'}
    service.run.assert_not_called()


def test_geometry_cannot_hot_apply_to_perception_while_controller_keeps_startup_geometry(tmp_path,monkeypatch):
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    paths=resolve_config_paths(ROOT/'configs/base',[ROOT/'configs/resident/perception.yaml'])
    bundle=runtime_bundle(paths)
    settings=LiveSettings(paths,unit='jetson/idcs-perception.service',apply=Mock(),
        initial_bundle=bundle,hot_prefixes=('laser',),topology='resident')
    try:
        ready=settings._prepare(dict(laser=dict(offset_m=dict(x=float(bundle.data['laser']['offset_m']['x'])+.01))),
            'desired',bundle,1,False)
        assert ready.bundle is bundle and 'laser.offset_m.x' in ready.restart
        assert supports_hot('jetson.deepstream.runtime','laser.offset_m.x',topology='legacy')
        assert not supports_hot('jetson.deepstream.runtime','laser.offset_m.x',topology='resident')
        assert supports_hot('jetson.deepstream.runtime','deepstream.shadow_tracks.min_confidence',topology='resident')
    finally:settings.close()


def test_custom_stack_retains_local_module_contract_without_installed_identity(tmp_path,monkeypatch):
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    settings=LiveSettings(resolve_config_paths(ROOT/'configs/base'),unit='local/jetson.deepstream.runtime',
        apply=Mock(),hot_prefixes=('laser',),topology='resident')
    try:
        assert settings.module=='jetson.deepstream.runtime'
        assert settings.unit=='local/jetson.deepstream.runtime'
        prepared=settings._prepare(dict(laser=dict(offset_m=dict(x=.01))),'desired',settings.bundle,1,False)
        assert 'laser.offset_m.x' in prepared.restart
    finally:settings.close()


def test_unrelated_overlay_cannot_change_actual_resident_snapshot_or_call_prepare(tmp_path,monkeypatch):
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    prepare=Mock(side_effect=AssertionError('unrelated values are not an application'))
    settings=LiveSettings(resolve_config_paths(ROOT/'configs/base'),unit='jetson/idcs-controller.service',
        apply=Mock(),prepare=prepare,topology='resident')
    try:
        ready=settings._prepare(dict(operator=dict(lock_lost_s=.91)),'observed',settings.bundle,1,False)
        assert ready.bundle is settings.bundle and ready.requested_digest=='observed'
        assert not ready.records and not ready.pending and not ready.restart
        prepare.assert_not_called()
    finally:settings.close()


def test_panel_receipt_keeps_actual_startup_gpio_snapshot_and_requires_restart(tmp_path,monkeypatch):
    from common.live_config import resident_settings
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    paths=resolve_config_paths(ROOT/'configs/base');bundle=runtime_bundle(paths)
    settings=resident_settings('rpi.runtime_control',paths,bundle)
    try:
        assert settings.unit=='rpi/idcs-manual.service' and settings.bundle is bundle
        overlay=dict(rpi=dict(runtime_control=dict(invert_pitch=False)))
        ready=settings._prepare(overlay,'desired',bundle,1,False)
        assert ready.bundle is bundle and 'rpi.runtime_control.invert_pitch' in ready.restart
        assert not ready.pending
    finally:settings.close()


def test_status_worker_cannot_renew_owning_loop_progress(tmp_path,monkeypatch):
    import common.live_config as live
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    monkeypatch.setattr(live.time,'monotonic_ns',lambda:NOW)
    settings=LiveSettings(resolve_config_paths(ROOT/'configs/base'),unit='jetson/idcs-controller.service',
        apply=Mock(),topology='resident')
    try:
        assert settings.status()['owner_tick_monotonic_ns'] is None
        settings.tick(engaged=False)
        monkeypatch.setattr(live.time,'monotonic_ns',lambda:NOW+4_000_000_000)
        assert settings.status()['owner_tick_monotonic_ns']==NOW
    finally:settings.close()


@pytest.mark.parametrize('fault',[None,'unknown','missing_panel','enabled','unreadable','stale','future','wrong_pid','wrong_token','real_capable'])
def test_resident_calibration_uses_current_controller_proof_not_empty_legacy_active_set(tmp_path,monkeypatch,fault):
    import common.live_config as live
    monkeypatch.setattr(live.time,'monotonic_ns',lambda:NOW)
    tok=dict(source_session='fake');proof=dict(pid=123,token=tok,real_capable=False,
        config_safety=dict(token=tok,panel=dict(received_ns=NOW,valid=True,enabled=False)))
    if fault=='missing_panel':proof['config_safety']['panel']=None
    elif fault=='enabled':proof['config_safety']['panel']['enabled']=True
    elif fault=='unreadable':proof['config_safety']['panel']['valid']=False
    elif fault=='stale':proof['config_safety']['panel']['received_ns']=NOW-350_000_001
    elif fault=='future':proof['config_safety']['panel']['received_ns']=NOW+1
    elif fault=='wrong_pid':proof['pid']=124
    elif fault=='wrong_token':proof['config_safety']['token']={'source_session':'old'}
    elif fault=='real_capable':proof['real_capable']=True
    service=agent(tmp_path,'jetson',resident_guard=lambda:proof)
    service.status=Mock(return_value={'jetson/idcs-controller.service':dict(
        presence='unknown' if fault=='unknown' else 'active',process_owner=dict(pid=123))})
    if fault is None:assert service.fire_control_notice(['laser.offset_m.x']) is None
    else:
        with pytest.raises(ConfigError):service.fire_control_notice(['laser.offset_m.x'])


def test_controller_status_does_not_refresh_old_panel_or_cross_epoch():
    from common.runtime_ipc import OwnerCommand
    from common.runtime_state import RuntimeSelection
    from jetson.control.resident_runtime import SoftwareControllerOwner
    from tests.test_resident_motion import token,control_config,panel
    owner=SoftwareControllerOwner(control_config());tok=token(backend='disabled')
    owner.handle(OwnerCommand(request_id='one',phase='prepare',token=tok,selection=RuntimeSelection(source='camera')),now_ns=NOW)
    owner.handle(OwnerCommand(request_id='one',phase='commit',token=tok),now_ns=NOW)
    value=panel(control_cmd_enabled=False)
    assert owner.panel(value,now_ns=NOW)
    value.control_cmd_enabled=True  # caller mutation cannot change a saved receipt
    proof=owner.handle(OwnerCommand(request_id='status',phase='status'),now_ns=NOW+100_000_000)
    assert proof['config_safety']['panel']['received_ns']==NOW
    assert proof['config_safety']['panel']['enabled'] is False
    owner.handle(OwnerCommand(request_id='stop',phase='stop'),now_ns=NOW+100_000_000)
    assert owner.config_safety()['panel'] is None


def test_operator_safety_query_refuses_busy_or_wrong_applied_epoch():
    from jetson.resident_operator import ResidentOperatorAgent
    instance=object.__new__(ResidentOperatorAgent);reply=dict(token={'epoch':'current'})
    state=dict(busy=None,token=reply['token'])
    instance.runtime=NS(status=lambda:state,transaction=NS(_call=Mock(return_value=reply)))
    assert instance.config_safety_proof()==reply
    state['busy']='switching'
    with pytest.raises(ConfigError):instance.config_safety_proof()
    state['busy']=None;state['token']={'epoch':'different'}
    with pytest.raises(ConfigError):instance.config_safety_proof()
    state['busy']=None
    state['token']=reply['token']
    instance.runtime.transaction._call=Mock(side_effect=lambda *a: (state.update(busy='switching') or reply))
    with pytest.raises(ConfigError):instance.config_safety_proof()


@pytest.mark.parametrize('value',[None,[],True,{'updated_ns':None},{'updated_ns':0,'process_owner':[]}])
def test_malformed_receipt_is_unknown_not_worker_failure(tmp_path,value):
    import json
    service=agent(tmp_path)
    unit=next(iter(service.stacks));folder=tmp_path/'config-status';folder.mkdir()
    (folder/(unit.replace('/','--')+'.json')).write_text(json.dumps(value))
    assert service.status()[unit]['presence']=='unknown'
