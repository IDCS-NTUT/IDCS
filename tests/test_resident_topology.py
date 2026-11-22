"""Offline 26-to-13/config ownership, no installed units or physical I/O."""
import copy
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest

from common.config import ConfigError,resolve_config_paths
from common.live_config import ConfigAgent,resident_settings,runtime_bundle,service_unit,unit_stacks,uses_key
from tools.resident_topology import migration_plan,unit_files,validate_topology

ROOT=Path(__file__).resolve().parents[1]


def test_topologies_are_distinct_complete_and_every_old_service_is_mapped():
    coverage=validate_topology(ROOT)
    assert coverage['counts']==dict(jetson=dict(old_services=10,resident_services=7),
        pc=dict(old_services=14,resident_services=6),rpi=dict(old_services=2,resident_services=2))
    legacy=unit_stacks(ROOT,topology='legacy');resident=unit_stacks(ROOT,topology='resident')
    assert len(resident)==15 and 'pc/idcs-sim-controller.service' in legacy
    assert 'pc/idcs-sim-controller.service' not in resident
    assert resident['jetson/idcs-operator-agent.service']['module']=='jetson.resident_operator'
    assert service_unit('jetson.resident_operator',resolve_config_paths(ROOT/'configs/base'),
        topology='resident')=='jetson/idcs-operator-agent.service'
    assert coverage['mappings']['pc']['idcs-sim-controller.service']=='jetson/idcs-controller.service'
    assert coverage['mappings']['pc']['idcs-sim-panel.service']=='jetson/idcs-controller.service'


def test_unknown_topology_never_falls_back_to_deployed_registry(monkeypatch):
    monkeypatch.setenv('IDCS_RUNTIME_TOPOLOGY','typo')
    with pytest.raises(ConfigError,match='unknown runtime topology'):unit_stacks(ROOT)
    assert len(unit_stacks(ROOT,topology='resident'))==15


@pytest.mark.parametrize('host',['jetson','pc','pi'])
def test_plan_preserves_every_fragment_and_cannot_execute_or_authorize_activation(host):
    role='rpi' if host=='pi' else host
    old=unit_files(ROOT,role,resident=False)
    inventory=dict(role=host,units={name:dict(state=dict(ActiveState='inactive'),
        main_text=text,dropins={'old-override':'retained'}) for name,text in old.items()})
    original=copy.deepcopy(inventory)
    result=migration_plan(ROOT,host,inventory)
    assert result['rollback_inventory']==original and inventory==original
    assert not result['activation_ready'] and not result['physical_activation'] and not result['service_actions_executed']
    assert set(result['retire'])|set(result['replace'])==set(old)
    assert set(result['add'])|set(result['replace'])==set(result['desired'])
    if host=='jetson':
        assert 'idcs-serial.service' not in result['desired']['idcs-runtime.target']['text']
        inventory['units']['idcs-bridge.service']['state']['ActiveState']='active'
        with pytest.raises(ValueError,match='physical/HIL'):migration_plan(ROOT,host,inventory)


def test_update_from_a_release_without_the_restart_helper_adds_it(tmp_path):
    new=unit_files(ROOT,'pc',resident=True)
    inventory=dict(role='pc',units={name:dict(state=dict(ActiveState='inactive'),main_text=text,dropins={})
        for name,text in new.items() if name!='idcs-repair.service'})
    result=migration_plan(ROOT,'pc',inventory)
    assert result['previous_topology']=='resident' and result['add']==['idcs-repair.service']
    assert result['retire']==[]
    del inventory['units']['idcs-ui.service']
    with pytest.raises(ValueError,match='inventory differs'):migration_plan(ROOT,'pc',inventory)


def test_unknown_installed_fragments_or_software_serial_dependency_are_refused(tmp_path):
    inventory=dict(role='pc',units={})
    with pytest.raises(ValueError,match='inventory differs'):migration_plan(ROOT,'pc',inventory)
    shutil.copytree(ROOT/'deploy',tmp_path/'deploy')
    path=tmp_path/'deploy/resident-systemd/jetson/idcs-controller.service'
    path.write_text(path.read_text()+'\n[Unit]\nRequires=idcs-serial.service\n')
    with pytest.raises(ValueError,match='pulls in physical serial'):validate_topology(tmp_path)


def test_config_agents_validate_actual_resident_stacks_including_swarm_variant(tmp_path,monkeypatch):
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    for host,count in (('pc',6),('jetson',7)):
        agent=ConfigAgent(ROOT,host,run=Mock(side_effect=AssertionError('no service action')),
            topology='resident')
        assert len(agent.stacks)==count
        bundles=agent.bundles({})
        assert len(bundles)==count
        if host=='pc':
            assert set(agent.stacks['pc/idcs-sim-runtime.service']['variants'])=={'swarm','fast'}
            assert len(agent._fingerprint())==count+2
    assert uses_key('jetson.resident_operator','controller.yaw_kp')
    assert uses_key('jetson.control.resident_runtime','camera.fx_px')
    assert not uses_key('pc.sim_runtime','controller.yaw_kp')
    assert not uses_key('jetson.motion.runtime','controller.yaw_kp')
    assert uses_key('jetson.motion.runtime','controller.clock.drift_ppm')


def test_startup_receipt_uses_resident_module_and_never_hot_applies_geometry(tmp_path,monkeypatch):
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'live.yaml'))
    paths=resolve_config_paths(ROOT/'configs/base');bundle=runtime_bundle(paths)
    settings=resident_settings('jetson.control.resident_runtime',paths,bundle)
    try:
        assert settings.module=='jetson.control.resident_runtime'
        ready=settings._prepare(dict(camera=dict(known_size_ranging=dict(class_sizes_m=dict(drone=.6)))),
            'desired',bundle,1,False)
        assert 'camera.known_size_ranging.class_sizes_m.drone' in ready.restart
        assert ready.bundle is bundle  # no false applied ACK from a no-op callback.
    finally:settings.close()


def test_shared_ownership_uses_actual_topology_and_refuses_mixed_peers_before_any_write(tmp_path,monkeypatch):
    from common.shared_config import SharedConfigAgent,shared_keys
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'unused.yaml'))
    assert 'controller.yaw_kp' in shared_keys(ROOT,topology='legacy')
    assert 'controller.yaw_kp' not in shared_keys(ROOT,topology='resident')
    local=ConfigAgent(ROOT,'jetson',run=Mock(side_effect=AssertionError('no service action')),
        topology='resident',path=tmp_path/'resident/live.yaml')
    agent=SharedConfigAgent(local)
    result=agent.receive(dict(phase='snapshot'))
    assert not result['ok'] and result['topology']=='resident'
    result=agent.receive(dict(phase='snapshot',topology='resident'))
    assert result['ok'] and result['topology']=='resident'
    local.path.parent.mkdir(parents=True,exist_ok=True)
    marker=local.path.with_name('config-shared.json')
    marker.write_text('{"ready":true,"topology":"legacy"}')
    with pytest.raises(ConfigError,match='reviewed state backup'):SharedConfigAgent(local)
    assert marker.read_text()=='{"ready":true,"topology":"legacy"}'


def test_resident_shared_peers_reconcile_and_mixed_topologies_stay_pending(tmp_path,monkeypatch):
    from common.shared_config import SharedConfigAgent
    from tests.test_shared_config import FakeLink
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'unused.yaml'))
    def peer(host,topology,suffix):
        return SharedConfigAgent(ConfigAgent(ROOT,host,run=Mock(),topology=topology,
            path=tmp_path/suffix/host/'live.yaml',result_wait_s=0))
    jetson=peer('jetson','resident','one');pc=peer('pc','resident','one')
    jetson.peer,pc.peer=FakeLink(pc),FakeLink(jetson)
    assert pc.reconcile()['state']=='ready'
    legacy=peer('pc','legacy','other')
    jetson.peer,legacy.peer=FakeLink(legacy),FakeLink(jetson)
    assert legacy.reconcile()['state']=='pending'
    assert 'topology differs' in legacy.reconcile()['error']
    assert not (tmp_path/'other/pc/live.yaml').exists()


def test_pi_rebuild_requires_explicit_evidence_and_keeps_activation_gates():
    inventory=dict(role='pi',units={},participant_rebuild=dict(
        cohort_id='resident-20261026-167-sealed',commit='8b6332c591afa6942c6bdfdd0f924700752f105c',
        approval_ref='user:codex-pi-laptop-20261118'))
    result=migration_plan(ROOT,'pi',inventory)
    assert result['previous_topology']=='participant-rebuild'
    assert set(result['add'])==set(unit_files(ROOT,'rpi',resident=True))
    assert result['rollback_inventory']==inventory
    assert not result['activation_ready'] and not result['service_actions_executed']
    assert not result['physical_activation']
    for value in [None,{},dict(inventory['participant_rebuild'],commit='short'),
                  dict(inventory['participant_rebuild'],approval_ref='old-handoff')]:
        with pytest.raises(ValueError):
            migration_plan(ROOT,'pi',dict(inventory,participant_rebuild=value))
    with pytest.raises(ValueError):
        migration_plan(ROOT,'jetson',dict(inventory,role='jetson'))
    with pytest.raises(ValueError):
        migration_plan(ROOT,'pi',dict(role='pi',units={},bootstrap=True))
