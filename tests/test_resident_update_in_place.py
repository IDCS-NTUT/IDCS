"""13-to-13 update in place: injected OS/process responses and synthetic trees only.

An installed resident release runs its software controller/bridge under the
physical unit names. Those owners may be stopped and, on rollback, restarted
from their recorded source only with the same proofs required of candidate
fakes. Serial/HIL are never stopped or started; anything real or unknown refuses
before the first service command.
"""
import base64
import copy
import json
import os
from pathlib import Path
import re

import pytest

from tests.test_resident_service_lifecycle import Files,OS
from tests.test_resident_file_transaction import value
from tools.deployment import require_safe_states
from tools.resident_file_transaction import digest,record
from tools.resident_host_files import HostFiles
from tools.resident_migration import capture_tree,prepare_package,rehearse
from tools.resident_service_lifecycle import PHYSICAL,ServiceLifecycle
from tools.resident_topology import FAKE_OWNERS,migration_plan,resident_fake_owner,unit_files

ROOT=Path(__file__).resolve().parents[1]
PROJECT='/home/idcs/Desktop/project/IDCS-releases/'
posix=pytest.mark.skipif(os.name!='posix',reason='POSIX trees/links')


def resident_inventory(host,old_source,*,serial='inactive'):
    """Installed resident release: every software service active from old_source."""
    role='pi' if host=='rpi' else host
    units={}
    for name,text in unit_files(ROOT,host,resident=True).items():
        text=text.replace('@RELEASE@',str(old_source))
        state=dict(ActiveState='inactive',MainPID='0',NRestarts='0')
        if name=='idcs-runtime.target':state['ActiveState']='active'
        elif name=='idcs-serial.service':state['ActiveState']=serial
        else:
            module=re.search(r'^ExecStart=.*? -m ([\w.]+)',text,re.M)[1]
            state.update(ActiveState='active',MainPID=str(200+len(units)),WorkingDirectory=str(old_source),
                process_cwd=str(old_source),process_cmdline='python -m '+module)
        units[name]=dict(main_text=text,state=state,dropins={})
    return dict(role=role,units=units)


def fixture(tmp_path,host='jetson',*,inventory=None,previous_topology='resident'):
    source=tmp_path/'IDCS-releases/candidate';old_source=tmp_path/'IDCS-releases/installed'
    inventory=inventory or resident_inventory(host,old_source)
    new=unit_files(ROOT,host,resident=True)
    package=dict(host=host,release_path=str(source),
        baseline_tree={name:item['main_text'] for name,item in inventory['units'].items()},
        desired_tree={name:dict(data=base64.b64encode(text.replace('@RELEASE@',str(source)).encode()).decode())
            for name,text in new.items()},
        topology=dict(rollback_inventory=inventory,previous_topology=previous_topology))
    package['package_sha256']=digest(package);files=Files(package);system=OS(package,source)
    role='pi' if host=='rpi' else host
    grant=dict(cohort_id='fixture',packages={name:'a'*64 for name in ('jetson','pc','pi')},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='fixture-no-services')
    grant['packages'][role]=package['package_sha256']
    def probe(name):return dict(pid=int(system.rows[name]['MainPID']),real_capable=False)
    lifecycle=ServiceLifecycle(files,grant,lambda:True,run=system.run,
        read_process=lambda pid:copy.deepcopy(system.procs.get(pid)),fake_probe=probe,owner_scan=system.scan,
        real_permission=tmp_path/'no-real-permission',unit_tree=lambda:copy.deepcopy(package['baseline_tree']),
        video_scan=lambda:[])
    return lifecycle,files,system,str(old_source)


def touched(calls,verb):
    return {name for args in calls if verb in args for name in args[args.index(verb)+1:]}


# --- plan and capture ---------------------------------------------------------

@pytest.mark.parametrize('host',['jetson','pc','pi'])
def test_installed_resident_release_is_a_valid_starting_point(host):
    role='rpi' if host=='pi' else host
    inventory=resident_inventory(role,PROJECT+'resident-20261024-38')
    original=copy.deepcopy(inventory)
    plan=migration_plan(ROOT,host,inventory)
    assert plan['previous_topology']=='resident' and plan['rollback_inventory']==original
    assert plan['add']==plan['retire']==[] and set(plan['replace'])==set(plan['desired'])
    assert plan['legacy_to_resident']=={}
    assert not plan['activation_ready'] and not plan['physical_activation']
    legacy=dict(role=host,units={name:dict(state=dict(ActiveState='inactive'),main_text=text)
        for name,text in unit_files(ROOT,role,resident=False).items()})
    assert migration_plan(ROOT,host,legacy)['previous_topology']=='legacy'


@pytest.mark.parametrize('fault',['real_module','trial_tree','serial','hil','legacy_inventory'])
def test_plan_refuses_anything_but_the_resident_software_controller_and_bridge(fault):
    inventory=resident_inventory('jetson',PROJECT+'resident-20261024-38')
    bridge=inventory['units']['idcs-bridge.service']['state']
    if fault=='real_module':bridge['process_cmdline']='python -m jetson.gimbal_bridge'
    elif fault=='trial_tree':bridge.update(process_cwd='/home/idcs/Desktop/project/IDCS-trials/x',
        WorkingDirectory='/home/idcs/Desktop/project/IDCS-trials/x')
    elif fault=='serial':inventory['units']['idcs-serial.service']['state']['ActiveState']='active'
    elif fault=='hil':inventory['units']['idcs-hil.target']=dict(main_text='',state=dict(ActiveState='active'))
    else:
        # A legacy inventory never runs physical names, even if they look like fakes.
        inventory=dict(role='jetson',units={name:dict(state=dict(ActiveState='inactive'),main_text=text)
            for name,text in unit_files(ROOT,'jetson',resident=False).items()})
        inventory['units']['idcs-bridge.service']['state']=bridge
    with pytest.raises(ValueError,match='physical/HIL|inventory differs'):migration_plan(ROOT,'jetson',inventory)


def test_capture_safety_accepts_resident_fakes_only_when_asked():
    inventory=resident_inventory('jetson',PROJECT+'resident-20261024-38')
    states={name:inventory['units'][name]['state'] for name in ('idcs-controller.service','idcs-bridge.service',
        'idcs-serial.service')}
    with pytest.raises(RuntimeError,match='not inactive'):require_safe_states(states)
    require_safe_states(states,resident_fake=True)
    states['idcs-serial.service']=dict(ActiveState='active')
    with pytest.raises(RuntimeError,match='not inactive'):require_safe_states(states,resident_fake=True)
    assert not resident_fake_owner('idcs-serial.service',dict(states['idcs-serial.service']))
    assert all(resident_fake_owner(name,inventory['units'][name]['state']) for name in FAKE_OWNERS)


@posix
@pytest.mark.parametrize('host',['jetson','pc','rpi'])
def test_resident_unit_tree_rehearses_forward_and_restores_exact_bytes(tmp_path,host):
    inventory=resident_inventory(host,PROJECT+'resident-20261024-38')
    units=tmp_path/'units';units.mkdir()
    for name,item in inventory['units'].items():(units/name).write_bytes(item['main_text'].encode())
    package=prepare_package(ROOT,host,inventory,capture_tree(units),release_path=PROJECT+'resident-20261025-39')
    assert package['topology']['previous_topology']=='resident'
    assert all(PROJECT+'resident-20261025-39' in base64.b64decode(item['data']).decode()
        for name,item in package['desired_tree'].items() if name.endswith('.service'))
    result=rehearse(package,tmp_path/'rehearsal')
    assert result['passed'] and result['candidate_applied'] and result['baseline_restored']


# --- service lifecycle --------------------------------------------------------

@pytest.mark.parametrize('host',['jetson','pc','rpi'])
def test_update_in_place_then_rollback_restores_the_previous_release(tmp_path,host):
    owner,files,system,old_source=fixture(tmp_path,host)
    before={name:row['MainPID'] for name,row in system.rows.items()}
    assert owner.baseline() and owner.quiesce_old() and owner.verify_quiesced()
    assert not system.procs  # every previous software owner stopped, fakes included
    files.candidate=True
    assert owner.reload(candidate=True) and owner.start_new() and owner.confirm_fake_startup()
    assert all(proc['cwd']==str(owner.source) for proc in owner.verify_new().values())
    assert owner.quiesce_all() and owner.verify_quiesced()
    files.candidate=False
    assert owner.reload(candidate=False) and owner.start_previous() and owner.confirm_fake_startup(previous=True)
    restored=owner.verify_previous()
    assert set(restored)=={name for name,pid in before.items() if pid!='0'}
    assert all(proc['cwd']==old_source for proc in restored.values())
    assert 'idcs-serial.service' not in touched(system.calls,'stop')|touched(system.calls,'start')
    assert system.rows.get('idcs-serial.service',dict(ActiveState='inactive'))['ActiveState']=='inactive'
    if host=='jetson':
        assert set(FAKE_OWNERS)<=touched(system.calls,'stop') and set(FAKE_OWNERS)<=touched(system.calls,'start')
        assert owner.held==PHYSICAL-set(FAKE_OWNERS)


@pytest.mark.parametrize('fault',['real_capable','real_module','foreign_source','real_permission','serial_running',
                                  'unmanaged_bridge'])
def test_previous_real_or_unknown_owner_refuses_before_any_service_command(tmp_path,fault):
    owner,files,system,old_source=fixture(tmp_path)
    bridge=int(system.rows['idcs-bridge.service']['MainPID'])
    if fault=='real_capable':owner.fake_probe=lambda name:dict(pid=int(system.rows[name]['MainPID']),real_capable=True)
    elif fault=='real_module':system.procs[bridge]['argv']=['python','-m','jetson.gimbal_bridge']
    elif fault=='foreign_source':system.procs[bridge]['cwd']=str(owner.source)
    elif fault=='real_permission':owner.permission.write_text('not authorized by software test')
    elif fault=='serial_running':system.on('idcs-serial.service')
    else:system.procs[999]=dict(pid=999,cwd='foreign',argv=['python','-m','jetson.gimbal_bridge'])
    for phase in (owner.baseline,owner.quiesce_old):
        with pytest.raises(RuntimeError):phase()
    assert not touched(system.calls,'stop') and not touched(system.calls,'start')


@pytest.mark.parametrize('fault',['legacy_topology','serial_recorded_active','candidate_source','real_module'])
def test_inventory_that_is_not_a_prior_resident_release_is_refused_at_construction(tmp_path,fault):
    old_source=tmp_path/'IDCS-releases/installed'
    inventory=resident_inventory('jetson',old_source)
    kwargs={}
    if fault=='legacy_topology':kwargs['previous_topology']='legacy'
    elif fault=='serial_recorded_active':inventory['units']['idcs-serial.service']['state'].update(
        ActiveState='active',MainPID='300',process_cwd=str(old_source),process_cmdline='python -m tools.serial_io_service')
    elif fault=='candidate_source':
        for name in FAKE_OWNERS:inventory['units'][name]['state'].update(
            process_cwd=str(tmp_path/'IDCS-releases/candidate'),WorkingDirectory=str(tmp_path/'IDCS-releases/candidate'))
    else:inventory['units']['idcs-bridge.service']['state']['process_cmdline']='python -m jetson.gimbal_bridge'
    with pytest.raises(ValueError,match='prior resident software owner'):fixture(tmp_path,inventory=inventory,**kwargs)


def test_interrupted_quiesce_rolls_back_with_previous_fakes_still_running(tmp_path):
    owner,files,system,old_source=fixture(tmp_path)
    owner.baseline()
    system.off('idcs-ui.service') if 'idcs-ui.service' in system.rows else system.off('idcs-recorder.service')
    assert owner.quiesce_all() and owner.verify_quiesced()  # previous fakes accepted only from their own source
    assert set(FAKE_OWNERS)<=touched(system.calls,'stop')
    assert owner.start_previous() and owner.confirm_fake_startup(previous=True) and owner.verify_previous()


def test_restarted_previous_fake_must_still_prove_it_cannot_move_motors(tmp_path):
    owner,files,system,old_source=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new();owner.quiesce_all();files.candidate=False
    owner.start_previous()
    owner.fake_probe=lambda name:dict(pid=int(system.rows[name]['MainPID']),real_capable=True)
    with pytest.raises(RuntimeError,match='fake capability'):owner.confirm_fake_startup(previous=True)
    with pytest.raises(RuntimeError,match='fake capability'):owner.verify_previous()


# --- config marker ------------------------------------------------------------

@posix
def test_repeated_restore_keeps_a_previous_resident_marker_and_refuses_topology_change(tmp_path):
    inventory=resident_inventory('pc',PROJECT+'resident-20261024-38')
    units=tmp_path/'units';units.mkdir()
    for name,item in inventory['units'].items():(units/name).write_bytes(item['main_text'].encode())
    config=tmp_path/'config';config.mkdir()
    overlay=config/'live.yaml';overlay.write_bytes(b'{}\n')
    marker=config/'config-shared.json';marker.write_text(json.dumps(dict(topology='resident',ready=True,shared={})))
    package=prepare_package(ROOT,'pc',inventory,capture_tree(units),release_path=PROJECT+'resident-20261025-39',
        shared_marker=marker,live_overlay=overlay)
    adapter=HostFiles.prepare(package,tmp_path/'host-files',unit_dir=units,config_dir=config,
        overlay_after=value(b'{}\n'),boot_links={},unit_owner=(os.getuid(),os.getgid()))
    adapter.apply()
    assert not marker.exists()  # fresh peers reconcile, never inherit ready=True
    marker.write_text(json.dumps(dict(topology='resident',ready=True,shared={},updated_ns=1)))
    assert adapter.rollback(runtime_marker_sha256=digest(record(marker)))['files_match']
    baseline=record(marker)
    marker.write_text(json.dumps(dict(topology='resident',ready=True,shared={},updated_ns=2)))
    assert adapter.rollback(runtime_marker_sha256=digest(record(marker)))['files_match'] and record(marker)==baseline
    marker.write_text(json.dumps(dict(topology='legacy',ready=True,shared={})))
    changed=record(marker)
    with pytest.raises(ValueError,match='quiesced review'):adapter.rollback(runtime_marker_sha256=digest(changed))
    assert record(marker)==changed
