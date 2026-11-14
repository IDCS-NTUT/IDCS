"""Injected systemd/process responses only: never execute OS service commands."""
import base64
from copy import deepcopy
from pathlib import Path
import re
from types import SimpleNamespace as NS

import pytest

from tools.resident_file_transaction import digest
from tools.resident_service_lifecycle import ServiceLifecycle,PHYSICAL,FAKE_MODULES,module_of
from tools.resident_topology import unit_files,ROLES

ROOT=Path(__file__).resolve().parents[1]


class Files:
    def __init__(self,package):
        self.descriptor={'package':package};self.candidate=False;self.marker=None;self.drift=False
        self.units=NS(descriptor={'before':package['baseline_tree'],'after':package['desired_tree']},
            capture=lambda:deepcopy(package['desired_tree'] if self.candidate else package['baseline_tree']),
            _check_union=self.check)
        self.config=NS(descriptor={'before':{'live.yaml':'old','config-shared.json':'legacy'},'after':{'live.yaml':'new'}},
            capture=self.config_values)

    def check(self):
        if self.drift:raise RuntimeError('unit drift')

    def config_values(self):
        value={'live.yaml':'new'} if self.candidate else {'live.yaml':'old','config-shared.json':'legacy'}
        if self.marker is not None:value['config-shared.json']=self.marker
        return value

    def verify(self,*,candidate):
        self.check()
        if candidate!=self.candidate:raise RuntimeError('wrong file cohort')
        return True


class OS:
    def __init__(self,package,source):
        self.package=package;self.source=str(source);self.calls=[];self.procs={};self.rows={};self.next_pid=100
        self.modules={name+'.service':item[0] for name,item in ROLES[package['host']].items()}
        for name,item in package['topology']['rollback_inventory']['units'].items():
            old=item['state'];self.rows[name]=dict(ActiveState=old['ActiveState'],MainPID=old['MainPID'],NRestarts='0')
            if old['MainPID']!='0':self.procs[int(old['MainPID'])]=dict(pid=int(old['MainPID']),start_ticks=1,boot_id='fixture',
                cwd=old['process_cwd'],argv=old['process_cmdline'].split())

    def off(self,name):
        self.procs.pop(int(self.rows.get(name,{}).get('MainPID','0')),None)
        self.rows[name]=dict(ActiveState='inactive',MainPID='0',NRestarts='0')

    def on(self,name,*,old=False):
        if name.endswith('.target'):self.rows[name]=dict(ActiveState='active',MainPID='0',NRestarts='0');return
        self.next_pid+=1;pid=self.next_pid
        if old:
            state=self.package['topology']['rollback_inventory']['units'][name]['state']
            cwd=state['process_cwd'];argv=state['process_cmdline'].split()
        else:cwd=self.source;argv=['python','-m',self.modules[name]]
        self.procs[pid]=dict(pid=pid,start_ticks=pid,boot_id='fixture',cwd=cwd,argv=argv)
        self.rows[name]=dict(ActiveState='active',MainPID=str(pid),NRestarts='0')

    def run(self,args):
        self.calls.append(args)
        verb=next(value for value in args if value in ('show','stop','start','daemon-reload'))
        names=args[args.index(verb)+1:]
        if verb=='show':
            units=names[:names.index('-p')]
            return '\n'.join(('Id='+name+'\n' if 'Id' in names else '')+''.join(key+'='+value+'\n'
                for key,value in self.rows.get(name,dict(ActiveState='inactive',MainPID='0',NRestarts='0')).items()
                if not name.endswith('.target') or key not in ('MainPID','NRestarts')) for name in units)
        if verb=='stop':
            if 'idcs-runtime.target' in names:
                for name in self.modules:
                    if name!='idcs-serial.service':self.off(name)
            for name in names:self.off(name)
        elif verb=='start':
            if names==['idcs-runtime.target']:
                self.on('idcs-runtime.target')
                for name in self.modules:
                    if name!='idcs-serial.service':self.on(name)
            else:
                for name in names:self.on(name,old=True)
        return ''

    def scan(self,modules):return [deepcopy(proc) for proc in self.procs.values() if module_of(proc['argv']) in modules]


def fixture(tmp_path,host='jetson',*,bound=True):
    source=tmp_path/'IDCS-releases/candidate';old_source=tmp_path/'IDCS-releases/old'
    old=unit_files(ROOT,host,resident=False);new=unit_files(ROOT,host,resident=True)
    previous={name:dict(main_text=text,state=dict(ActiveState='inactive',MainPID='0',NRestarts='0')) for name,text in old.items()}
    active=next(name for name,text in old.items() if name.endswith('.service') and name not in PHYSICAL)
    module=re.search(r'^ExecStart=.*? -m ([\w.]+)',old[active],re.M)[1]
    previous[active]['state'].update(ActiveState='active',MainPID='20',process_cwd=str(old_source),
        process_cmdline='python -m '+module)
    package=dict(host=host,release_path=str(source),baseline_tree={name:text for name,text in old.items()},
        desired_tree={name:dict(data=base64.b64encode(text.replace('@RELEASE@',str(source)).encode()).decode()) for name,text in new.items()},
        topology=dict(rollback_inventory=dict(units=previous)))
    package['package_sha256']=digest(package);files=Files(package);system=OS(package,source)
    role='pi' if host=='rpi' else host
    grant=dict(cohort_id='fixture',packages={name:'a'*64 for name in ('jetson','pc','pi')},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='fixture-no-services')
    grant['packages'][role]=package['package_sha256']
    def probe(name):return dict(pid=int(system.rows[name]['MainPID']),real_capable=False)
    lifecycle=ServiceLifecycle(files if bound else package,grant,lambda:True,run=system.run,
        read_process=lambda pid:deepcopy(system.procs.get(pid)),fake_probe=probe,owner_scan=system.scan,
        real_permission=tmp_path/'no-real-permission',unit_tree=lambda:deepcopy(package['baseline_tree']),video_scan=lambda:[])
    return lifecycle,files,system,active


@pytest.mark.parametrize('host',['jetson','pc','rpi'])
def test_reviewed_fake_cohort_start_verify_stop_and_only_previous_software_restore(tmp_path,host):
    owner,files,system,active=fixture(tmp_path,host)
    assert owner.baseline() and owner.quiesce_old() and owner.quiesce_old()
    files.candidate=True
    assert owner.reload(candidate=True) and owner.start_new()
    assert set(owner.verify_new())==set(system.modules)-{'idcs-serial.service'}
    files.marker='new resident state'
    pids=set(system.procs)
    assert owner.start_new()  # duplicate does not reset processes or config
    assert set(system.procs)==pids
    assert owner.quiesce_all()
    files.candidate=False;files.marker=None
    assert owner.reload(candidate=False) and owner.start_previous()
    assert set(owner.verify_previous())=={active}
    assert owner.start_previous()
    writes=[args for args in system.calls if 'start' in args]
    assert not any('idcs-serial.service' in args for args in writes)


@pytest.mark.parametrize('fault',['real_permission','foreign_source','foreign_module','real_capable','foreign_pid','unmanaged_serial'])
def test_no_stop_or_start_when_physical_or_unknown_capability_exists(tmp_path,fault):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new()
    pid=int(system.rows['idcs-bridge.service']['MainPID'])
    if fault=='real_permission':owner.permission.write_text('not authorized by software test')
    elif fault=='foreign_source':system.procs[pid]['cwd']='foreign'
    elif fault=='foreign_module':system.procs[pid]['argv']=['python','-m','jetson.gimbal_bridge']
    elif fault=='real_capable':owner.fake_probe=lambda name:dict(pid=int(system.rows[name]['MainPID']),real_capable=True)
    elif fault=='foreign_pid':owner.fake_probe=lambda name:dict(pid=999,real_capable=False)
    else:system.procs[999]=dict(pid=999,cwd='foreign',argv=['python','-m','tools.serial_io_service'])
    mark=len(system.calls)
    with pytest.raises(RuntimeError):owner.quiesce_all()
    assert not any('stop' in args or 'start' in args for args in system.calls[mark:])


@pytest.mark.parametrize('fault',['unit_files','replaced_owner','source_proof'])
def test_baseline_or_replacement_drift_refuses_before_stopping_software(tmp_path,fault):
    owner,files,system,active=fixture(tmp_path)
    if fault=='unit_files':owner.unit_tree=lambda:{}
    elif fault=='replaced_owner':system.procs[20]['argv']=['python','-m','unreviewed.module']
    else:owner.source_check=lambda:False
    with pytest.raises(RuntimeError):owner.quiesce_old()
    assert not any('stop' in args or 'start' in args for args in system.calls)


def test_package_can_be_quiesced_before_binding_final_file_snapshot(tmp_path):
    owner,files,system,active=fixture(tmp_path,bound=False)
    assert owner.baseline() and owner.quiesce_old()
    with pytest.raises(RuntimeError,match='not bound'):owner.start_new()
    owner.bind_files(files);files.candidate=True
    assert owner.start_new()


def test_candidate_integrity_failure_does_not_block_scoped_stop_and_previous_restore(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new()
    owner.source_check=lambda:False
    with pytest.raises(RuntimeError,match='source proof'):owner.verify_new()
    assert owner.quiesce_all() and owner.verify_quiesced()
    files.candidate=False
    assert owner.reload(candidate=False) and owner.start_previous() and owner.verify_previous()
    assert system.rows[active]['ActiveState']=='active'
    assert system.rows['idcs-serial.service']['ActiveState']=='inactive'


def test_only_private_rpc_bind_timeout_gets_bounded_startup_grace(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new()
    original=owner.fake_probe;calls=[];clock=[0.]
    def wait(delay):clock[0]+=delay
    def delayed(name):
        calls.append(name)
        if len(calls)<3:raise TimeoutError('private socket not bound yet')
        return original(name)
    owner.fake_probe=delayed
    assert owner.confirm_fake_startup(clock=lambda:clock[0],wait=wait)
    assert clock[0]==.1
    owner.fake_probe=lambda name:dict(pid=999,real_capable=False)
    with pytest.raises(RuntimeError,match='PID proof'):owner.confirm_fake_startup(clock=lambda:clock[0],wait=wait)
    assert clock[0]==.1
    owner.fake_probe=lambda name:(_ for _ in ()).throw(TimeoutError('still unavailable'))
    with pytest.raises(TimeoutError):owner.confirm_fake_startup(clock=lambda:clock[0],wait=wait)
    assert clock[0]>=3


def test_new_owner_ack_is_not_readiness_and_duplicates_or_restarts_refuse(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;assert owner.start_new()
    pid=int(system.rows['idcs-perception.service']['MainPID'])
    system.rows['idcs-perception.service']['NRestarts']='1'
    with pytest.raises(RuntimeError):owner.verify_new()
    system.rows['idcs-perception.service']['NRestarts']='0'
    system.procs[999]=dict(system.procs[pid],pid=999)
    with pytest.raises(RuntimeError,match='duplicate'):owner.verify_new()


def test_fresh_batched_queries_preserve_all_owner_checks_without_per_unit_spawns(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new()
    system.calls.clear()
    owners=owner.verify_new()
    assert len(owners)==6
    assert len([call for call in system.calls if 'show' in call])==1
    system.rows['idcs-perception.service']['NRestarts']='1'
    with pytest.raises(RuntimeError,match='restart'):owner.verify_new()


@pytest.mark.parametrize('fault',['permission','serial','bridge_module','bridge_capability'])
def test_combined_fresh_owner_query_does_not_omit_physical_guards(tmp_path,fault):
    owner,files,system,active=fixture(tmp_path)
    owner.quiesce_old();files.candidate=True;owner.start_new()
    if fault=='permission':owner.permission.write_text('forbidden')
    elif fault=='serial':system.on('idcs-serial.service')
    elif fault=='bridge_module':
        system.procs[int(system.rows['idcs-bridge.service']['MainPID'])]['argv']=['python','-m','jetson.gimbal_bridge']
    else:owner.fake_probe=lambda name:dict(pid=int(system.rows[name]['MainPID']),real_capable=True)
    mark=len(system.calls)
    with pytest.raises(RuntimeError):owner.verify_new()
    assert not any('stop' in call or 'start' in call for call in system.calls[mark:])


@pytest.mark.parametrize('fault',['missing','duplicate','foreign','duplicate_property','missing_pid'])
def test_batched_os_proof_rejects_ambiguous_or_incomplete_blocks(tmp_path,fault):
    owner,files,system,active=fixture(tmp_path)
    names={'idcs-controller.service','idcs-bridge.service'}
    original=system.run
    def run(args):
        raw=original(args)
        blocks=raw.strip().split('\n\n')
        if fault=='missing':return blocks[0]+'\n'
        if fault=='duplicate':return raw+'\n'+blocks[0]+'\n'
        if fault=='foreign':return raw.replace('Id=idcs-bridge.service','Id=ssh.service')
        if fault=='duplicate_property':return raw+'ActiveState=inactive\n'
        return raw.replace('MainPID=0\n','')
    owner.run=run
    with pytest.raises(RuntimeError):owner.states(names)


def test_scope_or_unbound_file_state_cannot_invoke_commands(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    with pytest.raises(ValueError):owner.state('ssh.service')
    bad=deepcopy(owner.grant);bad['packages']['jetson']='f'*64
    with pytest.raises(ValueError,match='grant package'):
        ServiceLifecycle(files,bad,lambda:True,run=system.run)
    assert not system.calls


@pytest.mark.parametrize('foreign',[False,True])
def test_default_fake_probe_binds_actual_reply_to_unique_status_request(monkeypatch,foreign):
    import common.runtime_rpc as rpc
    from tools.resident_service_lifecycle import probe_fake
    def call(role,request):
        return dict(ok=True,phase='status',request_id='foreign' if foreign else request.request_id,
            pid=123,real_capable=False)
    monkeypatch.setattr(rpc,'LocalOwnerRpc',lambda endpoints:call)
    if foreign:
        with pytest.raises(RuntimeError,match='foreign'):probe_fake('idcs-bridge.service')
    else:assert probe_fake('idcs-controller.service')['pid']==123


def test_standalone_gpu_fixture_refuses_service_cutover_before_stopping_any_owner(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    owner.video_scan=lambda:[dict(pid=999,module='tools.verify_resident_pipeline')]
    with pytest.raises(RuntimeError,match='unmanaged video'):owner.quiesce_old()
    assert not any('stop' in args or 'start' in args for args in system.calls)


def test_target_has_no_process_but_missing_service_pid_is_not_absence_proof(tmp_path):
    owner,files,system,active=fixture(tmp_path)
    assert owner.state('idcs-hil.target')['pid']==0
    original=owner.run
    owner.run=lambda args:'ActiveState=inactive\n' if 'show' in args and args[args.index('show')+1].endswith('.service') else original(args)
    with pytest.raises(RuntimeError,match='MainPID missing'):owner.state('idcs-bridge.service')


def test_readiness_os_proof_uses_current_birth_source_and_real_permission_absence(tmp_path):
    owner,files,system,active=fixture(tmp_path);owner.quiesce_old();files.candidate=True;owner.start_new()
    expected={role:deepcopy(system.procs[int(system.rows[name]['MainPID'])]) for role,name in
        dict(operator='idcs-operator-agent.service',controller='idcs-controller.service',bridge='idcs-bridge.service').items()}
    assert owner.current_readiness_proof(expected)==dict(owners_match=True,real_permission_absent=True,serial_inactive=True)
    expected['controller']['start_ticks']+=1
    with pytest.raises(RuntimeError,match='differs'):owner.current_readiness_proof(expected)


def test_unreadable_real_permission_path_is_not_evidence_of_absence(tmp_path):
    from unittest.mock import Mock
    owner,files,system,active=fixture(tmp_path)
    owner.permission=NS(lstat=Mock(side_effect=PermissionError('unreadable')))
    with pytest.raises(PermissionError):owner.quiesce_old()
    assert not any('stop' in args or 'start' in args for args in system.calls)


@pytest.mark.parametrize('host,euid,prefix',[
    ('jetson',0,['systemctl']),('jetson',1000,['sudo','-n','systemctl']),
    ('pc',0,['systemctl','--user']),('pc',1000,['systemctl','--user']),
    ('rpi',0,['systemctl','--user']),('rpi',1000,['systemctl','--user'])])
def test_already_root_jetson_avoids_nested_credentials_but_other_managers_stay_scoped(tmp_path,monkeypatch,host,euid,prefix):
    monkeypatch.setattr('tools.resident_service_lifecycle.os.geteuid',lambda:euid,raising=False)
    life,files,system,active=fixture(tmp_path,host)
    assert life.ctl==prefix
    # Still performs a fresh exact OS query; no cached/fabricated health.
    assert life.states({active})[active]['pid']==20
    assert system.calls[-1][:len(prefix)]==prefix
    assert 'show' in system.calls[-1]
