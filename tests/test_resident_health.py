"""Concrete health composition with injected OS/RPC only; no live devices."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from tests.test_resident_service_lifecycle import fixture as lifecycle_fixture
from tests.test_resident_readiness import fixture as state_fixture
from tools.resident_health import HostHealth,parked_coordinator


def fixture(tmp_path,monkeypatch,host='pc'):
    life,files,system,active=lifecycle_fixture(tmp_path,host)
    life.quiesce_old();files.candidate=True;life.start_new();owners=life.verify_new()
    state,unused,expected=state_fixture()
    state['runtime_process_owner'].update(source_root=str(life.source))
    if host=='jetson':state['runtime_process_owner'].update({key:owners['idcs-operator-agent.service'][key]
        for key in ('pid','start_ticks','boot_id')})
    calls=[]
    def request(endpoint,command='status'):
        calls.append(('operator',command))
        if command=='standby':state['runtime']['revision']=1
        return dict(ok=True,state=deepcopy(state))
    def local(role,command):
        calls.append((role,command))
        if role=='recorder':
            unit='idcs-recorder.service' if host=='jetson' else 'idcs-pc-recorder.service'
            return dict(ok=True,pid=owners[unit]['pid'],request_id=command.request_id,healthy=True,recording=False,error=None)
        return dict(ok=True,pid=owners['idcs-sim-runtime.service']['pid'],request_id=command.request_id,
            owner='renderer',phase='status',prepared=None,local_plant=False,selection=None,token=None)
    def config_collect(rows,*,check_current_os):
        assert check_current_os(rows) is True
        return dict(config_digests={'fixture':'a'*64},shared_projection_digest=None if host=='rpi' else 'b'*64)
    config=NS(root=life.source,collect=config_collect)
    def private_collect(expected,*,check_current_os):
        assert check_current_os(expected)['serial_inactive'] is True
        return dict(health=dict(token=deepcopy(state['runtime']['token'])))
    monkeypatch.setattr('tools.resident_health.StandbyProbe',lambda *a,**k:NS(collect=private_collect))
    clock=[0]
    def wait(delay):clock[0]+=int(delay*1e9)
    health=HostHealth(life,config,'tcp://127.0.0.1:5590',request=request,call=local,clock=lambda:clock[0],wait=wait)
    return health,owners,state,calls


@pytest.mark.parametrize('host',['jetson','pc','rpi'])
def test_host_standby_gate_checks_config_and_current_local_owners_without_actuation(tmp_path,monkeypatch,host):
    health,owners,state,calls=fixture(tmp_path,monkeypatch,host)
    result=health(owners)
    assert result['stable'] and result['config_ready'] and result['serial_active'] is False
    assert result['stability']['samples']>=3
    assert all(command=='status' for role,command in calls if role=='operator')
    for role,command in calls:
        if role=='recorder':assert command.on is None
        elif role=='renderer':assert command.phase=='status'
    scope=result['stability']['last']['coordinator_scope']
    assert ('separately' in scope)==(host!='jetson')  # never claim remote OS inspected locally


def test_only_jetson_may_initialize_explicit_disabled_standby(tmp_path,monkeypatch):
    health,owners,state,calls=fixture(tmp_path,monkeypatch,'jetson');state['runtime']['revision']=0
    health.initialize_standby(owners)
    assert calls==[('operator','status'),('operator','standby')]
    health,owners,state,calls=fixture(tmp_path/'pc',monkeypatch,'pc')
    with pytest.raises(ValueError):health.initialize_standby(owners)
    assert not calls


@pytest.mark.parametrize('fault',['coordinator_pid','coordinator_source','coordinator_module','initial','active',
    'busy','inhibited','real','renderer_pid','renderer_active','recorder_pid','recorder_fault','recording','bad_reply'])
def test_foreign_unparked_or_unhealthy_protocol_cannot_qualify(tmp_path,monkeypatch,fault):
    health,owners,state,calls=fixture(tmp_path,monkeypatch)
    if fault=='coordinator_pid':state['runtime_process_owner']['pid']=0
    elif fault=='coordinator_source':state['runtime_process_owner']['source_root']='/foreign'
    elif fault=='coordinator_module':state['runtime_process_owner']['module']='legacy'
    elif fault=='initial':state['runtime']['revision']=0
    elif fault=='active':state['runtime']['selection']['source']='sim'
    elif fault=='busy':state['busy']='switch'
    elif fault=='inhibited':state['runtime']['inhibited']=False
    elif fault=='real':state['runtime']['token']['backend']='real'
    else:
        local=health.local
        def changed(role,command):
            reply=local(role,command)
            if fault=='bad_reply':return []
            if role=='renderer':
                if fault=='renderer_pid':reply['pid']=999
                elif fault=='renderer_active':reply['selection']=dict(source='sim')
            elif role=='recorder':
                if fault=='recorder_pid':reply['pid']=999
                elif fault=='recorder_fault':reply['healthy']=False
                elif fault=='recording':reply['recording']=True
            return reply
        health.local=changed
    with pytest.raises((ValueError,RuntimeError)):health.once(owners)


def test_new_process_or_source_cannot_replace_expected_cohort_during_health(tmp_path,monkeypatch):
    health,owners,state,calls=fixture(tmp_path,monkeypatch)
    changed=deepcopy(owners);changed['idcs-ui.service']['start_ticks']+=1
    with pytest.raises(RuntimeError,match='owner changed'):health.once(changed)
