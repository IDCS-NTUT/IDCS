"""Pure/loopback-injected readiness; no service/source/motion commands."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from tools.resident_readiness import StandbyProbe,standby_health
from common.runtime_state import RuntimeSelection
from tests.test_resident_motion import token


def fixture(*,native=True):
    tok=token(backend='disabled');wire=tok.model_dump()
    roles=('operator','controller','bridge','perception') if native else ('operator','controller','bridge')
    expected={role:dict(pid=i+1,start_ticks=i+10,boot_id='fixture',cwd='/fixture') for i,role in enumerate(roles)}
    state=dict(busy=None,runtime_process_owner=dict(expected['operator'],source_root='/fixture',module='jetson.resident_operator'),
        runtime=dict(coordinator_session=tok.coordinator_session,revision=1,selection=RuntimeSelection().model_dump(),
            token=deepcopy(wire),inhibited=True,transition=None,busy=None,error=None))
    owners={role:dict(ok=True,phase='status',request_id='fixture',owner=role,pid=expected[role]['pid'],
        token=deepcopy(wire),prepared=None,fault=None) for role in roles if role!='operator'}
    for role in ('controller','bridge'):owners[role]['real_capable']=False
    owners['bridge'].update(backend='disabled',inhibited=True,stopped=True,permit_until_ns=None)
    if native:owners['perception']['applying']=False
    return state,owners,expected


def test_protocol_check_cannot_fabricate_os_config_or_stability_proof():
    state,owners,expected=fixture()
    result=standby_health(state,owners,expected)
    assert result['ready'] and result['scope']=='standby-owner-protocol-only'
    assert not {'serial_active','real_permission','config_ready','stable'}&result.keys()
    owners['perception']['token']=None  # first parked boot may not bind optional input yet
    assert standby_health(state,owners,expected)['ready']


@pytest.mark.parametrize('fault',['foreign_coordinator','source','busy','active','real','foreign_controller',
    'foreign_perception','perception_pending','not_stopped','permit','fake_unknown','pid','missing_native'])
def test_unknown_or_nonparked_state_never_qualifies_standby(fault):
    state,owners,expected=fixture()
    if fault=='foreign_coordinator':state['runtime_process_owner']['start_ticks']+=1
    elif fault=='source':state['runtime_process_owner']['source_root']='/foreign'
    elif fault=='busy':state['runtime']['busy']='switching'
    elif fault=='active':state['runtime']['inhibited']=False
    elif fault=='real':owners['bridge']['real_capable']=True
    elif fault=='foreign_controller':owners['controller']['token']=None
    elif fault=='foreign_perception':owners['perception']['token']['backend_epoch']+=1
    elif fault=='perception_pending':owners['perception']['applying']=True
    elif fault=='not_stopped':owners['bridge']['stopped']=False
    elif fault=='permit':owners['bridge']['permit_until_ns']=123
    elif fault=='fake_unknown':owners['controller']['real_capable']=None
    elif fault=='pid':owners['bridge']['pid']=999
    else:owners.pop('perception')
    with pytest.raises((RuntimeError,ValueError)):standby_health(state,owners,expected)


def probe_fixture():
    state,owners,expected=fixture()
    def call(role,request):
        assert request.phase=='status'
        return dict(deepcopy(owners[role]),request_id=request.request_id)
    ticks=iter((10_000_000_000,10_010_000_000))
    probe=StandbyProbe('tcp://127.0.0.1:11110',dict(controller='tcp://127.0.0.1:11111',
        bridge='tcp://127.0.0.1:11112',perception='tcp://127.0.0.1:11113'),call=call,clock=lambda:next(ticks))
    probe.operator_status=Mock(side_effect=lambda:deepcopy(state))
    return probe,state,owners,expected


def os_proof(_):return dict(owners_match=True,real_permission_absent=True,serial_inactive=True)


def test_read_only_collection_requires_current_os_before_and_after_and_keeps_config_unknown():
    probe,state,owners,expected=probe_fixture();check=Mock(side_effect=os_proof)
    result=probe.collect(expected,check_current_os=check)
    assert result['health']['scope']=='standby-software-only' and result['health']['serial_active'] is False
    assert 'config_ready' not in result['health'] and 'stable' not in result['health']
    assert check.call_count==2 and probe.operator_status.call_count==2


@pytest.mark.parametrize('fault',['boolean_os','changed_os','foreign_reply','changed_epoch','collection_age'])
def test_collection_does_not_promote_cached_or_uncertain_proofs(fault):
    probe,state,owners,expected=probe_fixture();check=os_proof
    if fault=='boolean_os':check=lambda _:True
    elif fault=='changed_os':check=Mock(side_effect=[os_proof(None),dict(owners_match=False)])
    elif fault=='foreign_reply':probe.owner_call=lambda role,request:dict(owners[role],request_id='old')
    elif fault=='changed_epoch':
        changed=deepcopy(state);changed['runtime']['revision']+=1
        probe.operator_status=Mock(side_effect=[state,changed])
    else:
        ticks=iter((0,2_000_000_001));probe.clock=lambda:next(ticks)
    with pytest.raises(RuntimeError):probe.collect(expected,check_current_os=check)
