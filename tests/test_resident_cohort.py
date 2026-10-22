"""Pure ordered cutover/restore contracts; no network, services or devices."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from tools.resident_cohort import Cohort,HOSTS,FORWARD,RESTORE,COMMON


def fixture(*,fault=None,previous=None):
    calls=[];journal=[]
    grant=dict(cohort_id='software-fixture',packages={host:('abc'[i]*64) for i,host in enumerate(HOSTS)},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='test-only-no-services')
    expected=dict(FORWARD+RESTORE)
    def call(request):
        calls.append(deepcopy(request))
        reply={key:value for key,value in request.items() if key!='kind'}
        reply.update(ok=True,proof=COMMON|expected[request['phase']])
        if request['phase'] in ('baseline','verify_new'):reply['proof']['commit']='a'*40
        if fault is not None:fault(request,reply)
        return reply
    hosts={host:NS(call=call) for host in HOSTS}
    return Cohort(hosts,grant,journal.append,previous=previous),calls,journal


def test_every_forward_phase_is_a_three_host_barrier_and_source_is_never_real():
    cohort,calls,journal=fixture();result=cohort.activate()
    assert result['status']=='accepted' and not result['hardware_qualified']
    assert [(row['phase'],row['host']) for row in calls]==[(phase,host) for phase,_ in FORWARD for host in HOSTS]
    assert len({row['request_id'] for row in calls})==len(calls)
    assert all(row['kind']=='software-only-maintenance-and-fake-unit-activation' for row in calls)
    assert any(row['inflight'] is not None for row in journal)
    with pytest.raises(ValueError,match='forward replay'):cohort.activate()


def test_host_refusal_retains_underlying_error_for_activation_failure_archive():
    def refused(request,reply):
        if request['phase']=='verify_new' and request['host']=='jetson':
            reply.clear();reply.update(ok=False,error='native parser rejected registered return')
    cohort,calls,journal=fixture(fault=refused)
    with pytest.raises(RuntimeError,match='native parser rejected registered return'):cohort.activate()
    assert 'registered return' in cohort.state['error']


@pytest.mark.parametrize('failed_phase',[phase for phase,_ in FORWARD])
@pytest.mark.parametrize('failed_host',HOSTS)
def test_every_partial_forward_failure_requires_whole_cohort_restore(failed_phase,failed_host):
    def fault(request,reply):
        if (request['phase'],request['host'])==(failed_phase,failed_host):raise TimeoutError('injected unknown delivery')
    cohort,calls,journal=fixture(fault=fault)
    with pytest.raises(TimeoutError):cohort.activate()
    assert cohort.state['status']=='failed' and cohort.state['inflight']==failed_host
    expected=[(phase,host) for phase,_ in FORWARD for host in HOSTS]
    index=expected.index((failed_phase,failed_host))
    assert [(row['phase'],row['host']) for row in calls]==expected[:index+1]
    restored,restore_calls,_=fixture(previous=cohort.state)
    result=restored.rollback()
    assert result['status']=='restored'
    assert [(row['phase'],row['host']) for row in restore_calls]==(
        [] if failed_phase=='baseline' else [(phase,host) for phase,_ in RESTORE for host in HOSTS])


@pytest.mark.parametrize('phase',[phase for phase,_ in RESTORE])
def test_restore_partition_cannot_restart_previous_owners_before_all_files_restored(phase):
    cohort,_,_=fixture();cohort.activate()
    def fault(request,reply):
        if request['phase']==phase and request['host']=='pc':raise TimeoutError('partition')
    reopened,calls,_=fixture(fault=fault,previous=cohort.state)
    with pytest.raises(TimeoutError):reopened.rollback()
    assert reopened.state['status']=='restore_failed'
    if [name for name,_ in RESTORE].index(phase)<[name for name,_ in RESTORE].index('start_previous'):
        assert not any(row['phase']=='start_previous' for row in calls)
    recovered,_,_=fixture(previous=reopened.state)
    assert recovered.rollback()['status']=='restored'


@pytest.mark.parametrize('key',['cohort_id','host','phase','package_sha256','request_id'])
def test_foreign_receipt_never_advances_barrier(key):
    def fault(request,reply):reply[key]='foreign'
    cohort,calls,_=fixture(fault=fault)
    with pytest.raises(RuntimeError,match='foreign'):cohort.activate()
    assert len(calls)==1


@pytest.mark.parametrize('proof',['real_permission_absent','physical_authority','source_clean'])
def test_boolean_proof_is_strict_and_real_permission_cannot_be_assumed(proof):
    def fault(request,reply):reply['proof'][proof]=1 if proof!='physical_authority' else None
    cohort,calls,_=fixture(fault=fault)
    with pytest.raises(RuntimeError,match='proof refused'):cohort.activate()
    assert len(calls)==1


def test_coordinator_crash_writeahead_is_not_permission_to_replay_forward():
    class Crash(BaseException):pass
    def fault(request,reply):
        if request['phase']=='place' and request['host']=='pc':raise Crash()
    cohort,_,journal=fixture(fault=fault)
    with pytest.raises(Crash):cohort.activate()
    assert journal[-1]['status']=='running' and journal[-1]['inflight']=='pc'
    restored,_,_=fixture(previous=journal[-1])
    with pytest.raises(ValueError):restored.activate()
    assert restored.rollback()['status']=='restored'


def test_missing_host_or_unscoped_grant_refused_before_journal_or_host_calls():
    cohort,calls,journal=fixture();saved=len(journal)
    with pytest.raises(ValueError):Cohort({'pc':cohort.hosts['pc']},cohort.grant,journal.append)
    bad=deepcopy(cohort.grant);bad['kind']='real'
    with pytest.raises(ValueError):Cohort(cohort.hosts,bad,journal.append)
    bad=deepcopy(cohort.grant);bad['packages']['pc']='unknown'
    with pytest.raises(ValueError):Cohort(cohort.hosts,bad,journal.append)
    assert not calls and len(journal)==saved
    with pytest.raises(ValueError,match='no cutover'):cohort.rollback()


def test_mixed_candidate_commits_refuse_before_service_changes_and_rollback_leaves_old_running():
    def fault(request,reply):
        if request['phase']=='baseline' and request['host']=='pc':reply['proof']['commit']='b'*40
    cohort,calls,_=fixture(fault=fault)
    with pytest.raises(RuntimeError,match='commits differ'):cohort.activate()
    assert all(row['phase']=='baseline' for row in calls)
    assert cohort.rollback()['status']=='restored'
    assert all(row['phase']=='baseline' for row in calls)


def test_changed_commit_after_startup_cannot_publish_manifests():
    def fault(request,reply):
        if request['phase']=='verify_new':reply['proof']['commit']='b'*40
    cohort,calls,_=fixture(fault=fault)
    with pytest.raises(RuntimeError,match='commit changed'):cohort.activate()
    assert not any(row['phase']=='publish' for row in calls)
