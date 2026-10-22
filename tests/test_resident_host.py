"""Composition with real lifecycle logic, injected OS/files/manifests only."""
from copy import deepcopy
import os
from types import SimpleNamespace as NS

import pytest

from tools.resident_cohort import Cohort,HOSTS,FORWARD,RESTORE
from tools.resident_host import Host,Maintenance
from tests.test_resident_service_lifecycle import fixture as lifecycle_fixture


def fixture(tmp_path,monkeypatch):
    monkeypatch.setattr('tools.resident_host.record',lambda path:None)
    pieces={host:lifecycle_fixture(tmp_path/host,'rpi' if host=='pi' else host) for host in HOSTS}
    grant=dict(cohort_id='composition-fixture',packages={host:value[0].package['package_sha256'] for host,value in pieces.items()},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='injected-os-no-installed-services')
    journals={host:[] for host in HOSTS};hosts={};publications=[]
    for host,(life,files,system,active) in pieces.items():
        life.grant=deepcopy(grant)
        def apply(files=files):files.candidate=True;return files.verify(candidate=True)
        def rollback(*,runtime_marker_sha256,files=files):files.candidate=False;files.marker=None;return files.verify(candidate=False)
        files.apply=apply;files.rollback=rollback
        def publish(operation,receipt,*,check_current_owners,host=host):
            assert check_current_owners(receipt) is True
            publications.append((host,deepcopy(receipt)));return dict(published=True)
        def restore(operation,*,previous_units,check_current_owners,candidate_record):
            assert check_current_owners(previous_units) is True
            return dict(published=True)
        publisher=NS(publish=publish,restore_unverified=restore,root=tmp_path,name=host+'.json',plan=dict(before=None))
        def health(owners):return dict(scope='standby-software-only',ready=True,inhibited=True,
            real_permission=False,serial_active=False,config_ready=True,stable=True)
        hosts[host]=Host(life,grant,'a'*40,prepare_files=lambda files=files:files,publisher=publisher,
            readiness=health,previous_readiness=lambda owners:dict(stable=True,previous_sources_match=True),
            review=lambda:dict(config_reviewed=True,boot_reviewed=True),maintenance_held=lambda:True,
            save=journals[host].append)
    cohort_journal=[]
    return Cohort(hosts,grant,cohort_journal.append),pieces,journals,publications


def test_concrete_host_composition_follows_cohort_barriers_and_restores_previous_software(tmp_path,monkeypatch):
    cohort,pieces,journals,publications=fixture(tmp_path,monkeypatch)
    assert cohort.activate()['status']=='accepted'
    assert len(publications)==3
    for host,(life,files,system,active) in pieces.items():
        assert files.candidate and set(life.verify_new())==set(system.modules)-{'idcs-serial.service'}
        phases=[row['request']['phase'] for row in journals[host] if row['state']=='complete']
        assert phases==[phase for phase,_ in FORWARD]
    assert cohort.rollback()['status']=='restored'
    for host,(life,files,system,active) in pieces.items():
        assert not files.candidate and set(life.verify_previous())=={active}
        assert not any('start' in args and 'idcs-serial.service' in args for args in system.calls)
        phases=[row['request']['phase'] for row in journals[host] if row['state']=='complete']
        assert phases==[phase for phase,_ in FORWARD+RESTORE]


@pytest.mark.parametrize('fault',['apply','restart','health','config','publication','source'])
def test_partial_candidate_failure_restores_all_hosts_without_losing_previous_set(tmp_path,monkeypatch,fault):
    cohort,pieces,journals,publications=fixture(tmp_path,monkeypatch)
    host=cohort.hosts['pc'];life,files,system,active=pieces['pc']
    if fault=='apply':
        def apply():files.candidate=True;raise RuntimeError('injected after file placement')
        files.apply=apply
    elif fault=='restart':
        start=life.start_new
        def restarted():start();system.rows['idcs-ui.service']['NRestarts']='1';return True
        life.start_new=restarted
    elif fault in ('health','config'):
        health=host.readiness
        host.readiness=lambda owners:dict(health(owners),**{('ready' if fault=='health' else 'config_ready'):False})
    elif fault=='publication':host.publisher.publish=lambda *a,**k:dict(published=False)
    else:
        start=life.start_new
        def changed():start();life.source_check=lambda:False;return True
        life.start_new=changed
    with pytest.raises(RuntimeError):cohort.activate()
    assert cohort.state['status']=='failed'
    assert cohort.rollback()['status']=='restored'
    for owner,files,system,active in pieces.values():assert set(owner.verify_previous())=={active}


@pytest.mark.parametrize('fault',['lock','package','request','kind','review'])
def test_foreign_scope_or_missing_review_cannot_stop_old_services(tmp_path,monkeypatch,fault):
    cohort,pieces,journals,publications=fixture(tmp_path,monkeypatch);host=cohort.hosts['pc']
    request=cohort.request('baseline','pc')
    if fault=='lock':host.maintenance_held=lambda:False
    elif fault=='package':request['package_sha256']='f'*64
    elif fault=='request':request['request_id']='f'*64
    elif fault=='kind':request['kind']='physical'
    else:host.review=lambda:dict(config_reviewed=False,boot_reviewed=True)
    with pytest.raises((ValueError,RuntimeError)):host.call(request)
    assert not any('start' in args or 'stop' in args for life,files,system,active in pieces.values() for args in system.calls)


def test_publication_collects_new_health_instead_of_reusing_prebarrier_snapshot(tmp_path,monkeypatch):
    cohort,pieces,journals,publications=fixture(tmp_path,monkeypatch);host=cohort.hosts['pc'];calls=[]
    health=host.readiness
    def current(owners):calls.append(1);return health(owners)
    host.readiness=current
    cohort.activate()
    assert len(calls)==2  # verify_new, then fresh publish


@pytest.mark.skipif(os.name!='posix',reason='actual flock integration requires Linux')
def test_maintenance_lock_spans_calls_refuses_second_owner_and_detects_replacement(tmp_path):
    path=tmp_path/'resident-maintenance.lock'
    first=Maintenance(path)
    with first:
        assert first.held()
        with pytest.raises(BlockingIOError):
            with Maintenance(path):pass
        archived=tmp_path/'retained-original.lock';path.rename(archived)
        path.touch()
        assert not first.held()
    assert not first.held() and archived.exists()
    with Maintenance(path) as second:assert second.held()
