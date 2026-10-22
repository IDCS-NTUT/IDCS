"""Sandbox manifest files and synthetic owners, never services or motion."""
from copy import deepcopy
import json
import os

import pytest

from tools.resident_manifest import ManifestPublisher
from tools.resident_file_transaction import record
from tools.resident_topology import ROLES

NOW=10_000_000_000


def fixture(tmp_path):
    if os.name!='posix':pytest.skip('durable POSIX manifest file transactions')
    root=tmp_path/'managed';root.mkdir();path=root/'pc-current.json'
    old=dict(role='pc',release='old',units={'pid':1});path.write_text(json.dumps(old))
    grant=dict(cohort_id='fixture',packages={host:'a'*64 for host in ('pc','jetson','pi')},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='fixture-no-services')
    publisher=ManifestPublisher.prepare(tmp_path/'publication',root,'pc',grant,owner=(os.getuid(),os.getgid()),clock=lambda:NOW)
    receipt=dict(host='pc',cohort_id='fixture',package_sha256='a'*64,source='/x/IDCS-releases/new',commit='b'*40,
        units={name+'.service':dict(pid=i+2,start_ticks=i+20,boot_id='fixture',cwd='/x/IDCS-releases/new',active=True,module=item[0])
            for i,(name,item) in enumerate(ROLES['pc'].items())},
        health=dict(scope='standby-software-only',inhibited=True,real_permission=False,serial_active=False,ready=True,config_ready=True,stable=True),
        verified_monotonic_ns=NOW)
    return publisher,path,receipt,old


def test_verified_manifest_publication_is_durable_idempotent_and_rollback_not_old_pid_acceptance(tmp_path):
    publisher,path,receipt,old=fixture(tmp_path)
    assert publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)['published']
    assert publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)['published']
    candidate=record(path);new=json.loads(path.read_text());assert new['status']=='software-verified' and not new['hardware_qualified']
    previous={'idcs-old.service':dict(pid=3)}
    result=publisher.restore_unverified('2'*64,previous_units=previous,check_current_owners=lambda _:True,candidate_record=candidate)
    restored=json.loads(path.read_text())
    assert result['published'] and restored['status']=='restored-unverified'
    assert restored['units']==previous and restored['previous_manifest']==old
    assert publisher.plan['before']!=record(path)


@pytest.mark.parametrize('fault',['future','stale','foreign','real','shadow_not_inhibited','owner','source','config_not_ready','unstable'])
def test_unknown_stale_or_real_authority_cannot_publish_accepted_current(tmp_path,fault):
    publisher,path,receipt,old=fixture(tmp_path)
    if fault=='future':receipt['verified_monotonic_ns']=NOW+1
    elif fault=='stale':receipt['verified_monotonic_ns']=NOW-2_000_000_001
    elif fault=='foreign':receipt['cohort_id']='foreign'
    elif fault=='real':receipt['health']['real_permission']=True
    elif fault=='shadow_not_inhibited':receipt['health']['inhibited']=False
    elif fault=='owner':receipt['units']['idcs-ui.service']['pid']=0
    elif fault=='config_not_ready':receipt['health']['config_ready']=False
    elif fault=='unstable':receipt['health']['stable']=False
    else:receipt['source']='/unreviewed/path'
    with pytest.raises(ValueError):publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)
    assert json.loads(path.read_text())==old


def test_external_current_edit_and_post_verification_owner_change_are_retained(tmp_path):
    publisher,path,receipt,old=fixture(tmp_path)
    with pytest.raises(RuntimeError,match='owner changed'):
        publisher.publish('1'*64,receipt,check_current_owners=lambda _:False)
    path.write_text('operator progress')
    with pytest.raises(RuntimeError,match='refuse overwrite'):
        publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)
    assert path.read_text()=='operator progress'
    with pytest.raises(ValueError,match='preserve external edit'):
        publisher.restore_unverified('2'*64,previous_units={},check_current_owners=lambda _:True,candidate_record=record(path))
    assert path.read_text()=='operator progress'


def test_publication_id_body_cannot_be_reused_for_different_owner_set(tmp_path):
    publisher,path,receipt,old=fixture(tmp_path)
    publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)
    changed=deepcopy(receipt);changed['units']['idcs-ui.service']['pid']=999
    with pytest.raises(ValueError,match='ID/body'):
        publisher.publish('1'*64,changed,check_current_owners=lambda _:True)


def test_pure_validation_requires_all_unique_current_source_owners_without_fs(tmp_path):
    from unittest.mock import Mock
    publisher=object.__new__(ManifestPublisher)
    publisher.clock=lambda:NOW
    grant=dict(cohort_id='fixture',packages={host:'a'*64 for host in ('pc','jetson','pi')},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='fixture-no-services')
    publisher.plan=dict(host='pc',before=None);publisher.grant=grant;publisher._publish=Mock(return_value={'published':True})
    source=str(tmp_path/'IDCS-releases/new')
    receipt=dict(host='pc',cohort_id='fixture',package_sha256='a'*64,source=source,commit='b'*40,
        units={name+'.service':dict(pid=i+2,start_ticks=i+20,boot_id='fixture',cwd=source,active=True,module=item[0])
            for i,(name,item) in enumerate(ROLES['pc'].items())},
        health=dict(scope='standby-software-only',inhibited=True,real_permission=False,serial_active=False,ready=True,config_ready=True,stable=True),
        verified_monotonic_ns=NOW)
    assert publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)['published']
    publisher._publish.reset_mock()
    bad=deepcopy(receipt);bad['units'].pop('idcs-ui.service')
    with pytest.raises(ValueError,match='complete'):publisher.publish('1'*64,bad,check_current_owners=lambda _:True)
    bad=deepcopy(receipt)
    for row in bad['units'].values():row['pid']=99
    with pytest.raises(ValueError,match='duplicate'):publisher.publish('1'*64,bad,check_current_owners=lambda _:True)
    publisher._publish.assert_not_called()


def test_interruption_after_manifest_rename_reopens_without_losing_prior_backup(tmp_path,monkeypatch):
    from tools.resident_file_transaction import FileTransaction
    from tests.test_resident_file_transaction import Crash
    publisher,path,receipt,old=fixture(tmp_path);original=FileTransaction.apply
    def interrupted(instance,**kwargs):
        def fault(stage,name):
            if stage=='replaced':raise Crash()
        return original(instance,fault=fault)
    monkeypatch.setattr(FileTransaction,'apply',interrupted)
    with pytest.raises(Crash):publisher.publish('1'*64,receipt,check_current_owners=lambda _:True)
    monkeypatch.setattr(FileTransaction,'apply',original)
    reopened=ManifestPublisher(publisher.artifact,clock=lambda:NOW)
    assert reopened.publish('1'*64,receipt,check_current_owners=lambda _:True)['published']
    assert reopened.plan['before']==publisher.plan['before']
    assert json.loads(path.read_text())['status']=='software-verified'
