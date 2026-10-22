"""Concrete file adapter only, with synthetic unit/config directories."""
import json
import os

import pytest

from tools.resident_host_files import HostFiles
from tools.resident_file_transaction import record,digest,snapshot
from tools.resident_migration import capture_tree,prepare_package
from tests.test_resident_migration import baseline,ROOT
from tests.test_resident_file_transaction import value,Crash

pytestmark=pytest.mark.skipif(os.name!='posix',reason='POSIX file adapter, no Windows permission emulation')


def fixture(tmp_path,*,boot=None):
    units,inventory=baseline(tmp_path)
    config=tmp_path/'config';config.mkdir()
    overlay=config/'live.yaml';overlay.write_bytes(b'{}\n')
    marker=config/'config-shared.json';marker.write_text(json.dumps(dict(topology='legacy',ready=True,shared={})))
    package=prepare_package(ROOT,'pc',inventory,capture_tree(units),release_path='/home/idcs/Desktop/project/IDCS-releases/review-only',
        shared_marker=marker,live_overlay=overlay)
    adapter=HostFiles.prepare(package,tmp_path/'host-files',unit_dir=units,config_dir=config,
        overlay_after=value(b'{}\n'),boot_links={} if boot is None else boot,unit_owner=(os.getuid(),os.getgid()))
    return adapter,units,config,package


def test_explicit_config_and_boot_policy_no_legacy_ready_inheritance(tmp_path):
    link='default.target.wants/idcs-runtime.target'
    adapter,units,config,package=fixture(tmp_path,boot={link:dict(kind='symlink',target='../idcs-runtime.target')})
    old=record(config/'config-shared.json')
    adapter.apply()
    assert not (config/'config-shared.json').exists()
    assert (units/link).readlink().as_posix()=='../idcs-runtime.target'
    assert adapter.rollback()['files_match'] and record(config/'config-shared.json')==old
    assert HostFiles(adapter.artifact).rollback()['files_match']
    assert adapter.descriptor['package']==package


@pytest.mark.parametrize('component',['units','config'])
def test_interruption_between_components_or_after_atomic_replace_recovers(tmp_path,component):
    adapter,units,config,package=fixture(tmp_path)
    def fault(actual,stage,name):
        if actual==component and stage=='replaced':raise Crash()
    with pytest.raises(Crash):adapter.apply(fault=fault)
    reopened=HostFiles(adapter.artifact)
    assert reopened.rollback()['files_match']
    assert capture_tree(units)==package['baseline_tree']


def test_candidate_runtime_marker_needs_exact_quiesced_review_and_is_preserved(tmp_path):
    adapter,units,config,package=fixture(tmp_path);adapter.apply()
    marker=config/'config-shared.json';marker.write_text(json.dumps(dict(topology='resident',ready=True,shared={})))
    actual=record(marker)
    with pytest.raises(ValueError,match='quiesced review'):adapter.rollback()
    assert record(marker)==actual
    expected=digest(actual)
    # Crash after restoring the OLD marker but before its progress receipt.
    def fault(component,stage,name):
        if component=='config' and stage=='replaced' and name=='config-shared.json':raise Crash()
    with pytest.raises(Crash):adapter.rollback(runtime_marker_sha256=expected,fault=fault)
    assert HostFiles(adapter.artifact).rollback()['files_match']
    archived=json.loads((adapter.artifact/'retired-resident-marker/descriptor.json').read_text())
    assert archived['before']['config-shared.json']==actual
    assert json.loads(marker.read_text())['topology']=='legacy'


def test_runtime_overlay_edits_are_not_discarded_by_rollback(tmp_path):
    adapter,units,config,package=fixture(tmp_path);adapter.apply()
    (config/'live.yaml').write_bytes(b'operator_progress: keep\n')
    with pytest.raises(RuntimeError,match='drift'):adapter.rollback()
    assert (config/'live.yaml').read_bytes()==b'operator_progress: keep\n'


@pytest.mark.parametrize('fault',['overlay','shared','pending','unknown_prepare','topology','boot'])
def test_unreviewed_config_or_boot_changes_refuse_before_target_mutation(tmp_path,fault):
    adapter,units,config,package=fixture(tmp_path)
    # Preparing a second independent candidate is allowed only against the
    # original still-unmodified unit tree and reviewed durable values.
    if fault=='overlay':(config/'live.yaml').write_bytes(b'changed: true\n')
    elif fault in ('shared','pending','unknown_prepare','topology'):
        marker=dict(topology='legacy',shared={})
        if fault=='shared':marker['shared']={'operator.lock_lost_s':2}
        elif fault=='pending':marker['decision']={'pending':'not resolved'}
        elif fault=='unknown_prepare':marker['hosts']={'pc':dict(state='prepare_unknown')}
        else:marker['topology']='resident'
        (config/'config-shared.json').write_text(json.dumps(marker))
    before=snapshot(units,namespace='idcs_units')
    boot={} if fault!='boot' else {'default.target.wants/idcs-serial.service':dict(kind='symlink',target='../idcs-serial.service')}
    with pytest.raises(ValueError):
        HostFiles.prepare(package,tmp_path/'refused',unit_dir=units,config_dir=config,
            overlay_after=value(b'{}\n'),boot_links=boot,unit_owner=(os.getuid(),os.getgid()))
    assert snapshot(units,namespace='idcs_units')==before and not (tmp_path/'refused').exists()


def test_progressing_transient_marker_is_archived_at_actual_quiescence_not_stale_package(tmp_path):
    adapter,units,config,package=fixture(tmp_path)
    marker=config/'config-shared.json';marker.write_text(json.dumps(dict(topology='legacy',shared={},ready=False,updated_ns=123)))
    final=record(marker)
    fresh=HostFiles.prepare(package,tmp_path/'fresh',unit_dir=units,config_dir=config,
        overlay_after=value(b'{}\n'),boot_links={},unit_owner=(os.getuid(),os.getgid()))
    assert fresh.config.descriptor['before']['config-shared.json']==final
    fresh.apply();fresh.rollback()
    assert record(marker)==final


@pytest.mark.parametrize('crash',[False,True])
def test_repeated_restore_archives_fresh_previous_peer_progress_without_losing_bytes(tmp_path,crash):
    adapter,units,config,package=fixture(tmp_path);adapter.apply();adapter.rollback()
    marker=config/'config-shared.json';baseline=record(marker)
    marker.write_text(json.dumps(dict(topology='legacy',shared={},ready=True,updated_ns=999,
        hosts={'pc':dict(state='ready')},useful_diagnostic='retain these actual bytes')))
    actual=record(marker)
    with pytest.raises(ValueError,match='quiesced review'):adapter.rollback()
    def fault(component,stage,name):
        if crash and component=='restored-marker' and stage=='replaced':raise Crash()
    if crash:
        with pytest.raises(Crash):adapter.rollback(runtime_marker_sha256=digest(actual),fault=fault)
    else:assert adapter.rollback(runtime_marker_sha256=digest(actual))['files_match']
    assert HostFiles(adapter.artifact).rollback()['files_match'] and record(marker)==baseline
    archives=list(adapter.artifact.glob('retired-restored-marker-*'));assert len(archives)==1
    saved=json.loads((archives[0]/'descriptor.json').read_text())
    assert saved['before']['config-shared.json']==actual


@pytest.mark.parametrize('fault',['overlay','shared','pending','unknown_prepare','resident'])
def test_repeated_restore_never_hides_a_new_durable_or_uncertain_change(tmp_path,fault):
    adapter,units,config,package=fixture(tmp_path);adapter.apply();adapter.rollback()
    marker=config/'config-shared.json';row=dict(topology='legacy',shared={},ready=True,updated_ns=999)
    if fault=='overlay':(config/'live.yaml').write_bytes(b'operator_progress: retain\n')
    elif fault=='shared':row['shared']={'operator.lock_lost_s':.91}
    elif fault=='pending':row['decision']={'transaction':'uncertain'}
    elif fault=='unknown_prepare':row['hosts']={'pc':dict(state='prepare_unknown')}
    else:row['topology']='resident'
    marker.write_text(json.dumps(row));actual=record(marker)
    with pytest.raises((ValueError,RuntimeError)):adapter.rollback(runtime_marker_sha256=digest(actual))
    assert record(marker)==actual
