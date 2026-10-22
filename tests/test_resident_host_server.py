"""Sealed plan/preflight and identity-window tests; never start host endpoint."""
import base64
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tools.resident_file_transaction import digest,sha
from tools.resident_host_server import checked_plan,previous_stability,review_config,configure_environment,manifest_archive_path
from tests.test_resident_service_lifecycle import fixture as lifecycle_fixture

ROOT=Path(__file__).resolve().parents[1]


def fixture(tmp_path,host='pc'):
    life,files,system,active=lifecycle_fixture(tmp_path,host)
    life.source.mkdir(parents=True)
    project=life.source.parent.parent;role='pi' if host=='rpi' else host
    value=dict(version=1,package=life.package,grant=life.grant,commit='a'*40,assets={},
        artifact=str(project/'deployments/managed'/life.grant['cohort_id']/role),
        unit_dir=str(Path('/etc/systemd/system') if host=='jetson' else Path('/home/idcs/.config/systemd/user')),
        config_dir=str(Path('/home/idcs/.config/idcs')),manifest_dir=str(project/'deployments/managed'),
        overlay_after=None,boot_links={},unit_owner=[0,0] if host=='jetson' else [1000,1000],manifest_owner=[1000,1000])
    value['sha256']=digest(value)
    return value,life.source


@pytest.mark.parametrize('host',['pc','jetson','rpi'])
def test_complete_explicit_plan_has_no_inferred_activation_or_boot_policy(tmp_path,host):
    value,source=fixture(tmp_path,host)
    assert checked_plan(value,source=source)==value
    assert value['boot_links']=={}  # explicitly empty is not enablement


@pytest.mark.parametrize('fault',['extra','seal','scope','package','commit','artifact','units','config','manifest',
    'unit_owner','manifest_owner','serial_boot','linked_overlay'])
def test_unreviewed_scope_or_paths_refuse_before_service_access(tmp_path,fault):
    value,source=fixture(tmp_path)
    if fault=='extra':value['real_allowed']=True
    elif fault=='seal':value['sha256']='f'*64
    elif fault=='scope':value['grant']['kind']='physical'
    elif fault=='package':value['package']['release_path']='/foreign'
    elif fault=='commit':value['commit']='short'
    elif fault=='artifact':value['artifact']='/tmp/arbitrary'
    elif fault=='units':value['unit_dir']='/tmp/arbitrary'
    elif fault=='config':value['config_dir']='/root/.config/idcs'
    elif fault=='manifest':value['manifest_dir']='/tmp/arbitrary'
    elif fault in ('unit_owner','manifest_owner'):value[fault]=[-1,0]
    elif fault=='serial_boot':value['boot_links']={'default.target.wants/idcs-serial.service':dict(kind='symlink',target='../idcs-serial.service')}
    else:value['overlay_after']=dict(kind='symlink',target='/foreign',uid=0,gid=0)
    if fault!='seal':value['sha256']=digest({key:item for key,item in value.items() if key!='sha256'})
    with pytest.raises(ValueError):checked_plan(value,source=source)


@pytest.mark.parametrize('host',['pc','jetson','rpi'])
def test_all_candidate_profiles_validate_before_quiescence(host):
    value=dict(package=dict(host=host,release_path=str(ROOT)),overlay_after=None)
    proof=review_config(value)
    assert proof['config_reviewed'] and proof['boot_reviewed'] and proof['config_digests']
    assert not any('serial.service' in key for key in proof['config_digests'])
    if host=='pc':assert any(key.endswith(':swarm') for key in proof['config_digests'])


def test_bad_config_plan_cannot_wait_until_after_service_stop_to_fail():
    raw=b'controller:\n  rate_limit_rad_s: -1\n'
    value=dict(package=dict(host='jetson',release_path=str(ROOT)),overlay_after=dict(
        kind='file',data=base64.b64encode(raw).decode(),sha256=sha(raw),mode=0o644,uid=1000,gid=1000))
    with pytest.raises(ValueError):review_config(value)


def test_endpoint_establishes_source_context_instead_of_inheriting_ssh_home(tmp_path,monkeypatch):
    import os
    monkeypatch.chdir(tmp_path);monkeypatch.setenv('IDCS_LIVE_CONFIG','unrelated')
    plan=dict(package=dict(release_path=str(ROOT),host='jetson'),config_dir=str(tmp_path/'config'),overlay_after=None)
    configure_environment(plan)
    assert Path.cwd()==ROOT and os.environ['IDCS_LIVE_CONFIG']==str(tmp_path/'config/live.yaml')
    assert review_config(plan)['config_reviewed']


def test_manifest_archive_is_outside_managed_current_files_not_inside_cohort_plan(tmp_path):
    plan,source=fixture(tmp_path)
    path=manifest_archive_path(plan)
    assert not path.is_relative_to(Path(plan['manifest_dir']))
    assert path==source.parent.parent/'deployments/resident-manifest-archives/fixture/pc'


@pytest.mark.skipif(os.name!='posix',reason='actual durable publisher preparation requires Linux')
def test_host_constructor_prepares_actual_disjoint_manifest_backup_without_services(tmp_path,monkeypatch):
    import tools.resident_host_server as server
    plan,source=fixture(tmp_path);artifact=Path(plan['artifact']);artifact.mkdir(parents=True)
    lifecycle=NS(grant=plan['grant'],host='pc',source=source,files=None)
    monkeypatch.setattr(server,'ServiceLifecycle',lambda *a,**k:lifecycle)
    host=server.compose(plan,NS(held=lambda:True))
    assert host.publisher.plan['before'] is None
    assert not host.publisher.artifact.is_relative_to(Path(plan['manifest_dir']))
    assert not (Path(plan['manifest_dir'])/'pc-current.json').exists()


def test_previous_pid_stability_never_claims_standby_video_or_restored_health():
    owners={'old.service':dict(pid=10,start_ticks=20,boot_id='fixture',cwd='/old')};clock=[0]
    life=NS(verify_previous=lambda:deepcopy(owners))
    def wait(delay):clock[0]+=int(delay*1e9)
    result=previous_stability(life,owners,clock=lambda:clock[0],wait=wait)
    assert result['stable'] and result['previous_sources_match'] and result['samples']>=3
    assert not {'standby','video_ready','healthy'}&result.keys()
    original=deepcopy(owners)
    def changed(delay):wait(delay);owners['old.service']['pid']+=1
    with pytest.raises(RuntimeError,match='changed'):previous_stability(life,original,clock=lambda:clock[0],wait=changed)
