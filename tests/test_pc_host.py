"""Sealed PC role endpoints, inactive host fence and per-host rendering."""
import json
from pathlib import Path
import pytest
from common.pc_host import checked_selection, project, require_active, seal
from tools.deployment import render_unit

def selected(tmp_path,monkeypatch,host):
    value=dict(version=1,active_pc_host=host,operation='fixture')
    value['sha256']=seal(value)
    p=tmp_path/'active.json';p.write_text(json.dumps(value))
    monkeypatch.setenv('IDCS_PC_HOST_SELECTION',str(p))
    return p,value

@pytest.mark.parametrize('host,address,other',[('desktop','192.168.0.1','laptop'),('laptop','192.168.0.4','desktop')])
def test_every_pc_endpoint_follows_sealed_host(tmp_path,monkeypatch,host,address,other):
    selected(tmp_path,monkeypatch,host)
    authored=dict(net=dict(pc_bind_ip='192.168.0.1',return_ip='192.168.0.1',
        zmq_source_clock_sync='tcp://192.168.0.1:5575',jetson_ip='192.168.0.5',
        pose='tcp://192.168.0.1:5574',scene='tcp://192.168.0.4:5594'),
        rpi=dict(operator_display=dict(menu_key_peers=['192.168.0.1'])))
    actual=project(authored)
    assert actual['net']['pc_bind_ip']==actual['net']['return_ip']==address
    assert actual['net']['pose']==f'tcp://{address}:5574'
    assert actual['net']['scene']==f'tcp://{address}:5594'
    assert actual['net']['zmq_source_clock_sync']==f'tcp://{address}:5575'
    assert actual['net']['jetson_ip']=='192.168.0.5'
    assert actual['rpi']['operator_display']['menu_key_peers']==[address]
    assert authored['net']['return_ip']=='192.168.0.1'
    require_active(host)
    with pytest.raises(RuntimeError,match='inactive'):require_active(other)

def test_changed_or_missing_selection_fails_closed(tmp_path,monkeypatch):
    p,value=selected(tmp_path,monkeypatch,'desktop')
    value['active_pc_host']='laptop';p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='sealed'):project({})
    p.unlink()
    with pytest.raises(ValueError,match='missing'):require_active('desktop')

def test_laptop_template_uses_its_venv_home_and_guard(tmp_path):
    source=tmp_path/'Desktop/project/IDCS-releases/candidate';(source/'deploy').mkdir(parents=True)
    (source/'deploy/host-context.json').write_text(json.dumps(dict(home=str(tmp_path),python=str(tmp_path/'Desktop/project/bin/python3'),host='laptop')))
    root=Path(__file__).resolve().parents[1]
    text=(root/'deploy/resident-systemd/pc/idcs-sim-runtime.service').read_text()
    actual=render_unit(text,source)
    assert str(tmp_path/'Desktop/project/bin/python3') in actual
    assert '--require-active laptop' in actual and '/home/idcs' not in actual.replace(str(tmp_path),'') and '@' not in actual

def test_inactive_host_phase_never_calls_start_new():
    from tools.pc_host_cutover import InactiveHost
    from types import SimpleNamespace
    calls=[]
    host=object.__new__(InactiveHost)
    host._request=lambda request:None
    host.lifecycle=SimpleNamespace(safety=lambda **kw:calls.append('safety'),verify_quiesced=lambda:calls.append('absent'))
    host._files=lambda:SimpleNamespace(verify=lambda **kw:calls.append('files'))
    host.save=lambda event:None
    reply=host.call(dict(phase='start_new',kind='fixture'))
    assert calls==['safety','absent','files'] and reply['proof']['inactive_pc']

def test_health_uses_explicit_remote_coordinator_source():
    from types import SimpleNamespace
    from tools.resident_health import HostHealth
    life=SimpleNamespace(source=Path('/home/alternate/Desktop/project/IDCS-releases/fixture'))
    health=HostHealth(life,SimpleNamespace(root=life.source),'tcp://192.168.0.5:5590',call=lambda *a:None,
        coordinator_source='/home/server/Desktop/project/IDCS-releases/fixture')
    assert health.coordinator_source==Path('/home/server/Desktop/project/IDCS-releases/fixture')


def test_source_cache_detects_same_size_edit_and_added_code(tmp_path,monkeypatch):
    from tools.pc_host_cutover import SnapshotSource
    from tools.resident_file_transaction import digest
    source=tmp_path/'IDCS-releases/candidate';(source/'deploy').mkdir(parents=True)
    selection=dict(version=1,active_pc_host='laptop',operation='fixture');selection['sha256']=seal(selection)
    (source/'deploy/active-pc-host.json').write_text(json.dumps(selection))
    code=source/'owner.py';code.write_text('first')
    files={p.relative_to(source).as_posix():__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    manifest=dict(files=files);(source/'deploy/source-seal.json').write_text(json.dumps(manifest))
    node=dict(package=dict(release_path=str(source)),source_seal_sha256=digest(manifest),assets={})
    check=SnapshotSource(node,selection);assert check();assert check()
    # Deterministic coarse-filesystem collision: content and directory changes
    # remain inside one timestamp quantum, even on fast CI filesystems.
    original_stat=check._stat
    identities={str(p):original_stat(p) for p in [source,*source.rglob('*')]}
    monkeypatch.setattr(check,'_stat',lambda path:identities.get(str(path),original_stat(path)))
    old=code.stat();code.write_text('other');__import__('os').utime(code,ns=(old.st_atime_ns,old.st_mtime_ns))
    with pytest.raises(RuntimeError,match='changed'):check()
    code.write_text('first');assert check()
    (source/'extra.py').write_text('unreviewed')
    with pytest.raises(RuntimeError,match='unsealed'):check()


def test_previous_pc_requires_rpc_from_current_owner(monkeypatch):
    import tools.pc_host_cutover as m
    from types import SimpleNamespace
    monkeypatch.setattr(m,'previous_stability',lambda *a:dict(stable=True,previous_sources_match=True))
    life=SimpleNamespace(host='pc');owners={'idcs-sim-runtime.service':{'pid':123}}
    def status(role,command):
        return dict(ok=True,request_id=command.request_id,owner='renderer',pid=123)
    assert m.previous_health(life,owners,status=status)['renderer_rpc_confirmed']
    def wrong_owner(role,command):
        return dict(ok=True,request_id=command.request_id,owner='renderer',pid=456)
    with pytest.raises(RuntimeError,match='restoration unconfirmed'):m.previous_health(life,owners,status=wrong_owner)

def test_source_settling_uses_elapsed_time_with_future_file_timestamp(tmp_path, monkeypatch):
    import tools.pc_host_cutover as m
    check=m.SnapshotSource({'package':{'release_path':str(tmp_path)}}, {})
    clock=[100]
    monkeypatch.setattr(m.time,'monotonic_ns',lambda:clock[0])
    future=tmp_path/'future.py';future.write_text('sealed')
    import os
    os.utime(future,ns=(9_000_000_000_000_000_000,9_000_000_000_000_000_000))
    identity=check._stat(future)
    assert not check._settled(identity)
    clock[0]+=2_000_000_001
    assert check._settled(check._stat(future))
    future.write_text('changed')
    assert not check._settled(check._stat(future))


def test_only_the_explicit_unchanged_laptop_selection_allows_deferred_cutover(tmp_path):
    from copy import deepcopy
    from tools.pc_host_cutover import ABSENT_APPROVAL, checked_plan, participants

    selection = dict(version=1, active_pc_host='laptop', operation='pi-laptop-20261118-candidate6-sealed')
    selection['sha256'] = seal(selection)
    release = tmp_path / 'IDCS-releases' / 'standalone'
    package = dict(release_path=str(release))
    package['package_sha256'] = seal(package)
    plan = dict(version=1, operation='standalone', deferred_pc='laptop',
                approval_ref=ABSENT_APPROVAL, selection=selection, nodes={})
    for name, target in (('jetson', 'idcs@192.168.0.5'), ('desktop', 'local'), ('pi', 'idcs@192.168.0.3')):
        plan['nodes'][name] = dict(target=target, physical_host=name, enabled=name != 'desktop',
            config_dir='/home/idcs/.config/idcs',
            unit_dir='/etc/systemd/system' if name=='jetson' else '/home/idcs/.config/systemd/user',
            artifact=str(tmp_path / 'deployments/managed/standalone' / name), package=package)

    def check(value):
        return checked_plan(dict(value, sha256=seal(value)))

    assert participants(check(plan)) == ('jetson', 'desktop', 'pi')
    for updates in (dict(approval_ref='user:codex-pi-laptop-20261118'), dict(deferred_pc='desktop')):
        with pytest.raises(ValueError, match='deferred laptop'):
            check(dict(plan, **updates))
    changed = deepcopy(plan)
    changed['nodes']['desktop']['enabled'] = True
    with pytest.raises(ValueError, match='membership'):
        check(changed)
    full = dict(plan, approval_ref='user:codex-pi-laptop-20261118')
    del full['deferred_pc']
    with pytest.raises(ValueError, match='participants'):
        check(full)
    for approval in ('user:claude-pc-laptop-20261125', 'user:codex-pi-laptop-20261118'):
        with pytest.raises(ValueError, match='participants'):  # approved scope; fails only on the 3-node fixture
            check(dict(full, approval_ref=approval))
    with pytest.raises(ValueError, match='software-only handoff scope'):
        check(dict(full, approval_ref='user:unknown'))


def test_stale_manifest_archive_from_earlier_staging_is_refused_before_mutation(tmp_path, monkeypatch):
    # candidate50 (2026-11-24): a re-staged cohort reused an archive holding the earlier package hash and every
    # publish failed late with 'foreign/stale host verification'. compose must refuse it up front.
    import pytest
    import tools.pc_host_cutover as m
    source = tmp_path/'IDCS-releases'/'rel'; source.mkdir(parents=True)
    archive = tmp_path/'deployments'/'resident-manifest-archives'/'op'/'jetson'; archive.mkdir(parents=True)
    class Stale:
        def __init__(self, path):
            self.grant = dict(cohort_id='op', kind='software-only-maintenance-and-fake-unit-activation',
                approval_ref='a', packages={'pc': '0'*64, 'jetson': '1'*64, 'pi': '0'*64})
    for name in ('SnapshotSource', 'ServiceLifecycle', 'ConfigProbe', 'HostHealth'):
        monkeypatch.setattr(m, name, lambda *a, **k: object())
    monkeypatch.setattr(m, 'ManifestPublisher', Stale)
    # compose sets IDCS_LIVE_CONFIG / IDCS_PC_HOST_SELECTION (and may chdir) process-wide: register them so they are
    # restored. Leaked, they broke ~220 later tests in a full run (shared config, readiness, transactions; 2026-11-25).
    for name in ('IDCS_LIVE_CONFIG', 'IDCS_PC_HOST_SELECTION'):
        monkeypatch.setenv(name, 'placeholder')  # records the original (absent) value for teardown
    monkeypatch.chdir(tmp_path)
    plan = dict(operation='op', approval_ref='a', baseline_commit='0'*40, selection=dict(active_pc_host='desktop'),
        nodes=dict(jetson=dict(package=dict(release_path=str(source), host='jetson', package_sha256='2'*64),
            config_dir=str(tmp_path/'cfg'), artifact=str(tmp_path/'art'), unit_dir='', overlay_after=[], boot_links=[],
            unit_owner=[0, 0], manifest_owner=[0, 0], enabled=True)))
    with pytest.raises(ValueError, match='earlier staging'):
        m.compose(plan, 'jetson', maintenance=None)
