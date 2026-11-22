"""Synthetic process receipts and temporary config only; no GPIO or services."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from common.live_config import digest,runtime_bundle
from common.shared_config import shared_keys
from tools.resident_config_readiness import ConfigProbe

ROOT=Path(__file__).resolve().parents[1]
NOW=10_000_000_000


def fixture(tmp_path,host='pc'):
    probe=ConfigProbe(ROOT,host,tmp_path,clock=lambda:NOW,owner_check=lambda *args,**kwargs:True)
    (tmp_path/'config-status').mkdir()
    expected={};rows={}
    for i,(name,spec) in enumerate(probe.stacks.items()):
        identity=dict(pid=i+10,start_ticks=i+20,boot_id='fixture',cwd=str(ROOT))
        expected[name.split('/',1)[1]]=identity
        row=dict(unit=name,updated_monotonic_ns=NOW,owner_tick_monotonic_ns=NOW,
            process_owner=dict(identity,module=spec['module'],source_root=str(ROOT)),
            config_digest=runtime_bundle(spec['paths'],overlay={}).digest,requested_digest=digest({}),
            pending_config_keys=[],restart_config_keys=[],config_error=None,config_notification_error=None)
        path=tmp_path/'config-status'/(name.replace('/','--')+'.json')
        path.write_text(json.dumps(row));rows[name]=(path,row)
    marker=None
    if host!='pi':
        name='pc/idcs-pc-mode-agent.service' if host=='pc' else 'jetson/idcs-operator-agent.service'
        marker=dict(rows[name][1],topology='resident',keys=sorted(shared_keys(ROOT,topology='resident')),
            ready=True,shared={},hosts=dict(pc=dict(state='ready'),jetson=dict(state='ready')),
            prepared=None,decision=None,conflicts={})
        (tmp_path/'config-shared.json').write_text(json.dumps(marker))
    return probe,expected,rows,marker


@pytest.mark.parametrize('host',['pc','jetson','pi'])
def test_all_actual_local_config_consumers_and_shared_marker_are_required(tmp_path,host):
    probe,expected,rows,marker=fixture(tmp_path,host);check=Mock(return_value=True)
    proof=probe.collect(expected,check_current_os=check)
    assert proof['config_ready'] and len(proof['receipts'])==len(expected)
    assert proof['shared_projection_digest']==(None if host=='pi' else digest({}))
    assert 'stable' not in proof and 'standby' not in proof and check.call_count==2


@pytest.mark.parametrize('fault',['missing','stale','future','pid','birth','digest','requested','unit','pending',
    'restart','error','notification','worker','source','owner','overlay_change','os_before','os_after','incomplete',
    'tick_missing','tick_stale','tick_future'])
def test_unqualified_or_stale_config_cannot_become_readiness(tmp_path,fault):
    probe,expected,rows,marker=fixture(tmp_path);path,row=next(iter(rows.values()));check=lambda _:True
    if fault=='missing':path.unlink()
    elif fault=='stale':row['updated_monotonic_ns']=NOW-3_000_000_001
    elif fault=='future':row['updated_monotonic_ns']=NOW+1
    elif fault=='pid':row['process_owner']['pid']+=1
    elif fault=='birth':row['process_owner']['start_ticks']+=1
    elif fault=='digest':row['config_digest']='a'*64
    elif fault=='requested':row['requested_digest']='a'*64
    elif fault=='unit':row['unit']='foreign'
    elif fault in ('pending','restart'):row['pending_config_keys' if fault=='pending' else 'restart_config_keys']=['camera.fov_deg']
    elif fault=='error':row['config_error']='failed'
    elif fault=='notification':row['config_notification_error']='failed'
    elif fault=='worker':row['pending_selection_config_digest']='b'*64
    elif fault=='source':next(iter(expected.values()))['cwd']='/wrong'
    elif fault=='owner':probe.owner_check=lambda *a,**k:False
    elif fault=='overlay_change':
        def owner(*a,**k):(tmp_path/'live.yaml').write_text('operator:\n  lock_lost_s: 0.91\n');return True
        probe.owner_check=owner
    elif fault=='os_before':check=lambda _:False
    elif fault=='os_after':check=Mock(side_effect=[True,False])
    elif fault=='tick_missing':row['owner_tick_monotonic_ns']=None
    elif fault=='tick_stale':row['owner_tick_monotonic_ns']=NOW-3_000_000_001
    elif fault=='tick_future':row['owner_tick_monotonic_ns']=NOW+1
    else:expected.pop(next(iter(expected)))
    if fault!='missing':path.write_text(json.dumps(row))
    with pytest.raises((ValueError,RuntimeError,OSError)):probe.collect(expected,check_current_os=check)


@pytest.mark.parametrize('fault',['stale','foreign','not_ready','pending','conflict','keys','values','topology','peer'])
def test_durable_marker_ready_alone_is_not_current_reconciliation(tmp_path,fault):
    probe,expected,rows,marker=fixture(tmp_path)
    if fault=='stale':marker['updated_monotonic_ns']=NOW-3_000_000_001
    elif fault=='foreign':marker['process_owner']['pid']=999
    elif fault=='not_ready':marker['ready']=False
    elif fault=='pending':marker['decision']={'transaction':'uncertain'}
    elif fault=='conflict':marker['conflicts']={'key':'value'}
    elif fault=='keys':marker['keys']=[]
    elif fault=='values':marker['shared']={'key':'value'}
    elif fault=='topology':marker['topology']='legacy'
    else:marker['hosts']['pc']['state']='reconcile_pending'
    (tmp_path/'config-shared.json').write_text(json.dumps(marker))
    with pytest.raises(RuntimeError):probe.collect(expected,check_current_os=lambda _:True)


def test_deferred_pc_uses_durable_shared_marker_and_fresh_local_owners(tmp_path):
    strict, expected, rows, marker = fixture(tmp_path, 'jetson')
    probe = ConfigProbe(ROOT, 'jetson', tmp_path, clock=lambda:NOW,
                        owner_check=strict.owner_check, deferred_pc=True)
    check = lambda _:True
    marker['updated_monotonic_ns'] = NOW-4_000_000_000
    path = tmp_path/'config-shared.json'
    path.write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match='owner is not current'):
        strict.collect(expected, check_current_os=check)
    assert probe.collect(expected, check_current_os=check)['scope'] == 'local-applied-config-pc-deferred'

    bootstrap = dict(marker, ready=False, hosts={})
    path.write_text(json.dumps(bootstrap))
    assert probe.collect(expected, check_current_os=check)['config_ready'] is True
    with pytest.raises(RuntimeError):
        strict.collect(expected, check_current_os=check)
    path.write_text(json.dumps(dict(bootstrap, hosts=dict(pc=dict(state='rejected')))))
    with pytest.raises(RuntimeError, match='not reconciled'):
        probe.collect(expected, check_current_os=check)

    invalid = deepcopy(marker)
    invalid['process_owner']['start_ticks'] += 1
    path.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match='durable shared config owner'):
        probe.collect(expected, check_current_os=check)

    invalid = dict(marker, decision=dict(transaction='uncertain'))
    path.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match='transaction state differs'):
        probe.collect(expected, check_current_os=check)

    path.write_text(json.dumps(marker))
    local_path, local = rows['jetson/idcs-operator-agent.service']
    local['updated_monotonic_ns'] = marker['updated_monotonic_ns']
    local_path.write_text(json.dumps(local))
    with pytest.raises(RuntimeError, match='owner is not current'):
        probe.collect(expected, check_current_os=check)
