import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from tools import pi_boot_diagnosis as pi
from tools.prepare_laptop_demo import prepare
from tools.score_saved_coasting import annotate, evaluate


def track(tid,x,missed=0,conf=.8):
    return dict(id=tid,box=[x,.2,.04,.08],missed=missed,conf=conf)


def test_coast_filter_uses_evidence_without_truth_and_preserves_selection():
    rows=[]
    for i in range(6):
        tracks=[track(1,.2)]
        if i==1:tracks.append(track(2,.8,conf=.25))
        if i>=2:tracks.append(track(2,.8,missed=i-1,conf=.3))
        rows.append(dict(index=i,stream_start=i==0,truth_boxes=[[.2,.2,.04,.08]],truth_ids=[10],tracks=tracks,selected=1))
    annotate(rows)
    base=evaluate(rows,{})
    out=evaluate(rows,dict(confirmed=3,cap=3))
    assert base['baseline_extra_unmatched']==5
    assert out['extra_unmatched_removed']==4
    assert out['truth_matched_boxes_removed']==out['truth_coverage_lost']==0
    assert out['saved_selection_observations']==6 and out['saved_selection_suppressed']==0
    # The probation proxy must account for true startup visibility cost.
    probation=evaluate(rows,dict(probation=5))
    assert probation['truth_coverage_lost']==3
    assert probation['saved_selection_suppressed']==3


def test_sparse_history_is_censored_not_reset_to_a_new_track():
    rows=[dict(index=i,truth_boxes=[],truth_ids=[],tracks=[track(7,.5,missed=5)],selected=None) for i in [10,11,1000]]
    annotate(rows)
    out=evaluate(rows,dict(confirmed=5,probation=10))
    assert out['extra_unmatched_removed']==0
    assert out['censored_history_boxes']==3


def event(msg,boot='old',cursor='one',unit='idcs-operator-display.service'):
    return dict(MESSAGE=msg,_BOOT_ID=boot,__CURSOR=cursor,__REALTIME_TIMESTAMP='1794900000000000',__MONOTONIC_TIMESTAMP='100',_SYSTEMD_UNIT=unit)


def test_pi_summary_keeps_failure_evidence_and_missing_previous_boot(tmp_path):
    raw=dict(hostname='fixture-pi',boot_id='new',collected_utc='fixture',privileged_journal=False,commands={
        'previous':dict(rc=1,output='No journal boot entry found\n'),
        'current':dict(rc=0,output=json.dumps(event('eth0: DHCP timeout; idcs failed',boot='new'))+'\n'),
        'failed-system':dict(rc=0,output='idcs-example.service failed\n')})
    (tmp_path/'raw.json').write_text(json.dumps(raw))
    out=pi.summarize(tmp_path)
    assert out['counts']['current']['timeouts / hangs']==1
    assert out['counts']['current']['network bring-up']==1
    assert not out['sections']['previous']['clean_shutdown_marker_observed']
    assert any('no retained readable' in v for v in out['warnings'])
    assert 'idcs-example.service failed' in (tmp_path/'summary.md').read_text()


def test_pi_summary_deduplicates_kernel_cursor_and_decodes_message_bytes(tmp_path):
    row=event('placeholder',unit='kernel');row['MESSAGE']=list(b'EXT4-fs error; reboot: Restarting system')
    journal=dict(rc=0,output=json.dumps(row)+'\n')
    raw=dict(hostname='fixture-pi',boot_id='new',collected_utc='fixture',privileged_journal=True,commands={'previous':journal,'previous-kernel':journal,'current':dict(rc=0,output='')})
    (tmp_path/'raw.json').write_text(json.dumps(raw));out=pi.summarize(tmp_path)
    assert out['counts']['previous']['filesystem / fsck / power']==1
    assert out['sections']['previous']['clean_shutdown_marker_observed']
    assert len(out['sections']['previous']['last 50 retained events'])==1


def test_pi_collect_builds_only_the_expected_read_only_ssh_request(tmp_path,monkeypatch):
    captured=[]
    def fake_run(argv,**kw):
        captured.append((argv,kw))
        return SimpleNamespace(returncode=0,stderr='',stdout=json.dumps(dict(hostname='fixture-pi',boot_id='new',collected_utc='fixture',privileged_journal=False,commands={})))
    monkeypatch.setattr(pi.subprocess,'run',fake_run)
    pi.collect(tmp_path/'bundle')
    argv,kw=captured[0]
    assert argv[-2:]==['idcs@192.168.0.3','python3 - 0']
    assert kw['timeout']==420 and 'journalctl' in kw['input']
    assert all(action not in pi.REMOTE for action in ['systemctl restart','systemctl start','systemctl stop','sudo reboot','apt install'])


def test_laptop_bundle_has_persistent_context_every_unit_and_no_desktop_paths(tmp_path):
    root=Path(__file__).resolve().parents[1]
    output=prepare(root,tmp_path/'bundle')
    context=json.loads((output/'host-context.json').read_text())
    assert context['host']=='laptop' and context['gl_render_node']=='/dev/dri/renderD128'
    assert context['va_encoder_factory']=='vah264enc'
    services=list((output/'units').glob('*.service'));assert len(services)==6
    for unit in services:
        text=unit.read_text()
        assert '/home/idcs' not in text and '@RELEASE@' not in text
        assert '--require-active laptop' in text
        assert 'GST_PLUGIN_PATH=/home/tankman/' in text
        assert 'GST_REGISTRY=/home/tankman/' in text
    assert 'default.target' in (output/'units/idcs-runtime.target').read_text()
    with pytest.raises(FileExistsError):prepare(root,output)



def test_remote_pi_collector_executes_with_fixture_commands_only(monkeypatch,capsys):
    import sys
    calls=[]
    original=Path.read_text
    def read_text(path,*args,**kwargs):
        if str(path)=='/proc/sys/kernel/random/boot_id':return 'fixture-boot\n'
        if str(path)=='/proc/uptime':return '12.0 3.0\n'
        return original(path,*args,**kwargs)
    class Process:
        returncode=0
        def __init__(self,argv,stdout,**kwargs):
            calls.append(argv)
            stdout.write((json.dumps(event('fixture network and IDCS'))+'\n').encode())
        def wait(self,timeout):return 0
    monkeypatch.setattr(Path,'read_text',read_text)
    monkeypatch.setattr(pi.subprocess,'Popen',Process)
    monkeypatch.setattr(sys,'argv',['collector','0'])
    exec(compile(pi.REMOTE,'<fixture-collector>','exec'),{})
    data=json.loads(capsys.readouterr().out)
    assert data['boot_id']=='fixture-boot'
    assert {'previous','current','previous-kernel','current-kernel'}<=set(data['commands'])
    assert len(calls)==17
    assert all(not (a[0]=='sudo') for a in calls)
