"""Sealed routing and isolated pipe protocol, no SSH/systemd execution."""
from copy import deepcopy
import os
from pathlib import Path
import shlex
import sys

import pytest

from tools.resident_cohort import HOSTS
from tools.resident_cutover import TARGETS,checked_plan,host_command,JsonProcess
from tools.resident_file_transaction import digest


def fixture(tmp_path):
    source=tmp_path/'IDCS-releases/candidate';source.mkdir(parents=True)
    grant=dict(cohort_id='fixture',packages={host:'a'*64 for host in HOSTS},
        kind='software-only-maintenance-and-fake-unit-activation',approval_ref='unit-test-no-services')
    root=tmp_path/'deployments/managed/fixture'
    value=dict(version=1,source=str(source),commit='a'*40,grant=grant,
        nodes={host:dict(target=TARGETS[host],plan=str(root/host/'node-plan.json')) for host in HOSTS})
    value['sha256']=digest(value)
    return value,source


def test_exact_three_host_plan_and_argument_only_commands(tmp_path):
    value,source=fixture(tmp_path)
    assert checked_plan(value,source=source)==value
    for host in HOSTS:
        argv=host_command(value,host,check=True)
        if host=='pc':assert argv[0]=='/usr/bin/env' and '--check' in argv
        else:
            assert argv[0]=='ssh' and 'idcs@'+TARGETS[host] in argv
            remote=shlex.split(argv[-1])
            assert '--check' in remote and '-m' in remote and 'tools.resident_host_server' in remote
            assert (remote[:2]==['sudo','-n'])==(host=='jetson')
        assert not any(word in argv for word in ('start','stop','enable','serial','bash','-c'))


@pytest.mark.parametrize('fault',['extra','missing','target','path','source','commit','grant','seal'])
def test_unknown_targets_or_plan_scope_never_launch_a_channel(tmp_path,fault):
    value,source=fixture(tmp_path)
    if fault=='extra':value['real_allowed']=True
    elif fault=='missing':value['nodes'].pop('pi')
    elif fault=='target':value['nodes']['pi']['target']='external.example'
    elif fault=='path':value['nodes']['pc']['plan']='/tmp/arbitrary.json'
    elif fault=='source':value['source']='/foreign'
    elif fault=='commit':value['commit']='short'
    elif fault=='grant':value['grant']['kind']='physical'
    else:value['sha256']='f'*64
    if fault!='seal':value['sha256']=digest({key:item for key,item in value.items() if key!='sha256'})
    with pytest.raises(ValueError):checked_plan(value,source=source)


@pytest.mark.skipif(os.name!='posix',reason='Linux pipe selector protocol; Windows is not a host runner')
def test_partial_line_is_not_a_reply_and_multiple_lines_preserve_buffer(tmp_path):
    code="import sys,time\nsys.stdout.write('{\\\"ready\\\":');sys.stdout.flush();time.sleep(.05);print('true}',flush=True)\nfor line in sys.stdin:print(line.strip(),flush=True)"
    with (tmp_path/'stderr.log').open('wb') as log:
        channel=JsonProcess([sys.executable,'-u','-c',code],cwd=tmp_path,stderr=log)
        try:
            assert channel.hello=={'ready':True}
            request=dict(phase='fixture',host='pc')
            assert channel.call(request)==request
        finally:channel.close()
    assert channel.process.returncode==0 and not channel.usable


@pytest.mark.skipif(os.name!='posix',reason='Linux pipe selector integration')
def test_incomplete_or_dead_channel_never_becomes_reusable_receipt(tmp_path):
    code="import sys,time\nprint('{\\\"ready\\\":true}',flush=True)\nsys.stdout.write('{');sys.stdout.flush();time.sleep(3)"
    with (tmp_path/'stderr.log').open('wb') as log:
        channel=JsonProcess([sys.executable,'-u','-c',code],cwd=tmp_path,stderr=log)
        try:
            with pytest.raises(TimeoutError):channel.receive(.05)
            assert not channel.usable
            with pytest.raises(RuntimeError):channel.call(dict(phase='fixture',host='pc'))
        finally:channel.close()


def test_maintenance_lease_is_written_atomically_on_the_pi_and_read_back_by_the_display(tmp_path):
    import json
    from tools.resident_cutover import LEASE_PATH,LEASE_S,lease_command
    from rpi.display import maintenance
    value,_=fixture(tmp_path)
    argv,payload=lease_command(value,'activate',now=1000.)
    assert argv[0]=='ssh' and 'idcs@'+TARGETS['pi'] in argv
    assert argv[-1].endswith('.tmp && mv -f '+LEASE_PATH+'.tmp '+LEASE_PATH)
    assert LEASE_PATH==str(maintenance.lease_path('/home/idcs/.local/state/idcs/faults.jsonl'))
    lease=tmp_path/'maintenance.json';lease.write_text(payload)
    assert maintenance.read_lease(lease,1001.)==dict(release='fixture',action='activate',until_wall_s=1000.+LEASE_S)
    assert LEASE_S<maintenance.MAX_LEASE_S and json.loads(payload)['type']==maintenance.LEASE_TYPE


def test_detached_run_is_its_own_unit_and_the_follower_ends_on_its_exit_code(tmp_path,monkeypatch,capsys):
    from tools import resident_cutover as cutover
    name,argv,log,status=cutover.detached_command(tmp_path/'cohort-plan.json','activate',tmp_path,'T1')
    assert argv[:3]==['systemd-run','--user','--quiet'] and '--collect' in argv and name in argv
    assert 'IDCS_CUTOVER_STATUS='+str(status) in argv and argv[-4:]==['--plan',str(tmp_path/'cohort-plan.json'),
                                                                      '--action','activate']
    started=[]
    def fake_run(command,check):
        started.append(command)
        log.write_text('place/pi\n');status.write_text('0\n')
    monkeypatch.setattr(cutover.subprocess,'run',fake_run)
    monkeypatch.setattr(cutover.time,'strftime',lambda fmt:'T1')
    assert cutover.run_detached(tmp_path/'cohort-plan.json','activate',tmp_path,poll_s=0)==0
    assert started==[argv] and 'place/pi' in capsys.readouterr().out


def test_detached_child_always_leaves_its_exit_code(tmp_path,monkeypatch):
    from tools import resident_cutover as cutover
    status=tmp_path/'run.exit'
    monkeypatch.setenv('IDCS_CUTOVER_STATUS',str(status))
    monkeypatch.setattr(cutover,'_main',lambda argv:(_ for _ in ()).throw(RuntimeError('host down')))
    with pytest.raises(RuntimeError):cutover.main([])
    assert status.read_text()=='1\n'
