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
