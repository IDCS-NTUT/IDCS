"""Deterministic local clock and health samples only, no real waits/services."""
from copy import deepcopy
import pytest

from tools.resident_stability import observe


def fixture():
    state=dict(healthy=True,standby=True,real_permission_absent=True,serial_inactive=True,
        units={'fixture.service':dict(pid=10,start_ticks=20,boot_id='boot',cwd='/fixture')},
        config_digests={'fixture.service':'a'*64},applied={'revision':1},shared_projection_digest='b'*64)
    clock=[0];samples=[]
    def read():samples.append(1);return deepcopy(state)
    def wait(delay):clock[0]+=int(delay*1e9)
    return state,clock,samples,read,wait


def test_bounded_stability_requires_current_repeated_unchanged_health():
    state,clock,samples,read,wait=fixture()
    result=observe(read,duration_s=2,clock=lambda:clock[0],wait=wait)
    assert result['stable'] and result['samples']==11 and result['observed_ns']==2_000_000_000
    assert 'endurance' not in result and 'video' not in result


@pytest.mark.parametrize('fault',['pid','birth','boot','cwd','config','applied','shared','health','serial','permission','standby','empty'])
def test_loss_or_replacement_cannot_reset_or_pass_the_window(fault):
    state,clock,samples,read,wait=fixture()
    def changed(delay):
        wait(delay)
        if fault in ('pid','birth','boot','cwd'):
            key=dict(birth='start_ticks',boot='boot_id').get(fault,fault)
            state['units']['fixture.service'][key]=999 if key in ('pid','start_ticks') else 'changed'
        elif fault=='config':state['config_digests']['fixture.service']='c'*64
        elif fault=='applied':state['applied']['revision']=2
        elif fault=='shared':state['shared_projection_digest']='c'*64
        elif fault=='health':state['healthy']=False
        elif fault=='serial':state['serial_inactive']=False
        elif fault=='permission':state['real_permission_absent']=False
        elif fault=='standby':state['standby']=False
        else:state['units']={}
    with pytest.raises(RuntimeError):observe(read,duration_s=2,clock=lambda:clock[0],wait=changed)
    assert len(samples)<=2


def test_slow_or_regressing_collection_is_not_stability():
    state,clock,samples,read,wait=fixture()
    def slow():clock[0]+=2_000_000_001;return read()
    with pytest.raises(RuntimeError,match='deadline'):observe(slow,clock=lambda:clock[0],wait=wait)
    def regressed(delay):clock[0]-=1
    with pytest.raises(RuntimeError,match='regressed'):observe(read,clock=lambda:clock[0],wait=regressed)
    def suspended(delay):clock[0]+=3_000_000_000
    with pytest.raises(RuntimeError,match='gap'):observe(read,clock=lambda:clock[0],wait=suspended)


def test_minimum_window_waits_for_three_bounded_samples_without_weakening_deadlines():
    state,clock,samples,read,wait=fixture()
    def bounded_read():clock[0]+=1_500_000_000;return read()
    result=observe(bounded_read,duration_s=3,clock=lambda:clock[0],wait=wait)
    assert result['samples']==3
    assert result['observed_ns']==4_900_000_000
    assert result['sample_spans_ns']==[1_500_000_000]*3
    state,clock,samples,read,wait=fixture()
    def fails_third():
        clock[0]+=1_500_000_000
        if len(samples)==2:state['serial_inactive']=False
        return read()
    with pytest.raises(RuntimeError):observe(fails_third,duration_s=3,clock=lambda:clock[0],wait=wait)
    assert len(samples)==3
