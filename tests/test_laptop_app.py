import json
import pytest
from tools import laptop_app as app

def frame(count=1,pts=1,pid=2):
    return dict(pid=pid,decoded_cadence=dict(count=count,samples=[dict(pts_ns=pts)]))

def test_readiness_requires_advancing_count_and_pts():
    app.advancing(frame(),frame(2,2))
    for other in [frame(),frame(2,1),frame(1,2),frame(2,2,3)]:
        with pytest.raises(RuntimeError):app.advancing(frame(),other)

def test_clock_checks_echo_width_and_permission(monkeypatch):
    plan={'nodes':{'jetson':dict(target='idcs@192.168.0.5',python='/home/idcs/Desktop/project/bin/python3')}}
    good=dict(clock=dict(version=1,jetson_send_ns=10,pc_receive_ns=100,pc_send_ns=102),t0=10,t3=20,real_permission=False,bridge=dict(source_clock_state=dict(ready=True,reason='verified_under_configured_policy')))
    monkeypatch.setattr(app,'run',lambda *a,**k:json.dumps(good))
    assert app.remote(plan)[1]==8
    for change in [dict(bridge=dict(source_clock_state=dict(ready=False,reason='clock_drift_policy_violated'))),dict(real_permission=True),dict(t3=20_000_020),dict(t3=9),dict(clock=dict(good['clock'],jetson_send_ns=11))]:
        value=dict(good,**change)
        monkeypatch.setattr(app,'run',lambda *a,**k:json.dumps(value))
        with pytest.raises(RuntimeError):app.remote(plan)

def test_standby_rejects_unready_or_active_backend(monkeypatch):
    from tools import resident_readiness
    good=dict(mode='standby',busy=None,pc_online=True,clock_peer_online=True,
              runtime=dict(inhibited=True,selection=dict(backend='disabled')),
              return_route=dict(receipt=dict(ok=True)))
    monkeypatch.setattr(resident_readiness,'operator_request',lambda *a:dict(state=good))
    assert app.standby()==good
    for change in [dict(clock_peer_online=False),dict(pc_online=False),dict(busy='switching'),
                   dict(runtime=dict(inhibited=False,selection=dict(backend='simulated'))),
                   dict(return_route=dict(receipt=dict(ok=False)))]:
        value=dict(good,**change)
        monkeypatch.setattr(resident_readiness,'operator_request',lambda *a:dict(state=value))
        with pytest.raises(RuntimeError):app.standby()

def test_stop_explicitly_stops_every_pc_role_service(monkeypatch):
    import tools.laptop_app as m
    import tools.resident_readiness as readiness
    calls=[]
    monkeypatch.setattr(m,'installed',lambda:({},{}))
    monkeypatch.setattr(readiness,'operator_request',lambda *a,**kw:{'state':{'mode':'standby','runtime':{'inhibited':True}}})
    monkeypatch.setattr(m,'run',lambda argv,**kw:calls.append(argv) or '')
    monkeypatch.setattr(m,'units',lambda:{name:{'MainPID':'0','ActiveState':'inactive'} for name in m.UNITS})
    assert m.operate('stop').startswith('Stopped.')
    assert calls==[['systemctl','--user','stop','idcs-runtime.target',*m.UNITS]]


def test_display_waits_for_first_frame_before_readiness_baseline(monkeypatch,tmp_path):
    import time
    state=tmp_path/'.local/state/idcs';state.mkdir(parents=True)
    path=state/'pc-ui.json'
    monkeypatch.setattr(app.Path,'home',lambda:tmp_path)
    rows={'idcs-ui.service':{'MainPID':'2'}}
    value=dict(pid=2,mono_ns=time.monotonic_ns(),decoded_cadence=dict(count=0,samples=[]))
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='first decoded'):app.display(rows)
    value['decoded_cadence']=dict(count=1,samples=[dict(pts_ns=3)])
    path.write_text(json.dumps(value))
    assert app.display(rows)==value
