from common.runtime_rpc import owner_rpc_timeout


def test_only_non_actuating_native_source_commit_has_cold_handover_budget():
    assert owner_rpc_timeout('perception','commit')==1.5
    # Bridge prepare (once per HIL enable; no motion) collects serial authorization, stop proof and first
    # feedback on the real bus (bench 2026-11-24).
    assert owner_rpc_timeout('bridge','prepare')==1.5
    for role in ['perception','controller','bridge','renderer']:
        for phase in ['prepare','status','stop','permit','abort','commit']:
            if (role,phase) not in (('perception','commit'),('bridge','prepare')):
                assert owner_rpc_timeout(role,phase)==.5


def test_recording_rpc_retains_normal_deadline_without_owner_phase(monkeypatch):
    import json
    import sys
    from types import SimpleNamespace as NS
    from common.recording import RecordingCommand
    from common.runtime_rpc import LocalOwnerRpc
    options=[];messages=[];closed=[]
    socket=NS(setsockopt=lambda *args:options.append(args),connect=lambda endpoint:None,
        send_string=messages.append,poll=lambda timeout:True,
        recv_json=lambda:dict(ok=True,recording=False),close=lambda linger:closed.append('socket'))
    context=NS(socket=lambda kind:socket,term=lambda:closed.append('context'))
    monkeypatch.setitem(sys.modules,'zmq',NS(Context=lambda:context,REQ=0,LINGER=1,SNDTIMEO=2,
        MAXMSGSIZE=3,ZMQError=RuntimeError))
    result=LocalOwnerRpc({'recording':'tcp://127.0.0.1:25570'})(
        'recording',RecordingCommand(request_id='recording-status'))
    assert result==dict(ok=True,recording=False)
    assert (2,500) in options and json.loads(messages[0])['type']=='RecordingCommand'
    assert closed==['socket','context']
