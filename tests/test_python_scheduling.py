from types import SimpleNamespace
import sys

import pytest

from jetson.deepstream.python_scheduling import apply_resident_scheduling, switch_interval_ms


@pytest.mark.parametrize('invalid',[True,False,None,'1',0,.49,5.01,float('nan'),float('inf')])
def test_reject_unbounded_or_non_numeric_policy_before_any_setter_call(invalid):
    calls=[]
    with pytest.raises(ValueError,match='python_switch_interval_ms'):
        apply_resident_scheduling(SimpleNamespace(input_mode='resident',resident_python_switch_interval_ms=invalid),setter=calls.append)
    assert calls==[]


@pytest.mark.parametrize('ms',[.5,1,5.0])
def test_only_explicit_resident_startup_applies_seconds_conversion(ms):
    before=sys.getswitchinterval();calls=[]
    assert apply_resident_scheduling(SimpleNamespace(input_mode='resident',resident_python_switch_interval_ms=ms),setter=calls.append)==ms
    assert calls==[ms/1000] and sys.getswitchinterval()==before
    assert apply_resident_scheduling(SimpleNamespace(input_mode='rtp'),setter=calls.append) is None
    assert calls==[ms/1000]


def test_resident_config_default_and_read_only_pipeline_preflight(tmp_path):
    from common.config_schema import FIELDS
    from jetson.deepstream.runtime import load_settings,build_pipeline_argv
    from jetson.deepstream.pipeline import run
    model=tmp_path/'model.txt';model.write_text('x')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',seamless_roi=True,verified_rtp_headers=True,resident=dict(owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',mode_connect='tcp://127.0.0.1:25566')))
    settings=load_settings(cfg,base_dir=tmp_path)
    assert settings.resident_python_switch_interval_ms==5
    before=sys.getswitchinterval()
    for value in (.5,1,5):
        cfg['deepstream']['resident']['python_switch_interval_ms']=value
        settings=load_settings(cfg,base_dir=tmp_path)
        assert settings.resident_python_switch_interval_ms==value
        assert run(build_pipeline_argv(settings,[]),validate_only=True)['native_opened'] is False
        assert sys.getswitchinterval()==before
    assert FIELDS['deepstream.resident.python_switch_interval_ms']['tier']=='restart'
    cfg['deepstream']['resident']['python_switch_interval_ms']=True
    with pytest.raises(ValueError,match='python_switch_interval_ms'):load_settings(cfg,base_dir=tmp_path)
