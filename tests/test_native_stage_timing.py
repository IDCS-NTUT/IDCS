"""Real CPU Gst contracts for the target SDK readout, without GPU owners."""
import math
from pathlib import Path
import time
import pytest

if not Path('/opt/nvidia/deepstream/deepstream/sources/includes/nvds_latency_meta.h').exists():
    pytest.skip('target DeepStream SDK required',allow_module_level=True)
gi=pytest.importorskip('gi')
gi.require_version('Gst','1.0')
from gi.repository import Gst
from jetson.deepstream.native_timing import NativeStageTiming
Gst.init(None)

def test_native_input_join_keeps_missing_and_out_of_order_explicit():
    p=Gst.parse_launch('appsrc name=input format=time ! identity name=entry ! appsink name=output sync=false')
    t=NativeStageTiming();t.attach(p.get_by_name('entry').get_static_pad('sink'),'infer_input')
    p.set_state(Gst.State.PLAYING)
    try:
        samples=[]
        for pts in [100,300,900]:
            b=Gst.Buffer.new_allocate(None,1,None);b.pts=pts
            assert p.get_by_name('input').emit('push-buffer',b)==Gst.FlowReturn.OK
            sample=p.get_by_name('output').emit('try-pull-sample',Gst.SECOND);assert sample is not None
            samples.append(sample)
        # A dropped/missing metadata callback cannot shift the next input join.
        before=time.monotonic()*1000
        for idx in [2,0]:
            decode,elapsed,rx=t.consume_buffer(samples[idx].get_buffer(),pts_ns=[100,300,900][idx])
            assert decode is None and elapsed is None and rx is not None and rx<=before
        _,_,rx=t.consume_buffer(samples[1].get_buffer(),pts_ns=777);assert rx is None
        _,_,rx=t.consume_buffer(samples[1].get_buffer(),pts_ns=300);assert rx is not None
        _,_,rx=t.consume_buffer(samples[1].get_buffer(),pts_ns=300);assert rx is None
        report=t.report();assert report['matched_infer_inputs']==3 and report['unmatched_infer_inputs']==2
        snapshot=t.snapshot()['infer_input'];assert snapshot['count']==3 and [v['pts_ns'] for v in snapshot['samples']]==[100,300,900]
    finally:p.set_state(Gst.State.NULL)

def test_native_cadence_is_bounded_and_progresses_without_python_stream_callbacks():
    p=Gst.parse_launch('videotestsrc num-buffers=900 ! video/x-raw,width=16,height=16 ! identity name=entry ! fakesink sync=false')
    t=NativeStageTiming();t.attach(p.get_by_name('entry').get_static_pad('sink'),'decode')
    p.set_state(Gst.State.PLAYING)
    try:
        # No Python buffer handler is installed; the native streaming task runs
        # while this thread performs work with the GIL.
        deadline=time.monotonic()+.15
        while time.monotonic()<deadline:sum(range(100))
        assert t.snapshot()['decode']['count']>100
        message=p.get_bus().timed_pop_filtered(3*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR)
        assert message is not None and message.type==Gst.MessageType.EOS
        snapshot=t.snapshot()['decode'];assert snapshot['count']==900 and len(snapshot['samples'])==256
        assert snapshot['invalid_pts']==snapshot['nonmonotonic_pts']==snapshot['clock_regressions']==0
        assert all(y['received_ns']>x['received_ns'] for x,y in zip(snapshot['samples'],snapshot['samples'][1:]))
    finally:p.set_state(Gst.State.NULL)


def test_sdk_component_readout_uses_current_buffer_without_fabricating_identity(tmp_path):
    import os
    import shlex
    import subprocess
    sdk=Path('/opt/nvidia/deepstream/deepstream')
    root=Path(__file__).resolve().parents[1]
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','gstreamer-1.0'],text=True))
    binary=tmp_path/'sdk-fixture'
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',
        str(root/'tests/native_stage_timing_sdk_fixture.c'),str(root/'jetson/deepstream/native/timing_readout.c'),
        '-o',str(binary),*flags,'-I'+str(sdk/'sources/includes'),'-L'+str(sdk/'lib'),
        '-Wl,-rpath,'+str(sdk/'lib'),'-lnvdsgst_meta','-lnvds_meta','-lnvds_utils'],check=True,capture_output=True,text=True,timeout=30)
    result=subprocess.run([str(binary)],env={**os.environ,'NVDS_LATENCY_MEASUREMENT_SILENT':'1'},check=True,capture_output=True,text=True,timeout=10)
    assert 'adapter_rx_unavailable=1' in result.stdout and 'adapter_tracker_unavailable=1' in result.stdout


def test_sdk_initialization_survives_cleared_codec_diagnostic_environment():
    import subprocess, sys
    script = """
import ctypes, os, gi
gi.require_version('Gst','1.0')
from gi.repository import Gst
from jetson.deepstream.native_timing import initialize_sdk_measurement
Gst.init(None)
initialize_sdk_measurement()
lib=ctypes.CDLL('/opt/nvidia/deepstream/deepstream/lib/libnvdsgst_meta.so')
assert lib.nvds_get_enable_latency_measurement()==1
assert lib.nvds_get_latency_measurement_silent()==1
assert all(k not in os.environ for k in ('NVDS_ENABLE_LATENCY_MEASUREMENT',
 'NVDS_LATENCY_MEASUREMENT_SILENT','NVDS_ENABLE_LATENCY_PRINT'))
print('SDK_INITIALIZED_CODEC_FLAGS_CLEARED')
"""
    result=subprocess.run([sys.executable,'-c',script],check=True,capture_output=True,text=True,timeout=20)
    assert result.stdout.strip()=='SDK_INITIALIZED_CODEC_FLAGS_CLEARED'
