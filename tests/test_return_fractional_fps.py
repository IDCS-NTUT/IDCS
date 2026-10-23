"""59.94fps file returns preserve real images/PTS at nominal encoder cadence."""
from pathlib import Path

import pytest

from jetson.deepstream.pipeline import ReturnRateGate, _pipeline_description, _return_rate_description


@pytest.mark.parametrize('resident',[False,True])
def test_return_rate_probe_wiring_keeps_only_the_selected_policy_and_output_counter(resident):
    from types import SimpleNamespace
    from jetson.deepstream.pipeline import (_attach_return_rate_probes,
        _return_gate_probe, _return_rate_probe)
    class Pad:
        def __init__(self): self.probes=[]
        def add_probe(self, *args): self.probes.append(args)
    sink,src=Pad(),Pad()
    rate=SimpleNamespace(get_static_pad=lambda name: {'sink':sink,'src':src}[name])
    pipeline=SimpleNamespace(get_by_name=lambda name: rate if name=='return_rate' else None)
    gst=SimpleNamespace(PadProbeType=SimpleNamespace(BUFFER=1))
    stats=SimpleNamespace(return_frames=0)
    _attach_return_rate_probes(gst,pipeline,stats,fps=30,resident=resident)
    assert [p[1] for p in sink.probes]==[_return_gate_probe]
    assert len(src.probes)==1 and src.probes[0][1] is _return_rate_probe
    assert src.probes[0][2]==(gst,stats)
    gate=sink.probes[0][2][1]
    assert isinstance(gate,ReturnRateGate) and gate._tolerance==(0.4 if resident else 0.25)


def test_file_single_rate_preserves_frames_at_irregular_input_cadence():
    """CPU Gst only: source images/PTS are never synthesized or retimestamped."""
    gi=pytest.importorskip('gi')
    try: gi.require_version('Gst','1.0')
    except ValueError: pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    Gst.init(None)
    if not Gst.ElementFactory.find('capssetter'): pytest.skip('capssetter unavailable')
    pipeline=Gst.parse_launch('appsrc name=source format=time ! '
        +_return_rate_description(30,file_replay=True)
        +'video/x-raw,format=GRAY8,width=1,height=1,framerate=30/1 ! appsink name=sink sync=false')
    source=pipeline.get_by_name('source')
    source.set_property('caps',Gst.Caps.from_string('video/x-raw,format=GRAY8,width=1,height=1,framerate=60/1'))
    gate=ReturnRateGate(30)
    # Inject virtual local arrivals to exercise exactly the production gate,
    # independently of how quickly this unpaced CPU fixture feeds appsrc.
    def admit(_pad,info):
        return Gst.PadProbeReturn.OK if gate.admit(info.get_buffer().pts/1e9) else Gst.PadProbeReturn.DROP
    pipeline.get_by_name('return_rate').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,admit)
    # ~55Hz actual images, alternating render jitter, nonzero continuous PTS.
    originals={i:1_000_000_000+i*18_000_000+(i%3)*500_000 for i in range(240)}
    reference=Gst.Caps.from_string('timestamp/x-idcs-source')
    try:
        pipeline.set_state(Gst.State.PLAYING)
        for frame_id,pts in originals.items():
            buffer=Gst.Buffer.new_wrapped(bytes([frame_id%256]));buffer.pts=pts
            buffer.duration=18_000_000
            buffer.add_reference_timestamp_meta(reference,frame_id,buffer.duration)
            assert source.emit('push-buffer',buffer)==Gst.FlowReturn.OK
        source.emit('end-of-stream');seen=[]
        while True:
            sample=pipeline.get_by_name('sink').emit('try-pull-sample',Gst.SECOND)
            if sample is None: break
            buffer=sample.get_buffer();meta=buffer.get_reference_timestamp_meta(reference)
            assert meta is not None and buffer.pts==originals[meta.timestamp]
            seen.append((meta.timestamp,buffer.pts))
        assert 128<=len(seen)<=132
        assert len({v[0] for v in seen})==len(seen)
        assert max(b[1]-a[1] for a,b in zip(seen,seen[1:]))<=55_000_000
        assert pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR) is None
    finally:
        pipeline.set_state(Gst.State.NULL)


@pytest.mark.parametrize('fps',[30,60])
@pytest.mark.parametrize('source',['file','argus','rtp','resident'])
def test_fractional_file_return_sets_nominal_caps_without_rate_negotiation(source,fps):
    text = _pipeline_description(input_file=Path('fixture.mp4') if source == 'file' else None,
        live_argus=source in ('argus','resident'),rtp_input_port=5000 if source in ('rtp','resident') else None,
        resident_sources=source == 'resident',
        argus_sensor_id=0,argus_sensor_mode=4,argus_width=1280,argus_height=720,argus_fps=60,
        nvinfer_config=Path('fixture.txt'),paced=True,tracker='none',gpu_osd=True,
        return_h264=True,return_udp_host=None,return_udp_port=None,return_h264_file=None,return_fps=fps)
    if source in ('file','resident'):
        assert 'identity name=return_rate' in text
        assert 'capssetter name=return_caps' in text
        assert 'videorate' not in text
    else:
        assert f'videorate name=return_rate drop-only=true max-rate={fps}' in text
        assert 'capssetter' not in text
    assert f'framerate={fps}/1' in text
    assert 'copy-timestamp=true' in text
    assert text.count('nvv4l2h264enc') == 1


def test_resident_arrival_gate_resyncs_after_a_switch_gap_without_skipping():
    gate=ReturnRateGate(30,0.4)
    # Paced ~57 Hz arrivals, an 80 ms switch gap, then a short catch-up burst.
    times=[i*0.0175 for i in range(30)]+[0.5075+0.08+i*0.006 for i in range(4)]+[0.62+i*0.0175 for i in range(30)]
    kept=[t for t in times if gate.admit(t)]
    gaps=[b-a for a,b in zip(kept,kept[1:])]
    assert max(gaps)<=0.098                     # input gap plus at most one input frame
    assert 28<=len(kept)/(times[-1]-times[0])<=31

@pytest.mark.parametrize('fps,expected',[(30,60),(60,120)])
def test_fractional_input_arrival_gate_remains_bounded(fps,expected):
    gate = ReturnRateGate(fps)
    admitted = [i for i in range(120) if gate.admit(1.+i*1001/60000)]
    assert len(admitted) == expected
    assert len(set(admitted)) == len(admitted)


@pytest.mark.parametrize('fps,expected',[(30,60),(60,120)])
def test_gst_fractional_file_caps_preserve_unique_source_pts_and_metadata(fps,expected):
    gi = pytest.importorskip('gi')
    try:
        gi.require_version('Gst','1.0')
    except ValueError:
        pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    Gst.init(None)
    if not Gst.ElementFactory.find('capssetter'):
        pytest.skip('capssetter unavailable')
    # CPU-only caps/metadata fixture: NVMM is a caps feature, no GPU allocation.
    pipeline = Gst.parse_launch('appsrc name=source format=time ! '
        + _return_rate_description(fps,file_replay=True) + 'appsink name=sink sync=false')
    source = pipeline.get_by_name('source')
    source.set_property('caps',Gst.Caps.from_string(
        'video/x-raw(memory:NVMM),format=GRAY8,width=1,height=1,framerate=60000/1001'))
    gate = ReturnRateGate(fps)
    def admit(_pad,info):
        # Deterministic injection into the same gate used by the runtime;
        # timestamp identity is checked separately below, not inferred by time.
        return Gst.PadProbeReturn.OK if gate.admit(info.get_buffer().pts/1e9) else Gst.PadProbeReturn.DROP
    pipeline.get_by_name('return_rate').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,admit)
    reference = Gst.Caps.from_string('timestamp/x-idcs-source')
    originals = {}
    try:
        pipeline.set_state(Gst.State.PLAYING)
        for i in range(120):
            buffer = Gst.Buffer.new_wrapped(b'\x00')
            buffer.pts = 1_000_000_000+round(i*1_000_000_000*1001/60000)
            buffer.duration = round(1_000_000_000*1001/60000)
            originals[i+1] = buffer.pts
            buffer.add_reference_timestamp_meta(reference,i+1,buffer.duration)
            assert source.emit('push-buffer',buffer) == Gst.FlowReturn.OK
        source.emit('end-of-stream')
        seen = []
        while True:
            sample = pipeline.get_by_name('sink').emit('try-pull-sample',Gst.SECOND)
            if sample is None: break
            buffer = sample.get_buffer()
            metadata = buffer.get_reference_timestamp_meta(reference)
            assert metadata is not None
            assert buffer.pts == originals[metadata.timestamp]
            seen.append(metadata.timestamp)
            caps = sample.get_caps()
            assert caps.get_features(0).contains('memory:NVMM')
            assert tuple(caps.get_structure(0).get_fraction('framerate'))[-2:] == (fps,1)
        assert len(seen) == expected and len(set(seen)) == expected
        assert pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR) is None
    finally:
        pipeline.set_state(Gst.State.NULL)
