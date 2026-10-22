from types import SimpleNamespace
from pathlib import Path

import pc.ui as ui
import pytest


@pytest.mark.parametrize('available,expected',[
    ({'avdec_h264','nvh264dec'},('avdec_h264','avdec_h264 name=return_decoder max-threads=1')),
    ({'avdec_h264'},('avdec_h264','avdec_h264 name=return_decoder max-threads=1')),
    ({'nvh264dec'},('nvh264dec','nvh264dec name=return_decoder'))])
def test_return_decoder_prefers_measured_no_frame_threading_latency(available,expected):
    gst=SimpleNamespace(ElementFactory=SimpleNamespace(find=lambda name:object() if name in available else None))
    assert ui.return_decoder_description(gst)==expected


def test_return_decoder_refuses_missing_plugin():
    gst=SimpleNamespace(ElementFactory=SimpleNamespace(find=lambda name:None))
    with pytest.raises(RuntimeError):ui.return_decoder_description(gst)


class _Pipeline:
    def __init__(self):
        self.calls = []

    def set_state(self, state):
        self.calls.append(("set_state", state))

    def get_state(self, timeout):
        self.calls.append(("get_state", timeout))


def test_return_video_release_waits_for_null_transition(monkeypatch):
    fake_gst = SimpleNamespace(State=SimpleNamespace(NULL="null"), SECOND=1_000)
    monkeypatch.setattr(ui, "Gst", fake_gst)
    pipeline = _Pipeline()
    video = ui.GstReturnVideo.__new__(ui.GstReturnVideo)
    video._pipeline = pipeline
    video._appsink = object()
    video._bus = object()
    video._eos = False

    video.release()

    assert pipeline.calls == [("set_state", "null"), ("get_state", 2_000)]
    assert video._pipeline is None
    assert video._appsink is None
    assert video._bus is None
    assert video._eos is True


def test_return_video_release_is_idempotent(monkeypatch):
    fake_gst = SimpleNamespace(State=SimpleNamespace(NULL="null"), SECOND=1_000)
    monkeypatch.setattr(ui, "Gst", fake_gst)
    video = ui.GstReturnVideo.__new__(ui.GstReturnVideo)
    video._pipeline = None
    video._appsink = None
    video._bus = None
    video._eos = False

    video.release()
    video.release()

    assert video._eos is True


def test_report_write_failure_is_nonfatal(monkeypatch, capsys, tmp_path):
    report_path = tmp_path / "report.json"

    def fail_write(_self, *_args, **_kwargs):
        raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(Path, "write_text", fail_write)

    assert ui.write_ui_report(report_path, {"metadata_messages": 12}) is False
    assert "Disk quota exceeded" in capsys.readouterr().out


def test_periodic_report_is_atomic_and_creates_only_its_parent(tmp_path):
    import json
    path=tmp_path/'state'/'pc-ui.json'
    assert ui.write_ui_report(path,{'pid':12})
    assert json.loads(path.read_text())=={'pid':12}
    assert not path.with_name(path.name+'.tmp').exists()


def test_decode_probe_records_actual_buffer_pts_without_waiting_for_ui_read(monkeypatch):
    from common.video_health import DecodedCadence
    monkeypatch.setattr(ui,'Gst',SimpleNamespace(PadProbeReturn=SimpleNamespace(OK='ok')))
    monkeypatch.setattr(ui.time,'monotonic_ns',lambda:1000)
    video=ui.GstReturnVideo.__new__(ui.GstReturnVideo);video.decoded_cadence=DecodedCadence()
    assert video._on_decoded_buffer(None,SimpleNamespace(get_buffer=lambda:SimpleNamespace(pts=123)))=='ok'
    assert video.decoded_cadence.snapshot()['samples']==[dict(received_ns=1000,pts_ns=123,generation=0)]


def test_return_bus_drains_recovery_messages_without_treating_them_as_eos(monkeypatch):
    types=SimpleNamespace(EOS=1,ERROR=2,ELEMENT=4)
    monkeypatch.setattr(ui,'Gst',SimpleNamespace(MessageType=types))
    messages=[SimpleNamespace(type=4),SimpleNamespace(type=4),None]
    video=ui.GstReturnVideo.__new__(ui.GstReturnVideo)
    video._eos=False
    video._bus=SimpleNamespace(timed_pop_filtered=lambda *_:messages.pop(0))
    seen=[]
    video.recovery=SimpleNamespace(on_message=lambda bus,msg:seen.append(msg))
    video._appsink=SimpleNamespace(emit=lambda *_:None)
    video._pull_timeout_ns=0
    assert video.read()==(False,None)
    assert len(seen)==2 and video._eos is False
