import pytest

from jetson.deepstream import argus_sensor_meta as meta


class _Aux:
    def __init__(self, n, ts): self.frame_num, self.timestamp, self.sensor_data = n, ts, None


def reader_returning(monkeypatch, offset, ts):
    r = meta.ArgusSensorMetaReader.__new__(meta.ArgusSensorMetaReader)
    r.capture_offset_ns = offset
    r._get_qdata = lambda *_a: 1; r._quark = 0
    monkeypatch.setattr(meta._AuxData, 'from_address', classmethod(lambda cls, p: _Aux(7, ts)))
    return r


def test_default_offset_moves_the_stamp_back_23_5_ms(monkeypatch):
    assert meta.DEFAULT_CAPTURE_OFFSET_NS == -23_500_000
    r = reader_returning(monkeypatch, meta.DEFAULT_CAPTURE_OFFSET_NS, 1_000_000_000)
    assert r.read(object()) == meta.SensorFrame(7, 976_500_000)


def test_zero_offset_is_the_raw_stamp_and_range_is_enforced(monkeypatch):
    r = reader_returning(monkeypatch, 0, 1_000_000_000)
    assert r.read(object()).start_ns == 1_000_000_000
    with pytest.raises(ValueError):
        meta.ArgusSensorMetaReader.__init__(meta.ArgusSensorMetaReader.__new__(meta.ArgusSensorMetaReader), 5_000_000)


def test_runtime_reads_and_validates_the_config_key():
    from jetson.deepstream import runtime
    assert runtime._argus_capture_offset({}) == -23.5
    assert runtime._argus_capture_offset({"argus_capture_offset_ms": 0}) == 0.0
    with pytest.raises(ValueError):
        runtime._argus_capture_offset({"argus_capture_offset_ms": 10})
