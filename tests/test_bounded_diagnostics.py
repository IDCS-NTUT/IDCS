import json
import os
from pathlib import Path
from types import SimpleNamespace

from common.bounded_diagnostics import RotatingDiagnostic, drain


def test_hard_cap_even_for_a_chunk_larger_than_the_entire_budget(tmp_path):
    path = tmp_path / 'native.log'
    sink = RotatingDiagnostic(path, max_bytes=31, files=3, min_free_bytes=0)
    for _ in range(5):
        assert sink.write(b'x' * 1000)
        files = list(tmp_path.iterdir())
        assert len(files) <= 3
        assert all(p.stat().st_size <= 31 for p in files)
        assert sum(p.stat().st_size for p in files) <= 93


def test_whole_json_records_survive_rotation(tmp_path):
    path = tmp_path / 'trace.jsonl'
    sink = RotatingDiagnostic(path, max_bytes=32, files=3, min_free_bytes=0)
    for i in range(20):
        assert sink.write((json.dumps({'id': i}) + '\n').encode(), whole_record=True)
    rows = [json.loads(line) for p in [Path(str(path)+'.2'), Path(str(path)+'.1'), path]
            for line in p.read_text().splitlines()]
    assert [r['id'] for r in rows] == list(range(rows[0]['id'], 20))
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= 96


def test_low_space_latches_off_but_keeps_draining(tmp_path):
    free = [100]
    path = tmp_path / 'native.log'
    sink = RotatingDiagnostic(path, min_free_bytes=90,
                              disk_usage=lambda _: SimpleNamespace(free=free[0]))
    assert sink.write(b'first')
    free[0] = 80
    assert not sink.write(b'low')
    free[0] = 100
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b'after')
    os.close(write_fd)
    drain(read_fd, sink)
    assert sink.disabled and sink.dropped_bytes == 8
    assert path.read_bytes() == b'first'


def test_io_error_disables_sink_without_propagating(tmp_path):
    path = tmp_path / 'directory'
    path.mkdir()
    sink = RotatingDiagnostic(path, min_free_bytes=0)
    assert not sink.write(b'data')
    assert sink.disabled
