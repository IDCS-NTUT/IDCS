from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing

from common import live_config as live


def _append_process(path, count, start, limit):
    live.JOURNAL_MAX_BYTES = limit
    for i in range(start, start + count):
        live.append_journal({'id': i}, path)


def test_rotation_has_a_hard_retained_bound_and_history_order(tmp_path, monkeypatch):
    monkeypatch.setattr(live, 'JOURNAL_MAX_BYTES', 70)
    path = tmp_path / 'live-journal.jsonl'
    for i in range(100):
        live.append_journal({'id': i}, path)
    files = [p for p in tmp_path.iterdir() if not p.name.endswith('.lock')]
    assert len(files) == 4
    assert all(p.stat().st_size <= 70 for p in files)
    ids = [r['id'] for r in live.journal_records(path)]
    assert ids == list(range(ids[0], 100))


def test_concurrent_threads_and_processes_append_during_rotation(tmp_path, monkeypatch):
    path = tmp_path / 'live-journal.jsonl'
    limit = 1200
    monkeypatch.setattr(live, 'JOURNAL_MAX_BYTES', limit)
    # Four files retain all 240 small records while forcing multiple rotations.
    ctx = multiprocessing.get_context('spawn')
    processes = [ctx.Process(target=_append_process, args=(path, 60, n * 60, limit)) for n in range(2)]
    for process in processes:
        process.start()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda start: _append_process(path, 60, start, limit), (120, 180)))
    for process in processes:
        process.join(15)
        assert not process.is_alive() and process.exitcode == 0
    rows = list(live.journal_records(path))
    assert len(rows) == 240
    assert sorted(r['id'] for r in rows) == list(range(240))
    assert len(list(tmp_path.glob('live-journal.jsonl*'))) <= 5


def test_history_cli_reads_rotations_without_agent(tmp_path, monkeypatch, capsys):
    from tools.idcs_config import main
    monkeypatch.setenv('IDCS_LIVE_CONFIG', str(tmp_path / 'live.yaml'))
    monkeypatch.setattr(live, 'JOURNAL_MAX_BYTES', 40)
    for i in range(8):
        live.append_journal({'id': i})
    assert main(['history', '--limit', '6']) == 0
    assert [json.loads(line)['id'] for line in capsys.readouterr().out.splitlines()] == list(range(2, 8))
