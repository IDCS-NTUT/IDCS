"""Stale live-config writer locks (2026-11-29 power loss: an ownerless lock survived the reboot and refused every config
handshake). Provably stale locks are moved aside; anything else still fails closed."""
import json
import os
import subprocess

import pytest

from common.config import ConfigError
from common import live_config as lc


def lock_of(tmp_path):
    return (tmp_path / 'live.yaml').with_suffix('.lock')


def test_lock_records_its_owner_and_is_removed_after(tmp_path):
    with lc.writer_lock(tmp_path / 'live.yaml'):
        owner = json.loads(lock_of(tmp_path).read_text())
        assert owner['pid'] == os.getpid() and owner['boot_id'] == lc._boot_id() and owner['start_ticks']
    assert not lock_of(tmp_path).exists()


def test_live_owner_and_unknown_fresh_lock_stay_busy(tmp_path):
    lock = lock_of(tmp_path)
    lock.write_text(json.dumps(dict(pid=os.getpid(), boot_id=lc._boot_id(), start_ticks=lc._start_ticks(os.getpid()))))
    with pytest.raises(ConfigError, match='writer busy'):
        with lc.writer_lock(tmp_path / 'live.yaml'):
            pass
    lock.write_text('')                                   # ownerless but created during this boot: cannot prove stale
    with pytest.raises(ConfigError, match='writer busy'):
        with lc.writer_lock(tmp_path / 'live.yaml'):
            pass
    assert lock.exists() and not list(tmp_path.glob('live.lock.stale-*'))


@pytest.mark.parametrize('kind', ['earlier boot', 'dead pid', 'ownerless before boot'])
def test_provably_stale_lock_is_moved_aside_and_the_write_proceeds(tmp_path, kind):
    lock = lock_of(tmp_path)
    if kind == 'earlier boot':
        lock.write_text(json.dumps(dict(pid=1, boot_id='00000000-dead-boot', start_ticks=1)))
    elif kind == 'dead pid':
        p = subprocess.Popen(['true']); p.wait()
        lock.write_text(json.dumps(dict(pid=p.pid, boot_id=lc._boot_id(), start_ticks=12345)))
    else:
        lock.write_text('')
        os.utime(lock, (1_000_000, 1_000_000))            # mtime 1970: before this boot
    with lc.writer_lock(tmp_path / 'live.yaml'):
        assert json.loads(lock.read_text())['pid'] == os.getpid()
    assert len(list(tmp_path.glob('live.lock.stale-*'))) == 1  # kept as evidence, never deleted
    assert not lock.exists()


def test_jetson_units_start_after_time_sync():
    # 2026-11-29: the RTC lost power; all IDCS units started on a 1970 clock and chrony stepped it 12 s later.
    from pathlib import Path
    for unit in sorted(Path('deploy/resident-systemd/jetson').glob('idcs-*.service')):
        after = [l for l in unit.read_text().splitlines() if l.startswith('After=')]
        assert any('time-sync.target' in l for l in after), unit.name
