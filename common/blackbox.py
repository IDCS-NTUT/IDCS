"""Black box: the last few seconds of motor-bus evidence, saved when a reading no stage can make appears.

Why (user 2026-12-02): yaw spins of >= 90 deg happened at the demonstration and on 2026-11-30 12:23 (run M) and left
no wire-level trace: the Jetson's journal was volatile and the flight recorder did not carry bus frames. A spin is
over in ~0.1 s, so the evidence has to be kept *before* it is known to matter: a bounded ring of raw RS485 frames
(TX and RX, including failed replies), published positions, commanded rates and the stage IMU yaw rate. The ring
costs memory only; ``dump`` writes it to ``/var/log/idcs/blackbox`` when the serial owner trips its position-jump
guard. ``dump`` never raises: evidence capture must not be able to disturb motion or the stop path.
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import threading
import time

DEFAULT_DIRECTORY = '/var/log/idcs/blackbox'  # IDCS_BLACKBOX_DIR overrides it (read at dump time; tests point it at tmp)
RESERVED_FIELDS = ('t_ns', 'wall_ns', 'kind')


class BlackBox:
    def __init__(self, name, *, directory=None, window_s=5.0, max_events=8000, keep=40,
                 min_dump_interval_s=5.0, clock=time.monotonic_ns, wall=time.time_ns):
        if not name or not name.replace('-', '').replace('_', '').isalnum():raise ValueError('black box name must be a word')
        if not 0.5<=window_s<=60:raise ValueError('window_s must be in [0.5, 60]')
        self.name=name;self._directory=None if directory is None else Path(directory)
        self.window_ns=int(window_s*1e9);self.keep=int(keep);self.min_dump_interval_ns=int(min_dump_interval_s*1e9)
        self._clock=clock;self._wall=wall;self._lock=threading.Lock()
        self._events=deque(maxlen=int(max_events))
        self.dumps=0;self.last_path=None;self.last_error=None;self._last_dump_ns=None

    def record(self,kind,/,**fields):
        """Append one event. Safe from any thread; old events fall out of the window."""
        for reserved in RESERVED_FIELDS:
            if reserved in fields:raise ValueError(f'{reserved} is set by the black box')
        now=self._clock()
        event=dict(t_ns=now,wall_ns=self._wall(),kind=kind,**fields)
        with self._lock:
            self._events.append(event)
            horizon=now-self.window_ns
            while self._events and self._events[0]['t_ns']<horizon:self._events.popleft()

    def bus_tap(self,direction,addr,func,data,note=None):
        """RS485Bus.tap signature: one raw frame ('tx' / 'rx') or a failed reply ('rxerr', with what was read)."""
        self.record(direction,addr=addr,func=func,hex=bytes(data or b'').hex(),**({} if note is None else dict(note=note)))

    @property
    def directory(self):
        return self._directory if self._directory is not None else Path(os.environ.get('IDCS_BLACKBOX_DIR',DEFAULT_DIRECTORY))

    def snapshot(self):
        with self._lock:return list(self._events)

    def dump(self,reason,**extra):
        """Write the ring (and ``extra``) to one JSON file; returns its path, or None when rate-limited or the disk
        refuses. At most one dump per ``min_dump_interval_s``: a persistent fault must not fill the disk."""
        try:
            now=self._clock()
            if self._last_dump_ns is not None and now-self._last_dump_ns<self.min_dump_interval_ns:return self.last_path
            events=self.snapshot();wall=self._wall()
            self.directory.mkdir(parents=True,exist_ok=True)
            stamp=time.strftime('%Y%m%dT%H%M%S',time.localtime(wall/1e9))+f'{wall//1_000_000%1000:03d}'
            path=self.directory/f'{stamp}-{self.name}.json'
            body=dict(name=self.name,reason=reason,dumped_wall_ns=wall,dumped_monotonic_ns=now,
                      window_ns=self.window_ns,events=events,**extra)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(body,separators=(',',':'),default=str))
            os.replace(tmp,path)
            self._last_dump_ns=now;self.last_path=str(path);self.dumps+=1;self.last_error=None
            self._prune()
            return self.last_path
        except Exception as exc:  # noqa: BLE001 -- evidence capture must never disturb the caller
            self.last_error=f'{type(exc).__name__}: {exc}'
            print(f'[blackbox] {self.name} dump failed: {self.last_error}',flush=True)
            return None

    def _prune(self):
        files=sorted(self.directory.glob(f'*-{self.name}.json'))
        for old in files[:-self.keep] if self.keep>0 else files:
            try:old.unlink()
            except OSError:pass
