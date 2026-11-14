"""Managed receiver policy and bounded evidence; no devices or sockets."""
from pathlib import Path
from queue import Empty, Full, Queue
import re
import shutil
import threading
import uuid

MODES = {"camera_visual_lock": "camera", "sim_visual_lock": "sim"}


def validate_managed(mode, source, *, roi_bind, identity_bind, seed, handoff):
    if mode is None:
        return
    if (MODES.get(mode) != source or not roi_bind or not identity_bind
            or seed is not None or handoff):
        raise ValueError("managed mode requires matching source, panel ROI and exact return identity; VPI only")


SESSION = re.compile(r"session-[0-9a-f]{32}")


def _size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def evidence_directory(root, *, budget_bytes=4_000_000_000, reserve_bytes=512_000_000,
                       min_free_bytes=5_000_000_000):
    """Rotate managed sessions within a size budget per source.

    Each managed run caps its logs/capture/seed diagnostics below 512 MB
    (``reserve_bytes``). Before a new session the oldest managed
    ``session-<hex>`` directories in this root are deleted until the kept
    sessions plus the reserve fit ``budget_bytes``. Nothing else is touched:
    other names in the root, trials, recordings and rollback data are never
    pruned. Startup is refused only if the disk itself has less than
    ``min_free_bytes`` free. The exclusive systemd source owner serializes this.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sessions = sorted((p for p in root.iterdir() if p.is_dir() and not p.is_symlink()
                       and SESSION.fullmatch(p.name)), key=lambda p: p.stat().st_mtime)
    sizes = {p: _size(p) for p in sessions}
    while sessions and sum(sizes.values()) + reserve_bytes > budget_bytes:
        oldest = sessions.pop(0)
        shutil.rmtree(oldest)
        del sizes[oldest]
    if shutil.disk_usage(root).free < min_free_bytes:
        raise ValueError(f"visual-lock evidence: less than {min_free_bytes // 1_000_000_000} GB free under {root}")
    return root / ("session-" + uuid.uuid4().hex)


class BoundedLog:
    """Keep complete initial JSONL records; a full budget never stops tracking."""
    def __init__(self, path, max_bytes):
        self.stream = Path(path).open("x", encoding="utf-8")
        self.max_bytes, self.bytes, self.dropped = max_bytes, 0, 0

    def write(self, row):
        size = len(row.encode("utf-8"))
        if self.bytes + size > self.max_bytes:
            self.dropped += 1
            return
        self.stream.write(row)
        self.bytes += size

    def flush(self):
        self.stream.flush()

    def close(self):
        self.stream.close()

    def report(self):
        return dict(bytes=self.bytes, max_bytes=self.max_bytes, dropped=self.dropped)


class QueuedBoundedLog(BoundedLog):
    """One producer, bounded records; frame completion never waits for disk.

    Final close waits for accepted records and file closure. The ROI retirement
    protocol already waits for that acknowledgement away from streaming.
    Writer errors surface on the next write/flush/close, never as hidden faults.
    """
    def __init__(self, path, max_bytes, *, queue_size=256):
        if queue_size < 1:
            raise ValueError('evidence queue size must be positive')
        super().__init__(path, max_bytes)
        self._queue = Queue(maxsize=queue_size)
        self._closing = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._write_rows,
            name='roi-frame-evidence', daemon=True)
        self._thread.start()

    def _raise_error(self):
        if self._error is not None:
            raise OSError('frame evidence writer: ' + str(self._error)) from self._error

    def _write_rows(self):
        try:
            while True:
                try:
                    kind, value = self._queue.get(timeout=.05)
                except Empty:
                    if self._closing.is_set():
                        break
                    continue
                try:
                    if kind == 'close':
                        break
                    if self._error is None:
                        if kind == 'row':
                            self.stream.write(value)
                        else:
                            self.stream.flush()
                except Exception as exc:
                    if self._error is None:
                        self._error = exc
                finally:
                    if kind == 'flush':
                        value.set()
                    self._queue.task_done()
        finally:
            try:
                self.stream.close()
            except Exception as exc:
                if self._error is None:
                    self._error = exc

    def write(self, row):
        self._raise_error()
        if self._closing.is_set():
            raise ValueError('write to closed frame evidence')
        size = len(row.encode('utf-8'))
        if self.bytes + size > self.max_bytes:
            self.dropped += 1
            return
        try:
            self._queue.put_nowait(('row', row))
        except Full:
            self.dropped += 1
            return
        self.bytes += size

    def flush(self):
        self._raise_error()
        if self._closing.is_set():
            raise ValueError('flush of closed frame evidence')
        done = threading.Event()
        try:
            self._queue.put(('flush', done), timeout=5.)
        except Full as exc:
            raise TimeoutError('frame evidence flush queue remained full') from exc
        if not done.wait(5.):
            raise TimeoutError('frame evidence writer did not acknowledge flush')
        self._raise_error()

    def close(self):
        if not self._closing.is_set():
            self._closing.set()
            try:
                self._queue.put_nowait(('close', None))
            except Full:
                pass  # The closing flag retires the writer after its last row.
        self._thread.join(5.)
        if self._thread.is_alive():
            raise TimeoutError('frame evidence writer did not acknowledge close')
        self._raise_error()


def loss_returns_to_selection(request, result):
    return request is not None and result is not None and result.decision.state == "lost"


def recycle_lost_roi(request, result, *, close, clear_cache, prepare, notify):
    """Discard lost authority and prepare resources, without ever calling seed."""
    if not loss_returns_to_selection(request,result):
        return False
    notify(request,False,result.decision.reason)
    close()
    clear_cache()
    prepare()
    return True
