"""Size-bounded diagnostic sinks; native logging is drained outside the GIL."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

# Leave an extra GiB above the operational 8 GiB floor for in-flight writes.
MIN_FREE_BYTES = 9 * 1024**3


class RotatingDiagnostic:
    """Hard cap including the active file; latch off on low space or I/O failure."""

    def __init__(self, path, *, max_bytes=64 * 1024**2, files=4,
                 min_free_bytes=MIN_FREE_BYTES, disk_usage=shutil.disk_usage):
        if max_bytes < 1 or files < 1:
            raise ValueError("diagnostic limits must be positive")
        self.path = Path(path)
        self.max_bytes, self.files = max_bytes, files
        self.min_free_bytes, self.disk_usage = min_free_bytes, disk_usage
        self.disabled = False
        self.dropped_bytes = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: bytes, *, whole_record=False):
        if self.disabled:
            self.dropped_bytes += len(payload)
            return False
        try:
            if self.disk_usage(self.path.parent).free < self.min_free_bytes:
                self.disabled = True
            elif whole_record and len(payload) > self.max_bytes:
                self.dropped_bytes += len(payload)
                return False
            else:
                while payload:
                    size = self.path.stat().st_size if self.path.exists() else 0
                    if size >= self.max_bytes or (whole_record and size + len(payload) > self.max_bytes):
                        if self.files == 1:
                            self.path.unlink(missing_ok=True)
                        else:
                            for n in range(self.files - 1, 0, -1):
                                source = self.path if n == 1 else Path(str(self.path) + f".{n - 1}")
                                if source.exists():
                                    os.replace(source, Path(str(self.path) + f".{n}"))
                        size = 0
                    chunk = payload[:self.max_bytes - size]
                    with self.path.open("ab", buffering=0) as stream:
                        if stream.write(chunk) != len(chunk):
                            raise OSError("short diagnostic write")
                    payload = payload[len(chunk):]
                return True
        except OSError:
            self.disabled = True
        self.dropped_bytes += len(payload)
        return False


def drain(fd, sink):
    """Keep consuming even after logging is disabled; never fill disk on errors."""
    try:
        while chunk := os.read(fd, 64 * 1024):
            sink.write(chunk)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--path", type=Path, required=True)
    args = parser.parse_args()
    drain(args.fd, RotatingDiagnostic(args.path))


if __name__ == "__main__":
    main()
