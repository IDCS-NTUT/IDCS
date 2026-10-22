"""Reject a runtime launch when the same Python module already owns a process."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable, Sequence


def python_module(argv: Sequence[str]) -> str | None:
    """Python's actual module, never a nested command in module arguments.

    Project interpreters are python/python3/PyPy (including venv and Windows
    names). Stop at script/-c/-- or the first -m; waiting guards and systemd-run
    argv may describe a child but are not that child's owner.
    """
    if not argv:return None
    executable=argv[0].replace('\\','/').rsplit('/',1)[-1].lower()
    if not re.fullmatch(r'(?:pythonw?|pypy)(?:\d+(?:\.\d+)*)?(?:_d)?(?:\.exe)?',executable):return None
    index=1
    while index<len(argv):
        value=argv[index]
        if value=='-m':return argv[index+1] if index+1<len(argv) else None
        if value in ('-c','--') or not value.startswith('-'):return None
        if value in ('-W','-X','--check-hash-based-pycs'):index+=2;continue
        if value.startswith(('-W','-X','--check-hash-based-pycs=')):index+=1;continue
        if len(value)>1 and all(char in 'bBdEiIOPqRsSuvx' for char in value[1:]):index+=1;continue
        return None
    return None


def command_runs_module(argv: Sequence[str], module: str) -> bool:
    return python_module(argv)==module


def iter_process_commands(proc_root: Path = Path("/proc")) -> Iterable[tuple[int, list[str]]]:
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        argv = [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]
        if argv:
            yield pid, argv


def find_module_owners(
    modules: Sequence[str], *, proc_root: Path = Path("/proc"), self_pid: int | None = None
) -> list[dict[str, object]]:
    own_pid = os.getpid() if self_pid is None else self_pid
    owners: list[dict[str, object]] = []
    for pid, argv in iter_process_commands(proc_root):
        if pid == own_pid:
            continue
        matched = [module for module in modules if command_runs_module(argv, module)]
        if matched:
            owners.append({"pid": pid, "modules": matched, "argv": argv})
    return owners


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", action="append", required=True)
    parser.add_argument("--proc-root", type=Path, default=Path("/proc"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    owners = find_module_owners(args.module, proc_root=args.proc_root)
    result = {"modules": args.module, "owners": owners, "safe_to_start": not owners}
    print(json.dumps(result, separators=(",", ":")))
    return 1 if owners else 0


if __name__ == "__main__":
    raise SystemExit(main())
