"""Show and check the resident HIL timing limits and tuning (common/hil_timing.py).

    python3 tools/hil_timing.py check [--config configs/base] [--config-extra ...] [--bus-ms 3.0]

Prints every limit and tuning value as loaded from the configuration and the budget table (renewals per
permit, worst feedback age on the measured bus, command validity against the controller cadence, ...).
Exit status 1 if any budget row fails. The grant drafter runs the same check before writing a grant.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("check",))
    p.add_argument("--config", default="configs/base")
    p.add_argument("--config-extra", default="")
    p.add_argument("--bus-ms", type=float, default=3.0, help="measured RS485 read round trip (2026-11-23: 3.0)")
    a = p.parse_args(argv)
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    lim, tun = hil_timing.configure(load_config_bundle(resolve_config_paths(a.config, a.config_extra)).mutable_copy())
    print("limits (bound into every grant):")
    for k, v in asdict(lim).items():
        print(f"  {k:24s} {v}")
    print("tuning:")
    for k, v in asdict(tun).items():
        print(f"  {k:24s} {v}")
    rows = hil_timing.check_budget(bus_ms=a.bus_ms)
    print(f"budget (bus {a.bus_ms} ms per read):")
    for r in rows:
        print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['check']:44s} {r['value']:>8} vs {r['limit']:<8} {r['note']}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
