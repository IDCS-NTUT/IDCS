"""Write the selected stage contact models of a stage-plant study as a SIM config overlay.

    python -m tools.export_sim_stage_params <study>/summary.json --out configs/sim/stage_contact.yaml [--axes yaw,pitch]

The overlay sets ``resident_hil.tuning.sim_stage_{axis}_contact`` (jetson.motion.stage_plant.ContactAxis), which
replaces that axis's legacy play/lag stage model in the software SIM and the SIM HIL render. Only contact models are
exported. The fitted static gap offset and per-recording initial fractions are measurement nuisances, not plant, and are
left out: the SIM stage starts at rest at the gap centre (a load then settles it on a flank).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jetson.motion.stage_plant import CONTACT_KEYS


def contact_params(summary: dict, axis: str) -> dict:
    selected = summary["axes"][axis]["selection"]["selected"]
    values = selected["values"]
    if not values.get("contact"):
        raise ValueError(f"{axis}: the selected model ({selected.get('model')}) is not a contact model")
    return {k: float(values[k]) for k in CONTACT_KEYS if k in values}


def overlay(summary: dict, axes, source: str) -> str:
    lines = [f"# SIM camera-stage contact models, exported from {source}",
             "# (tools/export_sim_stage_params.py; do not edit by hand). Load after configs/base.",
             "resident_hil:", "  tuning:"]
    for axis in axes:
        model = summary["axes"][axis]["selection"]["selected"].get("model", "")
        lines.append(f"    sim_stage_{axis}_contact:   # {model}")
        lines += [f"      {k}: {v:.6g}" for k, v in contact_params(summary, axis).items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("summary", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--axes", default="yaw,pitch")
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text())
    args.out.write_text(overlay(summary, [a for a in args.axes.split(",") if a], str(args.summary)))
    print(args.out)


if __name__ == "__main__":
    main()
