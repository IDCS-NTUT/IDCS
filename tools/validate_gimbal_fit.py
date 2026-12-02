#!/usr/bin/env python3
"""Score a frozen gimbal fit report against an independent sweep CSV.

This never fits, tunes, publishes, or opens hardware.  Rows affected by motor
limits or transport-quality faults are excluded by the same quality filter as
the fitter; their counts remain in the report so a seemingly good score cannot
hide an invalid experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np

from tools.fit_gimbal_response import (
    _axis_samples,
    _discrete_metrics,
    _metrics,
    _sequences_for,
    _simulate_discrete_sequence,
    _simulate_sequence,
    load_sweep_samples,
    with_f5_limit_geometry,
    _load_manifest,
)


REPORT_FORMAT = "idcs.gimbal_frozen_fit_validation"
REPORT_VERSION = 3

DEFAULT_MIN_SAMPLES_PER_AXIS = 200
DEFAULT_MIN_COMMAND_ABS_RAD_S = 0.45
DEFAULT_MAX_OMEGA_RMSE_RAD_S = 0.05
DEFAULT_MAX_THETA_RMSE_RAD = 0.01
DEFAULT_MAX_DIRECTION_BIAS_RAD_S = 0.02
# Omega is scored against a smoothed derivative of the measured angle (user decision 2026-11-22):
# the raw backward difference at 20 ms carries one encoder count = 0.019 rad/s of quantization, and
# its noise alone (yaw 0.061, pitch 0.041 rad/s) exceeded the 0.05 rad/s gate for any model.
DEFAULT_OMEGA_REFERENCE = "smoothed"
DEFAULT_REANCHOR_S = 1.0
SMOOTH_HALF_WINDOW = 4  # 9 samples (~180 ms at 50 Hz), local quadratic


def _smoothed_derivative(t: np.ndarray, theta: np.ndarray, half: int = SMOOTH_HALF_WINDOW) -> np.ndarray:
    """Local quadratic least-squares slope at each sample (Savitzky-Golay on actual timestamps)."""
    out = np.zeros_like(theta)
    n = theta.size
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo < 3:
            out[i] = 0.0 if n < 2 else (theta[min(n - 1, i + 1)] - theta[max(0, i - 1)]) / max(
                1e-9, t[min(n - 1, i + 1)] - t[max(0, i - 1)])
            continue
        x = t[lo:hi] - t[i]
        coeffs = np.polyfit(x, theta[lo:hi], 2)
        out[i] = coeffs[1]  # derivative at x = 0
    return out


def _continuous_runs(axis_samples: Sequence[Any]) -> list[list[Any]]:
    """Keep continuous excitation and its adjoining holds, across setting IDs."""
    runs: list[list[Any]] = []
    times = np.asarray([sample.t for sample in axis_samples])
    steps = np.diff(times)
    max_gap = 3 * np.median(steps[steps > 0]) if np.any(steps > 0) else 0
    run: list[Any] = []
    for sample in axis_samples:
        if run and not 0 < sample.t - run[-1].t <= max_gap:
            runs.append(run)
            run = []
        if sample.phase in ("chirp", "sine", "stepped_sine", "settle"):
            run.append(sample)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return [run for run in runs if any(sample.phase != "settle" for sample in run)]


def _replay_metrics(entry: Mapping[str, Any], sequences: Sequence[Sequence[Any]], *,
                    omega_reference: str, reanchor_s: float | None = None) -> dict[str, Any]:
    candidate = _selected_discrete_candidate(entry)
    parameters = entry["parameters"]
    delay_s = float(parameters.get("delay_s", 0.0))
    theta_res, omega_res, dirs, us = [], [], [], []
    for seq in sequences:
        if len(seq) < 2:
            continue
        if candidate is not None:
            sim = _simulate_discrete_sequence(seq, coeffs=candidate["coefficients"],
                                              delay_s=float(candidate.get("delay_s", delay_s)),
                                              model_name=str(entry["selected_model"]))
        else:
            params = tuple(float(parameters[name]) for name in ("a_u", "a_f", "bias"))
            sim = _simulate_sequence(seq, params=params, delay_s=delay_s)
        valid = np.isfinite(sim["theta_pred"])
        if not np.any(valid):
            continue
        t = sim["t"]
        if omega_reference == "smoothed":
            w_pred = _smoothed_derivative(t, np.where(valid, sim["theta_pred"], 0.0))
            w_meas = _smoothed_derivative(t, sim["theta_meas"])
        else:
            w_pred, w_meas = sim["omega_pred"], sim["omega_meas"]
        theta_error = sim["theta_pred"] - sim["theta_meas"]
        if reanchor_s is None:
            theta_res.append(theta_error[valid])
            directions = [x.direction for x in seq]
        else:
            # Shift only the angle origin. Preserve simulated rate and internal state.
            start = 0
            while start < len(t) and valid[start]:
                stop = max(start + 1, t.searchsorted(t[start] + reanchor_s))
                indices = np.arange(start + 1, stop)
                theta_res.append(theta_error[indices[valid[indices]]] - theta_error[start])
                start = stop
            valid[0] = False  # initialized from this measurement
            directions = np.sign(sim["u"])
        omega_res.append((w_pred - w_meas)[valid])
        dirs.append(np.asarray(directions, dtype=float)[valid])
        us.append(np.asarray(sim["u"], dtype=float)[valid])
    if not theta_res:
        empty = {"sample_count": 0, "omega_rmse": None, "theta_rmse": None, "omega_mae": None,
                 "theta_mae": None, "command_max_abs": None, "direction_omega_bias": {}}
        if reanchor_s is not None:
            empty["theta_sample_count"] = 0
        return empty
    th, om, d, u = (np.concatenate(x) for x in (theta_res, omega_res, dirs, us))
    bias = {str(int(k)): float(np.mean(om[d == k])) for k in (-1.0, 1.0) if np.any(d == k)}
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    metrics = {"sample_count": int(om.size), "omega_rmse": rms(om) if om.size else None,
               "theta_rmse": rms(th) if th.size else None,
               "omega_mae": float(np.mean(np.abs(om))) if om.size else None,
               "theta_mae": float(np.mean(np.abs(th))) if th.size else None,
               "command_max_abs": float(np.max(np.abs(u))) if u.size else None,
               "direction_omega_bias": bias}
    if reanchor_s is not None:
        metrics["theta_sample_count"] = int(th.size)
    return metrics


def _selected_discrete_candidate(entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the coefficients for the selected discrete model, if recorded."""

    selected_model = str(entry.get("selected_model", ""))
    if not (selected_model.startswith("discrete-") or selected_model == "f5-target-follower"):
        return None
    candidates = entry.get("model_comparison")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError(f"selected model {selected_model!r} has no model_comparison list")
    for candidate in candidates:
        if not isinstance(candidate, Mapping) or candidate.get("model") != selected_model:
            continue
        coefficients = candidate.get("coefficients")
        if not isinstance(coefficients, Mapping):
            raise ValueError(f"selected model {selected_model!r} has no discrete coefficients")
        return candidate
    raise ValueError(f"selected model {selected_model!r} is absent from model_comparison")


def _validation_metrics(entry: Mapping[str, Any], axis_samples: Sequence[Any]) -> dict[str, Any]:
    """Score samples with the exact transition type selected by the fitter."""

    candidate = _selected_discrete_candidate(entry)
    parameters = entry["parameters"]
    delay_s = float(parameters.get("delay_s", 0.0))
    if candidate is not None:
        return _discrete_metrics(
            axis_samples,
            coeffs=candidate["coefficients"],
            delay_s=float(candidate.get("delay_s", delay_s)),
            model_name=str(entry["selected_model"]),
        )
    params = tuple(float(parameters[name]) for name in ("a_u", "a_f", "bias"))
    return _metrics(axis_samples, params=params, delay_s=delay_s)


def _resolved(path: Path) -> Path:
    """Resolve a provenance path without requiring it to still exist."""

    return path.expanduser().resolve(strict=False)


def _metric_float(value: Any, *, fallback: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if math.isfinite(parsed) else fallback


def _axis_failures(
    *,
    axis: str,
    fit_metrics: Mapping[str, Any],
    validation_metrics: Mapping[str, Any],
    min_samples_per_axis: int,
    min_command_abs_rad_s: float,
    max_omega_rmse_rad_s: float,
    max_theta_rmse_rad: float,
    max_direction_bias_rad_s: float,
) -> list[str]:
    failures: list[str] = []
    if int(validation_metrics.get("sample_count", 0)) < min_samples_per_axis:
        failures.append(f"{axis}:insufficient_samples")
    if _metric_float(fit_metrics.get("command_max_abs"), fallback=0.0) < min_command_abs_rad_s:
        failures.append(f"{axis}:fit_command_coverage")
    if _metric_float(validation_metrics.get("command_max_abs"), fallback=0.0) < min_command_abs_rad_s:
        failures.append(f"{axis}:validation_command_coverage")
    if _metric_float(validation_metrics.get("omega_rmse"), fallback=float("inf")) > max_omega_rmse_rad_s:
        failures.append(f"{axis}:omega_rmse")
    if _metric_float(validation_metrics.get("theta_rmse"), fallback=float("inf")) > max_theta_rmse_rad:
        failures.append(f"{axis}:theta_rmse")
    direction_bias = validation_metrics.get("direction_omega_bias", {})
    if not isinstance(direction_bias, Mapping) or not direction_bias:
        failures.append(f"{axis}:missing_direction_bias")
    elif max(abs(_metric_float(value, fallback=float("inf"))) for value in direction_bias.values()) > max_direction_bias_rad_s:
        failures.append(f"{axis}:direction_bias")
    return failures


def build_validation_report(
    fit_report: Mapping[str, Any],
    *,
    fit_report_path: Path,
    validation_csv: Path,
    min_samples_per_axis: int = DEFAULT_MIN_SAMPLES_PER_AXIS,
    min_command_abs_rad_s: float = DEFAULT_MIN_COMMAND_ABS_RAD_S,
    max_omega_rmse_rad_s: float = DEFAULT_MAX_OMEGA_RMSE_RAD_S,
    max_theta_rmse_rad: float = DEFAULT_MAX_THETA_RMSE_RAD,
    max_direction_bias_rad_s: float = DEFAULT_MAX_DIRECTION_BIAS_RAD_S,
    omega_reference: str = DEFAULT_OMEGA_REFERENCE,
    axes_to_score: Sequence[str] = ("yaw", "pitch"),
    continuous: bool = False,
    reanchor_s: float = DEFAULT_REANCHOR_S,
) -> dict[str, Any]:
    samples, quality_filter = load_sweep_samples(validation_csv)
    samples = with_f5_limit_geometry(samples, _load_manifest(validation_csv.with_suffix(".json")))
    if omega_reference not in ("smoothed", "measured"):
        raise ValueError("omega_reference must be 'smoothed' or 'measured'")
    if continuous and not (math.isfinite(reanchor_s) and reanchor_s > 0):
        raise ValueError("reanchor_s must be finite and positive")
    limit_blocks = int(quality_filter.get("rejected_limit_blocked", 0))
    axes_raw = fit_report.get("axes")
    if not isinstance(axes_raw, Mapping):
        raise ValueError("fit report has no axes mapping")
    source = fit_report.get("source")
    fit_csv = source.get("csv") if isinstance(source, Mapping) else None
    independent_validation = bool(fit_csv) and _resolved(Path(str(fit_csv))) != _resolved(validation_csv)
    axes: dict[str, Any] = {}
    failures: list[str] = []
    for axis in axes_to_score:
        entry = axes_raw.get(axis)
        if not isinstance(entry, Mapping) or not isinstance(entry.get("parameters"), Mapping):
            raise ValueError(f"fit report has no usable {axis} parameters")
        parameters = entry["parameters"]
        params = tuple(float(parameters[name]) for name in ("a_u", "a_f", "bias"))
        delay_s = float(parameters.get("delay_s", 0.0))
        axis_samples = _axis_samples(samples, axis)
        fit_metrics = entry.get("train_metrics")
        if not isinstance(fit_metrics, Mapping):
            fit_metrics = {}
        if continuous:
            metrics = _replay_metrics(entry, _continuous_runs(axis_samples),
                                      omega_reference=omega_reference, reanchor_s=reanchor_s)
        elif omega_reference == "smoothed":
            sequences = _sequences_for(axis_samples, str(entry.get("selected_model", "")))
            metrics = _replay_metrics(entry, sequences, omega_reference=omega_reference)
        else:
            metrics = _validation_metrics(entry, axis_samples)
        axis_failures = _axis_failures(
            axis=axis,
            fit_metrics=fit_metrics,
            validation_metrics=metrics,
            min_samples_per_axis=min_samples_per_axis,
            min_command_abs_rad_s=min_command_abs_rad_s,
            max_omega_rmse_rad_s=max_omega_rmse_rad_s,
            max_theta_rmse_rad=max_theta_rmse_rad,
            max_direction_bias_rad_s=max_direction_bias_rad_s,
        )
        failures.extend(axis_failures)
        axes[axis] = {
            "selected_model": entry.get("selected_model"),
            "parameters": {"a_u": params[0], "a_f": params[1], "bias": params[2]},
            "delay_s": delay_s,
            "accepted_sample_count": len(axis_samples),
            "fit_command_max_abs_rad_s": _metric_float(fit_metrics.get("command_max_abs"), fallback=0.0),
            "metrics": metrics,
            "qualified": not axis_failures,
            "failures": axis_failures,
        }
    if not samples:
        failures.append("no_accepted_samples")
    if limit_blocks:
        failures.append("limit_blocked")
    if not independent_validation:
        failures.append("validation_not_independent")
    qualified = not failures
    report = {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "fit_report": str(fit_report_path),
        "validation_csv": str(validation_csv),
        "quality_filter": quality_filter,
        "acceptance": {
            "min_samples_per_axis": min_samples_per_axis,
            "min_fit_command_abs_rad_s": min_command_abs_rad_s,
            "min_validation_command_abs_rad_s": min_command_abs_rad_s,
            "max_omega_rmse_rad_s": max_omega_rmse_rad_s,
            "max_theta_rmse_rad": max_theta_rmse_rad,
            "max_abs_direction_bias_rad_s": max_direction_bias_rad_s,
            "independent_validation_required": True,
            "omega_reference": omega_reference,
            "omega_smoothing": None if omega_reference != "smoothed" else {
                "method": "local quadratic slope", "window_samples": 2 * SMOOTH_HALF_WINDOW + 1},
        },
        "qualification": {
            "qualified": qualified,
            "reason": "qualified_model_accuracy" if qualified else "not_qualified_model_accuracy",
            "failures": failures,
            "independent_validation": independent_validation,
        },
        "axes": axes,
    }
    if continuous:
        report["scoring"] = {"mode": "continuous", "angle_reanchor_s": reanchor_s}
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-report", required=True, type=Path)
    parser.add_argument("--validation-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--axes", default="yaw,pitch",
                        help="axes to score; a single-axis sweep (pitch on B alone, 2026-11-24) names its axis explicitly")
    parser.add_argument("--min-samples-per-axis", type=int, default=DEFAULT_MIN_SAMPLES_PER_AXIS)
    parser.add_argument("--min-command-abs-rad-s", type=float, default=DEFAULT_MIN_COMMAND_ABS_RAD_S)
    parser.add_argument("--max-omega-rmse-rad-s", type=float, default=DEFAULT_MAX_OMEGA_RMSE_RAD_S)
    parser.add_argument("--max-theta-rmse-rad", type=float, default=DEFAULT_MAX_THETA_RMSE_RAD)
    parser.add_argument("--max-direction-bias-rad-s", type=float, default=DEFAULT_MAX_DIRECTION_BIAS_RAD_S)
    parser.add_argument("--omega-reference", choices=("smoothed", "measured"), default=DEFAULT_OMEGA_REFERENCE,
                        help="score omega against a smoothed angle derivative (default) or the raw difference")
    parser.add_argument("--continuous", action="store_true", help="score complete chirp and sine runs")
    parser.add_argument("--reanchor-s", type=float, default=DEFAULT_REANCHOR_S,
                        help="angle re-anchor interval in seconds for continuous scoring (default: 1)")
    args = parser.parse_args(argv)
    fit_report = json.loads(args.fit_report.read_text(encoding="utf-8"))
    if not isinstance(fit_report, Mapping):
        raise SystemExit("fit report must be a JSON object")
    report = build_validation_report(
        fit_report,
        fit_report_path=args.fit_report,
        validation_csv=args.validation_csv,
        min_samples_per_axis=args.min_samples_per_axis,
        min_command_abs_rad_s=args.min_command_abs_rad_s,
        max_omega_rmse_rad_s=args.max_omega_rmse_rad_s,
        max_theta_rmse_rad=args.max_theta_rmse_rad,
        max_direction_bias_rad_s=args.max_direction_bias_rad_s,
        omega_reference=args.omega_reference,
        axes_to_score=tuple(a for a in args.axes.split(",") if a in ("yaw", "pitch")),
        continuous=args.continuous,
        reanchor_s=args.reanchor_s,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "qualification": report["qualification"], "quality_filter": report["quality_filter"],
                      "axes": {axis: values["metrics"] for axis, values in report["axes"].items()}},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
