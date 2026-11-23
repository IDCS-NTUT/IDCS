#!/usr/bin/env python3
"""Frequency-domain view of the gimbal loop: model, measured plant response, measured closed-loop points.

1. Model: the F5 target follower (rate u -> angle) linearised without its speed cap,
       P(s) = (1 + L s) / (s (tau s + 1)),   L = F5 lead, tau = fitted lag,
   and the P-only open loop  G(s) = Kp e^{-sT} P(s)  with T the measured scene->decision latency;
   gain/phase margins per Kp. Feedforward is approximated as an ideal delayed target-rate feed-forward
   (scale f): closed loop  R->Theta = P e^{-sT} (Kp + f s) / (1 + Kp P e^{-sT}).
2. Measured plant response (sysid runs): empirical transfer function angle/requested-rate by Welch
   cross-spectra on 50 Hz-resampled data, with coherence (trust where coherence is high).
3. Measured closed loop (hardware gain sweep): amplitude ratio and phase of angle vs target at each
   sine scenario's frequency, per gain / feedforward setting.
Writes one JSON for the report page. Offline only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import signal

SINES = {"sine_0p06_3s": (0.06, 1 / 3.0), "sine_0p03_1p5s": (0.03, 1 / 1.5),
         "sine_0p2_2s": (0.2, 1 / 2.0), "sine_0p1_1s": (0.1, 1.0)}


def plant(s, tau, lead):
    return (1 + lead * s) / (s * (tau * s + 1))


def margins(freqs, G):
    mag, ph = np.abs(G), np.unwrap(np.angle(G))
    out = {}
    i = np.where(np.diff(np.sign(mag - 1.0)))[0]
    if i.size:
        k = i[0]; f = np.interp(1.0, [mag[k + 1], mag[k]], [freqs[k + 1], freqs[k]])
        out["gain_crossover_hz"] = float(f)
        out["phase_margin_deg"] = float(180 + math.degrees(np.interp(f, freqs, ph)))
    j = np.where(np.diff(np.sign(ph + math.pi)))[0]
    if j.size:
        k = j[0]; f = np.interp(-math.pi, [ph[k + 1], ph[k]], [freqs[k + 1], freqs[k]])
        out["phase_crossover_hz"] = float(f)
        out["gain_margin_db"] = float(-20 * math.log10(np.interp(f, freqs, mag)))
    return out


def etfe(files, fs=50.0, nperseg=256):
    """Average Welch spectra over runs; u = requested rate, y = angle."""
    Puu = Pyu = Pyy = None; n = 0
    for f in files:
        r = list(csv.DictReader(open(f)))
        t = np.array([float(x["elapsed_s"]) for x in r]); u = np.array([float(x["cmd_rate_rad_s"]) for x in r])
        y = np.array([float(x["angle_rad"]) for x in r])
        tg = np.arange(t[0], t[-1], 1 / fs)
        ug = np.interp(tg, t, u); yg = signal.detrend(np.interp(tg, t, y))
        if len(tg) < nperseg:
            continue
        fr, a = signal.csd(ug, ug, fs=fs, nperseg=nperseg); _, b = signal.csd(ug, yg, fs=fs, nperseg=nperseg)
        _, c = signal.csd(yg, yg, fs=fs, nperseg=nperseg)
        Puu, Pyu, Pyy = (a, b, c) if Puu is None else (Puu + a, Pyu + b, Pyy + c); n += 1
    H = Pyu / Puu; coh = np.abs(Pyu) ** 2 / (Puu.real * Pyy.real)
    keep = fr > 0
    return dict(freq_hz=fr[keep].tolist(), mag=np.abs(H[keep]).tolist(),
                phase_deg=np.degrees(np.unwrap(np.angle(H[keep]))).tolist(), coherence=coh[keep].real.tolist(), runs=n)


def sine_points(run_dir):
    """Closed-loop angle/target at each sine scenario frequency, per setting (all repeats)."""
    out = []
    for f in sorted(glob.glob(str(Path(run_dir) / "*.json"))):
        name = Path(f).name
        sc = next((k for k in SINES if name.endswith(k + ".json")), None)
        if sc is None or name == "runs.jsonl":
            continue
        tr = json.load(open(f))
        t = np.array([p[0] for p in tr]); target = np.array([p[1] for p in tr]); ang = np.array([p[2] for p in tr])
        amp, fq = SINES[sc]; w = 2 * math.pi * fq
        m = t > 1.0 / fq * 0.5                              # skip the first half period (transient)
        X = np.column_stack([np.sin(w * t[m]), np.cos(w * t[m]), np.ones(m.sum())])
        ct, *_ = np.linalg.lstsq(X, target[m], rcond=None); ca, *_ = np.linalg.lstsq(X, ang[m], rcond=None)
        zt, za = complex(ct[0], ct[1]), complex(ca[0], ca[1])
        ratio = za / zt
        parts = name[:-5].split("_")
        out.append(dict(file=name, scenario=sc, freq_hz=fq, kp=float(parts[1][2:]), ff=parts[3:6],
                        mag=abs(ratio), phase_deg=math.degrees(math.atan2(ratio.imag, ratio.real))))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fit-report", type=Path, required=True)
    p.add_argument("--sysid", type=Path, required=True, help="directory with the sysid CSVs")
    p.add_argument("--gains", type=Path, required=True, help="hardware gain sweep directory (yaw/, pitch/)")
    p.add_argument("--latency-ms", type=float, default=60.0, help="scene -> decision (measured p50 ~60)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    fit = json.load(open(a.fit_report))
    freqs = np.geomspace(0.02, 25, 600); s = 2j * math.pi * freqs; T = a.latency_ms / 1000.0
    report = dict(latency_ms=a.latency_ms, axes={})
    files = {"yaw": sorted(glob.glob(str(a.sysid / "yaw-*slew2*.csv"))),
             "pitch": sorted(glob.glob(str(a.sysid / "pitchB-*.csv")))}
    for axis in ("yaw", "pitch"):
        c = next(x for x in fit["axes"][axis]["model_comparison"] if x["model"] == "f5-target-follower")["coefficients"]
        P = plant(s, c["tau_s"], c["lead_s"])
        loops = {}
        for kp in (2, 3, 4, 6, 9):
            G = kp * np.exp(-s * T) * P
            cl = {f"ff{fs}": (P * np.exp(-s * T) * (kp + fs * s) / (1 + G)) for fs in (0.0, 0.5, 1.0)}
            loops[str(kp)] = dict(open_mag=np.abs(G).tolist(), open_phase_deg=np.degrees(np.unwrap(np.angle(G))).tolist(),
                                  open_re=G.real.tolist(), open_im=G.imag.tolist(), margins=margins(freqs, G),
                                  closed={k: dict(mag=np.abs(v).tolist(),
                                                  phase_deg=np.degrees(np.unwrap(np.angle(v))).tolist())
                                          for k, v in cl.items()})
        report["axes"][axis] = dict(
            model=dict(tau_s=c["tau_s"], lead_s=c["lead_s"], speed_scale=c["speed_scale"]),
            freq_hz=freqs.tolist(), plant_mag=np.abs(P).tolist(),
            plant_phase_deg=np.degrees(np.unwrap(np.angle(P))).tolist(), loops=loops,
            measured_plant=etfe(files[axis]) if files[axis] else None, sysid_files=[Path(f).name for f in files[axis]],
            closed_points=sine_points(a.gains / axis) if (a.gains / axis).is_dir() else [])
    a.output.write_text(json.dumps(report))
    for axis, d in report["axes"].items():
        print(axis, "tau %.0f ms" % (d["model"]["tau_s"] * 1e3), "| margins:",
              {k: {m: round(v, 2) for m, v in l["margins"].items()} for k, l in d["loops"].items()},
              "| sine points:", len(d["closed_points"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
