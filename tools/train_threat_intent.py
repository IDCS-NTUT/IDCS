#!/usr/bin/env python3
"""Train and score the per-track intent model (jetson.threat_intent) on simulated behaviours.

    python tools/train_threat_intent.py --output assets/models/threat_intent/threat_intent.npz \
        --report artifacts/threat_intent/<date>/report.json

Training, validation and test tracks come from independent seeds of
tools/threat_intent_sim.py. The report compares, on the test tracks, the
deployed rules, rules + closest-approach rule, the model alone, and
rules OR model (the model may only escalate).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jetson.threat_intent import FEATURE_SIZE, INTENT_CLASSES, ThreatIntentModel, track_features  # noqa: E402
from tools import threat_intent_sim as sim  # noqa: E402


def _examples(args):
    n, seed, stride_s, profile = args
    tracks = sim.make_dataset(n, seed, profile)
    xs, ys = [], []
    for tr in tracks:
        next_t = -1.0
        for k, o in enumerate(tr.observations):
            if o.time_s + 1e-9 < next_t:
                continue
            next_t = o.time_s + stride_s
            f = track_features(tr.observations[: k + 1], camera_height_m=sim.CAMERA_HEIGHT_M)
            if f is not None:
                xs.append(f)
                ys.append(tr.intent)
    return np.array(xs, np.float32), np.array(ys, np.int64)


def build(n_tracks, seed, stride_s, workers, profile="nominal"):
    chunk = max(1, n_tracks // workers)
    jobs = [(chunk, seed * 1000 + i, stride_s, profile) for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_examples, jobs))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def train(x, y, xv, yv, *, hidden, epochs, seed, threads):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    mean, std = x.mean(0), x.std(0) + 1e-3
    tx, ty = torch.tensor((x - mean) / std), torch.tensor(y)
    vx, vy = torch.tensor((xv - mean) / std), torch.tensor(yv)
    sizes = [FEATURE_SIZE, *hidden, len(INTENT_CLASSES)]
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1])
    counts = np.bincount(y, minlength=len(INTENT_CLASSES)).astype(np.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (len(counts) * counts)))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, history = 1e9, None, []
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(tx))
        for i in range(0, len(tx), 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad()
            loss = loss_fn(net(tx[idx]), ty[idx])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            out = net(vx)
            vloss = float(loss_fn(out, vy))
            acc = float((out.argmax(1) == vy).float().mean())
        history.append(dict(epoch=epoch, val_loss=round(vloss, 4), val_acc=round(acc, 4)))
        if vloss < best:
            best = vloss
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    weights = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    for i, m in enumerate(linear):
        weights[f"w{i}"] = m.weight.detach().numpy().T.astype(np.float32)
        weights[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    return weights, history


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--train-tracks", type=int, default=12000)
    p.add_argument("--val-tracks", type=int, default=1200)
    p.add_argument("--test-tracks", type=int, default=1200)
    p.add_argument("--stride-s", type=float, default=0.3)
    p.add_argument("--hidden", default="64,64")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--profile", default="nominal", help="training/validation world (tools/threat_intent_sim.py PROFILES)")
    a = p.parse_args(argv)
    t0 = time.time()
    x, y = build(a.train_tracks, 11, a.stride_s, a.workers, a.profile)
    xv, yv = build(a.val_tracks, 12, a.stride_s, a.workers, a.profile)
    print(f"examples train {len(x)} val {len(xv)} ({time.time() - t0:.0f} s)", flush=True)
    weights, history = train(x, y, xv, yv, hidden=[int(v) for v in a.hidden.split(",")],
                             epochs=a.epochs, seed=a.seed, threads=a.threads)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, **weights)
    model = ThreatIntentModel.load(a.output)
    print(f"trained ({time.time() - t0:.0f} s); last {history[-1]}", flush=True)

    tracks = sim.make_dataset(a.test_tracks, 5)
    classify = sim.rule_classifier()
    decisions = [sim.evaluate_track(tr, classify, model) for tr in tracks]
    deciders = dict(sim.RULE_DECIDERS, **sim.model_deciders())
    report = dict(
        params=int(sum(v.size for k, v in weights.items() if k[0] in "wb")),
        examples=dict(train=int(len(x)), val=int(len(xv))),
        class_counts=np.bincount(y, minlength=3).tolist(),
        history=history,
        test_tracks=a.test_tracks,
        train_profile=a.profile,
        scores=sim.score(tracks, decisions, deciders),
    )
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["scores"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
