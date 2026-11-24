"""Smoothness from the IMU: gyro ripple during steady moves, wobble during holds (per step window)."""
import json, math, statistics, sys
imu = [json.loads(l) for l in open(sys.argv[1])]; steps = [json.loads(l) for l in open(sys.argv[2]) if '"step"' in l]
# align: pcseq t is relative to its own t0; use the wall clock of the step file's first line is not stored -> pass offset
t0 = float(sys.argv[3])  # wall time of pcseq start
marks = [(t0 + s['t'], s['step']) for s in steps]
marks.append((marks[-1][0] + 2, 'end'))
def window(a, b): return [m for m in imu if a + 0.4 <= m['wall'] <= b - 0.2]  # skip ramps
for (a, name), (b, _) in zip(marks, marks[1:]):
    if not any(k in name for k in ('steady', 'hold')): continue
    w = window(a, b)
    if len(w) < 20: print(f'{name:16s} n={len(w)} (too few)'); continue
    g = list(zip(*[m['gyro'] for m in w]))
    ax = max(range(3), key=lambda i: abs(statistics.mean(g[i])) + statistics.pstdev(g[i]))
    v = g[ax]; mean = statistics.mean(v); sd = statistics.pstdev(v)
    # dominant ripple frequency via zero crossings of the de-meaned signal
    zc = sum(1 for x, y in zip(v, v[1:]) if (x - mean) * (y - mean) < 0); dur = w[-1]['wall'] - w[0]['wall']
    acc = [m['acc'] for m in w]; tilt = [math.degrees(math.atan2(a_[0], math.hypot(a_[1], a_[2]))) for a_ in acc]
    print(f'{name:16s} gyro axis {ax} mean {mean:+.3f} rad/s  ripple sd {sd:.3f} ({(sd/abs(mean)*100 if abs(mean)>0.05 else float("nan")):.0f}%)  '
          f'~{zc/2/dur:.1f} Hz | tilt p-p {max(tilt)-min(tilt):.2f} deg  n={len(w)}')
