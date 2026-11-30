"""Read-only: average the stage IMU for --seconds from the motion owner's IMU stream and print the gravity tilt
(pitch-up, ImuMount convention) next to the motor pitch the bridge reports. Run on the Jetson from a release tree."""
import argparse, json, math, sys, time
sys.path.insert(0, '.')
import zmq
from common.gimbal.slip_monitor import ImuMount, imu_pitch_up_rad

ap = argparse.ArgumentParser(); ap.add_argument('--seconds', type=float, default=2.0)
ap.add_argument('--imu', default='tcp://127.0.0.1:25579'); a = ap.parse_args()
c = zmq.Context(); s = c.socket(zmq.SUB); s.setsockopt_string(zmq.SUBSCRIBE, ''); s.connect(a.imu)
acc = []; end = time.monotonic() + a.seconds + 0.5
while time.monotonic() < end:
    if s.poll(200):
        m = json.loads(s.recv()); acc.append(m['acc'])
if not acc:
    print(json.dumps(dict(error='no IMU samples'))); raise SystemExit(1)
mean = [sum(v[i] for v in acc) / len(acc) for i in range(3)]
tilt = imu_pitch_up_rad(*mean, ImuMount())
print(json.dumps(dict(samples=len(acc), acc_g=[round(x, 4) for x in mean], imu_pitch_up_rad=round(tilt, 4),
                      imu_pitch_up_deg=round(math.degrees(tilt), 2))))
