"""Camera latency against the pitch-stage gyro (bench tool; analysis in common/imu_latency.py).

Needs: perception stopped (this tool opens the camera itself), the resident stack not owning the RS485
bus, yaw enabled, the user's motion authorization, a textured scene in view (not a blank wall).

Sequence: open camera (nvarguscamerasrc, the perception sensor mode; per-frame Argus start-of-frame
stamp on CLOCK_MONOTONIC + arrival time) and the gyro FIFO (500 Hz, DLPF 184 Hz; registers restored
afterwards) -> settle -> --moves alternating yaw F5 moves of +-step at --rpm -> stop -> analyse.
Image shift between consecutive frames by phase correlation on a 640x360 grey image (sub-pixel
bias up to ~0.2 px on fractional shifts; it averages out over the hundreds of frames fitted). Results:
  delay vs start-of-frame stamp:  image content time = SOF stamp - d   (what the pipeline calls capture)
  delay vs arrival in software:   image content time = arrival - d     (what the controller experiences)
  command -> load motion delay:   F5 write to gyro onset
The gyro's DLPF group delay is removed from its sample times before fitting. Everything raw is saved
(exclusive create) next to the JSON summary. Guards: yaw travel within 2 x step of the start; any
exception sends F7 to yaw.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from common.imu_latency import command_to_motion, fit_delay_any_axis  # noqa: E402

YAW = 1
CPR = 16384


def image_shifts(frames: list[np.ndarray]) -> np.ndarray:
    """Per-frame (dx, dy) pixel shift from the previous frame (phase correlation, Hanning window)."""
    import cv2
    out = np.zeros((len(frames), 2))
    if not frames:
        return out
    win = cv2.createHanningWindow(frames[0].shape[::-1], cv2.CV_32F)
    prev = frames[0].astype(np.float32)
    for i in range(1, len(frames)):
        cur = frames[i].astype(np.float32)
        (dx, dy), _response = cv2.phaseCorrelate(prev, cur, win)
        out[i] = (dx, dy); prev = cur
    return out


class Camera:
    def __init__(self, sensor_id, sensor_mode, width, height, fps, out_w=640, out_h=360):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        from jetson.deepstream.argus_sensor_meta import ArgusSensorMetaReader, SensorFrameIndex
        Gst.init(None)
        self.Gst = Gst
        self.pipe = Gst.parse_launch(
            f'nvarguscamerasrc name=camera sensor-id={sensor_id} sensor-mode={sensor_mode} ! '
            f'video/x-raw(memory:NVMM),width={width},height={height},framerate={fps}/1,format=NV12 ! '
            f'nvvidconv ! video/x-raw,format=GRAY8,width={out_w},height={out_h} ! '
            'appsink name=sink emit-signals=true max-buffers=8 drop=false sync=false')
        self.meta, self.index = ArgusSensorMetaReader(0), SensorFrameIndex(512)  # raw stamp: this tool measures the offset
        self.frames, self.rows = [], []   # rows: (arrival_ns, sof_ns or -1, pts)
        self.w, self.h = out_w, out_h
        pad = self.pipe.get_by_name('camera').get_static_pad('src')
        pad.add_probe(Gst.PadProbeType.BUFFER, self._on_camera)
        self.pipe.get_by_name('sink').connect('new-sample', self._on_sample)

    def _on_camera(self, _pad, info):
        buf = info.get_buffer()
        self.index.record(buf.pts, self.meta.read(buf))
        return self.Gst.PadProbeReturn.OK

    def _on_sample(self, sink):
        arrival = time.monotonic_ns()
        sample = sink.emit('pull-sample'); buf = sample.get_buffer()
        ok, info = buf.map(self.Gst.MapFlags.READ)
        if ok:
            try:
                img = np.frombuffer(info.data, np.uint8, count=self.w * self.h).reshape(self.h, self.w).copy()
            finally:
                buf.unmap(info)
            sof = self.index.pop(buf.pts)
            self.frames.append(img); self.rows.append((arrival, sof.start_ns if sof else -1, buf.pts))
        return self.Gst.FlowReturn.OK

    def start(self):
        if self.pipe.set_state(self.Gst.State.PLAYING) == self.Gst.StateChangeReturn.FAILURE:
            raise RuntimeError('camera pipeline failed to start (is perception still holding the camera?)')

    def stop(self):
        self.pipe.set_state(self.Gst.State.NULL)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--moves', type=int, default=20); p.add_argument('--step-deg', type=float, default=4.0)
    p.add_argument('--rpm', type=int, default=10); p.add_argument('--acc', type=int, default=50)
    p.add_argument('--pause-s', type=float, default=0.5)
    p.add_argument('--sensor-id', type=int, default=0); p.add_argument('--sensor-mode', type=int, default=4)
    p.add_argument('--width', type=int, default=1280); p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, default=60); p.add_argument('--gyro-hz', type=int, default=500)
    p.add_argument('--out', type=Path, required=True, help='output directory (must not exist)')
    a = p.parse_args(argv)
    assert 0 < a.step_deg <= 10 and 1 <= a.rpm <= 20 and 0 < a.acc <= 255 and 1 <= a.moves <= 100
    a.out.mkdir(parents=True, exist_ok=False)
    from jetson.motion.imu_sampler import Mpu9255Fifo
    from jetson.tools.f5_response_sweep import Bus

    bus = Bus(a.port, a.baud)
    if bus.read(YAW, 0x3A, 1)[0] != 1:
        raise SystemExit('yaw not enabled')
    start = bus.counts(YAW); step = round(a.step_deg / 360 * CPR); guard = 2 * step
    cam = Camera(a.sensor_id, a.sensor_mode, a.width, a.height, a.fps)
    fifo = Mpu9255Fifo(rate_hz=a.gyro_hz); gyro = []; stop = threading.Event(); commands = []; ok = True; reason = None

    def gyro_loop():
        while not stop.is_set():
            gyro.extend(fifo.read_burst()); time.sleep(0.005)

    thread = threading.Thread(target=gyro_loop, daemon=True)
    try:
        cam.start(); thread.start(); time.sleep(1.5)   # camera auto-exposure + still baseline
        for i in range(a.moves):
            target = start + (step if i % 2 == 0 else 0)
            commands.append(time.monotonic_ns()); bus.f5(YAW, a.rpm, a.acc, target)
            t_end = time.monotonic() + 3 * abs(step) / CPR * 60 / a.rpm + 2
            while True:
                c = bus.counts(YAW)
                if abs(c - start) > guard:
                    raise RuntimeError(f'yaw outside guard: {c - start} counts')
                if abs(c - target) <= 15 and bus.read(YAW, 0xF1, 1)[0] == 1:
                    break
                if time.monotonic() > t_end:
                    raise RuntimeError('yaw move timeout')
                time.sleep(0.01)
            time.sleep(a.pause_s)
        time.sleep(0.5)
    except Exception as exc:  # noqa: BLE001
        ok, reason = False, repr(exc)
        try: bus.stop(YAW)
        except Exception: pass
    finally:
        stop.set(); thread.join(1.0); cam.stop(); fifo.close()

    g = np.asarray(gyro, float)
    rows = np.asarray(cam.rows, float) if cam.rows else np.zeros((0, 3))
    shifts = image_shifts(cam.frames)
    np.savez(a.out / 'raw.npz', gyro=g, frame_rows=rows, shifts=shifts, commands_ns=np.asarray(commands))
    summary = dict(ok=ok, reason=reason, args={k: str(v) for k, v in vars(a).items()}, frames=len(cam.frames),
                   gyro_samples=len(g), gyro_overflows=fifo.overflows, gyro_group_delay_s=fifo.group_delay_s,
                   frames_without_sof=int(np.sum(rows[:, 1] < 0)) if len(rows) else 0)
    if ok and len(g) > 100 and len(rows) > 30:
        gt = (g[:, 0] - fifo.group_delay_s * 1e9) / 1e9   # sample time of the motion, not of the filter output
        for name, col in (('sof', 1), ('arrival', 0)):
            good = rows[:, col] > 0
            fit = fit_delay_any_axis(gt, g[:, 1:4], rows[good, col] / 1e9, shifts[good, 0])
            summary[f'delay_vs_{name}_ms'] = round(fit.delay_s * 1e3, 2)
            summary[f'fit_vs_{name}'] = dict(axis=fit.axis, sign=fit.sign, px_per_rad=round(fit.scale, 1),
                                             explained=round(fit.explained, 4), residual_px=round(fit.residual_rms, 3))
        axis = summary['fit_vs_sof']['axis']
        c2m = command_to_motion(np.asarray(commands) / 1e9, gt, g[:, 1 + axis])
        summary['command_to_motion_ms'] = dict(median=round(float(np.median(c2m)) * 1e3, 1) if c2m else None,
                                               n=len(c2m), all=[round(x * 1e3, 1) for x in c2m])
        good = rows[:, 1] > 0
        summary['arrival_minus_sof_ms'] = dict(
            median=round(float(np.median(rows[good, 0] - rows[good, 1])) / 1e6, 2) if good.any() else None)
    with open(a.out / 'summary.json', 'x') as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
