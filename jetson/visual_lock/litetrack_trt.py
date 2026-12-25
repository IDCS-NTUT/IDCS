# Vendored from deployments/litetrack-trt-20261202/trt_litetrack.py; only change: TrtLiteTrack._patch hook (numpy path stays
# the default; litetrack_backend.GpuLiteTrack overrides it). Imports torch+tensorrt: import lazily.
"""Standalone TensorRT FP16 LiteTrack runner & benchmark for Jetson Orin.

Zero timm/einops dependency: uses tensorrt + torch CUDA + cv2 + numpy only.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _sample_target(im: np.ndarray, target_bb, search_area_factor: float, output_sz: int):
    x, y, w, h = [float(v) for v in target_bb]
    crop_sz = math.ceil(math.sqrt(max(1.0, w * h)) * search_area_factor)
    if crop_sz < 1:
        raise ValueError("Too small bounding box.")
    x1 = round(x + 0.5 * w - crop_sz * 0.5)
    x2 = x1 + crop_sz
    y1 = round(y + 0.5 * h - crop_sz * 0.5)
    y2 = y1 + crop_sz

    x1_pad = max(0, -x1)
    x2_pad = max(x2 - im.shape[1] + 1, 0)
    y1_pad = max(0, -y1)
    y2_pad = max(y2 - im.shape[0] + 1, 0)

    crop = im[y1 + y1_pad : y2 - y2_pad, x1 + x1_pad : x2 - x2_pad, :]
    crop_pad = cv2.copyMakeBorder(crop, y1_pad, y2_pad, x1_pad, x2_pad, cv2.BORDER_CONSTANT)
    resize_factor = output_sz / crop_sz
    resized = cv2.resize(crop_pad, (output_sz, output_sz))
    return resized, resize_factor


def _preprocess(img_rgb_u8: np.ndarray) -> torch.Tensor:
    arr = np.ascontiguousarray(img_rgb_u8.transpose(2, 0, 1)[None, ...], dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr).cuda(non_blocking=False)


def _hann2d(sz: int) -> np.ndarray:
    w1d = np.hanning(sz + 2)[1:-1].astype(np.float32)
    return np.outer(w1d, w1d)[None, None, :, :]


def _clip_box(box, h: int, w: int, margin: int = 10):
    x1, y1, bw, bh = box
    x2, y2 = x1 + bw, y1 + bh
    x1 = min(max(0.0, x1), w - margin)
    x2 = min(max(margin, x2), w)
    y1 = min(max(0.0, y1), h - margin)
    y2 = min(max(margin, y2), h)
    return [x1, y1, max(margin, x2 - x1), max(margin, y2 - y1)]


class _TrtRunner:
    def __init__(self, engine_path: Path):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine: {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.current_stream()
        self.inputs = []
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            torch_dtype = torch.float16 if dtype == np.float16 else torch.float32
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                buf = torch.empty(shape, dtype=torch_dtype, device="cuda")
                self.outputs[name] = buf
                self.ctx.set_tensor_address(name, buf.data_ptr())

    def run(self, feed: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for name in self.inputs:
            t = feed[name].contiguous()
            self.ctx.set_tensor_address(name, t.data_ptr())
        ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        self.stream.synchronize()
        return self.outputs


class TrtLiteTrack:
    def __init__(self, engine_dir: Path, variant: str = "b4"):
        self.tmpl = _TrtRunner(engine_dir / f"litetrack_{variant}_template_fp16.engine")
        self.trk = _TrtRunner(engine_dir / f"litetrack_{variant}_track_fp16.engine")
        self.template_factor = 2.0
        self.template_size = 128
        self.search_factor = 4.0
        self.search_size = 256
        self.feat_sz = 16
        self.output_window = _hann2d(self.feat_sz)
        self.z_feat = None
        self.state = None

    def _patch(self, frame, bbox, factor, size):
        """(normalized (1,3,size,size) CUDA float tensor, resize_factor) for a crop around bbox."""
        patch, resize_factor = _sample_target(frame, bbox, factor, size)
        return _preprocess(patch), resize_factor

    def initialize(self, rgb: np.ndarray, init_bbox_xywh):
        z_t, resize_factor = self._patch(rgb, init_bbox_xywh, self.template_factor, self.template_size)
        w, h = float(init_bbox_xywh[2]), float(init_bbox_xywh[3])
        cx = 0.5 * self.template_size
        cy = 0.5 * self.template_size
        bw = w * resize_factor
        bh = h * resize_factor
        bb = np.array([[cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh]], dtype=np.float32) / self.template_size
        bb_t = torch.from_numpy(bb).cuda(non_blocking=False)
        out = self.tmpl.run({"template": z_t, "template_bb": bb_t})
        self.z_feat = out["z_feat"].clone()
        self.state = [float(v) for v in init_bbox_xywh]

    def track(self, rgb: np.ndarray):
        H, W, _ = rgb.shape
        x_t, resize_factor = self._patch(rgb, self.state, self.search_factor, self.search_size)
        out = self.trk.run({"z_feat": self.z_feat, "search": x_t})
        score = out["score_map"].float().cpu().numpy()
        size_map = out["size_map"].float().cpu().numpy()
        offset_map = out["offset_map"].float().cpu().numpy()

        response = self.output_window * score
        flat_idx = int(np.argmax(response[0, 0]))
        iy, ix = divmod(flat_idx, self.feat_sz)
        cx = (ix + float(offset_map[0, 0, iy, ix])) / self.feat_sz
        cy = (iy + float(offset_map[0, 1, iy, ix])) / self.feat_sz
        bw = float(size_map[0, 0, iy, ix])
        bh = float(size_map[0, 1, iy, ix])

        pred_cx = self.state[0] + 0.5 * self.state[2] + (cx - 0.5) * self.search_size / resize_factor
        pred_cy = self.state[1] + 0.5 * self.state[3] + (cy - 0.5) * self.search_size / resize_factor
        pred_w = bw * self.search_size / resize_factor
        pred_h = bh * self.search_size / resize_factor
        self.state = _clip_box([pred_cx - 0.5 * pred_w, pred_cy - 0.5 * pred_h, pred_w, pred_h], H, W, margin=10)
        return self.state, float(score.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", type=Path, default=Path("/home/idcs/gate1/litetrack-trt"))
    ap.add_argument("--variant", default="b4", choices=("b4", "b9"))
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    tracker = TrtLiteTrack(args.engine_dir, args.variant)
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    init_box = [600.0, 330.0, 40.0, 30.0]

    init_ms = []
    for _ in range(10):
        tracker.initialize(frame, init_box)
    for _ in range(30):
        t0 = time.perf_counter()
        tracker.initialize(frame, init_box)
        init_ms.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(args.warmup):
        tracker.track(frame)
    trk_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        box, score = tracker.track(frame)
        trk_ms.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"LiteTrack-{args.variant.upper()} TRT FP16 (Jetson, 1280x720 end-to-end): "
        f"init p50={np.percentile(init_ms, 50):.2f} ms p95={np.percentile(init_ms, 95):.2f} ms | "
        f"track p50={np.percentile(trk_ms, 50):.2f} ms p95={np.percentile(trk_ms, 95):.2f} ms "
        f"(last_box={[round(v, 1) for v in box]}, score={score:.3f})"
    )


if __name__ == "__main__":
    main()
