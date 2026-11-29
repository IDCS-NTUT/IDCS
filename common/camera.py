"""Helpers for camera intrinsics shared across Jetson and PC components."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Optional, Tuple


class CameraIntrinsicsConfigError(ValueError):
    """Raised when the camera intrinsics configuration is invalid."""


@dataclass(frozen=True)
class CameraIntrinsics:
    """Calibrated camera intrinsics expressed in pixel units."""

    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    fov_deg: Optional[Tuple[float, float]]

    @classmethod
    def from_vertical_fov(
        cls, frame_size: Tuple[int, int], vfov_deg: float
    ) -> "CameraIntrinsics":
        """Intrinsics for an aspect-derived simulated camera, in pixel units."""
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise CameraIntrinsicsConfigError("frame dimensions must be positive")
        hfov_deg = math.degrees(2 * math.atan(
            width / height * math.tan(math.radians(vfov_deg) / 2)
        ))
        fx_px, fy_px = focal_lengths_from_fov(width, height, hfov_deg, vfov_deg)
        return cls(fx_px, fy_px, width / 2.0, height / 2.0, (hfov_deg, vfov_deg))

    @classmethod
    def from_raw_config(
        cls, cfg: Mapping[str, Any], frame_size: Tuple[int, int]
    ) -> "CameraIntrinsics":
        camera_section: MutableMapping[str, Any] = dict(cfg.get("camera", {}))
        if not camera_section:
            raise CameraIntrinsicsConfigError("config is missing 'camera' section")

        intrinsics_cfg = camera_section.get("intrinsics")
        if not isinstance(intrinsics_cfg, Mapping):
            raise CameraIntrinsicsConfigError(
                "camera.intrinsics section is required and must be a mapping"
            )

        width, height = frame_size
        if width <= 0 or height <= 0:
            raise CameraIntrinsicsConfigError("frame dimensions must be positive")

        source = str(intrinsics_cfg.get("source", "fov")).strip().lower()

        cx_px = _parse_principal_component(intrinsics_cfg.get("cx_px"), width / 2.0, "cx_px")
        cy_px = _parse_principal_component(intrinsics_cfg.get("cy_px"), height / 2.0, "cy_px")

        if source == "fov":
            fov_cfg = intrinsics_cfg.get("fov_deg")
            if not isinstance(fov_cfg, Mapping):
                raise CameraIntrinsicsConfigError(
                    "camera.intrinsics.fov_deg must be a mapping with 'h' and 'v'"
                )
            try:
                hfov = float(fov_cfg["h"])
                vfov = float(fov_cfg["v"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CameraIntrinsicsConfigError(
                    "camera.intrinsics.fov_deg must include numeric h and v"
                ) from exc

            fx_px, fy_px = focal_lengths_from_fov(width, height, hfov, vfov)
            return cls(fx_px=fx_px, fy_px=fy_px, cx_px=cx_px, cy_px=cy_px, fov_deg=(hfov, vfov))

        if source == "direct":
            try:
                fx_px = float(intrinsics_cfg["fx_px"])
                fy_px = float(intrinsics_cfg["fy_px"])
            except KeyError as exc:
                raise CameraIntrinsicsConfigError(
                    "camera.intrinsics.fx_px and fy_px are required when source='direct'"
                ) from exc
            except (TypeError, ValueError) as exc:
                raise CameraIntrinsicsConfigError(
                    "camera.intrinsics.fx_px and fy_px must be numeric"
                ) from exc

            if fx_px <= 0.0 or fy_px <= 0.0:
                raise CameraIntrinsicsConfigError("focal lengths must be positive")

            return cls(fx_px=fx_px, fy_px=fy_px, cx_px=cx_px, cy_px=cy_px, fov_deg=None)

        raise CameraIntrinsicsConfigError(
            "camera.intrinsics.source must be either 'fov' or 'direct'"
        )


def intrinsics_for_source(config, frame_size, *, sim: bool) -> "CameraIntrinsics":
    """Pixel -> angle model of the frame's source (2026-11-29): SIM frames come from the SIM renderer's camera
    (sim.camera fov_x/fov_y, 135 x 73), camera frames from the real camera (camera.intrinsics, measured 77.3 x 48.5).
    One shared camera.intrinsics made SIM ranges ~3x too far and SIM control under-read angles."""
    if sim:
        cam = ((config.get("sim") or {}).get("camera") or {})
        if cam.get("fov_x_deg") is not None and cam.get("fov_y_deg") is not None:
            w, h = frame_size
            fx, fy = focal_lengths_from_fov(w, h, float(cam["fov_x_deg"]), float(cam["fov_y_deg"]))
            return CameraIntrinsics(fx, fy, w / 2.0, h / 2.0, (float(cam["fov_x_deg"]), float(cam["fov_y_deg"])))
    return CameraIntrinsics.from_raw_config(config, frame_size)


def focal_lengths_from_fov(
    width_px: int, height_px: int, hfov_deg: float, vfov_deg: float
) -> Tuple[float, float]:
    """Compute focal lengths in pixels from the provided FOV angles."""

    if width_px <= 0 or height_px <= 0:
        raise CameraIntrinsicsConfigError("frame dimensions must be positive")

    if not (0.0 < hfov_deg < 180.0) or not (0.0 < vfov_deg < 180.0):
        raise CameraIntrinsicsConfigError("FOV degrees must lie in (0, 180)")

    fx_px = (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy_px = (height_px / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    return fx_px, fy_px


def _parse_principal_component(value: Any, default: float, key: str) -> float:
    if value is None:
        return default
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise CameraIntrinsicsConfigError(
            f"camera.intrinsics.{key} must be numeric if provided"
        ) from exc
    return val
