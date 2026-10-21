"""Shared utilities available to both Jetson and PC processes."""

from .camera import (
    CameraIntrinsics,
    CameraIntrinsicsConfigError,
    focal_lengths_from_fov,
)
from .config import (
    ConfigBundle,
    ConfigError,
    ConfigSource,
    load_config_bundle,
    merge_config_layers,
    resolve_config_paths,
)
from .config_sync import (
    ConfigMetadata,
    ConfigSnapshot,
    parse_config_text,
    resolve_active_video_profile,
    read_snapshot,
)
from .control import (
    AxisPair,
    ControlConfig,
    ControlConfigError,
    LaserAimingControlConfig,
    LaserConfigError,
    LaserMountConfig,
    LaserRenderConfig,
    Vector3,
    angular_error_from_pixel_delta,
    angular_error_from_pixels,
    pixel_error,
    pixel_delta,
)
from .geometry import (
    intersect_ray_with_depth,
    laser_ray_to_pixel,
    pixel_to_camera_ray,
    project_point_to_pixel,
)
from .perception import (
    NormalizedBoxV2,
    PerceptionDetectionV2,
    PerceptionFrameV2,
    PerceptionSnapshotV2,
    PerceptionTrackV2,
    TargetSelectionV2,
    TrackAssessmentV2,
    perception_snapshot_from_json,
    perception_snapshot_to_json,
)
from .ranging import (
    KnownSizeRangingConfig,
    KnownSizeRangingConfigError,
    NormalizedDistanceEstimate,
    estimate_normalized_distance,
    resolve_class_label,
)
from .schemas import (
    CamState,
    ControlCmd,
    ManualControlState,
    control_cmd_from_json,
    manual_control_state_from_json,
)
def __getattr__(name):
    # Metadata, UI and fake-backend users must not import serial drivers just
    # because they import common.schemas. Preserve the old explicit exports.
    if name in {'GimbalInterface', 'GimbalSample', 'MksServo42Axis', 'PitchAxisGroup', 'RS485Bus'}:
        from importlib import import_module
        value = getattr(import_module('common.gimbal'), name)
        globals()[name] = value
        return value
    raise AttributeError(name)

__all__ = [
    "CameraIntrinsics",
    "CameraIntrinsicsConfigError",
    "AxisPair",
    "ControlConfig",
    "ControlConfigError",
    "LaserAimingControlConfig",
    "LaserConfigError",
    "LaserMountConfig",
    "LaserRenderConfig",
    "Vector3",
    "angular_error_from_pixel_delta",
    "angular_error_from_pixels",
    "focal_lengths_from_fov",
    "intersect_ray_with_depth",
    "KnownSizeRangingConfig",
    "KnownSizeRangingConfigError",
    "NormalizedDistanceEstimate",
    "estimate_normalized_distance",
    "resolve_class_label",
    "laser_ray_to_pixel",
    "pixel_delta",
    "pixel_error",
    "pixel_to_camera_ray",
    "project_point_to_pixel",
    "NormalizedBoxV2",
    "PerceptionDetectionV2",
    "PerceptionFrameV2",
    "PerceptionSnapshotV2",
    "PerceptionTrackV2",
    "TargetSelectionV2",
    "TrackAssessmentV2",
    "perception_snapshot_from_json",
    "perception_snapshot_to_json",
    "CamState",
    "ControlCmd",
    "ManualControlState",
    "control_cmd_from_json",
    "manual_control_state_from_json",
    "ConfigBundle",
    "ConfigError",
    "ConfigSource",
    "load_config_bundle",
    "merge_config_layers",
    "resolve_config_paths",
    "ConfigMetadata",
    "ConfigSnapshot",
    "parse_config_text",
    "resolve_active_video_profile",
    "read_snapshot",
    "GimbalInterface",
    "GimbalSample",
    "MksServo42Axis",
    "PitchAxisGroup",
    "RS485Bus",
]
