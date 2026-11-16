"""Pi return-video recording: retention, pipeline and config (no GStreamer)."""
import os

import pytest

from rpi.display.recording import prune


def test_prune_removes_oldest_recordings_only(tmp_path):
    other = tmp_path / "notes.txt"; other.write_bytes(b"x" * 500)
    files = []
    for i in range(4):
        f = tmp_path / f"2026102{i}T000000-0000{i}-return.mkv"; f.write_bytes(b"x" * 100)
        os.utime(f, (i, i)); files.append(f)
    deleted = prune(tmp_path, budget_bytes=300, reserve_bytes=100)
    assert deleted == files[:2] and all(f.exists() for f in files[2:]) and other.exists()


def test_retention_preserves_owned_and_symlink_fragments(tmp_path):
    active = tmp_path / 'active-return.mkv'; active.write_bytes(b'x' * 100)
    closed = tmp_path / 'closed-return.mkv'; closed.write_bytes(b'x' * 100)
    link = tmp_path / 'link-return.mkv'; link.symlink_to(active)
    assert prune(tmp_path, 0, 0, exclude=[active]) == [closed]
    assert active.exists() and link.is_symlink()


def test_pipeline_has_recording_branch_only_when_configured():
    pytest.importorskip("gi")
    try:
        from rpi.display.video import receiver_description
    except (ImportError, ValueError) as exc:
        pytest.skip(f"GStreamer bindings unavailable: {exc}")
    plain = receiver_description(port=5002, jitter_ms=20)
    assert "tee" not in plain and "splitmuxsink" not in plain
    rec = receiver_description(port=5002, jitter_ms=20, record_segment_s=60)
    assert "h264parse name=return_parse ! tee name=return_tee allow-not-linked=true ! v4l2h264dec name=return_decoder" in rec


def test_display_config_recording_section():
    try:
        from rpi.operator_display import DisplayConfig
    except (ImportError, ValueError) as exc:
        pytest.skip(f"display import unavailable: {exc}")
    base = {"net": {"rtp_return_port": 5002}, "rpi": {"operator_display": {"panel_state_endpoint": "tcp://x:1"}}}
    assert DisplayConfig(base, None).recording is None
    base["rpi"]["operator_display"]["recording"] = {"dir": "/tmp/r", "segment_s": 60, "max_total_gb": 15}
    assert DisplayConfig(base, None).recording == {"dir": "/tmp/r", "segment_s": 60, "max_total_gb": 15.0}
    base["rpi"]["operator_display"]["recording"]["segment_s"] = 5
    from common.config import ConfigError
    with pytest.raises(ConfigError):
        DisplayConfig(base, None)
