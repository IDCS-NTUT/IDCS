"""deepstream.roi_min_points / roi_seed_box_scale reach the ROI runtime (user 2026-11-28: "less giving up and start
criteria easier to achieve"; offline A/B points6 + box x1.5). Configuration/CLI only: no Gst, no native owners."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.config import ConfigError
from common.config_schema import validate_fields
from jetson.deepstream.roi_runtime import seed_box
from jetson.deepstream.runtime import build_pipeline_argv
from tests.test_roi_feature_clahe import _production


def test_seed_box_grows_about_the_centre_and_stays_in_frame():
    req = SimpleNamespace(x=600.0, y=300.0, w=40.0, h=20.0)
    b = seed_box(req, 1280, 720, 1.5)
    assert (b.x * 1280, b.y * 720, b.w * 1280, b.h * 720) == pytest.approx((590.0, 295.0, 60.0, 30.0))
    same = seed_box(req, 1280, 720, 1.0)
    assert (same.x * 1280, same.w * 1280) == pytest.approx((600.0, 40.0))
    edge = seed_box(SimpleNamespace(x=0.0, y=700.0, w=40.0, h=20.0), 1280, 720, 1.5)
    assert edge.x == 0.0 and edge.y * 720 + edge.h * 720 == pytest.approx(720.0)


def test_values_reach_the_pipeline_argv_and_the_runtime(tmp_path, monkeypatch):
    settings, paths = _production(tmp_path)
    args = build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json')
    base = (settings.roi_min_points, settings.roi_seed_box_scale)
    tuned = build_pipeline_argv(replace(settings, roi_min_points=6, roi_seed_box_scale=1.5), paths, 25, tmp_path / 'r.json')
    assert tuned[tuned.index('--roi-min-points') + 1] == '6'
    assert tuned[tuned.index('--roi-seed-box-scale') + 1] == '1.5'
    assert base == (6, 1.5)          # native A/B 2026-11-29
    assert args[args.index('--roi-min-points') + 1] == '6' and args[args.index('--roi-seed-box-scale') + 1] == '1.5'
    settings, paths = _production(tmp_path, roi_min_points=6, roi_seed_box_scale=1.5)
    assert (settings.roi_min_points, settings.roi_seed_box_scale) == (6, 1.5)
    from jetson.deepstream import pipeline
    monkeypatch.setattr('common.ui_fonts.configure_fonts', lambda: None)
    assert pipeline.run(build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json'), validate_only=True)['resident']
    source = Path('jetson/deepstream/roi_runtime.py').read_text()
    assert 'Gates(min_points=self.min_points)' in source
    assert 'seed_box(request, frame.width, frame.height, self.seed_box_scale)' in source
    assert 'min_points=args.roi_min_points, seed_box_scale=args.roi_seed_box_scale' in Path(
        'jetson/deepstream/pipeline.py').read_text()


def test_out_of_range_values_are_refused(tmp_path):
    for key, bad in (('roi_min_points', 3), ('roi_min_points', 6.5), ('roi_min_points', True),
                     ('roi_seed_box_scale', 0.8), ('roi_seed_box_scale', 3.0)):
        with pytest.raises((ValueError, ConfigError)):
            _production(tmp_path, **{key: bad})
    with pytest.raises(ConfigError):
        validate_fields({'deepstream': {'roi_min_points': 2}}, overlay=True)
    validate_fields({'deepstream': {'roi_min_points': 6, 'roi_seed_box_scale': 1.5}}, overlay=True)
