"""deepstream.roi_feature_clahe_clip reaches the native tracker's IDCS_VPI_FEATURE_CLAHE (bench 2026-11-26).

Configuration/CLI only: never import Gst or open native owners.
"""
from dataclasses import replace
from pathlib import Path

import pytest

from common.config import ConfigError, load_config_bundle, resolve_config_paths
from common.config_schema import validate_fields
from common.live_config import runtime_bundle
from jetson.deepstream.runtime import build_pipeline_argv, load_settings
from tools.verify_resident_entrypoint import isolated_overlay

ROOT = Path(__file__).resolve().parents[1]


def _production(tmp_path, **deepstream):
    import yaml
    overlay = isolated_overlay(registered_return=True); overlay['deepstream'].update(deepstream)
    private = tmp_path / 'private.yaml'; private.write_text(yaml.safe_dump(overlay))
    paths = resolve_config_paths(ROOT / 'configs/base', [private])
    return load_settings(runtime_bundle(paths, overlay={}).data, base_dir=ROOT), paths


def test_base_enables_clip_2_and_it_reaches_the_pipeline_argv(tmp_path):
    assert load_config_bundle(resolve_config_paths(ROOT / 'configs/base')).data['deepstream'][
        'roi_feature_clahe_clip'] == 2.0
    settings, paths = _production(tmp_path)
    assert settings.roi_feature_clahe_clip == 2.0
    args = build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json')
    assert args[args.index('--roi-feature-clahe') + 1] == '2'
    off = build_pipeline_argv(replace(settings, roi_feature_clahe_clip=0.0), paths, 25, tmp_path / 'r.json')
    assert off[off.index('--roi-feature-clahe') + 1] == '0'


def test_pipeline_sets_the_native_variable_and_config_wins_over_the_unit(tmp_path, monkeypatch):
    from jetson.deepstream import pipeline
    monkeypatch.setattr('common.ui_fonts.configure_fonts', lambda: None)
    monkeypatch.setenv('IDCS_VPI_FEATURE_CLAHE', '7')  # e.g. a stale unit drop-in
    settings, paths = _production(tmp_path)
    assert pipeline.run(build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json'), validate_only=True)['resident']
    import os
    assert os.environ['IDCS_VPI_FEATURE_CLAHE'] == '2'
    settings, paths = _production(tmp_path, roi_feature_clahe_clip=0)
    pipeline.run(build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json'), validate_only=True)
    assert os.environ['IDCS_VPI_FEATURE_CLAHE'] == '0'  # native: 0 = off


def test_out_of_range_values_are_refused(tmp_path, monkeypatch):
    from jetson.deepstream import pipeline
    for bad in (-1, 41, True, 'high'):
        with pytest.raises((ValueError, ConfigError)):
            _production(tmp_path, roi_feature_clahe_clip=bad)
    with pytest.raises(ConfigError):
        validate_fields({'deepstream': {'roi_feature_clahe_clip': 41}}, overlay=True)
    validate_fields({'deepstream': {'roi_feature_clahe_clip': 4}}, overlay=True)
    monkeypatch.setattr('common.ui_fonts.configure_fonts', lambda: None)
    settings, paths = _production(tmp_path)
    args = build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json')
    args[args.index('--roi-feature-clahe') + 1] = '50'
    with pytest.raises(SystemExit):
        pipeline.run(args, validate_only=True)


def test_apply_writes_only_the_given_environment():
    from jetson.deepstream.pipeline import apply_roi_feature_clahe
    env = {}
    apply_roi_feature_clahe(2.0, env)
    assert env == {'IDCS_VPI_FEATURE_CLAHE': '2'}


def test_validation_writes_nothing_to_stdout(tmp_path, monkeypatch, capsys):
    # The cutover reads a validating run's stdout as JSON lines (candidate57 activation failed on a stdout print).
    from jetson.deepstream import pipeline
    monkeypatch.setattr('common.ui_fonts.configure_fonts', lambda: None)
    monkeypatch.setenv('IDCS_VPI_FEATURE_CLAHE', '0')
    settings, paths = _production(tmp_path)
    capsys.readouterr()
    pipeline.run(build_pipeline_argv(settings, paths, 25, tmp_path / 'r.json'), validate_only=True)
    captured = capsys.readouterr()
    assert captured.out == '' and 'feature CLAHE clip 2' in captured.err
