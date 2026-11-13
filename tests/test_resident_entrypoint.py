"""Configuration isolation only: never import Gst or start native owners."""
from pathlib import Path
import sys
import pytest

from common.config import resolve_config_paths
from common.live_config import runtime_bundle
from jetson.deepstream.runtime import load_settings,build_pipeline_argv
from tools.verify_resident_entrypoint import isolated_overlay

ROOT=Path(__file__).resolve().parents[1]


def test_actual_native_canary_settings_preserve_candidate_camera_and_private_output(tmp_path):
    import yaml
    overlay=tmp_path/'private.yaml';overlay.write_text(yaml.safe_dump(isolated_overlay()))
    paths=resolve_config_paths(ROOT/'configs/base',[overlay]);bundle=runtime_bundle(paths,overlay={})
    settings=load_settings(bundle.data,base_dir=ROOT)
    assert settings.input_mode=='resident' and settings.return_host=='127.0.0.1' and not settings.return_mirror_hosts
    assert settings.resident_owner_bind=='tcp://127.0.0.1:15994'
    assert (settings.argus_width,settings.argus_height,settings.argus_fps)==(1280,720,60)
    assert settings.argus_flip_method==2 and settings.argus_wb_mode==3 and settings.return_fps==30
    assert not settings.resident_return_register and settings.runtime_snapshot_export is None
    args=build_pipeline_argv(settings,paths,25,tmp_path/'report.json')
    assert '--resident-sources' in args and '--seamless-roi' in args


def test_production_registered_roi_arguments_reach_bindings_without_a_fixed_host(tmp_path,monkeypatch):
    import yaml
    from jetson.deepstream import pipeline
    overlay=tmp_path/'private.yaml';overlay.write_text(yaml.safe_dump(isolated_overlay(registered_return=True)))
    paths=resolve_config_paths(ROOT/'configs/base',[overlay]);bundle=runtime_bundle(paths,overlay={})
    settings=load_settings(bundle.data,base_dir=ROOT)
    args=build_pipeline_argv(settings,paths,25,tmp_path/'report.json')
    assert settings.return_host is None and '--resident-return-register' in args and '--return-udp-host' not in args
    class BindingsBoundary(Exception):pass
    def reached():raise BindingsBoundary('validated production CLI; no GPU opened')
    monkeypatch.setattr(pipeline,'_require_bindings',reached)
    monkeypatch.setattr('common.ui_fonts.configure_fonts',lambda:None)
    assert pipeline.run(args,validate_only=True)==dict(validated=True,resident=True,seamless_roi=True,
        registered_return=True,rtp_return=True,native_opened=False)
    with pytest.raises(BindingsBoundary):pipeline.run(args)
    # Removing registration must not turn a missing destination into valid ROI.
    args.remove('--resident-return-register')
    with pytest.raises(SystemExit):pipeline.run(args)
    with pytest.raises(SystemExit):pipeline.run(args,validate_only=True)


def test_measurement_sim_only_resident_cli_validates_without_argus(tmp_path,monkeypatch):
    import yaml
    from jetson.deepstream import pipeline
    overlay=isolated_overlay();overlay['deepstream']['resident']['camera_branch_enabled']=False
    private=tmp_path/'private.yaml';private.write_text(yaml.safe_dump(overlay))
    paths=resolve_config_paths(ROOT/'configs/base',[private]);bundle=runtime_bundle(paths,overlay={})
    args=build_pipeline_argv(load_settings(bundle.data,base_dir=ROOT),paths)
    assert '--resident-no-camera' in args and '--live-argus' not in args
    monkeypatch.setattr('common.ui_fonts.configure_fonts',lambda:None)
    assert pipeline.run(args,validate_only=True)['resident'] is True
