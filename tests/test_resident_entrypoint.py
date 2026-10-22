"""Configuration isolation only: never import Gst or start native owners."""
from pathlib import Path
import sys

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
