import json
from pathlib import Path

import pytest
from jetson.deepstream.runtime import (
    build_pipeline_argv,
    load_settings,
    materialize_nvinfer_config,
    resolve_runtime_base_dir,
    run,
)


@pytest.fixture(autouse=True)
def isolated_live_overlay(tmp_path,monkeypatch):
    # A developer/production host overlay is not part of this parser fixture.
    monkeypatch.setenv('IDCS_LIVE_CONFIG',str(tmp_path/'host/live.yaml'))


def test_runtime_base_dir_follows_active_config_tree(tmp_path):
    overlay = tmp_path / "overlay"
    primary = overlay / "configs" / "network.yaml"
    primary.parent.mkdir(parents=True)
    primary.write_text("video: {}\n", encoding="utf-8")

    assert resolve_runtime_base_dir(primary, cwd=tmp_path / "other") == overlay.resolve()


def test_runtime_base_dir_falls_back_for_nonstandard_layout(tmp_path):
    primary = tmp_path / "network.yaml"
    primary.write_text("video: {}\n", encoding="utf-8")
    cwd = tmp_path / "checkout"

    assert resolve_runtime_base_dir(primary, cwd=cwd) == cwd.resolve()


def test_runtime_materializes_checkout_relative_nvinfer_paths(tmp_path):
    checkout = tmp_path / "v2-runtime"
    profile = _write(
        checkout / "configs" / "deepstream" / "nvinfer.txt",
        "# portable profile\n"
        "model-engine-file=assets/models/yolo/small.engine\n"
        "labelfile-path=configs/deepstream/labels.txt\n"
        "custom-lib-path=jetson/deepstream/parser.so\n"
        "output-blob-names=output0\n",
    )
    output = materialize_nvinfer_config(
        profile, base_dir=checkout, output_dir=tmp_path / "generated"
    )

    rendered = output.read_text(encoding="utf-8")
    assert f"model-engine-file={(checkout / 'assets/models/yolo/small.engine').resolve()}" in rendered
    assert f"labelfile-path={(checkout / 'configs/deepstream/labels.txt').resolve()}" in rendered
    assert f"custom-lib-path={(checkout / 'jetson/deepstream/parser.so').resolve()}" in rendered
    assert "output-blob-names=output0" in rendered


def test_runtime_resolves_rtp_contract(tmp_path):
    model = tmp_path / "model.txt"; model.write_text("x", encoding="utf-8")
    cfg = {"net": {"rtp_port": 5000, "header_push": "tcp://192.168.0.5:5555", "zmq_perception_v2": "tcp://192.168.0.5:5564", "return_ip": "192.168.0.1", "rtp_return_port": 5002}, "deepstream": {"input_mode": "rtp", "nvinfer_config": model.name, "target_selection": True}}
    settings = load_settings(cfg, base_dir=tmp_path)
    argv = build_pipeline_argv(settings, [Path("configs/network.yaml")], ready_file=tmp_path / "ready", health_file=tmp_path / "health")
    assert settings.header_bind == "tcp://0.0.0.0:5555"
    assert settings.snapshot_bind == "tcp://0.0.0.0:5564"
    assert "--snapshot-result-bind" in argv
    assert argv.count("--snapshot-result-bind") == 1
    assert argv[argv.index('--return-feedback-port')+1]=='5003'
    assert argv[argv.index('--return-sender-report-port')+1]=='5004'
    assert "--target-selection" in argv and "--return-h264" in argv and "--ready-file" in argv and "--health-file" in argv
    assert settings.seamless_roi is False and "--seamless-roi" not in argv
    assert settings.frame_trace_enabled is False and "--frame-trace-path" not in argv
    cfg["deepstream"]["seamless_roi"] = True
    cfg["deepstream"]["frame_trace"] = {"enabled": True, "path": "/tmp/frame.jsonl", "max_frames": 12}
    enabled = build_pipeline_argv(load_settings(cfg, base_dir=tmp_path), [])
    assert "--seamless-roi" in enabled
    assert enabled[enabled.index("--frame-trace-path") + 1] == "/tmp/frame.jsonl"


def test_resident_settings_preserve_both_inputs_and_portable_asset_launcher(tmp_path):
    model=tmp_path/'model.txt';model.write_text('x',encoding='utf-8')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',
        zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),
        deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',
            seamless_roi=True,verified_rtp_headers=True,resident=dict(
                owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',
                mode_connect='tcp://127.0.0.1:25566')))
    settings=load_settings(cfg,base_dir=tmp_path)
    argv=build_pipeline_argv(settings,[])
    for flag in ('--live-argus','--rtp-input-port','--header-bind','--verified-rtp-headers',
                 '--resident-sources','--resident-owner-bind','--runtime-snapshot-bind','--resident-mode-connect'):
        assert argv.count(flag)==1
    assert settings.nvinfer_config==model and settings.rtp_input_port==5000
    cfg['deepstream']['resident']['owner_bind']='tcp://0.0.0.0:25565'
    with pytest.raises(ValueError,match='loopback'):load_settings(cfg,base_dir=tmp_path)
    cfg['deepstream']['resident']['owner_bind']='tcp://127.0.0.1:25565'
    cfg['deepstream']['verified_rtp_headers']=False
    with pytest.raises(ValueError,match='verified'):load_settings(cfg,base_dir=tmp_path)


def test_resident_camera_branch_can_be_disabled_only_by_restart_config(tmp_path):
    model=tmp_path/'model.txt';model.write_text('x',encoding='utf-8')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',
        zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),
        deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',
            seamless_roi=True,verified_rtp_headers=True,resident=dict(camera_branch_enabled=False,
                owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',
                mode_connect='tcp://127.0.0.1:25566')))
    settings=load_settings(cfg,base_dir=tmp_path)
    argv=build_pipeline_argv(settings,[])
    assert settings.resident_camera_branch_enabled is False
    assert '--resident-no-camera' in argv and '--live-argus' not in argv
    cfg['deepstream']['resident']['camera_branch_enabled']='no'
    with pytest.raises(ValueError,match='camera_branch_enabled'):load_settings(cfg,base_dir=tmp_path)


def test_runtime_resolves_independent_return_video_profile(tmp_path):
    model = tmp_path / "model.txt"; model.write_text("x", encoding="utf-8")
    cfg = {
        "net": {
            "rtp_port": 5000,
            "header_push": "tcp://jetson:5555",
            "zmq_perception_v2": "tcp://jetson:5564",
            "return_ip": "pc",
            "rtp_return_port": 5002,
        },
        "video": {
            "active_profile": "input60",
            "active_return_profile": "return30",
            "profiles": {
                "input60": {"width": 1920, "height": 1080, "fps": 60, "bitrate_kbps": 9000},
                "return30": {"width": 1280, "height": 720, "fps": 30, "bitrate_kbps": 7000},
            },
        },
        "deepstream": {"input_mode": "rtp", "nvinfer_config": model.name},
    }
    settings = load_settings(cfg, base_dir=tmp_path)
    argv = build_pipeline_argv(settings, [])

    assert (settings.return_width, settings.return_height, settings.return_fps) == (1280, 720, 30)
    assert settings.return_bitrate_kbps == 7000
    assert argv[argv.index("--return-fps") + 1] == "30"
    assert argv[argv.index("--return-bitrate-kbps") + 1] == "7000"
    assert argv[argv.index("--return-vbv-bits") + 1] == "0"


def test_runtime_return_vbv_bits_is_bounded(tmp_path):
    model = tmp_path / "model.txt"; model.write_text("x", encoding="utf-8")
    net = {"rtp_port": 5000, "header_push": "tcp://jetson:5555", "zmq_perception_v2": "tcp://jetson:5564",
           "return_ip": "pc", "rtp_return_port": 5002}
    def settings(vbv):
        return load_settings({"net": net, "deepstream": {"input_mode": "rtp", "nvinfer_config": model.name,
                                                         "return_vbv_bits": vbv}}, base_dir=tmp_path)

    argv = build_pipeline_argv(settings(666667), [])
    assert argv[argv.index("--return-vbv-bits") + 1] == "666667"
    for bad in (50_000, 5_000_000, -1):
        with pytest.raises(ValueError, match="return_vbv_bits"):
            settings(bad)


def test_runtime_rejects_non_tcp_metadata_endpoint(tmp_path):
    model = tmp_path / "model.txt"; model.write_text("x", encoding="utf-8")
    cfg = {"net": {"rtp_port": 5000, "header_push": "ipc:///tmp/headers", "zmq_perception_v2": "tcp://x:5564", "return_ip": "pc", "rtp_return_port": 5002}, "deepstream": {"input_mode": "rtp", "nvinfer_config": model.name}}
    with pytest.raises(ValueError, match="net.header_push"):
        load_settings(cfg, base_dir=tmp_path)


def test_runtime_requires_authoritative_return_ip(tmp_path):
    model = tmp_path / "model.txt"
    model.write_text("x", encoding="utf-8")
    cfg = {
        "net": {
            "rtp_port": 5000,
            "header_push": "tcp://jetson:5555",
            "zmq_perception_v2": "tcp://jetson:5564",
            "pc_ip": "legacy-pc",
            "rtp_return_port": 5002,
        },
        "deepstream": {"input_mode": "rtp", "nvinfer_config": model.name},
    }

    with pytest.raises(ValueError, match="net.return_ip"):
        load_settings(cfg, base_dir=tmp_path)


def test_runtime_builds_headerless_argus_v2_metadata_contract(tmp_path):
    model = tmp_path / "model.txt"; model.write_text("x", encoding="utf-8")
    cfg = {"net": {"rtp_port": 5000, "header_push": "tcp://jetson:5555", "zmq_perception_v2": "tcp://jetson:5564", "return_ip": "pc", "rtp_return_port": 5002}, "deepstream": {"input_mode": "argus", "nvinfer_config": model.name, "argus_sensor_id": 0, "argus_sensor_mode": 4, "argus_width": 1280, "argus_height": 720, "argus_fps": 60}}
    settings = load_settings(cfg, base_dir=tmp_path)
    argv = build_pipeline_argv(settings, [])
    assert settings.rtp_input_port is None
    assert "--live-argus" in argv
    assert "--snapshot-result-bind" in argv
    assert "--header-bind" not in argv
    cfg['deepstream']['argus_sensor_id']=9999
    with pytest.raises(ValueError,match='0..255'):load_settings(cfg,base_dir=tmp_path)


def test_runtime_check_reports_immutable_config_provenance(tmp_path, capsys, monkeypatch):
    nvinfer = _write(tmp_path / "nvinfer.txt", "model-engine-file=model.engine\n")
    network = _write(
        tmp_path / "network.yaml",
        "net:\n"
        "  rtp_port: 5000\n"
        "  header_push: tcp://jetson:5555\n"
        "  zmq_perception_v2: tcp://jetson:5564\n"
        "  return_ip: pc\n"
        "  rtp_return_port: 5002\n",
    )
    runtime = _write(
        tmp_path / "runtime.yaml",
        "deepstream:\n"
        "  input_mode: rtp\n"
        f"  nvinfer_config: {nvinfer.name}\n",
    )
    monkeypatch.chdir(tmp_path)

    assert run([
        "--config", str(network),
        "--config-extra", str(runtime),
        "--check",
    ]) == 0

    result = json.loads(capsys.readouterr().out)
    assert len(result["config_digest"]) == 64
    assert [item["path"] for item in result["config_sources"]] == [
        str(network.resolve()), str(runtime.resolve())
    ]
    assert result["pipeline_argv"][:2] == ["--tracker", "nvsort"]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_resident_repeat_headers_is_restart_boolean_and_reaches_native_argv(tmp_path):
    from common.config_schema import FIELDS
    model=tmp_path/'model.txt';model.write_text('x',encoding='utf-8')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',
        zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),
        deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',
            seamless_roi=True,verified_rtp_headers=True,resident=dict(
                owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',
                mode_connect='tcp://127.0.0.1:25566')))
    settings=load_settings(cfg,base_dir=tmp_path)
    assert not settings.resident_sim_repeat_headers
    assert '--resident-sim-repeat-headers' not in build_pipeline_argv(settings,[])
    cfg['deepstream']['resident']['sim_repeat_headers']=True
    enabled=load_settings(cfg,base_dir=tmp_path)
    argv=build_pipeline_argv(enabled,[])
    assert '--resident-sim-repeat-headers' in argv
    from jetson.deepstream.pipeline import run as validate_pipeline
    assert validate_pipeline(argv,validate_only=True)['native_opened'] is False
    assert FIELDS['deepstream.resident.sim_repeat_headers']['tier'] == 'restart'
    for invalid in (1,'true',None):
        cfg['deepstream']['resident']['sim_repeat_headers']=invalid
        with pytest.raises(ValueError,match='sim_repeat_headers'):
            load_settings(cfg,base_dir=tmp_path)



def test_resident_yolo_latest_is_a_restart_boolean_without_native_check_work(tmp_path):
    from common.config_schema import FIELDS
    model=tmp_path/'model.txt';model.write_text('x')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',
        zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),
        deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',
            seamless_roi=True,verified_rtp_headers=True,resident=dict(
                owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',
                mode_connect='tcp://127.0.0.1:25566')))
    assert not load_settings(cfg,base_dir=tmp_path).resident_yolo_latest
    cfg['deepstream']['resident']['yolo_latest']=True
    argv=build_pipeline_argv(load_settings(cfg,base_dir=tmp_path),[])
    assert '--resident-yolo-latest' in argv
    from jetson.deepstream.pipeline import run as native
    assert native(argv,validate_only=True)['native_opened'] is False
    assert FIELDS['deepstream.resident.yolo_latest']['tier']=='restart'
    for bad in (1,'true',None):
        cfg['deepstream']['resident']['yolo_latest']=bad
        with pytest.raises(ValueError,match='yolo_latest'):load_settings(cfg,base_dir=tmp_path)


@pytest.mark.parametrize('queue,delay', [(4,30),(1,0),(2.0,10.0)])
def test_sim_input_experiment_options_are_restart_scoped_and_validate_without_native(tmp_path,queue,delay):
    from common.config_schema import FIELDS
    model=tmp_path/'model.txt';model.write_text('x')
    cfg=dict(net=dict(rtp_port=5000,header_push='tcp://jetson:5555',
        zmq_perception_v2='tcp://jetson:5564',return_ip='pc',rtp_return_port=5002),
        deepstream=dict(input_mode='resident',nvinfer_config=model.name,tracker='nvdcf',
            seamless_roi=True,verified_rtp_headers=True,resident=dict(
                owner_bind='tcp://127.0.0.1:25565',snapshot_bind='tcp://127.0.0.1:25564',
                mode_connect='tcp://127.0.0.1:25566')))
    baseline=load_settings(cfg,base_dir=tmp_path)
    assert baseline.resident_sim_decoded_queue_buffers==4
    assert baseline.resident_sim_playout_delay_ms==30
    cfg['deepstream']['resident'].update(sim_decoded_queue_buffers=queue,sim_playout_delay_ms=delay)
    settings=load_settings(cfg,base_dir=tmp_path);argv=build_pipeline_argv(settings,[])
    assert argv[argv.index('--resident-sim-decoded-queue-buffers')+1]==str(int(queue))
    assert argv[argv.index('--resident-sim-playout-delay-ms')+1]==str(int(delay))
    from jetson.deepstream.pipeline import run as pipeline
    assert pipeline(argv,validate_only=True)['native_opened'] is False
    for key in ['sim_decoded_queue_buffers','sim_playout_delay_ms']:
        assert FIELDS['deepstream.resident.'+key]['tier']=='restart'
    for key,invalids in [('sim_decoded_queue_buffers',[True,False,None,'1',0,5,1.5]),
                         ('sim_playout_delay_ms',[True,False,None,'0',-1,31,.5])]:
        previous=cfg['deepstream']['resident'][key]
        for invalid in invalids:
            cfg['deepstream']['resident'][key]=invalid
            with pytest.raises(ValueError,match=key):load_settings(cfg,base_dir=tmp_path)
        cfg['deepstream']['resident'][key]=previous


@pytest.mark.parametrize('override', [
    ['--resident-sim-decoded-queue-buffers','1'],
    ['--resident-sim-playout-delay-ms','0'],
])
def test_sim_input_experiment_cannot_silently_change_nonresident_pipeline(override):
    from jetson.deepstream.pipeline import run as pipeline
    with pytest.raises(SystemExit) as error:
        pipeline(['--rtp-input-port','5000',*override],validate_only=True)
    assert error.value.code==2
