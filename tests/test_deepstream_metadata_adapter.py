import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.perception import TrackAssessmentV2
from jetson.deepstream import metadata_adapter
from jetson.deepstream.metadata_adapter import (
    FrameTiming,
    UNTRACKED_OBJECT_ID,
    object_meta_to_observation_v2,
    perception_snapshot_from_metadata,
    pts_ns_to_ms,
)
from jetson.deepstream.pipeline import StageClock, _load_nvinfer_labels, _pipeline_description, _target_osd_suffix
from jetson.deepstream.header_correlation import HeaderCorrelator


def _object(*, left, top, width, height, class_id=4, confidence=0.8, object_id=UNTRACKED_OBJECT_ID):
    return SimpleNamespace(
        class_id=class_id,
        confidence=confidence,
        object_id=object_id,
        rect_params=SimpleNamespace(left=left, top=top, width=width, height=height),
    )


def test_metadata_enters_v2_as_separate_detections_and_tracks():
    timing = FrameTiming(
        frame_id=22,
        src_ts_ms=100,
        rx_ts_ms=108,
        infer_ts_ms=115,
        img_w=1280,
        img_h=720,
        source_clock_domain="pc_monotonic",
    )
    snapshot = perception_snapshot_from_metadata(timing, [
        _object(left=100, top=100, width=100, height=100),
        _object(left=300, top=100, width=100, height=100, object_id=77),
    ])

    assert snapshot.frame.source_clock_domain == "pc_monotonic"
    assert snapshot.frame.observation_clock_domain == "jetson_monotonic"
    assert snapshot.frame.source_time_ns == 100_000_000
    assert snapshot.frame.observed_time_ns == 115_000_000
    assert len(snapshot.detections) == 1
    assert snapshot.detections[0].detection_id == 0
    assert len(snapshot.tracks) == 1
    assert snapshot.tracks[0].track_id == 77
    assert snapshot.tracks[0].age_frames is None


def test_verified_rtp_timing_keeps_nanosecond_source_time():
    timing = FrameTiming(
        frame_id=22, src_ts_ms=100, src_ts_ns=100_123_456,
        rx_ts_ms=108, infer_ts_ms=115, img_w=1280, img_h=720,
        source_clock_domain="pc_monotonic", source_identity_verified=True,
    )
    snapshot = perception_snapshot_from_metadata(timing, [])
    assert snapshot.frame.source_time_ns == 100_123_456
    assert snapshot.frame.source_identity_verified is True


def test_v2_metadata_module_has_no_legacy_schema_dependency():
    source = Path(metadata_adapter.__file__).read_text(encoding="utf-8")
    assert "common.schemas" not in source
    assert "perception_compat" not in source

    timing = FrameTiming(
        frame_id=23,
        src_ts_ms=100,
        rx_ts_ms=108,
        infer_ts_ms=115,
        img_w=1280,
        img_h=720,
    )

    snapshot = perception_snapshot_from_metadata(
        timing,
        [_object(left=300, top=100, width=100, height=100, object_id=77)],
    )

    assert snapshot.tracks[0].track_id == 77


def test_v2_object_metadata_clips_without_legacy_schema():
    observation = object_meta_to_observation_v2(
        _object(left=-10, top=700, width=100, height=50, object_id=23),
        img_w=1280,
        img_h=720,
    )

    assert observation is not None
    assert observation.box.x == 0.0
    assert observation.box.h == 20 / 720
    assert observation.track_id == 23


def test_pts_conversion_is_relative_milliseconds():
    assert pts_ns_to_ms(1_234_567_890) == 1234
    assert pts_ns_to_ms(-1) == 0


def test_nvinfer_label_loader_reads_configured_labels(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text("drone\nperson\n", encoding="utf-8")
    config = tmp_path / "nvinfer.txt"
    config.write_text(f"labelfile-path={labels}\n", encoding="utf-8")

    assert _load_nvinfer_labels(config) == {0: "drone", 1: "person"}


def test_target_osd_suffix_uses_only_controller_independent_metadata():
    assessment = TrackAssessmentV2(
        track_id=7,
        distance_m=3.8,
        threat_level="threatening",
        engagement_rank=1,
    )

    assert _target_osd_suffix(assessment) == " 4 m"


def test_stage_clock_uses_ordered_single_source_buffers():
    clock = StageClock()
    clock.record_decode(10.000)
    clock.record_decode(10.010)
    clock.record_infer_input(10.004)
    clock.record_infer_input(10.015)

    first = clock.consume(10.012)
    second = clock.consume(10.023)

    assert first[0] == pytest.approx(4.0)
    assert first[1] == pytest.approx(8.0)
    assert first[2] == pytest.approx(10_004.0)
    assert second[0] == pytest.approx(5.0)
    assert second[1] == pytest.approx(8.0)
    assert second[2] == pytest.approx(10_015.0)
    assert clock.report()["matched_infer_inputs"] == 2


def test_first_metadata_frame_writes_readiness_file(tmp_path):
    from jetson.deepstream.pipeline import VerificationStats

    ready = tmp_path / "ready.json"
    stats = VerificationStats(ready_file=ready)
    stats.record_frame(SimpleNamespace(buf_pts=0), decode_to_infer_input_ms=None, infer_stage_ms=None)

    assert ready.is_file()


def test_stage_clock_missing_metadata_does_not_inflate_subsequent_frames():
    clock = StageClock()
    for i in range(3):
        clock.record_infer_input(10.+i/60., pts_ns=i)
    # The first admitted frame lost its batch metadata/callback. FIFO would
    # report 28.27 ms forever instead of the actual 11.6 ms frame latency.
    assert clock.consume(10.+1/60.+.0116, pts_ns=1)[1] == pytest.approx(11.6)
    assert clock.consume(10.+2/60.+.0116, pts_ns=2)[1] == pytest.approx(11.6)
    assert clock.report()["discarded_infer_inputs"] == 1


def test_stage_clock_unknown_metadata_does_not_consume_a_future_frame():
    clock = StageClock()
    clock.record_infer_input(10., pts_ns=123)
    assert clock.consume(10.01, pts_ns=99)[1] is None
    assert clock.consume(10.02, pts_ns=123)[1] == pytest.approx(20.)


def test_stage_clock_reports_real_queue_delay_and_bounds_missing_metadata():
    clock = StageClock()
    clock.record_infer_input(10., pts_ns=123)
    assert clock.consume(10.037, pts_ns=123)[1] == pytest.approx(37.)
    for i in range(1000):
        clock.record_infer_input(11.+i/60., pts_ns=i)
    assert len(clock.infer_input_at_s) <= 128
    assert clock.consume(11.+999/60.+.0116, pts_ns=999)[1] == pytest.approx(11.6)


def test_metadata_frame_refreshes_health_file(tmp_path):
    from jetson.deepstream.pipeline import VerificationStats

    health = tmp_path / "health.json"
    stats = VerificationStats(health_file=health)
    stats.record_frame(SimpleNamespace(buf_pts=0), decode_to_infer_input_ms=12., infer_stage_ms=14.)

    payload = json.loads(health.read_text(encoding="utf-8"))
    assert payload["frames"] == 1
    assert payload["stage_timing_ms_latest"] == dict(decode_to_infer_input=12., infer_and_metadata=14.)


def test_stats_reports_current_pipeline_fps():
    from jetson.deepstream.pipeline import VerificationStats

    stats = VerificationStats(started_at_s=1.0, frames=30)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("jetson.deepstream.pipeline.time.monotonic", lambda: 2.0)
        assert stats.current_pipeline_fps() == pytest.approx(30.0)


def test_gpu_osd_h264_tail_stays_on_nvmm_and_defaults_to_local_sink(tmp_path):
    pipeline = _pipeline_description(
        input_file=tmp_path / "input.mp4",
        live_argus=False,
        rtp_input_port=None,
        argus_sensor_id=0,
        argus_sensor_mode=4,
        argus_width=1280,
        argus_height=720,
        argus_fps=60,
        nvinfer_config=tmp_path / "nvinfer.txt",
        paced=True,
        tracker="nvsort",
        gpu_osd=True,
        return_h264=True,
        return_udp_host=None,
        return_udp_port=None,
        return_h264_file=None,
    )

    assert "nvdsosd name=osd process-mode=1" in pipeline
    assert "nvvideoconvert name=osd_rgba_convert" in pipeline
    assert "video/x-raw(memory:NVMM),format=RGBA" in pipeline
    assert "video/x-raw(memory:NVMM),format=NV12" in pipeline
    assert "nvv4l2h264enc name=encoder" in pipeline
    assert "h264parse name=h264parse" in pipeline
    assert "fakesink name=sink sync=false" in pipeline
    assert "appsrc" not in pipeline


def test_gpu_osd_h264_udp_tail_uses_idcs_return_payload_type(tmp_path):
    pipeline = _pipeline_description(
        input_file=None,
        live_argus=True,
        rtp_input_port=None,
        argus_sensor_id=0,
        argus_sensor_mode=4,
        argus_width=1280,
        argus_height=720,
        argus_fps=60,
        nvinfer_config=tmp_path / "nvinfer.txt",
        paced=False,
        tracker="none",
        gpu_osd=True,
        return_h264=True,
        return_udp_host="127.0.0.1",
        return_udp_port=5601,
        return_h264_file=None,
        return_width=1280,
        return_height=720,
        return_fps=30,
        return_bitrate_kbps=7000,
    )

    assert "rtph264pay name=rtp_pay pt=97 config-interval=1" in pipeline
    assert 'multiudpsink name=return_udp clients="127.0.0.1:5601"' in pipeline
    assert 'return_session.send_rtp_src_0 ! idcsresyncqueue name=return_wire' in pipeline
    assert 'rtpbin name=return_session rtp-profile=avpf' in pipeline
    assert 'udpsrc name=return_feedback port=5003' in pipeline
    assert 'return_session.recv_rtcp_sink_0' in pipeline
    assert "videorate name=return_rate drop-only=true max-rate=30" in pipeline
    assert "framerate=30/1" in pipeline
    assert "bitrate=7000000" in pipeline
    assert "iframeinterval=1 idrinterval=1" in pipeline
    assert "vbv-size" not in pipeline  # 0 keeps the encoder default
    assert "queue leaky=downstream max-size-buffers=1" in pipeline



def test_return_vbv_caps_the_encoder_buffer(tmp_path):
    pipeline = _pipeline_description(
        input_file=None, live_argus=True, rtp_input_port=None, argus_sensor_id=0, argus_sensor_mode=4,
        argus_width=1280, argus_height=720, argus_fps=60, nvinfer_config=tmp_path / "nvinfer.txt",
        paced=False, tracker="none", gpu_osd=True, return_h264=True, return_udp_host="127.0.0.1",
        return_udp_port=5601, return_h264_file=None, return_width=1280, return_height=720,
        return_fps=30, return_bitrate_kbps=20000, return_iframe_interval=30, return_vbv_bits=666667,
    )

    assert "iframeinterval=30 idrinterval=30 vbv-size=666667 num-B-Frames=0" in pipeline

def test_return_video_mirrors_share_one_encode(tmp_path):
    pipeline = _pipeline_description(
        input_file=None, live_argus=True, rtp_input_port=None, argus_sensor_id=0, argus_sensor_mode=4,
        argus_width=1280, argus_height=720, argus_fps=60, nvinfer_config=tmp_path / "nvinfer.txt",
        paced=False, tracker="none", gpu_osd=True, return_h264=True, return_udp_host="192.168.0.1",
        return_udp_port=5002, return_h264_file=None, return_mirror_hosts=("192.168.0.3",),
    )
    assert 'multiudpsink name=return_udp clients="192.168.0.1:5002,192.168.0.3:5002"' in pipeline
    assert 'multiudpsink name=return_reports clients="192.168.0.1:5004,192.168.0.3:5004"' in pipeline
    assert pipeline.count("nvv4l2h264enc") == 1


def test_header_correlator_is_ordered_bounded_and_never_fabricates_identity():
    correlator = HeaderCorrelator(capacity=2)
    assert correlator.push_mapping({"frame_id": 10, "src_ts_ms": 100})
    assert correlator.push_mapping({"type": "CamState", "frame_id": 11, "src_ts_ms": 117})
    assert correlator.push_mapping({"frame_id": 12, "src_ts_ms": 133})
    assert not correlator.push_mapping({"frame_id": 12, "src_ts_ms": 134})

    first = correlator.match_next()
    second = correlator.match_next()
    empty = correlator.match_next()

    assert first.header is not None and first.header.frame_id == 11
    assert first.dropped_stale == 1
    assert second.header is not None and second.header.src_ts_ms == 133
    assert empty.header is None
    assert correlator.dropped_nonmonotonic == 1


def test_tracker_only_objects_count_consecutive_missed_frames():
    from jetson.deepstream.metadata_adapter import MissedFrameCounter

    timing = FrameTiming(frame_id=1, src_ts_ms=0, rx_ts_ms=0, infer_ts_ms=0, img_w=1280, img_h=720,
                         source_clock_domain="pc_monotonic")
    counter = MissedFrameCounter()

    def frame(confidence):
        snapshot = perception_snapshot_from_metadata(
            timing, [_object(left=100, top=100, width=50, height=50, confidence=confidence, object_id=7)], counter)
        (track,) = snapshot.tracks
        return track

    assert frame(0.9).missed_frames == 0
    shadow = frame(-0.1)  # NvDCF carried the target without a detection
    assert shadow.missed_frames == 1 and shadow.confidence == 0.0
    assert frame(-0.1).missed_frames == 2
    assert frame(0.8).missed_frames == 0  # re-detected
    # Without a counter the adapter stays stateless.
    stateless = perception_snapshot_from_metadata(
        timing, [_object(left=1, top=1, width=5, height=5, confidence=-0.1, object_id=7)])
    assert stateless.tracks[0].missed_frames == 0


def test_tracker_profile_selects_the_nvtracker_config():
    from jetson.deepstream.pipeline import TRACKER_CONFIGS

    common = dict(input_file=None, live_argus=False, rtp_input_port=5000, argus_sensor_id=0,
                  argus_sensor_mode=4, argus_width=1280, argus_height=720, argus_fps=60,
                  nvinfer_config=Path("configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt"),
                  paced=False, gpu_osd=False, return_h264=False, return_udp_host=None,
                  return_udp_port=None, return_h264_file=None)
    nvdcf = _pipeline_description(tracker="nvdcf", **common)
    assert f"ll-config-file={TRACKER_CONFIGS['nvdcf']}" in nvdcf
    assert TRACKER_CONFIGS["nvdcf"].is_file()
    assert "nvtracker" not in _pipeline_description(tracker="none", **common)


def test_raw_detector_output_and_tracker_output_are_both_published():
    from jetson.deepstream.metadata_adapter import MissedFrameCounter, object_meta_to_observation_v2

    timing = FrameTiming(frame_id=3, src_ts_ms=0, rx_ts_ms=0, infer_ts_ms=0, img_w=1280, img_h=720,
                         source_clock_domain="pc_monotonic")
    raw = [object_meta_to_observation_v2(_object(left=100, top=100, width=40, height=40, confidence=0.45),
                                         img_w=1280, img_h=720)]
    tracked = [_object(left=102, top=101, width=40, height=40, confidence=0.45, object_id=5)]
    snapshot = perception_snapshot_from_metadata(timing, tracked, MissedFrameCounter(), raw_detections=raw)
    assert len(snapshot.detections) == 1 and snapshot.detections[0].confidence == pytest.approx(0.45)
    assert [t.track_id for t in snapshot.tracks] == [5]
    # A frame where YOLO saw nothing but the tracker carried the target:
    miss = perception_snapshot_from_metadata(
        timing, [_object(left=104, top=101, width=40, height=40, confidence=-0.1, object_id=5)],
        MissedFrameCounter(), raw_detections=[])
    assert miss.detections == () and miss.tracks[0].missed_frames == 1


def test_gated_shadow_estimates_become_tracker_only_tracks():
    from jetson.deepstream.metadata_adapter import MissedFrameCounter, ObjectObservationV2
    from common.perception import NormalizedBoxV2

    timing = FrameTiming(frame_id=9, src_ts_ms=0, rx_ts_ms=0, infer_ts_ms=0, img_w=1280, img_h=720,
                         source_clock_domain="pc_monotonic")
    counter = MissedFrameCounter()
    shadow = ObjectObservationV2(box=NormalizedBoxV2(x=0.5, y=0.5, w=0.05, h=0.05), class_id="1",
                                 confidence=0.3, track_id=4, detector_matched=False)
    snapshot = perception_snapshot_from_metadata(timing, [], counter, raw_detections=[], shadow_tracks=[shadow])
    assert [(t.track_id, t.missed_frames) for t in snapshot.tracks] == [(4, 1)]
    # A shadow entry for a target the tracker already reported is ignored.
    reported = perception_snapshot_from_metadata(
        timing, [_object(left=640, top=360, width=60, height=40, confidence=0.5, object_id=4)], counter,
        raw_detections=[], shadow_tracks=[shadow])
    assert [(t.track_id, t.missed_frames) for t in reported.tracks] == [(4, 0)]


def test_coasting_boxes_carry_tracker_confidence_and_pass_one_gate():
    from jetson.deepstream.metadata_adapter import MissedFrameCounter

    timing = FrameTiming(frame_id=1, src_ts_ms=0, rx_ts_ms=0, infer_ts_ms=0, img_w=1280, img_h=720,
                         source_clock_domain="pc_monotonic")
    counter = MissedFrameCounter()

    def coasting(tracker_confidence, **gate):
        obj = _object(left=100, top=100, width=50, height=50, confidence=-0.1, object_id=7)
        obj.tracker_confidence = tracker_confidence
        return perception_snapshot_from_metadata(timing, [obj], counter, **gate).tracks

    (track,) = coasting(0.45)
    assert track.confidence == 0.45 and track.missed_frames == 1
    assert coasting(0.1, coast_min_confidence=0.3) == ()  # low tracker confidence: a ghost
    (track,) = coasting(0.5, coast_min_confidence=0.3)
    assert track.missed_frames == 3  # gated frames still count as missed
    assert coasting(0.5, coast_min_confidence=0.3, coast_max_frames=4) == ()  # 4th missed frame
    # A detection is never gated.
    fresh = _object(left=100, top=100, width=50, height=50, confidence=0.2, object_id=7)
    assert len(perception_snapshot_from_metadata(timing, [fresh], counter, coast_min_confidence=0.9).tracks) == 1


def _obs(track_id, x, y, w=0.02, h=0.03, matched=True):
    from jetson.deepstream.metadata_adapter import ObjectObservationV2
    from common.perception import NormalizedBoxV2
    return ObjectObservationV2(box=NormalizedBoxV2(x=x, y=y, w=w, h=h), class_id="0",
                               confidence=0.8, track_id=track_id, detector_matched=matched)


def test_stitcher_keeps_one_id_when_the_tracker_reidentifies_a_drone():
    from jetson.deepstream.metadata_adapter import TrackIdStitcher

    stitcher = TrackIdStitcher(max_gap_frames=45)
    ids = []
    for frame in range(10):  # track 5 moving right 2 px/frame
        (o,) = stitcher.apply([_obs(5, 0.5 + frame * 2 / 1280, 0.4)], img_w=1280, img_h=720)
        ids.append(o.track_id)
    for _ in range(8):  # detection gap
        stitcher.apply([], img_w=1280, img_h=720)
    # NvDCF starts id 9 where track 5 should be by now (18 frames later).
    (o,) = stitcher.apply([_obs(9, 0.5 + 18 * 2 / 1280, 0.4)], img_w=1280, img_h=720)
    assert set(ids) == {5} and o.track_id == 5 and stitcher.stitched == 1
    # Far away or much larger: a different drone keeps its own id.
    far = stitcher.apply([_obs(9, 0.5 + 18 * 2 / 1280, 0.4), _obs(11, 0.1, 0.1)], img_w=1280, img_h=720)
    assert sorted(o.track_id for o in far) == [5, 11]


def test_stitcher_publishes_one_track_per_drone_under_the_older_id():
    from jetson.deepstream.metadata_adapter import TrackIdStitcher

    stitcher = TrackIdStitcher()
    stitcher.apply([_obs(3, 0.3, 0.3, matched=False)], img_w=1280, img_h=720)
    both = stitcher.apply([_obs(3, 0.3, 0.3, matched=False), _obs(8, 0.301, 0.3)], img_w=1280, img_h=720)
    assert [(o.track_id, o.detector_matched) for o in both] == [(3, True)]  # the detected box, older id
    # The id holds on the next frame once only the new tracker id remains.
    (o,) = stitcher.apply([_obs(8, 0.302, 0.3)], img_w=1280, img_h=720)
    assert o.track_id == 3 and stitcher.duplicates_dropped == 1


def test_stitcher_does_not_reuse_ids_lost_long_ago():
    from jetson.deepstream.metadata_adapter import TrackIdStitcher

    stitcher = TrackIdStitcher(max_gap_frames=5)
    stitcher.apply([_obs(2, 0.5, 0.5)], img_w=1280, img_h=720)
    for _ in range(10):
        stitcher.apply([], img_w=1280, img_h=720)
    (o,) = stitcher.apply([_obs(4, 0.5, 0.5)], img_w=1280, img_h=720)
    assert o.track_id == 4


def test_snapshot_deduplicates_live_shadow_and_stitcher_output():
    from dataclasses import replace
    from unittest.mock import Mock
    timing = FrameTiming(frame_id=1, src_ts_ms=1, rx_ts_ms=2, infer_ts_ms=3,
                         img_w=1280, img_h=720)
    live = [_object(left=100, top=100, width=50, height=50, object_id=7,
                    confidence=confidence) for confidence in (.3, .9, .6)]
    shadow = [_obs(7, .5, .5, matched=False), _obs(8, .4, .4, matched=False),
              replace(_obs(8, .6, .6, matched=False), confidence=.95)]
    snapshot = perception_snapshot_from_metadata(timing, live, shadow_tracks=shadow)
    assert [(o.track_id, o.confidence) for o in snapshot.tracks] == [(7, .9), (8, .95)]
    assert snapshot.tracks[0].box.x == 100/1280
    stitcher = Mock()
    stitcher.apply.return_value = [_obs(4, .2, .2), _obs(4, .8, .8)]
    assert len(perception_snapshot_from_metadata(timing, live, stitcher=stitcher).tracks) == 1


def test_stitched_aliases_diverging_after_bypass_never_duplicate_a_public_id():
    from jetson.deepstream.metadata_adapter import TrackIdStitcher
    stitcher = TrackIdStitcher()
    stitcher.apply([_obs(3, .3, .3, matched=False), _obs(8, .301, .3)], img_w=1280, img_h=720)
    # Two native aliases return at very different locations after YOLO resumes.
    # The old fallback assigned native 3 twice when native 8 claimed stable 3.
    out = stitcher.apply([_obs(8, .31, .3), _obs(3, .8, .8, matched=False)], img_w=1280, img_h=720)
    assert sorted(o.track_id for o in out) == [3, 8]
    out = stitcher.apply([_obs(8, .32, .3), _obs(8, .9, .9)], img_w=1280, img_h=720)
    assert len(out) == 1 and out[0].track_id == 8


def test_return_rate_gate_halves_a_60fps_stream_by_arrival_time():
    from jetson.deepstream.pipeline import ReturnRateGate

    gate = ReturnRateGate(30)
    passed = sum(gate.admit(i / 60 + (0.003 if i % 7 == 0 else 0.0)) for i in range(600))  # jittered 60 fps
    assert 295 <= passed <= 305
    gate = ReturnRateGate(30)
    assert sum(gate.admit(i / 20) for i in range(200)) == 200  # slower input passes whole


def test_argus_flip_method_rotates_before_the_muxer(tmp_path):
    import pytest as _pytest
    from jetson.deepstream.runtime import _argus_flip_method

    def pipeline(flip):
        return _pipeline_description(
            input_file=None, live_argus=True, rtp_input_port=None, argus_sensor_id=0,
            argus_sensor_mode=4, argus_width=1280, argus_height=720, argus_fps=60,
            nvinfer_config=tmp_path / "nvinfer.txt", paced=False, tracker="none", gpu_osd=False,
            return_h264=False, return_udp_host=None, return_udp_port=None, return_h264_file=None,
            argus_flip_method=flip,
        )

    upside_down = pipeline(2)
    camera, flip, mux = (upside_down.index(k) for k in
                         ("nvarguscamerasrc", "nvvideoconvert name=camera_flip flip-method=2", "mux.sink_0"))
    assert camera < flip < mux
    assert "camera_flip" not in pipeline(0)
    assert _argus_flip_method({"argus_flip_method": 2}) == 2
    assert _argus_flip_method({}) == 0
    with _pytest.raises(ValueError, match="argus_flip_method"):
        _argus_flip_method({"argus_flip_method": 1})  # 90 deg would swap width and height


def test_argus_white_balance_mode_reaches_the_camera(tmp_path):
    import pytest as _pytest
    from jetson.deepstream.runtime import _argus_wb_mode

    pipeline = _pipeline_description(
        input_file=None, live_argus=True, rtp_input_port=None, argus_sensor_id=0,
        argus_sensor_mode=4, argus_width=1280, argus_height=720, argus_fps=60,
        nvinfer_config=tmp_path / "nvinfer.txt", paced=False, tracker="none", gpu_osd=False,
        return_h264=False, return_udp_host=None, return_udp_port=None, return_h264_file=None,
        argus_wb_mode=3,
    )
    assert "nvarguscamerasrc name=camera sensor_id=0 sensor-mode=4 wbmode=3 !" in pipeline
    assert _argus_wb_mode({}) == 1 and _argus_wb_mode({"argus_wb_mode": 5}) == 5
    with _pytest.raises(ValueError, match="argus_wb_mode"):
        _argus_wb_mode({"argus_wb_mode": 12})


class _Colour:
    def set(self, *rgba):
        self.rgba = rgba


def _osd_text():
    return SimpleNamespace(font_params=SimpleNamespace(font_color=_Colour()), text_bg_clr=_Colour())


def _osd_rect(**values):
    return SimpleNamespace(border_color=_Colour(), **values)


def test_osd_labels_follow_stitched_ids_and_label_shadow_targets():
    from common.ui_style import RED, unit_rgb
    from common.perception import NormalizedBoxV2
    from jetson.deepstream.metadata_adapter import ObjectObservationV2
    from jetson.deepstream.pipeline import _decorate_osd_metadata

    display = SimpleNamespace(rect_params=[_osd_rect() for _ in range(16)],
                              text_params=[_osd_text() for _ in range(16)])
    added = []
    pyds = SimpleNamespace(nvds_acquire_display_meta_from_pool=lambda _batch: display,
                           nvds_add_display_meta_to_frame=lambda _frame, meta: added.append(meta))
    frame = SimpleNamespace(source_frame_width=1280, source_frame_height=720)
    # NvDCF re-identified the target as tracker id 9; the stitcher publishes it as 4.
    reidentified = SimpleNamespace(object_id=9, confidence=0.8, class_id=0,
                                   rect_params=_osd_rect(left=100.0, top=100.0,width=60.,height=40.), text_params=_osd_text())
    other = SimpleNamespace(object_id=5, confidence=-0.1, class_id=0,
                            rect_params=_osd_rect(left=300.0, top=300.0,width=60.,height=40.), text_params=_osd_text())
    shadow = ObjectObservationV2(track_id=11, box=NormalizedBoxV2(x=0.5, y=0.5, w=0.05, h=0.05),
                                 class_id="0", confidence=0.4, detector_matched=False)
    stable = {9: 4, 11: 7}.get
    assessment = TrackAssessmentV2(track_id=4, distance_m=42.0)
    _decorate_osd_metadata(pyds, None, frame, [reidentified, other], target_track_id=4,
                           class_labels={0: "drone"}, target_assessment=assessment,
                           shadow_boxes=[shadow], stable_id=lambda raw: stable(raw, raw))
    assert reidentified.text_params.display_text == "TGT drone 42 m 0.80"
    assert reidentified.rect_params.border_color.rgba[:3] == unit_rgb(RED)
    assert other.text_params.display_text == "drone COAST"
    assert display.num_rects == 1 and display.num_labels == 1
    assert display.text_params[0].display_text == "drone COAST"
    assert added == [display]

    # The same shadow box as the selected target gets the target label.
    _decorate_osd_metadata(pyds, None, frame, [], target_track_id=7, class_labels={0: "drone"},
                           target_assessment=TrackAssessmentV2(track_id=7, distance_m=30.0),
                           shadow_boxes=[shadow], stable_id=lambda raw: stable(raw, raw))
    assert display.text_params[0].display_text == "TGT drone 30 m COAST"
    assert display.rect_params[0].border_color.rgba[:3] == unit_rgb(RED)


def test_stitcher_reports_published_ids():
    from jetson.deepstream.metadata_adapter import TrackIdStitcher

    stitcher = TrackIdStitcher()
    assert stitcher.stable_id(12) == 12
    stitcher._stable_of[13] = 12
    assert stitcher.stable_id(13) == 12


def test_primary_input_guard_removes_only_objects_and_preserves_current_frame_identity():
    from types import SimpleNamespace as NS
    from jetson.deepstream.metadata_adapter import clear_primary_input_objects
    one,two=object(),object()
    tail=NS(data=two,next=None);head=NS(data=one,next=tail)
    frame=NS(obj_meta_list=head,buf_pts=12345,frame_num=7,user_meta=object())
    original_user_meta=frame.user_meta;batch=NS(frame_meta_list=NS(data=frame,next=None));removed=[]
    def remove(current,obj):
        assert current is frame
        removed.append(obj)
        # Simulate invalidation of the link being returned to the native pool.
        link=current.obj_meta_list;current.obj_meta_list=link.next;link.next=None
    api=NS(gst_buffer_get_nvds_batch_meta=lambda _:batch,
        NvDsFrameMeta=NS(cast=lambda x:x),NvDsObjectMeta=NS(cast=lambda x:x),
        nvds_remove_obj_meta_from_frame=remove)
    assert clear_primary_input_objects(api,object())==2
    assert removed==[one,two] and frame.obj_meta_list is None
    assert (frame.buf_pts,frame.frame_num,frame.user_meta)==(12345,7,original_user_meta)
    assert clear_primary_input_objects(api,object())==0
    api.gst_buffer_get_nvds_batch_meta=lambda _:None
    assert clear_primary_input_objects(api,object())==0
