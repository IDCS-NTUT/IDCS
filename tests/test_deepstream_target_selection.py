import queue
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.camera import CameraIntrinsics
from common.config import expand_config_dirs, load_config_bundle
from common.control import ControlConfig
from common.perception import (
    NormalizedBoxV2,
    PerceptionSnapshotV2,
    TargetSelectionV2,
    TrackAssessmentV2,
)
from common.synthetic_perception import load_synthetic_scenario, snapshot_at
from jetson.deepstream import async_target_selection as async_module
from jetson.deepstream.async_target_selection import (
    AsyncDeepStreamTargetSelector,
    _apply_completed_snapshot,
    _result_is_fresh,
)
from jetson.deepstream.target_selection import (
    DeepStreamTargetSelector,
    normalize_snapshot_class_labels,
)
from jetson.deepstream.range_guard import KnownSizeRangeGuard
from jetson.swarm_planner import (
    PlannerDecision,
    PlannerFrameObservation,
    PlannerObservationResult,
    SwarmPlannerRuntime,
)

BASE = expand_config_dirs([Path("configs/base")])


def _synthetic_snapshot(frame_index: int = 2):
    scenario = load_synthetic_scenario(
        Path("tests/fixtures/synthetic_tracking_v1.json")
    )
    return snapshot_at(scenario, frame_index)


def test_person_only_frame_is_unselected_without_loading_learned_runtime():
    selector = DeepStreamTargetSelector.from_paths(
        [
            *BASE,
        ]
    )
    source = _synthetic_snapshot()
    person_tracks = tuple(
        track.model_copy(update={"class_id": "1"})
        for track in source.tracks
    )
    source = source.model_copy(update={"tracks": person_tracks})

    result = selector.select_snapshot(source, now_s=1.0)

    assert result.tracks[0].class_id == "person"
    assert result.selection is None
    assert selector._planner is None


def test_source_session_reset_preserves_loaded_planner_but_retires_history():
    from unittest.mock import Mock
    config=load_config_bundle(BASE).data
    selector=DeepStreamTargetSelector(config)
    selector.bind_source_session('camera-A')
    planner=Mock()
    selector._planner=planner
    selector._previous_target_id=selector._lock_track_id=41
    guard=selector._range_guard
    selector.bind_source_session('sim-B')
    planner.reset_source_history.assert_called_once()
    assert selector._planner is planner and selector._range_guard is not guard
    assert selector._previous_target_id is None and selector._lock_track_id is None
    selector.bind_source_session('sim-B')
    planner.reset_source_history.assert_called_once()


def test_source_reset_invalidates_async_jobs_without_restarting_selector():
    import threading
    selector=_selector_stub(_synthetic_snapshot(),1)
    selector._session_lock=threading.RLock()
    selector._roi_gate=(threading.Event(),threading.Lock(),SimpleNamespace(value=4))
    selector._config=load_config_bundle(BASE).data
    selector._labels={}
    selector._operator=object()
    worker=SimpleNamespace(is_alive=lambda: True);selector._process=worker
    selector.reset_source('sim',processing_mode='roi')
    assert selector._source=='sim' and selector._operator is None
    assert selector._latest is None and selector._roi_gate[0].is_set()
    assert selector._roi_epoch()>4 and selector._process is worker
    selector.reset_source('camera')
    assert not selector._roi_gate[0].is_set() and selector._source=='camera'


def test_planner_source_reset_keeps_engine_and_rejects_old_async_completions():
    from unittest.mock import Mock
    planner=SwarmPlannerRuntime.__new__(SwarmPlannerRuntime)
    planner._track_history={41:object()};planner._last_choice=object()
    planner._latest_model_class_predictions={41:object()}
    planner._async_request_counter=9
    planner._async_latest_result=planner._sync_latest_result=object()
    engine=Mock();planner._learned_tensorrt=engine
    planner._async_result_queue=queue.Queue()
    planner.reset_source_history()
    planner._async_result_queue.put(dict(type='result',request_id=9))
    assert planner._get_async_result((41,),None) is None
    assert planner._learned_tensorrt is engine and not planner._track_history
    assert planner._last_choice is None and planner._sync_latest_result is None


def test_sim_scene_intrinsics_and_known_size_calibration() -> None:
    config = load_config_bundle([*BASE, Path("configs/sim/v2_scene.yaml")]).mutable_copy()
    from common.camera import intrinsics_for_source
    intrinsics = intrinsics_for_source(config, (1280, 720), sim=True)

    # The simulator renders its own camera (135 x 73 deg); SIM frames range with it (2026-11-29). The real camera
    # was measured at 77.3 x 48.5 deg and is used for camera frames only.
    assert intrinsics.fov_deg == pytest.approx((135.0, 73.0))
    assert CameraIntrinsics.from_raw_config(config, (1280, 720)).fov_deg == pytest.approx((77.3, 48.5))
    assert config["sim"]["camera"] == {"fov_x_deg": 135.0, "fov_y_deg": 73.0}
    assert config["camera"]["known_size_ranging"]["dimension"] == "width"
    # The ranging size is the detector's box width for this mesh (calibrated
    # against simulator truth), wider than the mesh's side length.
    assert config["camera"]["known_size_ranging"]["class_sizes_m"]["drone"] == 0.56
    assert config["sim"]["scene"]["targets"][0]["width"] == 0.35


def test_label_normalization_is_available_before_async_policy_results():
    source = _synthetic_snapshot()
    tracks = tuple(
        track.model_copy(update={"class_id": "1"})
        for track in source.tracks
    )
    source = source.model_copy(update={"tracks": tracks})

    result = normalize_snapshot_class_labels(source, {"0": "drone", "1": "person"})

    assert source.tracks[0].class_id == "1"
    assert result.tracks[0].class_id == "person"


def test_v2_selection_uses_guaranteed_synthetic_track_without_model_runtime():
    paths = [
        *BASE,
    ]
    config = load_config_bundle(paths).data
    calls = []

    class DeterministicPlanner:
        def update_and_select_snapshot(self, snapshot, **kwargs):
            calls.append((snapshot, kwargs))
            ranged = snapshot.assessments[0]
            assessment = TrackAssessmentV2.model_validate({
                **ranged.model_dump(mode="json"),
                "priority_score": 0.75,
            })
            return SimpleNamespace(
                selected_track_id=41,
                assessments=(assessment,),
            )

    selector = DeepStreamTargetSelector(
        config,
        planner_factory=lambda _control: DeterministicPlanner(),
    )
    source = _synthetic_snapshot()

    result = selector.select_snapshot(source, now_s=12.5)

    assert source.selection is None
    assert result.selection is not None
    assert result.selection.track_id == 41
    assert result.selection.source_frame_id == 2
    assert result.selection.applied_frame_id == 2
    assert result.selection.selected_time_ns == 12_500_000_000
    assert result.selection.selection_clock_domain == "synthetic"
    assert result.assessments[0].track_id == 41
    assert result.assessments[0].distance_m is not None
    assert result.assessments[0].priority_score == 0.75
    assert calls[0][0].tracks[0].track_id == 41
    assert calls[0][0].tracks[0].class_id == "drone"


def test_swarm_runtime_v2_adapter_returns_immutable_track_assessments():
    runtime = object.__new__(SwarmPlannerRuntime)
    calls = []

    def deterministic_update(observation, **kwargs):
        calls.append((observation, kwargs))
        decision = PlannerDecision(
            chosen_target_id=41,
            chosen_box_index=0,
            expected_total_damage=1.25,
            candidate_results=(),
        )
        return PlannerObservationResult(
            decision=decision,
            assessments=(TrackAssessmentV2(
                track_id=41,
                threat_level="threatening",
                priority_score=0.75,
            ),),
        )

    runtime.update_and_select_observation = deterministic_update
    source = _synthetic_snapshot()

    result = runtime.update_and_select_snapshot(
        source,
        current_time_s=12.5,
        previous_target_id=None,
    )

    assert result.selected_track_id == 41
    assert result.decision.expected_total_damage == 1.25
    assert result.assessments == (
        TrackAssessmentV2(
            track_id=41,
            threat_level="threatening",
            priority_score=0.75,
        ),
    )
    assert isinstance(calls[0][0], PlannerFrameObservation)
    assert calls[0][0].tracks[0].track_id == 41
    assert calls[0][0].tracks[0].class_id == "drone"
    assert source.assessments == ()


def test_v2_selector_composes_with_real_rule_planner_on_synthetic_track():
    paths = [
        *BASE,
    ]
    config = load_config_bundle(paths).mutable_copy()
    config["swarm_eval"]["learned_model"]["enabled"] = False
    selector = DeepStreamTargetSelector(config)

    result = selector.select_snapshot(_synthetic_snapshot(), now_s=12.5)

    assert result.selection is not None
    assert result.selection.track_id == 41
    assert result.assessments[0].track_id == 41
    assert result.assessments[0].distance_m is not None
    assert result.assessments[0].distance_src == "width"
    assert result.assessments[0].threat_level == "suspicious"
    assert result.assessments[0].priority_score == 1.0


def test_async_selector_passes_one_hashed_config_snapshot_to_worker(monkeypatch):
    class FakeQueue:
        def __init__(self):
            self.values = []

        def put_nowait(self, value):
            self.values.append(value)

        def get_nowait(self):
            raise queue.Empty

        def cancel_join_thread(self):
            self.join_cancelled = True

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon
            self.alive = False

        def start(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            self.alive = False

        def terminate(self):
            self.alive = False

    class FakeContext:
        def __init__(self):
            self.process = None

        def Queue(self, maxsize):
            return FakeQueue()

        def Process(self, **kwargs):
            self.process = FakeProcess(**kwargs)
            return self.process

    context = FakeContext()
    monkeypatch.setattr(async_module.mp, "get_context", lambda _method: context)
    selector = AsyncDeepStreamTargetSelector([
        *BASE,
    ])

    assert context.process is not None
    config_snapshot, digest, _requests, _results = context.process.args
    assert isinstance(config_snapshot, dict)
    assert len(digest) == 64
    assert selector.report()["config_digest"] == digest

    selector.close()


def test_async_result_preserves_decision_source_and_names_application_frame():
    scenario = load_synthetic_scenario(
        Path("tests/fixtures/synthetic_tracking_v1.json")
    )
    source = snapshot_at(scenario, 2)
    current = snapshot_at(scenario, 4)
    completed = source.model_copy(update={
        "assessments": (TrackAssessmentV2(track_id=41, priority_score=0.75),),
        "selection": TargetSelectionV2(
            track_id=41,
            source_frame_id=2,
            applied_frame_id=2,
            selected_time_ns=1_205_000_000,
            selection_clock_domain="synthetic",
            policy="deterministic_test",
        ),
    })

    result, selected = _apply_completed_snapshot(current, completed)

    assert selected
    assert result.selection is not None
    assert result.selection.source_frame_id == 2
    assert result.selection.applied_frame_id == 4
    assert result.assessments[0].track_id == 41


def test_async_result_drops_decision_when_track_is_no_longer_present():
    scenario = load_synthetic_scenario(
        Path("tests/fixtures/synthetic_tracking_v1.json")
    )
    source = snapshot_at(scenario, 2)
    current = snapshot_at(scenario, 4).model_copy(update={"tracks": ()})
    completed = source.model_copy(update={
        "assessments": (TrackAssessmentV2(track_id=41, priority_score=0.75),),
        "selection": TargetSelectionV2(
            track_id=41,
            source_frame_id=2,
            applied_frame_id=2,
            selected_time_ns=1_205_000_000,
            selection_clock_domain="synthetic",
            policy="deterministic_test",
        ),
    })

    result, selected = _apply_completed_snapshot(current, completed)

    assert not selected
    assert result.selection is None
    assert result.assessments == ()


def _selected_snapshot(frame_index: int = 2) -> PerceptionSnapshotV2:
    source = _synthetic_snapshot(frame_index)
    frame = source.frame.model_copy(update={"tracker_session": "camera-A"})
    return source.model_copy(update={
        "frame": frame,
        "assessments": (TrackAssessmentV2(track_id=41, priority_score=0.75),),
        "selection": TargetSelectionV2(
            track_id=41, source_frame_id=frame.frame_id,
            applied_frame_id=frame.frame_id, selected_time_ns=frame.observed_time_ns,
            selection_clock_domain=frame.observation_clock_domain, policy="test",
        ),
    })


def _selector_stub(completed: PerceptionSnapshotV2, now_ns: int) -> AsyncDeepStreamTargetSelector:
    selector = object.__new__(AsyncDeepStreamTargetSelector)
    selector._config = load_config_bundle(BASE).mutable_copy()
    selector._config_digest = selector._worker_config_digest = "a" * 64
    selector._labels = {}
    selector._range_guard = KnownSizeRangeGuard(
        load_config_bundle(BASE).mutable_copy(), selector._labels
    )
    selector._poll_operator = lambda: (None, None)
    selector._requests, selector._results = queue.Queue(), queue.Queue()
    selector._latest = {"type": "result", "snapshot": completed.model_dump(mode="json")}
    selector._latest_received_ns = now_ns
    selector._max_result_age_ns = 150_000_000
    selector._operator_sub, selector._operator = None, None
    selector._error = None
    selector.submitted = selector.applied = selector.operator_locked_frames = 0
    return selector


def test_async_result_reuse_requires_recent_same_session_frames(monkeypatch):
    now_ns = 10_000_000_000
    monkeypatch.setattr(async_module.time, "monotonic_ns", lambda: now_ns)
    completed = _selected_snapshot()
    current = _synthetic_snapshot(4).model_copy(update={
        "frame": _synthetic_snapshot(4).frame.model_copy(update={"tracker_session": "camera-A"}),
    })
    # Freeze the source-time interval within the configured 150 ms budget.
    current = current.model_copy(update={"frame": current.frame.model_copy(update={
        "observed_time_ns": completed.frame.observed_time_ns + 100_000_000,
        "source_time_ns": completed.frame.source_time_ns + 100_000_000,
    })})
    assert _result_is_fresh(current, completed, received_ns=now_ns, now_ns=now_ns,
                            max_age_ns=150_000_000)
    selector = _selector_stub(completed, now_ns)
    assert selector.submit_and_apply_snapshot(current).selection.track_id == 41
    assert selector.applied == 1

    for altered in (
        current.model_copy(update={"frame": current.frame.model_copy(update={"observed_time_ns": completed.frame.observed_time_ns + 151_000_000})}),
        current.model_copy(update={"frame": current.frame.model_copy(update={"tracker_session": "camera-B"})}),
        current.model_copy(update={"frame": current.frame.model_copy(update={"source_clock_domain": "another-source"})}),
    ):
        stale = _selector_stub(completed, now_ns)
        result = stale.submit_and_apply_snapshot(altered)
        assert result.selection is None
        assert all(item.priority_score is None for item in result.assessments)
        assert stale._latest is None

    stale = _selector_stub(completed, now_ns - 151_000_000)
    assert stale.submit_and_apply_snapshot(current).selection is None


def test_async_worker_error_discards_prior_selection(monkeypatch):
    now_ns = 10_000_000_000
    monkeypatch.setattr(async_module.time, "monotonic_ns", lambda: now_ns)
    completed = _selected_snapshot()
    selector = _selector_stub(completed, now_ns)
    selector._results.put_nowait({"type": "error", "message": "worker failed"})
    current = completed.model_copy(update={"selection": None, "assessments": ()})
    result = selector.submit_and_apply_snapshot(current)
    assert result.selection is None
    assert all(item.priority_score is None for item in result.assessments)
    assert selector._latest is None and selector._error == "worker failed"


def test_async_publication_drops_old_worker_range_on_current_edge_box(monkeypatch):
    now_ns = 10_000_000_000
    monkeypatch.setattr(async_module.time, "monotonic_ns", lambda: now_ns)
    completed = _selected_snapshot()
    completed = completed.model_copy(update={"assessments": (
        TrackAssessmentV2(track_id=41, distance_m=5.0, distance_src="width",
                          priority_score=0.75),
    )})
    clipped = NormalizedBoxV2(x=0.0, y=0.4, w=0.1, h=0.1)
    current = completed.model_copy(update={
        "tracks": (completed.tracks[0].model_copy(update={"box": clipped}),),
        "selection": None,
        "assessments": (),
    })
    result = _selector_stub(completed, now_ns).submit_and_apply_snapshot(current)

    assert result.selection is not None
    assert result.assessments[0].priority_score == 0.75
    assert result.assessments[0].distance_m is None
    assert result.assessments[0].distance_quality is None


def _carry_selector():
    from jetson.deepstream.async_target_selection import AsyncDeepStreamTargetSelector
    sel = object.__new__(AsyncDeepStreamTargetSelector)
    sel.carried, sel._planner_carry = 0, None
    return sel


def _carry_snapshot(track_ids, *, session="s1", selected=None, policy="swarm_planner", class_id="drone", frame_id=10):
    from common.perception import (NormalizedBoxV2, PerceptionFrameV2, PerceptionSnapshotV2, PerceptionTrackV2,
                                   TargetSelectionV2)
    frame = PerceptionFrameV2(tracker_session=session, frame_id=frame_id, source_time_ns=frame_id, observed_time_ns=frame_id,
                              source_clock_domain="pc_monotonic", observation_clock_domain="jetson_monotonic",
                              width=1280, height=720)
    tracks = tuple(PerceptionTrackV2(track_id=t, box=NormalizedBoxV2(x=0.4, y=0.4, w=0.02, h=0.03), class_id=class_id,
                                     confidence=0.9, missed_frames=0) for t in track_ids)
    selection = None if selected is None else TargetSelectionV2(
        track_id=selected, source_frame_id=frame_id, applied_frame_id=frame_id, selected_time_ns=1,
        selection_clock_domain="jetson_monotonic", policy=policy)
    return PerceptionSnapshotV2(sequence=frame_id, frame=frame, detections=(), tracks=tracks, assessments=(),
                                selection=selection)


def test_planner_choice_carries_over_an_empty_worker_decision_while_its_track_is_present():
    sel = _carry_selector()
    sel._carry_planner_choice(_carry_snapshot([3, 4], selected=3), None, 1.0)
    carried = sel._carry_planner_choice(_carry_snapshot([3, 4], frame_id=11), None, 1.3)
    assert carried.selection.track_id == 3 and carried.selection.applied_frame_id == 11 and sel.carried == 1
    assert sel._carry_planner_choice(_carry_snapshot([3, 4], frame_id=12), None, 1.6).selection is None   # > 0.5 s
    assert sel._carry_planner_choice(_carry_snapshot([4], frame_id=13), None, 1.1).selection is None      # track gone


def test_carry_respects_session_target_classes_and_operator_lock():
    sel = _carry_selector()
    sel._carry_planner_choice(_carry_snapshot([3], selected=3), None, 1.0)
    assert sel._carry_planner_choice(_carry_snapshot([3], session="s2"), None, 1.1).selection is None
    assert sel._carry_planner_choice(_carry_snapshot([3]), ("person",), 1.1).selection is None
    sel._carry_planner_choice(_carry_snapshot([3], selected=3, policy="operator_lock"), None, 1.2)
    assert sel._carry_planner_choice(_carry_snapshot([3]), None, 1.3).selection is None


def test_dead_selection_worker_cannot_apply_cached_or_operator_selection():
    selector = _selector_stub(_selected_snapshot(), 10_000_000_000)
    selector._process = SimpleNamespace(is_alive=lambda: False, exitcode=-6)
    selector._planner_carry = object()
    selector.carried = 0
    source = _selected_snapshot()
    result = selector.submit_and_apply_snapshot(source)
    assert result.selection is None and selector._latest is None
    assert selector._planner_carry is None and selector._requests.empty()
    assert 'exitcode=-6' in selector.report()['error']
    with pytest.raises(RuntimeError, match='selection worker exited'):
        selector.pause_for_roi()


def test_pose_receiver_drains_during_idle_and_roi_pause_and_closes(monkeypatch):
    import threading
    from jetson.deepstream import mount_pose
    calls = []
    class Pose:
        def __init__(self, endpoint):
            assert endpoint == 'fixture-only'
        def poll(self, *, max_messages):
            assert not gate[1].locked()
            calls.append(('poll', max_messages))
        def pose_at(self, *args):
            pytest.fail('paused policy must not run')
        def close(self): calls.append(('close',))
    monkeypatch.setattr(mount_pose, 'MountPoseHistory', Pose)
    monkeypatch.setattr(async_module, 'DeepStreamTargetSelector', lambda _: object())
    gate = (threading.Event(), threading.Lock(), SimpleNamespace(value=1))
    gate[0].set()
    class Requests:
        count = 0
        def get(self, *, timeout):
            assert 0 <= timeout <= .05
            self.count += 1
            if self.count == 1: raise queue.Empty
            if self.count == 2: return {'roi_epoch': 1}
            return {'type': 'stop'}
        def get_nowait(self): raise queue.Empty
    results = queue.Queue()
    async_module._worker({'swarm_eval': {'intent_model': {'enabled': True}},
                          'net': {'zmq_gimbal_state': 'fixture-only'}},
                         'digest', Requests(), results, gate)
    assert calls == [('poll', 256)] * 3 + [('close',)]
    assert results.get_nowait()['type'] == 'ready'
    assert results.empty()



@pytest.mark.parametrize("domain,fov", (("pc_monotonic", (135.0, 73.0)), ("jetson_monotonic", (77.3, 48.5))))
def test_range_guard_uses_the_sim_camera_for_sim_frames(domain, fov):
    # 2026-11-29: SIM frames ranged with the real camera came out ~3x too far (fx 800 vs 265 px).
    from jetson.deepstream.range_guard import KnownSizeRangeGuard
    config = load_config_bundle(list(BASE)).mutable_copy()
    guard = KnownSizeRangeGuard(config, {"0": "drone", "1": "person"})
    snapshot = _synthetic_snapshot()
    frame = snapshot.frame.model_copy(update={"source_clock_domain": domain})
    guard.apply(snapshot.model_copy(update={"frame": frame}), now_s=1.0)
    assert guard._intrinsics.fov_deg == pytest.approx(fov)
