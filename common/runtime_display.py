"""Read-only resident display adapter; never motion or clock authority.

Only the coordinator's applied status chooses a cohort. Telemetry cannot switch
sources, retire a session, or refresh a duplicate. Ages are producer-local lag
plus receiver residence, with network transit explicitly unknown. These latest
samples are not an exact returned-video-frame join.
"""
from dataclasses import dataclass
import math

from common.hud_telemetry import HudView, STALE_S
from common.runtime_state import MotionPose, RuntimePerception, RuntimeSelection, RuntimeToken
from common.runtime_telemetry import RuntimeControlTelemetry, RuntimeSceneTelemetry

MAX_BYTES = 262144


@dataclass(frozen=True)
class DisplaySample:
    sequence: int
    producer_ns: int
    received_s: float
    lag_s: float
    value: object


class RuntimeDisplayState:
    def __init__(self):
        self.token = self.selection = None
        self.revision = -1
        self.status_received_s = None
        self.samples = {}
        self.retired_coordinators = set()
        self.hil = None

    def on_agent(self, state, now_s):
        """Accept only applied coordinator state, never a requested selection."""
        if not math.isfinite(now_s) or now_s < 0 or not isinstance(state, dict):return False
        runtime = state.get('runtime')
        if not isinstance(runtime, dict):return False
        try:
            token = RuntimeToken.model_validate(runtime['token'])
            selection = RuntimeSelection.model_validate(runtime['selection'])
            revision = runtime['revision']
        except (KeyError, TypeError, ValueError):return False
        if (type(revision) is not int or revision < 0 or token.backend != selection.backend
                or token.coordinator_session in self.retired_coordinators):return False
        previous = self.token
        if previous is not None and previous.coordinator_session == token.coordinator_session:
            if revision < self.revision:return False
            if revision == self.revision and (token != previous or selection != self.selection):return False
        if token != previous:
            if previous is not None and previous.coordinator_session != token.coordinator_session:
                if len(self.retired_coordinators) >= 64:
                    self.status_received_s = None
                    raise ValueError('display coordinator retirement limit; restart display')
                self.retired_coordinators.add(previous.coordinator_session)
            self.samples.clear()
        self.token, self.selection, self.revision = token, selection, revision
        self.status_received_s = now_s
        self.hil=runtime.get('hil')
        return True

    def receive(self, name, raw, now_s):
        if name not in ('pose', 'diagnostics', 'perception', 'scene'):raise ValueError('unknown resident display input')
        if not math.isfinite(now_s) or now_s < 0:return False
        if self.token is None or self.selection.source == 'none':return False
        if not isinstance(raw, (bytes, str)) or len(raw) > MAX_BYTES:
            raise ValueError('invalid/oversized resident display input')
        schema = dict(pose=MotionPose, diagnostics=RuntimeControlTelemetry,
            perception=RuntimePerception, scene=RuntimeSceneTelemetry)[name]
        envelope = schema.model_validate_json(raw)
        if envelope.token != self.token:return False
        lag = 0.
        if name == 'pose':
            value = envelope.state
            sequence = stamp = value.state_monotonic_ns
            lag = (stamp - min(value.pan_sample_monotonic_ns, value.tilt_sample_monotonic_ns)) / 1e9
        elif name == 'diagnostics':
            value = envelope.diagnostics
            expected_clock = 'pc_monotonic' if self.selection.source == 'sim' else 'jetson_monotonic'
            if envelope.observation.source_clock_domain not in (None, expected_clock):return False
            sequence, stamp = value.intent_sequence, value.created_monotonic_ns
            lag = (stamp - envelope.observation.created_monotonic_ns) / 1e9
        elif name == 'perception':
            value = envelope.snapshot
            expected_clock = 'pc_monotonic' if self.selection.source == 'sim' else 'jetson_monotonic'
            if value.frame.source_clock_domain != expected_clock:return False
            sequence, stamp = value.sequence, value.frame.observed_time_ns
        else:
            if self.selection.source!='sim' or envelope.scene!=self.selection.scene:return False
            value = envelope
            sequence, stamp = value.frame_id, value.source_time_ns
            lag = value.relay_age_ns/1e9
        previous = self.samples.get(name)
        if previous is not None and (sequence <= previous.sequence or stamp <= previous.producer_ns):return False
        self.samples[name] = DisplaySample(sequence, stamp, now_s, lag, value)
        return True

    def current(self, name, now_s):
        if (self.token is None or self.selection.source == 'none' or self.status_received_s is None
                or not 0 <= now_s-self.status_received_s <= 5):return None, None
        sample = self.samples.get(name)
        if sample is None:return None, None
        age = now_s-sample.received_s+sample.lag_s
        return (sample.value if 0 <= age <= STALE_S else None), age

    def view(self, now_s, *, video_live=True):
        if (not video_live or self.selection is None or self.selection.source == 'none'
                or self.status_received_s is None or not 0 <= now_s-self.status_received_s <= 5):
            return HudView('UNAVAILABLE', '', age_basis='latest; transit unknown')
        pose, pose_age = self.current('pose', now_s)
        diagnostics, diag_age = self.current('diagnostics', now_s)
        perception, perception_age = self.current('perception', now_s)
        source = 'CAMERA' if self.selection.source == 'camera' else (
            'SIM-ONLY' if self.selection.backend != 'real' else 'SIM HIL')
        if self.selection.source=='camera' and self.selection.backend=='real':source='CAMERA REAL'
        if isinstance(self.hil,dict) and self.hil.get('error'):source+=' / '+str(self.hil.get('state') or 'UNKNOWN')
        pose_data = None if pose is None else pose.model_dump(mode='json')
        if pose_data is not None and self.selection.source == 'sim':
            scene, _age = self.current('scene', now_s)
            pose_data['sim_scene'] = self.selection.scene
            pose_data['swarm_score'] = None if scene is None or scene.score is None else scene.score.model_dump(mode='json')
        return HudView(source, self.token.source_session, pose=pose_data,
            diagnostics=None if diagnostics is None else diagnostics.model_dump(mode='json'),
            perception=None if perception is None else perception.model_dump(mode='json'),
            pose_age_s=pose_age, diagnostics_age_s=diag_age, perception_age_s=perception_age,
            age_basis='producer lag + rx age; transit unknown; latest, not frame-joined',
            processing_mode=self.selection.processing)
