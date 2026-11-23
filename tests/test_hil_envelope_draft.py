import json
from pathlib import Path

from common.resident_hil import HilEnvelope

PATH = Path(__file__).resolve().parents[1] / 'deploy/hil/envelope-yaw-b-20261123.json'


def test_single_pitch_envelope_draft_validates():
    env = HilEnvelope.model_validate_json(PATH.read_text())  # as GrantReader parses the grant file
    assert env.addresses == (1, 3) and env.actuation == 'f5_lead'
    assert env.acceleration_limit >= 2.0 and env.rate_limit == 1.0
    assert len(env.digest) == 64


def test_controller_hil_profile_acceleration_matches():
    from common.config import resolve_config_paths
    from common.live_config import runtime_bundle
    root = Path(__file__).resolve().parents[1]
    raw = runtime_bundle(resolve_config_paths(root / 'configs/base')).mutable_copy()['controller']
    assert raw['accel_limit_rad_s2'] == 2.0
    assert raw['accel_limit_rad_s2'] <= json.loads(PATH.read_text())['acceleration_limit']
