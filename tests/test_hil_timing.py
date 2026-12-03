import pytest

from common import hil_timing
from common.hil_timing import HilLimits, HilTuning, check_budget, from_config


def test_defaults_are_the_qualified_values_and_fit_the_budget():
    assert HilLimits().feedback_max_age_ms == 100 and HilLimits().permit_ms == 300 and HilLimits().intent_ttl_ms == 50
    assert all(r["ok"] for r in check_budget(HilLimits(), HilTuning()))


def test_config_overrides_and_rejects_unknown_keys():
    lim, tun = from_config({"resident_hil": {"limits": {"permit_ms": 400}, "tuning": {"renew_interval_ms": 60}}})
    assert lim.permit_ms == 400 and tun.renew_interval_ms == 60 and lim.panel_fresh_ms == 100
    with pytest.raises(ValueError):
        from_config({"resident_hil": {"limits": {"permit_ms_typo": 1}}})


def test_budget_flags_inconsistent_values():
    bad = check_budget(HilLimits(permit_ms=100), HilTuning(renew_interval_ms=50))
    assert not next(r for r in bad if r["check"] == "renewals per permit")["ok"]
    slow = check_budget(HilLimits(), HilTuning(), bus_ms=12.0)
    assert not next(r for r in slow if r["check"].startswith("worst feedback"))["ok"]


def test_base_config_matches_the_defaults_and_the_registry_bounds():
    import json
    from pathlib import Path
    from common.config import load_config_bundle, resolve_config_paths
    lim, tun = from_config(load_config_bundle(resolve_config_paths("configs/base")).mutable_copy())
    assert lim == HilLimits() and tun == HilTuning()
    reg = json.loads(Path("common/config_fields.json").read_text())
    for group, value in (("limits", lim), ("tuning", tun)):
        for name, v in hil_timing.asdict(value).items():
            spec = reg[f"resident_hil.{group}.{name}"]
            if v is None:
                assert "null" in spec["types"], name
                continue
            if isinstance(v, bool):
                assert spec["types"] == ["bool"], name
                continue
            assert spec["min"] <= v <= spec["max"], name


def test_grant_without_or_with_different_limits_is_refused():
    from types import SimpleNamespace as NS
    from common.resident_hil import check_grant_timing
    with pytest.raises(ValueError, match="no timing_limits"):
        check_grant_timing(NS(envelope=NS(timing_limits=None)))
    with pytest.raises(ValueError, match="differ"):
        check_grant_timing(NS(envelope=NS(timing_limits=dict(hil_timing.limits_dict(), permit_ms=999.0))))
    check_grant_timing(NS(envelope=NS(timing_limits=hil_timing.limits_dict())))
