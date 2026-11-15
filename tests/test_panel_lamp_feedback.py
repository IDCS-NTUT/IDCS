from types import SimpleNamespace
from rpi.display.menu_link import panel_feedback


def test_feedback_reports_cached_output_levels_instead_of_unmuted_requests(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"smbus",SimpleNamespace(SMBus=object))
    from rpi.manual_control import ManualSwitchIO
    io=object.__new__(ManualSwitchIO)
    io._ready=True;io._gpio=SimpleNamespace(LOW=0,HIGH=1)
    io._outputs={'fire_control_lamp':22,'safety_lamp':25,'green_light':18,'yellow_light':23,'red_light':24}
    io._last_out={22:0,25:1,18:0,23:1,24:0}
    io._output_active_level='low'
    outputs=io.lamp_outputs()
    assert outputs==dict(fire_control_lamp=True,safety_lamp=False,green_light=True,yellow_light=False,red_light=True)
    feedback=panel_feedback('ARMED',dict(emergency=False,lamp_outputs=outputs,
        indicators=dict(yellow_light=True,red_light=False)))
    assert feedback['lamps']==outputs  # quiet yellow and fault-only red are preserved
    io._ready=False
    assert all(v is None for v in io.lamp_outputs().values())


def test_old_peer_missing_output_cache_is_unknown_instead_of_off():
    feedback=panel_feedback('SAFE',dict(indicators=dict(yellow_light=True)))
    assert all(v is None for v in feedback['lamps'].values())
