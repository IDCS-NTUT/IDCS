import pytest

from common.uplink_rtp import uplink_receiver_head, UPLINK_PACKET_QUEUE, UPLINK_RECEIVE_QUEUE, native_packet_counters
from types import SimpleNamespace


def test_uplink_queue_has_complete_au_resync_before_identity_and_depay():
    text = uplink_receiver_head(5000)
    assert text.index('uplink_session') < text.index('rtp_packets') < text.index('rtp_depay')
    assert 'idcsresyncqueue name=rtp_packets mode=rtp' in text
    assert UPLINK_PACKET_QUEUE in text and 'leaky' not in text
    assert 'latency=50 drop-on-latency=false' in text
    assert 'payload=96,clock-rate=90000' in text
    assert text.index('rtp_receive') < text.index('uplink_session')
    assert UPLINK_RECEIVE_QUEUE in text


@pytest.mark.parametrize('port', [0, 65536, True, '5000'])
def test_invalid_uplink_port_is_rejected(port):
    with pytest.raises(ValueError):uplink_receiver_head(port)


def test_explicit_socket_reserve_retains_packet_timing_and_is_not_a_host_change():
    normal=uplink_receiver_head(5000)
    reserved=uplink_receiver_head(5000,socket_buffer_bytes=212992)
    assert reserved.replace('buffer-size=212992 ','')==normal
    for invalid in (True,-1,2**31,'212992'):
        with pytest.raises(ValueError):uplink_receiver_head(5000,socket_buffer_bytes=invalid)


def test_packet_diagnostics_are_native_and_polled_without_python_packet_callbacks():
    text = uplink_receiver_head(5000, native_counters=True)
    assert text.index('sim_udp_counter') < text.index('rtpbin name=uplink_session') < text.index('sim_jitter_counter') < text.index('rtp_packets')
    # The original packet timing/queue policy is retained around the counters.
    assert text.replace('identity name=sim_udp_counter silent=true ! ', '').replace(
        'identity name=sim_jitter_counter silent=true ! ', '') == uplink_receiver_head(5000)
    counts = {'sim_udp_counter': {'num-buffers': 486, 'num-bytes': 553419},
              'sim_jitter_counter': {'num-buffers': 439, 'num-bytes': 499897}}
    def element(name):
        if name not in counts:
            return None
        return SimpleNamespace(get_property=lambda key: SimpleNamespace(get_value=counts[name].__getitem__))
    result = native_packet_counters(SimpleNamespace(get_by_name=element))
    assert result['sim_udp']['buffers'] == 486 and result['sim_udp']['bytes'] == 553419
    assert result['sim_jitter']['buffers'] == 439
    assert all(row['clock'] is None for row in result.values())
    counts['sim_udp_counter']['num-buffers'] += 1
    assert native_packet_counters(SimpleNamespace(get_by_name=element))['sim_udp']['buffers'] == 487
    assert native_packet_counters(SimpleNamespace(get_by_name=lambda _: None)) == {}
    with pytest.raises(ValueError):
        uplink_receiver_head(5000, native_counters=1)
