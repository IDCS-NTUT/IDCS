import pytest

from common.uplink_rtp import uplink_receiver_head, UPLINK_PACKET_QUEUE


def test_uplink_queue_is_bounded_nonleaky_before_identity_and_depay():
    text = uplink_receiver_head(5000)
    assert text.index('rtp_jitter') < text.index('rtp_packets') < text.index('rtp_depay')
    assert 'max-size-buffers=0 max-size-bytes=524288 max-size-time=100000000' in text
    assert UPLINK_PACKET_QUEUE in text and 'leaky' not in text
    assert 'latency=50 drop-on-latency=true' in text
    assert 'payload=96,clock-rate=90000' in text


@pytest.mark.parametrize('port', [0, 65536, True, '5000'])
def test_invalid_uplink_port_is_rejected(port):
    with pytest.raises(ValueError):uplink_receiver_head(port)
