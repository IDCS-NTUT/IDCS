"""SIM RTP receive task boundary; no payload, timestamp or identity rewriting."""

# Do not run Python identity probes or decoder negotiation on the jitterbuffer's
# timed drain. Its drop-on-latency policy can otherwise remove a fragment from
# an in-flight IDR even when its network-loss counters remain zero. This bounded
# non-leaky queue absorbs bursts without waiting to fill or leaking references.
UPLINK_PACKET_QUEUE = ('queue name=rtp_packets max-size-buffers=0 '
                       'max-size-bytes=524288 max-size-time=100000000 ! ')


def uplink_receiver_head(port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('invalid RTP port')
    return (
        f'udpsrc name=rtp_input port={port} '
        'caps=application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000 ! '
        'rtpjitterbuffer name=rtp_jitter latency=50 drop-on-latency=true ! '
        + UPLINK_PACKET_QUEUE + 'rtph264depay name=rtp_depay ! ')
