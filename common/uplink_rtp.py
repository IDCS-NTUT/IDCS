"""SIM RTP receive task boundary; no payload, timestamp or identity rewriting."""

# Do not run Python identity probes or decoder negotiation on the jitterbuffer's
# timed drain. Its drop-on-latency policy can otherwise remove a fragment from
# an in-flight IDR even when its network-loss counters remain zero. This bounded
# non-leaky queue absorbs bursts without waiting to fill or leaking references.
UPLINK_PACKET_QUEUE = ('queue name=rtp_packets max-size-buffers=0 '
                       'max-size-bytes=524288 max-size-time=100000000 ! ')
# Keep cold jitter/depay negotiation off the socket receive task as well.
# A bounded, non-leaky native queue preserves packet order/PTS and drains
# immediately; it adds no target playout delay and runs no Python callback.
UPLINK_RECEIVE_QUEUE = ('queue name=rtp_receive max-size-buffers=0 '
                        'max-size-bytes=1048576 max-size-time=0 ! ')


def uplink_receiver_head(port, *, native_counters=False, socket_buffer_bytes=0):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('invalid RTP port')
    if type(native_counters) is not bool:
        raise ValueError('native_counters must be boolean')
    if type(socket_buffer_bytes) is not int or not 0 <= socket_buffer_bytes <= 2**31 - 1:
        raise ValueError('socket_buffer_bytes must be a nonnegative socket size')
    return (
        f'udpsrc name=rtp_input port={port} '
        + (f'buffer-size={socket_buffer_bytes} ' if socket_buffer_bytes else '') +
        'caps=application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000 ! '
        + ('identity name=sim_udp_counter silent=true ! ' if native_counters else '') +
        UPLINK_RECEIVE_QUEUE +
        # A packet-time latency eviction can remove only the SPS or one IDR
        # fragment during cold native negotiation. num-lost stays zero for
        # those evictions; even the downstream repeat-headers parser cannot
        # recover a parameter set it never received. Preserve ordered packets
        # here; the decoded queue discards old complete frames downstream.
        'rtpjitterbuffer name=rtp_jitter latency=50 drop-on-latency=false ! '
        + ('identity name=sim_jitter_counter silent=true ! ' if native_counters else '') +
        UPLINK_PACKET_QUEUE + 'rtph264depay name=rtp_depay ! ')


def native_packet_counters(pipeline):
    """Poll C identity statistics on RPC, without Python on timed packet tasks.

    A Python UDP/jitter pad probe can hold native receive waiting for the GIL
    and overflow the kernel socket during an IDR burst. These counters do not
    claim sample timestamps, frame identity or selected-source readiness.
    """
    result = {}
    for name in ('sim_udp', 'sim_jitter'):
        element = pipeline.get_by_name(name + '_counter')
        if element is not None:
            stats = element.get_property('stats')
            result[name] = dict(buffers=int(stats.get_value('num-buffers')),
                bytes=int(stats.get_value('num-bytes')), clock=None,
                scope='native cumulative packet count; no frame/readiness timestamp')
    return result
