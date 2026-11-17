"""SIM RTP receive task boundary; no payload, timestamp or identity rewriting."""

from common.encoded_queue import encoded_queue

# No packet FIFO before jitter. Its native drain hands complete AUs to a
# nonblocking resync mailbox before Python identity inspection or decode.
UPLINK_RECEIVE_QUEUE = 'identity name=rtp_receive silent=true ! '
UPLINK_PACKET_QUEUE = 'idcsresyncqueue name=rtp_packets mode=rtp ! '


def uplink_receiver_head(port, *, native_counters=False, socket_buffer_bytes=0, feedback_host=None):
    from common.return_rtp import _host
    encoded_queue("rtp_packets",rtp=True)
    from common.pc_host import pc_address
    feedback_host=_host(feedback_host or pc_address())
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('invalid RTP port')
    if type(native_counters) is not bool:
        raise ValueError('native_counters must be boolean')
    if type(socket_buffer_bytes) is not int or not 0 <= socket_buffer_bytes <= 2**31 - 1:
        raise ValueError('socket_buffer_bytes must be a nonnegative socket size')
    return (
        f'udpsrc name=rtp_input port={port} '
        + (f'buffer-size={socket_buffer_bytes} ' if socket_buffer_bytes else '') +
        'caps=\"application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000,rtcp-fb-nack-pli=(boolean)true\" ! '
        + ('identity name=sim_udp_counter silent=true ! ' if native_counters else '') +
        UPLINK_RECEIVE_QUEUE +
        'uplink_session.recv_rtp_sink_0 '
        'udpsrc port=5005 caps=application/x-rtcp ! uplink_session.recv_rtcp_sink_0 '
        'uplink_session.send_rtcp_src_0 ! '
        f'udpsink host={feedback_host} port=5001 sync=false async=false '
        'rtpbin name=uplink_session rtp-profile=avpf latency=50 drop-on-latency=false do-lost=true '
        'uplink_session. ! application/x-rtp,media=video,encoding-name=H264,payload=96 ! '
        + ('identity name=sim_jitter_counter silent=true ! ' if native_counters else '') +
        UPLINK_PACKET_QUEUE +
        'rtph264depay name=rtp_depay wait-for-keyframe=true request-keyframe=true ! '
        'video/x-h264,stream-format=byte-stream,alignment=au ! ')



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
