"""Deterministic whole-AU loss, expiry and resync contracts; no Gst/network."""
import struct
import pytest
from common.encoded_queue import EncodedMailbox, AccessUnit, MAX_AGE_NS, MAX_AU_BYTES


def packet(seq,stamp,payload,marker=False,ssrc=42):
    return struct.pack('!BBHII',128,96|(128 if marker else 0),seq,stamp,ssrc)+payload


def keyframe(q,start=0,stamp=0):
    for i,nal in enumerate((b'\x67sps',b'\x68pps',b'\x65idr')):
        raw=packet(start+i,stamp,nal,i==2)
        q.rtp(raw,raw)


def new():
    now=[0]
    return EncodedMailbox(lambda:now[0]),now


def test_newest_whole_au_overflow_requests_idr_and_fences_all_dependent_aus():
    q,now=new()
    keyframe(q)
    assert q.pending.keyframe
    raw=packet(3,1500,b'\x61delta',True);q.rtp(raw,raw)
    assert q.pending is None and q.waiting and q.request
    for i in range(4,20):
        raw=packet(i,i*1500,b'\x61delta',True);q.rtp(raw,raw)
    assert q.pending is None
    keyframe(q,20,30000)
    with q.condition:unit=q.take()
    assert unit.keyframe and len(unit.buffers)==3 and not q.waiting
    assert q.counts['overruns']==1


def test_wall_time_expiry_does_not_depend_on_foreign_pts_or_future_timestamps():
    q,now=new();keyframe(q)
    now[0]=MAX_AGE_NS+1
    assert q.take() is None and q.waiting and q.request
    keyframe(q,3,3000)
    assert q.take().keyframe


@pytest.mark.parametrize('lost',[0,1,2,3,4])
def test_missing_any_fragment_cannot_emit_partial_idr(lost):
    q,now=new()
    keyframe(q);assert q.take().keyframe
    data=[packet(3,1500,b'\x67sps'),packet(4,1500,b'\x68pps'),
          packet(5,1500,b'\x7c\x85start'),packet(6,1500,b'\x7c\x05middle'),
          packet(7,1500,b'\x7c\x45end',True)]
    for i,raw in enumerate(data):
        if i!=lost:q.rtp(raw,raw)
    assert q.pending is None
    keyframe(q,8,3000)
    assert q.take().keyframe


def test_sequence_wrap_and_stap_a_are_validated_without_rewriting_bytes():
    q,now=new()
    payload=b'\x78'+b''.join(len(nal).to_bytes(2,'big')+nal for nal in (b'\x67s',b'\x68p',b'\x65i'))
    raw=packet(65535,0,payload,True);q.rtp(raw,raw)
    assert q.take().buffers==[raw]
    raw=packet(0,1500,b'\x61delta',True);q.rtp(raw,raw)
    assert q.take().buffers==[raw]


@pytest.mark.parametrize('payload',[b'\x7c\x45end',b'\x78\x00\x05x',b'\x7c',b'\x79x'])
def test_malformed_packetization_closes_valve(payload):
    q,now=new();raw=packet(0,0,payload,True);q.rtp(raw,raw)
    assert q.pending is None and q.waiting and q.request


def test_partial_assembly_has_time_memory_and_packet_bounds():
    q,now=new();raw=packet(0,0,b'\x67sps');q.rtp(raw,raw)
    now[0]=MAX_AGE_NS+1
    raw=packet(1,0,b'\x68pps');q.rtp(raw,raw)
    assert not q.partial and q.counts['partial_bound']==1
    q.admit(AccessUnit([b''],MAX_AU_BYTES+1,now[0],True))
    assert q.pending is None and q.counts['oversize_or_expired']==1


def test_au_mode_requires_idr_and_repeated_parameter_sets():
    q,now=new()
    for raw in (b'\x00\x00\x01\x65idr',b'\x00\x00\x01\x61delta'):
        q.au(raw,raw);assert q.pending is None
    raw=b'\x00\x00\x01\x67sps\x00\x00\x00\x01\x68pps\x00\x00\x01\x65idr'
    q.au(raw,raw);assert q.take().buffers==[raw]
