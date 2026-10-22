"""Encoder completion cannot retag old scene pixels with today's token."""
import time
import pytest

from common.runtime_frame_tags import CapturedFrameTags
from common.rtp_identity import RtpFrameKey
from jetson.deepstream.snapshot_transport import SnapshotTransport
from tests.test_resident_ingest_owner import token
from tests.test_runtime_pc_transport import endpoint


def header(frame=1,stamp=100,**extra):
    return dict(frame_id=frame,source_time_ns=stamp,source_clock_domain='pc_monotonic',
        rtp_ssrc=7,rtp_timestamp=3000*frame,**extra)


def test_delayed_encoder_header_keeps_its_original_runtime_and_cannot_replay():
    tags=CapturedFrameTags(capacity=2)
    old,new=token(),token(2,'new')
    tags.remember(1,100,old);tags.remember(2,200,new)
    assert tags.tag(header())['runtime_token']==old.model_dump()
    assert tags.tag(header()) is None
    assert tags.tag(header(2,201)) is None  # Timestamp mismatch is not repaired.
    tags.remember(3,300,new);tags.remember(4,400,new);tags.remember(5,500,new)
    assert tags.tag(header(3,300)) is None
    with pytest.raises(ValueError,match='regressed'):tags.remember(1,600,new)


def test_resident_header_reader_correlates_epoch_before_any_metadata_callback():
    import zmq
    address=endpoint();context=zmq.Context();push=context.socket(zmq.PUSH)
    push.setsockopt(zmq.LINGER,0);push.setsockopt(zmq.SNDTIMEO,200)
    owner=SnapshotTransport(header_bind=address,snapshot_bind=endpoint(),runtime_bind=endpoint(),
        verified_rtp_headers=True)
    try:
        push.connect(address)
        current=token()
        push.send_json(header(runtime_token=current.model_dump()))
        deadline=time.monotonic()+1
        while owner.identity_headers_accepted<1 and time.monotonic()<deadline:time.sleep(.002)
        assert owner.identity_headers_accepted==1
        # No metadata/header-drain callback runs: the dedicated socket owner
        # must have made this exact identity available at decoded admission.
        owner.push_rtp_marker(decoded_pts_ns=123,key=RtpFrameKey(7,3000))
        matched=owner.next_header(decoded_pts_ns=123)
        assert matched.runtime_token==current and matched.source_time_ns==100
        assert matched.source_clock_domain=='pc_monotonic'
        assert owner.next_header(decoded_pts_ns=123) is None
        assert owner._header_thread.is_alive()
    finally:owner.close();push.close(0);context.term()
    assert not owner._header_thread.is_alive()
