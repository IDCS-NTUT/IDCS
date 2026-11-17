from types import SimpleNamespace as NS
import pytest
from jetson.deepstream.coasting_filter import CoastingPublicationFilter, allow_coast
from jetson.deepstream.metadata_adapter import FrameTiming, MissedFrameCounter, perception_snapshot_from_metadata


def obj(matched=True, confidence=.8, track_id=7):
    return NS(object_id=track_id, class_id=0, confidence=confidence if matched else -.1,
        tracker_confidence=confidence, rect_params=NS(left=10, top=10, width=20, height=20))


@pytest.mark.parametrize("confirmed,age,confidence,missed,expected", [
    (2,30,.9,1,False),(3,14,.9,3,True),(3,14,.9,4,False),
    (3,15,.4,120,True),(3,15,.4,121,False),(3,80,.399,4,False),
    (3,80,.399,3,True),(3,80,None,4,False)])
def test_policy_boundaries(confirmed,age,confidence,missed,expected):
    assert allow_coast(confirmed=confirmed, age=age, last_confidence=confidence, missed=missed) is expected


def test_metadata_filter_keeps_raw_detections_and_counts_hidden_coasts():
    gate=CoastingPublicationFilter(); counter=MissedFrameCounter()
    def frame(i, matched=True, confidence=.8, objects=None):
        return perception_snapshot_from_metadata(FrameTiming(i,0,0,0,100,100),
            [obj(matched,confidence)] if objects is None else objects,
            counter, publication_filter=gate, coast_min_confidence=.2, coast_max_frames=120)
    assert frame(0).tracks[0].age_frames==3
    assert not frame(1,False).tracks
    assert frame(2).tracks and frame(3).tracks
    for i in range(4,7): assert frame(i,False).tracks
    assert not frame(7,False).tracks
    # Third association was counted even after a hidden coast; confidence is the
    # last detector confidence, never a high tracker-confidence replacement.
    assert frame(8,True,.3).tracks
    for i in range(9,12): assert frame(i,False,.9).tracks
    assert not frame(12,False,.9).tracks
    frame(13,objects=[])
    assert not gate.history
    assert not frame(14,False).tracks  # re-used ID has no inherited evidence
    assert frame(15).tracks
    gate.reset()
    assert not frame(16,False).tracks


def test_mature_track_120_inclusive_and_reassociation():
    gate=CoastingPublicationFilter();counter=MissedFrameCounter()
    for i in range(14):
        perception_snapshot_from_metadata(FrameTiming(i,0,0,0,100,100),[obj()],counter,publication_filter=gate)
    for i in range(14,134):
        s=perception_snapshot_from_metadata(FrameTiming(i,0,0,0,100,100),[obj(False)],counter,
            publication_filter=gate,coast_max_frames=120)
        assert s.tracks
    assert s.tracks[0].missed_frames==120
    assert not perception_snapshot_from_metadata(FrameTiming(134,0,0,0,100,100),[obj(False)],counter,
        publication_filter=gate,coast_max_frames=120).tracks
    assert perception_snapshot_from_metadata(FrameTiming(135,0,0,0,100,100),[obj()],counter,
        publication_filter=gate).tracks


def test_duplicate_or_reversed_frame_cannot_accumulate_associations():
    gate=CoastingPublicationFilter()
    o=NS(track_id=1,detector_matched=True,confidence=.9)
    for i in [2,2,1]: gate.update([o],i)
    assert gate.history[1].confirmed==1
    assert not gate.keep(1,1)
