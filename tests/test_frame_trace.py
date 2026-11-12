import json
from jetson.deepstream.frame_trace import FrameTrace
from tools.frame_trace_analyze import summarize

def test_trace_is_bounded_and_writes_jsonl(tmp_path):
    path=tmp_path/'trace.jsonl'; trace=FrameTrace(path,max_frames=2,queue_size=2)
    trace.mark('decoder_output',10,7);trace.mark_frame('range_guard_entry',20,3)
    assert trace.finish(pts_ns=7,frame_id=3,counts={'tracks':2},timestamp_ns=30)
    assert trace.emit({'ts':{'decoder_output':1}})
    assert not trace.emit({'ts':{'decoder_output':1}})
    trace.close()
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]['ts']['range_guard_entry']==20 and len(rows)==2

def test_analyzer_groups_tracks_and_reports_slope():
    result=summarize([
        {'tracks':1,'ts':{'decoder_output':0,'snapshot_publish':10_000_000}},
        {'tracks':3,'ts':{'decoder_output':0,'snapshot_publish':30_000_000}},
    ])
    row=result['decoder_output->snapshot_publish']
    assert row['by_tracks']['1']['p50_ms']==10
    assert row['slope_ms_per_track']==10
