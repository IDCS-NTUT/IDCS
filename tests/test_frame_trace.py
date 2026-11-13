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
    rows=[json.loads(line) for line in path.read_text().splitlines() if '"ts"' in line]
    assert rows[0]['ts']['range_guard_entry']==20 and len(rows)==2

def test_trace_appends_start_header_and_late_worker_mark(tmp_path):
    path=tmp_path/'trace.jsonl'
    trace=FrameTrace(path,max_frames=1,queue_size=4)
    assert trace.finish(pts_ns=7,frame_id=3,counts={},timestamp_ns=30)
    trace.mark_frame('planner_job_start',40,3)
    trace.close()
    next_trace=FrameTrace(path,max_frames=1,queue_size=4)
    next_trace.close()
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert sum(row.get('type')=='frame_trace_start' for row in rows)==2
    assert any(row.get('frame_id')==3 and row['ts'].get('planner_job_start')==40 for row in rows)

def test_analyzer_groups_tracks_and_reports_slope():
    result=summarize([
        {'tracks':1,'ts':{'decoder_output':0,'snapshot_publish':10_000_000}},
        {'tracks':3,'ts':{'decoder_output':0,'snapshot_publish':30_000_000}},
    ])
    row=result['decoder_output->snapshot_publish']
    assert row['by_tracks']['1']['p50_ms']==10
    assert row['slope_ms_per_track']==10

def test_analyzer_joins_late_frame_record_and_reports_planner_duration():
    result=summarize([
        {'frame_id':3,'pts_ns':7,'tracks':1,'ts':{'snapshot_publish':10}},
        {'frame_id':3,'pts_ns':7,'ts':{'planner_job_start':20,'planner_job_end':30}},
    ])
    assert result['planner_job_start->planner_job_end']['p50_ms']==.00001
