#!/usr/bin/env python3
"""Summarize JSONL emitted by the opt-in DeepStream frame trace."""
from __future__ import annotations
import argparse, json, math
from collections import defaultdict
from pathlib import Path

def pct(values, q):
    values=sorted(values)
    if not values:return None
    p=(len(values)-1)*q; lo=int(p); hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(p-lo)

def slope(points):
    if len(points)<2:return None
    mx=sum(x for x,_ in points)/len(points); my=sum(y for _,y in points)/len(points)
    den=sum((x-mx)**2 for x,_ in points)
    return None if not den else sum((x-mx)*(y-my) for x,y in points)/den

def summarize(records):
    joined={}
    for index,record in enumerate(records):
        key=record.get('pts_ns')
        if key is None:
            key=('frame',record.get('frame_id',index))
        combined=joined.setdefault(key,{'ts':{}})
        combined.update({k:v for k,v in record.items() if k!='ts'})
        combined['ts'].update(record.get('ts',{}))
    records=list(joined.values())
    stages=defaultdict(list)
    for r in records:
        ts=r.get('ts',{}); tracks=int(r.get('tracks',0))
        order=['decoder_output','input_selector_output','nvstreammux_output','nvinfer_sink',
               'nvinfer_src','nvtracker_src','metadata_entry',
               'range_guard_entry','range_guard_exit','selection_entry','selection_exit',
               'metadata_exit','snapshot_publish','osd_return_output','encoder_output']
        ordered=[(k,ts[k]) for k in order if isinstance(ts.get(k),(int,float))]
        for (a,ta),(b,tb) in zip(ordered,ordered[1:]):
            stages[f'{a}->{b}'].append((tracks,(tb-ta)/1e6))
        if isinstance(ts.get('planner_job_start'),(int,float)) and isinstance(ts.get('planner_job_end'),(int,float)):
            stages['planner_job_start->planner_job_end'].append(
                (tracks,(ts['planner_job_end']-ts['planner_job_start'])/1e6))
    out={}
    for name, rows in stages.items():
        by=defaultdict(list)
        for n,ms in rows:by[n].append(ms)
        out[name]={'n':len(rows),'p50_ms':pct([v for _,v in rows],.5),'p95_ms':pct([v for _,v in rows],.95),
                   'slope_ms_per_track':slope(rows),
                   'by_tracks':{str(n):{'n':len(v),'p50_ms':pct(v,.5),'p95_ms':pct(v,.95)} for n,v in sorted(by.items())}}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--json',action='store_true');a=p.parse_args()
    records=[json.loads(x) for x in a.trace.read_text().splitlines() if x.strip() and 'ts' in json.loads(x)]
    result=summarize(records)
    if a.json:print(json.dumps(result,indent=2));return
    ranked=sorted(result.items(),key=lambda x: x[1]['slope_ms_per_track'] or -math.inf,reverse=True)
    for name,v in ranked:print(f"{name}: n={v['n']} p50/p95={v['p50_ms']:.2f}/{v['p95_ms']:.2f} ms slope={v['slope_ms_per_track']!s} ms/track")
if __name__=='__main__':main()
