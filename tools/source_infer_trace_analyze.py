"""Offline native pre-mux PTS joins; never join rewritten mux PTS by FIFO."""
import argparse,collections,json,re,hashlib,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--handoff-root',type=Path,required=True);p.add_argument('--release',type=int,required=True);p.add_argument('--scene',required=True);p.add_argument('--selection',default='operator');p.add_argument('--repeat',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();joined_output=a.output.with_suffix('.joined.json')
if a.output.exists() or joined_output.exists():p.error('output or joined sidecar already exists')
B=a.handoff_root;w=next(w for w in json.loads((B/f'finish-perception-r{a.release}-D-latency.json').read_text())['windows'] if (w['scene'],w['selection'],w['repeat'])==(a.scene,a.selection,a.repeat));mapping=json.loads((B/f'finish-perception-r{a.release}-native-map.json').read_text());fields=re.compile(r'([\w-]+)=\([^)]*\)([^,;]+)');elements={int(dict(fields.findall(x.split(':: new-element, ',1)[1]))['ix']):dict(fields.findall(x.split(':: new-element, ',1)[1]))['name'] for x in mapping['lines']};d=B/w['trace_snapshot']['label'];pid=w['before']['jetson']['idcs-perception.service']['MainPID']
clocks={};bounds=[]
for path in d.glob('*.jsonl*'):
 if '.native.log' in path.name:continue
 for line in path.open():
  try:r=json.loads(line)
  except ValueError:continue
  if r.get('type')=='native_clock':clocks[r['monotonic_ns']]=r['after_ns']
def elapsed(prefix):
 h,m,s=prefix.split(':');whole,frac=s.split('.');return (int(h)*3600+int(m)*60+int(whole))*10**9+int(frac.ljust(9,'0'))
paths=[p for p in d.glob('*.native.log*') if '.'+pid+'.' in p.name];wanted={'rtp_input','sim_udp_counter','rtp_receive','rtp_jitter','sim_jitter_counter','rtp_packets','rtp_depay','sim_parse','decoder','sim_queue','source_selector','source_normalize'};raw=[];packet_rows=[];stats=collections.Counter();provenance=[]
for path in paths:
 provenance.append(dict(path=str(path),bytes=path.stat().st_size))
 with path.open(errors='replace') as stream:
  for line in stream:
   if ' IDCS_NATIVE_CLOCK before_ns=' in line:
    try:
     before=int(line.rsplit('=',1)[1]);rel=elapsed(line.split()[0])
     if before in clocks:bounds.append((before-rel,clocks[before]-rel))
    except ValueError:pass
   if ':: new-element, ' in line:
    v=dict(fields.findall(line.split(':: new-element, ',1)[1]));elements[int(v['ix'])]=v['name']
   if ':: buffer, ' not in line:continue
   body=line.split(':: buffer, ',1)[1];m=re.search(r'element-ix=\(uint\)(\d+)',body)
   if m is None or elements.get(int(m[1])) not in wanted:continue
   v=dict(fields.findall(body));name=elements[int(v['element-ix'])]
   if v.get('have-buffer-pts')!='1':continue
   raw.append((name,int(v['buffer-pts']),int(v['ts']),int(v['buffer-size'])))
assert bounds
low=max(x[0] for x in bounds);high=min(x[1] for x in bounds);assert low<=high;origin=(low+high)//2
frames=collections.defaultdict(lambda:collections.defaultdict(list));packets=collections.defaultdict(lambda:collections.defaultdict(list))
for name,pts,ts,size in raw:
 stamp=ts+origin
 if not w['start_ns']-1_000_000_000<=stamp<=w['end_ns']+1_000_000_000:continue
 stats[name]+=1
 if name in ('rtp_input','sim_udp_counter','rtp_receive'):packets[(pts,size)][name].append(stamp)
 else:frames[pts][name].append(stamp)
def pct(xs,q):
 v=sorted(xs);pos=(len(v)-1)*q;i=int(pos);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(pos-i)
def metric(xs):return dict(n=len(xs),p50_ms=pct(xs,.5),p95_ms=pct(xs,.95),max_ms=max(xs)) if xs else None
legs=collections.defaultdict(list);invalid=collections.Counter();joined=[]
for (pts,size),r in packets.items():
 if len(r['rtp_input'])==len(r['rtp_receive'])==1 and w['start_ns']<=r['rtp_input'][0]<=w['end_ns']:
  delta=(r['rtp_receive'][0]-r['rtp_input'][0])/1e6
  if delta>=0:legs['native_receive_queue_packet'].append(delta)
  else:invalid['negative_receive_queue']+=1
for pts,r in frames.items():
 if len(r['sim_parse'])!=1 or not w['start_ns']<=r['sim_parse'][0]<=w['end_ns']:continue
 row=dict(pts_ns=pts,parsed=r['sim_parse'][0])
 for stage,key in [('decoder','decoded'),('sim_queue','queue_src'),('source_selector','selector'),('source_normalize','normalized')]:
  if len(r[stage])==1:row[key]=r[stage][0]
  elif r[stage]:invalid['ambiguous_'+stage]+=1
 if r['rtp_jitter']:row['last_jitter_packet']=max(r['rtp_jitter'])
 if r['rtp_packets']:row['last_packet_queue_output']=max(r['rtp_packets'])
 if r['rtp_depay']:row['last_depay_output']=max(r['rtp_depay'])
 pairs=[('last_jitter_packet','last_packet_queue_output'),('last_jitter_packet','parsed'),('last_packet_queue_output','parsed'),('last_depay_output','parsed'),('parsed','decoded'),('decoded','queue_src'),('queue_src','selector'),('selector','normalized'),('last_jitter_packet','normalized')]
 for x,y in pairs:
  if x not in row or y not in row:continue
  delta=(row[y]-row[x])/1e6
  if delta<0:invalid['negative_'+x+'->'+y]+=1
  else:legs[x+'->'+y].append(delta)
 joined.append(row)
pacer0=w['native_started']['sim_playout'];pacer1=w['native_after']['sim_playout'];nf=pacer1['frames']-pacer0['frames'];held=pacer1['held']-pacer0['held'];hold_ms=pacer1['held_ms_total']-pacer0['held_ms_total'];result=dict(release=a.release,scene=a.scene,selection=a.selection,repeat=a.repeat,clock='Jetson monotonic, calibrated native tracer',clock_uncertainty_ns=high-low,scope='Instrumented historical window; pre-mux same-source PTS joins only. Last jitter-output packet is not NIC receipt. Parse->decode includes decoder/backpressure, not pure kernel. Queue-source->selector includes pacer/GIL/selector. No rewritten mux PTS joins or median-sum claims.',window_ns=[w['start_ns'],w['end_ns']],metrics={k:metric(v) for k,v in legs.items()},invalid=dict(invalid),native_records=dict(stats),joined_frames=len(joined),pacer=dict(frames=nf,held=held,total_hold_ms=hold_ms,mean_hold_all_frames_ms=hold_ms/nf if nf else None,held_fraction=held/nf if nf else None),files=provenance)
with a.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
with joined_output.open('x') as stream:stream.write(json.dumps(joined)+'\n')
print(json.dumps(result,indent=2))
