"""CPU-only decoded-queue/pacer component; tagged buffers, no video/device/network."""
import gi,json,struct,time,sys,argparse
from pathlib import Path
gi.require_version('Gst','1.0');from gi.repository import Gst
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jetson.deepstream.sim_playout import SimPlayoutPacer
Gst.init(None)
def pct(v,q):
 v=sorted(v);pos=(len(v)-1)*q;i=int(pos);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(pos-i) if v else None
def run(cap,delay,work_ms=20):
 p=Gst.parse_launch(f'appsrc name=src is-live=true format=time caps=application/x-idcs-contract ! queue name=q max-size-buffers={cap} max-size-bytes=0 max-size-time=0 leaky=downstream ! identity name=work sleep-time={work_ms*1000} ! fakesink name=sink sync=false async=false')
 pacer=SimPlayoutPacer(delay_ns=delay*1000000);source=p.get_by_name('src');q=p.get_by_name('q');sent={};entries=[];out=[];n=180
 def pace(pad,info):
  b=info.get_buffer();idx=int(b.offset);now=time.monotonic_ns();hold=pacer.wait_ns(int(b.pts),now);entries.append(dict(seq=idx,ns=now,hold_ns=hold))
  if hold:time.sleep(hold/1e9)
  return Gst.PadProbeReturn.OK
 def done(pad,info):
  b=info.get_buffer();idx=int(b.offset);out.append(dict(seq=idx,ns=time.monotonic_ns(),pts=int(b.pts),payload=b.extract_dup(0,8).hex()));return Gst.PadProbeReturn.OK
 q.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,pace);p.get_by_name('sink').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,done)
 try:
  assert p.set_state(Gst.State.PLAYING)!=Gst.StateChangeReturn.FAILURE
  start=time.monotonic()+.05
  for seq in range(n):
   time.sleep(max(0,start+seq/60-time.monotonic()));b=Gst.Buffer.new_allocate(None,8,None);b.fill(0,struct.pack('!Q',seq));b.offset=seq;b.pts=seq*16666667;b.duration=16666667;sent[seq]=time.monotonic_ns();assert source.emit('push-buffer',b)==Gst.FlowReturn.OK
  source.emit('end-of-stream');msg=p.get_bus().timed_pop_filtered(3*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR);assert msg is not None
  if msg.type==Gst.MessageType.ERROR:raise RuntimeError(str(msg.parse_error()))
 finally:p.set_state(Gst.State.NULL);p.get_state(Gst.SECOND)
 mids=[r for r in out if 40<=r['seq']<n-15];age=[(r['ns']-sent[r['seq']])/1e6 for r in mids];seqs=[r['seq'] for r in out];assert seqs==sorted(set(seqs));assert all(r['pts']==r['seq']*16666667 for r in out);assert all(r['payload']==struct.pack('!Q',r['seq']).hex() for r in out)
 r=dict(queue_buffers=cap,pacer_delay_ms=delay,source_fps=60,work_ms=work_ms,received=len(out),dropped=n-len(out),steady_output_fps=(len(mids)-1)/((mids[-1]['ns']-mids[0]['ns'])/1e9),age_ms=dict(n=len(age),p50=pct(age,.5),p95=pct(age,.95),max=max(age)),pacer=pacer.diagnostics(),ordered_identity_preserved=True,rows=out);print(json.dumps({k:v for k,v in r.items() if k!='rows'}),flush=True);return r
def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--compare-workload',action='store_true');args=parser.parse_args(argv)
 if args.output.exists():raise FileExistsError(args.output)
 cases=[(4,30,10),(4,30,20)] if args.compare_workload else [(4,30,20),(1,30,20),(4,0,20),(1,0,20)]
 result=dict(scope='CPU synthetic workload; not live DeepStream/ROI/detection evidence',gst=Gst.version_string(),windows=[run(cap,delay,work) for cap,delay,work in cases])
 
 with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
 return 0
if __name__=='__main__':raise SystemExit(main())
