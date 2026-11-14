"""CPU-only in-process RTP jitter hold fixture; no UDP/camera/decoder/owners."""
import gi,json,struct,time,threading,argparse
from pathlib import Path
gi.require_version('Gst','1.0');from gi.repository import Gst
Gst.init(None)
def pct(v,q):
 v=sorted(v);pos=(len(v)-1)*q;i=int(pos);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(pos-i) if v else None
def run(latency,scenario):
 p=Gst.parse_launch('appsrc name=src is-live=true do-timestamp=true format=time caps="application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000" ! rtpjitterbuffer name=jitter latency='+str(latency)+' drop-on-latency=true ! fakesink name=sink sync=false async=false')
 src=p.get_by_name('src');sink=p.get_by_name('sink');sent={};out=[];lock=threading.Lock();n=90
 def observe(pad,info):
  b=info.get_buffer()
  if b is not None:
   data=b.extract_dup(0,12);seq=struct.unpack('!H',data[2:4])[0]
   with lock:out.append(dict(seq=seq,ns=time.monotonic_ns(),pts=int(b.pts),bytes=b.extract_dup(0,b.get_size()).hex()))
  return Gst.PadProbeReturn.OK
 sink.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,observe)
 try:
  assert p.set_state(Gst.State.PLAYING)!=Gst.StateChangeReturn.FAILURE
  start=time.monotonic()+.05;packets=[]
  for seq in range(n):
   delay=.04 if scenario=='reorder40ms' and seq==40 else 0
   packets.append((start+seq/60+delay,seq))
  for due,seq in sorted(packets):
   time.sleep(max(0,due-time.monotonic()));raw=struct.pack('!BBHII',0x80,0xe0,seq,seq*1500,0x12345678)+b'\x61fixture'
   b=Gst.Buffer.new_allocate(None,len(raw),None);b.fill(0,raw);sent[seq]=dict(ns=time.monotonic_ns(),bytes=raw.hex());assert src.emit('push-buffer',b)==Gst.FlowReturn.OK
  time.sleep(.15);src.emit('end-of-stream');message=p.get_bus().timed_pop_filtered(2*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR);assert message is not None
  if message.type==Gst.MessageType.ERROR:raise RuntimeError(str(message.parse_error()))
  stats=p.get_by_name('jitter').get_property('stats');st={k:stats.get_value(k) for k in ['num-pushed','num-lost','num-late','num-duplicates','avg-jitter']}
 finally:p.set_state(Gst.State.NULL);p.get_state(2*Gst.SECOND)
 holds=[(v['ns']-sent[v['seq']]['ns'])/1e6 for v in out if 12<=v['seq']<n-10 and (scenario=='ordered' or not 37<=v['seq']<=45)]
 assert all(v['bytes']==sent[v['seq']]['bytes'] for v in out)
 seqs=[v['seq'] for v in out];assert seqs==sorted(set(seqs))
 return dict(latency_ms=latency,scenario=scenario,sent=n,received=len(out),lost_sequences=sorted(set(sent)-set(seqs)),hold_ms=dict(n=len(holds),p50=pct(holds,.5),p95=pct(holds,.95),max=max(holds)),native_stats=st,packets_unchanged=True,rows=out)
def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args(argv)
 if args.output.exists():raise FileExistsError(args.output)
 result=dict(scope='CPU component only, no wire/encoder/decode; actual in-process appsrc-to-jitter-output hold',gst=Gst.version_string(),windows=[])
 for latency in [50,20,0]:
  for scenario in ['ordered','reorder40ms']:
   item=run(latency,scenario);result['windows'].append(item);print(json.dumps({k:v for k,v in item.items() if k!='rows'}),flush=True)
 
 with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
 return 0
if __name__=='__main__':raise SystemExit(main())
