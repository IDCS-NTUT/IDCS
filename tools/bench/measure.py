import zmq,time,json,sys,threading
c=zmq.Context(); dur=float(sys.argv[1]); tag=sys.argv[2]
res={}
def perc():
    s=c.socket(zmq.SUB);s.setsockopt_string(zmq.SUBSCRIBE,'');s.connect('tcp://192.168.0.5:25568');ro=[];n=0;end=time.time()+dur
    while time.time()<end:
        if s.poll(100):
            f=json.loads(s.recv())['snapshot']['frame'];n+=1
            if f.get('received_time_ns') and f.get('observed_time_ns'):ro.append((f['observed_time_ns']-f['received_time_ns'])/1e6)
    res['fps']=n/dur;res['ro']=sorted(ro)
def tel():
    s=c.socket(zmq.SUB);s.setsockopt_string(zmq.SUBSCRIBE,'');s.connect('tcp://192.168.0.5:5565');a=[];end=time.time()+dur
    while time.time()<end:
        if s.poll(100):
            t=(json.loads(s.recv()).get('diagnostics') or {}).get('timing') or {}
            if t.get('source_frame_age_ms') is not None:a.append(t['source_frame_age_ms'])
    res['age']=sorted(a)
ts=[threading.Thread(target=perc),threading.Thread(target=tel)];[t.start() for t in ts];[t.join() for t in ts]
q=lambda v,f: round(v[int(f*(len(v)-1))],1) if v else None
print(f"{tag:28s} perception {res['fps']:5.1f} fps  recv->observe p50 {q(res['ro'],.5)} p95 {q(res['ro'],.95)} ms | frame age p50 {q(res['age'],.5)} p95 {q(res['age'],.95)} ms (n {len(res['age'])}, >175 ms {sum(1 for x in res['age'] if x>175)})")
