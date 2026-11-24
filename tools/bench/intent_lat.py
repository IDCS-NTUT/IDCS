import zmq,json,time,sys
c=zmq.Context();s=c.socket(zmq.SUB);s.setsockopt_string(zmq.SUBSCRIBE,'');s.connect('tcp://127.0.0.1:25557')
lat=[];gaps=[];left=[];span=[];last=None;end=time.time()+float(sys.argv[1])
while time.time()<end:
    if s.poll(100):
        raw=s.recv();now=time.monotonic_ns()
        try:m=json.loads(raw)
        except Exception:continue
        it=m.get('intent') or {}
        if 'issued_monotonic_ns' not in it:continue
        lat.append((now-it['issued_monotonic_ns'])/1e6);left.append((it['valid_until_monotonic_ns']-now)/1e6);span.append((it['valid_until_monotonic_ns']-it['issued_monotonic_ns'])/1e6)
        if last is not None:gaps.append((now-last)/1e6)
        last=now
q=lambda v,f: round(sorted(v)[int(f*(len(v)-1))],1) if v else None
print(f"intents {len(lat)}  issue->received p50 {q(lat,.5)} p95 {q(lat,.95)} max {q(lat,1)} ms | gap p50 {q(gaps,.5)} p95 {q(gaps,.95)} max {q(gaps,1)} ms | gaps>45ms {sum(1 for g in gaps if g>45)}")
print(f"valid_until-issued p50 {q(span,.5)} min {q(span,0)} | lifetime left at arrival p50 {q(left,.5)} p05 {q(left,.05)} min {q(left,0)} ms")
