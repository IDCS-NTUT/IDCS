import zmq,time,json,sys
c=zmq.Context();s=c.socket(zmq.SUB);s.setsockopt_string(zmq.SUBSCRIBE,'');s.connect('tcp://192.168.0.5:25568')
ro=[];n=0;end=time.time()+float(sys.argv[1]);time.sleep(0.5)
while time.time()<end:
    if s.poll(100):
        f=json.loads(s.recv())['snapshot']['frame'];n+=1
        if f.get('received_time_ns') and f.get('observed_time_ns'): ro.append((f['observed_time_ns']-f['received_time_ns'])/1e6)
x=sorted(ro); print(f"{sys.argv[2]:22s} snapshots/s {n/(float(sys.argv[1])-0.5):5.1f}  receive->observe p50 {x[len(x)//2]:5.1f} p95 {x[int(.95*(len(x)-1))]:5.1f} ms")
