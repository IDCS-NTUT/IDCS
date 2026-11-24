import json, sys, time, zmq
out = open(sys.argv[1], 'w'); dur = float(sys.argv[2])
s = zmq.Context().socket(zmq.SUB); s.setsockopt_string(zmq.SUBSCRIBE, ''); s.connect('tcp://127.0.0.1:25579')
end = time.time() + dur; n = 0
while time.time() < end:
    if s.poll(100):
        m = json.loads(s.recv()); m['wall'] = time.time(); out.write(json.dumps(m) + '\n'); n += 1
print('imu samples', n)
