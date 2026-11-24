import zmq,json,sys,time
c=zmq.Context()
def op(cmd,**kw):
    s=c.socket(zmq.REQ); s.setsockopt(zmq.LINGER,0); s.setsockopt(zmq.RCVTIMEO,5000); s.connect('tcp://127.0.0.1:5590')
    s.send_string(json.dumps(dict(type='OperatorCommand',command=cmd,**kw))); r=json.loads(s.recv_string()); s.close(); return r
if sys.argv[1]=='enable':
    print('enable:',op('hil_enable',mode='camera').get('message'))  # 'already applied' = already ready
    for i in range(30):
        time.sleep(1); st=op('status').get('state') or {}; rt=st.get('runtime') or {}; h=rt.get('hil') or {}
        if h.get('state') in ('HIL READY','HIL ACTIVE') or 'already applied' in str(st) or (h.get('error') and i>5): break
    print(json.dumps(dict(mode=st.get('mode'),hil_state=h.get('state'),error=h.get('error') or rt.get('error'),grant=h.get('grant_id')))[:600])
elif sys.argv[1]=='paneltest':
    print('panel test:',op('hil_panel_test').get('message'))
elif sys.argv[1]=='status':
    st=op('status').get('state') or {}; rt=st.get('runtime') or {}; h=rt.get('hil') or {}
    print(json.dumps(dict(mode=st.get('mode'),hil_state=h.get('state'),error=h.get('error') or rt.get('error')))[:600])
elif sys.argv[1]=='revoke':
    print(op('hil_revoke'))
