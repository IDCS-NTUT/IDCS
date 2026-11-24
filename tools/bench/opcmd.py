import sys,json,time,zmq; sys.path.insert(0,'.')
from common.config import load_config_bundle, resolve_config_paths
from common.operator_commands import OperatorCommand
from tools.roi_live_trial import Agent
net=load_config_bundle(resolve_config_paths('configs/base')).data['net']; a=Agent(zmq.Context(),net['zmq_operator_command'])
cmd=sys.argv[1]; kw=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
if cmd!='status': print(cmd, a.send(OperatorCommand(cmd,**kw)).get('message'))
for _ in range(int(kw.pop('_wait',0)) if False else 12):
    time.sleep(1); st=a.state(); rt=st.get('runtime') or {}
    if rt.get('busy') is None: break
h=rt.get('hil') or {}
print('selection',rt.get('selection'),'busy',rt.get('busy'),'error',str(rt.get('error'))[:200],'| hil',h.get('state'),str(h.get('error'))[:200])
