"""Deliberate laptop user-session startup for the sealed software PC role."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import uuid

UNITS = ('idcs-hud-relay.service', 'idcs-pc-mode-agent.service',
         'idcs-pc-recorder.service', 'idcs-repair.service',
         'idcs-sim-runtime.service', 'idcs-ui.service')
SOURCE = Path(__file__).resolve().parents[1]
PROJECT = Path.home() / 'Desktop/project'

def run(argv, timeout=20):
    q = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    if q.returncode:
        raise RuntimeError(shlex.join(argv) + ': ' + (q.stderr or q.stdout).strip())
    return q.stdout

def installed():
    from tools.pc_host_cutover import checked_plan, SnapshotSource
    from common.pc_host import checked_selection
    m = json.loads((PROJECT/'deployments/managed/pc-current.json').read_text())
    if m.get('source') != str(SOURCE) or m.get('status') == 'inactive-pc-host':
        raise RuntimeError('This laptop is not the installed active PC host.')
    selection = checked_selection(json.loads((SOURCE/'deploy/active-pc-host.json').read_text()))
    if selection['active_pc_host'] != 'laptop' or selection['operation'] != m.get('cohort_id'):
        raise RuntimeError('The sealed active PC host is not this laptop.')
    context = json.loads((SOURCE/'deploy/host-context.json').read_text())
    if context.get('host') != 'laptop' or context.get('home') != str(Path.home()):
        raise RuntimeError('Installed physical host context differs from this user session.')
    plan = checked_plan(json.loads((PROJECT/'deployments/managed'/m['cohort_id']/'laptop/four-host-plan.json').read_text()))
    node = plan['nodes']['laptop']
    if node['package']['release_path'] != str(SOURCE) or not node['enabled'] or node['boot_links']:
        raise RuntimeError('Laptop activation or boot policy differs from the sealed plan.')
    SnapshotSource(node, selection)()
    if run(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value']).strip() != 'no':
        raise RuntimeError('Laptop linger must be disabled.')
    for directory in (Path.home()/'.config/systemd/user/default.target.wants',
                      Path.home()/'.config/systemd/user/graphical-session.target.wants'):
        link=directory/'idcs-runtime.target'
        if link.exists() or link.is_symlink():
            raise RuntimeError('Unexpected laptop boot/session target link: '+str(link))
    return plan, context

def units():
    result = {}
    for block in run(['systemctl','--user','show',*UNITS,'-p','Id','-p','ActiveState',
                       '-p','MainPID','-p','NRestarts','-p','WorkingDirectory']).strip().split('\n\n'):
        row = dict(s.split('=',1) for s in block.splitlines() if '=' in s)
        result[row.pop('Id')] = row
    if set(result) != set(UNITS):
        raise RuntimeError('Incomplete installed PC-role service inventory.')
    return result

def owners(rows):
    for name,row in rows.items():
        if row.get('ActiveState') != 'active' or int(row.get('MainPID','0')) <= 0:
            raise RuntimeError(name+': '+row.get('ActiveState','missing'))
        if row.get('NRestarts') != '0':
            raise RuntimeError(name+': unexpected restart count '+str(row.get('NRestarts')))
        actual = str((Path('/proc')/row['MainPID']/'cwd').resolve(strict=True))
        if row.get('WorkingDirectory') != str(SOURCE) or actual != str(SOURCE):
            raise RuntimeError(name+': live source differs from the sealed release')

def renderer(rows, context):
    from common.runtime_rpc import LocalOwnerRpc
    from common.runtime_ipc import OwnerCommand
    cmd = OwnerCommand(request_id=uuid.uuid4().hex,phase='status')
    v = LocalOwnerRpc({'renderer':'tcp://127.0.0.1:25562'})('renderer',cmd)
    if not v.get('ok') or v.get('request_id') != cmd.request_id or v.get('pid') != int(rows['idcs-sim-runtime.service']['MainPID']):
        raise RuntimeError('Renderer readiness receipt does not match its current owner.')
    warm = v.get('startup_warmup') or {}
    if warm.get('unpublished_frames') != 1 or warm.get('render_ns',0) <= 0:
        raise RuntimeError('Renderer private warmup is incomplete.')
    if 'NAVI33' not in warm.get('gl_renderer','') and '7700' not in warm.get('gl_renderer',''):
        raise RuntimeError('Renderer is not on the sealed discrete GPU: '+str(warm.get('gl_renderer')))
    if warm.get('encoder_factory') != 'vah264enc':
        raise RuntimeError('Required VA encoder is not active: '+str(warm.get('encoder_factory')))
    encoder = v.get('uplink_encoder') or {}
    if encoder.get('standby_frames',0) < 1 or encoder.get('standby_error'):
        raise RuntimeError('VA encoder private warmup failed: '+str(encoder))
    pid = rows['idcs-sim-runtime.service']['MainPID']
    env = dict(s.split('=',1) for s in (Path('/proc')/pid/'environ').read_bytes().decode().split('\0') if '=' in s)
    for key,field in [('GST_PLUGIN_PATH','gst_plugin_path'),('GST_REGISTRY','gst_registry')]:
        if not context.get(field) or env.get(key) != context[field]:
            raise RuntimeError('Encoder isolated plugin environment differs: '+key)
    return warm

# Read-only Jetson endpoints; no root or service commands.
PROBE = r"""
import json,time,zmq
from pathlib import Path
c=zmq.Context()
def req(port,body):
 s=c.socket(zmq.REQ);s.setsockopt(zmq.LINGER,0);s.setsockopt(zmq.RCVTIMEO,1000);s.setsockopt(zmq.SNDTIMEO,1000);s.connect('tcp://127.0.0.1:'+str(port))
 try:s.send_json(body);return s.recv_json()
 finally:s.close(0)
t0=time.monotonic_ns();v=req(25563,{'version':1,'jetson_send_ns':t0});t3=time.monotonic_ns()
print(json.dumps(dict(clock=v,t0=t0,t3=t3,video=req(25565,{'type':'ReturnVideoDiagnostics'}),bridge=req(25560,{'type':'ResidentOwnerCommand','phase':'status','request_id':'app-clock-'+str(t0)}),real_permission=Path('/run/idcs/real-bus-authorized').exists())))
c.term()
"""

def remote(plan):
    n=plan['nodes']['jetson']
    value=json.loads(run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=4',n['target'],
                          shlex.join([n['python'],'-c',PROBE])],timeout=8))
    c=value['clock']
    width=value['t3']-value['t0']-(c.get('pc_send_ns',0)-c.get('pc_receive_ns',0))
    if (c.get('jetson_send_ns') != value['t0'] or c.get('version') != 1
            or not 0 <= width <= 15_000_000 or value['real_permission']):
        raise RuntimeError('Clock exchange or software-only permission check failed: '+str(c))
    state=value.get('bridge',{}).get('source_clock_state',{})
    if state.get('ready') is not True or state.get('reason') != 'verified_under_configured_policy':
        raise RuntimeError('Production pose clock is not ready: '+str(state.get('reason','missing readiness receipt')))
    return value, width

def display(rows):
    v=json.loads((Path.home()/'.local/state/idcs/pc-ui.json').read_text())
    if v.get('pid') != int(rows['idcs-ui.service']['MainPID']) or not 0 <= time.monotonic_ns()-v.get('mono_ns',0) < 15_000_000_000:
        raise RuntimeError('Display status is stale or belongs to another owner.')
    cadence=v.get('decoded_cadence') or {}
    if cadence.get('count',0)<1 or not cadence.get('samples'):
        raise RuntimeError('Waiting for the first decoded return frame.')
    return v

def advancing(a,b):
    if b.get('pid') != a.get('pid'):
        raise RuntimeError('Display owner changed during readiness.')
    x=a['decoded_cadence']; y=b['decoded_cadence']
    if y['count'] <= x['count'] or y['samples'][-1]['pts_ns'] <= x['samples'][-1]['pts_ns']:
        raise RuntimeError('Return video is not advancing on the laptop.')

def standby():
    from tools.resident_readiness import operator_request
    s=operator_request('tcp://192.168.0.5:5590')['state'];r=s.get('runtime') or {}
    if (s.get('mode') != 'standby' or s.get('busy') or r.get('error') or r.get('transition')
            or r.get('selection',{}).get('backend') != 'disabled' or r.get('inhibited') is not True
            or not s.get('pc_online') or not s.get('clock_peer_online')
            or not s.get('return_route',{}).get('receipt',{}).get('ok')):
        raise RuntimeError('Standby, clock peer or registered return route is not ready: '+str(s.get('message') or r.get('error') or s.get('busy')))
    return s

def operate(action, timeout=75):
    plan,context=installed()
    if action=='stop':
        from tools.resident_readiness import operator_request
        park_error=None
        try:
            operator_request('tcp://192.168.0.5:5590','standby')
            end=time.monotonic()+15
            while time.monotonic()<end:
                s=operator_request('tcp://192.168.0.5:5590')['state']
                if s.get('mode')=='standby' and not s.get('busy') and s.get('runtime',{}).get('inhibited'):break
                time.sleep(.25)
            else:raise RuntimeError('Remote Standby was not confirmed before Stop.')
        except Exception as e:park_error=e
        run(['systemctl','--user','stop','idcs-runtime.target',*UNITS],timeout=30)
        if any(int(v.get('MainPID','0')) or v.get('ActiveState')=='active' for v in units().values()):
            raise RuntimeError('PC-role processes remain after Stop.')
        if park_error:raise RuntimeError('Laptop stopped; remote Standby was unconfirmed: '+str(park_error))
        return 'Stopped. All laptop PC-role services are inactive.'
    if action=='start':run(['systemctl','--user','start','idcs-runtime.target'],timeout=35)
    from tools.resident_readiness import operator_request
    end=time.monotonic()+timeout;last='Waiting for PC services';first=None;remote_first=None;parked=False
    while time.monotonic()<end:
        try:
            rows=units();owners(rows);warm=renderer(rows,context)
            if action=='start' and not parked:
                operator_request('tcp://192.168.0.5:5590','standby');parked=True
            standby()
            current=display(rows)
            if first is None:first=current
            advancing(first,current)
            proof,width=remote(plan)
            if remote_first is None:remote_first=proof;raise RuntimeError('Waiting for advancing Jetson return video.')
            for name in ('return_input','return_output','encoded_output'):
                if proof['video']['stages'][name]['count'] <= remote_first['video']['stages'][name]['count']:
                    raise RuntimeError('Jetson '+name+' is stalled.')
            return 'Ready: Standby, live video, discrete GPU, warm VA encoder and clock sync.'
        except Exception as e:last=str(e);time.sleep(.5)
    raise RuntimeError('Readiness timed out: '+last)

def feedback(ok,message):
    title='IDCS '+('OK' if ok else 'failed')
    subprocess.run(['notify-send',title,message],capture_output=True,timeout=5)
    if not ok:subprocess.Popen(['zenity','--error','--title=IDCS failed','--text='+message,'--width=600'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('start','stop','status'));p.add_argument('--no-ui',action='store_true');a=p.parse_args()
    directory=Path.home()/'.local/state/idcs';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'laptop-app.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            message=operate(a.action);ok=True
        except Exception as e:message=str(e);ok=False
        result=dict(ok=ok,action=a.action,message=message,wall_ns=time.time_ns())
        (directory/'laptop-app.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        if not a.no_ui:feedback(ok,message)
        return 0 if ok else 1
if __name__=='__main__':raise SystemExit(main())
