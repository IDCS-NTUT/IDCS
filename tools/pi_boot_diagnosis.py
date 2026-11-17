"""Read-only Pi boot evidence kit. Collection is explicit; summarize works offline.

No reboot, service action, repair, password prompt, install or network probe loop.
Run collect only after the Pi returns. Retains raw journals and command failures;
absence of a previous journal is an evidence gap, never a clean-shutdown claim.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

# Executed by the Pi's existing system Python; standard library only.
REMOTE = r"""
import json,os,subprocess,sys,tempfile,time
from pathlib import Path
privileged=sys.argv[1]=='1'

def run(argv, seconds=20, limit=8*1024*1024):
    with tempfile.TemporaryFile() as f:
        p=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,LC_ALL='C',SYSTEMD_COLORS='0',XDG_RUNTIME_DIR='/run/user/'+str(os.getuid())))
        timeout=False
        try:p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timeout=True;p.kill();p.wait(timeout=3)
        size=f.tell();f.seek(max(0,size-limit));data=f.read(limit)
        return dict(argv=argv,rc=p.returncode,timeout=timeout,total_bytes=size,truncated=size>limit,output=data.decode('utf-8','replace'))

journal=['sudo','-n','journalctl'] if privileged else ['journalctl']
commands={
 'boots':journal+['--list-boots','--no-pager'],
 'previous':journal+['-b','-1','-n','30000','-o','json','--no-pager'],
 'current':journal+['-b','0','-n','30000','-o','json','--no-pager'],
 'previous-kernel':journal+['-k','-b','-1','-n','10000','-o','json','--no-pager'],
 'current-kernel':journal+['-k','-b','0','-n','10000','-o','json','--no-pager'],
 'failed-system':['systemctl','--failed','--no-pager','--plain'],
 'failed-user':['systemctl','--user','--failed','--no-pager','--plain'],
 'idcs-system':['systemctl','list-units','--all','--no-pager','--plain','idcs*'],
 'idcs-user':['systemctl','--user','list-units','--all','--no-pager','--plain','idcs*'],
 'idcs-user-properties':['systemctl','--user','show','idcs-runtime.target','idcs-manual.service','idcs-operator-display.service','-p','ActiveState,SubState,Result,NRestarts,ExecMainStatus,ActiveEnterTimestamp,ExecMainStartTimestamp,WorkingDirectory'],
 'network':['ip','-details','address','show'],
 'routes':['ip','route','show','table','all'],
 'network-units':['systemctl','show','NetworkManager.service','systemd-networkd.service','networking.service','NetworkManager-wait-online.service','-p','ActiveState,SubState,Result,ExecMainStatus,ActiveEnterTimestamp'],
 'boot-chain':['systemd-analyze','critical-chain','--no-pager'],
 'storage':['df','-h','/','/boot','/var/log'],
 'journal-space':journal+['--disk-usage','--no-pager'],
 'linger':['loginctl','show-user',str(os.getuid()),'-p','Linger,State,RuntimePath'],
}
result=dict(collected_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),hostname=os.uname().nodename,uid=os.getuid(),privileged_journal=privileged,
 boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),uptime=Path('/proc/uptime').read_text().strip(),persistent_journal_directory=Path('/var/log/journal').is_dir(),commands={})
for name,argv in commands.items():
    try:result['commands'][name]=run(argv)
    except Exception as e:result['commands'][name]=dict(argv=argv,rc=None,error=repr(e),output='')
print(json.dumps(result))
"""

CATEGORIES = {
    'stop jobs / shutdown':r'stop job|stopping |stopped |shutdown|shutting down|reboot|power.off|reached target.*(shutdown|reboot)|systemd-shutdown',
    'timeouts / hangs':r'timed? out|timeout|watchdog|hung task|blocked for more|failed to (stop|start)|dependency failed|giving up',
    'failed units / crashes':r'failed|failure|segfault|core.dump|out of memory|oom.kill|killed process|panic|call trace',
    'filesystem / fsck / power':r'fsck|file.system check|ext4-fs|mmc|i/o error|read.only|corrupt|under.voltage|voltage normal|brownout|thermal',
    'network bring-up':r'networkmanager|systemd-networkd|dhcp|carrier|link is (up|down)|link becomes ready|renamed from|wlan|eth[0-9]|enx|192\.168\.0\.|network.*(online|unreachable)|duplicate address',
    'IDCS / user session':r'idcs|linger|user@|user manager|lightdm|wayfire|labwc|wayland|graphical',
}


def message(entry):
    value=entry.get('MESSAGE','')
    if isinstance(value,list):
        try:return bytes(value).decode('utf-8','replace')
        except (ValueError,TypeError):return str(value)
    return str(value)


def parse_journal(text):
    entries=[];other=[]
    for line in text.splitlines():
        try:
            row=json.loads(line)
            if not isinstance(row,dict):raise ValueError()
            entries.append(row)
        except (ValueError,TypeError):
            if line.strip():other.append(line)
    return entries,other


def display(entry):
    stamp=entry.get('__REALTIME_TIMESTAMP','')
    try:stamp=datetime.fromtimestamp(int(stamp)/1e6,timezone.utc).isoformat()
    except (ValueError,TypeError,OverflowError):stamp=str(stamp)
    unit=entry.get('_SYSTEMD_UNIT') or entry.get('_SYSTEMD_USER_UNIT') or entry.get('SYSLOG_IDENTIFIER','')
    return f'{stamp} {unit}: {message(entry)}'


def summarize(directory):
    directory=Path(directory);raw=json.loads((directory/'raw.json').read_text())
    warnings=[];journals={};sections={};counts={}
    for name,record in raw['commands'].items():
        if record.get('rc') != 0 or record.get('timeout') or record.get('truncated') or record.get('error'):
            warnings.append(f"{name}: rc={record.get('rc')}, timeout={record.get('timeout',False)}, truncated={record.get('truncated',False)}, error={record.get('error','')}")
        if name in ('previous','current','previous-kernel','current-kernel'):
            rows,other=parse_journal(record.get('output',''));journals[name]=rows
            if other:warnings.append(name+': journal diagnostics/non-JSON lines: '+' | '.join(other[:5]))
            if not rows:warnings.append(name+': no retained readable journal entries')
    for boot in ('previous','current'):
        # System journal already includes kernel events. Deduplicate separately
        # retained kernel queries by cursor before counting matching evidence.
        unique={r.get('__CURSOR',json.dumps(r,sort_keys=True)):r for source in (boot,boot+'-kernel') for r in journals.get(source,[])}
        rows=sorted(unique.values(),key=lambda r:int(r.get('__MONOTONIC_TIMESTAMP',0)))
        sections[boot]={};counts[boot]={}
        for category,pattern in CATEGORIES.items():
            matches=[r for r in rows if re.search(pattern,message(r)+' '+str(r.get('_SYSTEMD_UNIT',''))+' '+str(r.get('_SYSTEMD_USER_UNIT','')),re.I)]
            counts[boot][category]=len(matches);sections[boot][category]=[display(r) for r in matches[-60:]]
        sections[boot]['last 50 retained events']=[display(r) for r in rows[-50:]]
        if boot=='previous':
            sections[boot]['boot_ids']=sorted({r.get('_BOOT_ID','unknown') for r in rows})
            sections[boot]['clean_shutdown_marker_observed']=any(re.search(r'journal stopped|reboot: restarting system|power down|systemd-shutdown.*syncing',message(r),re.I) for r in rows)
    previous=sections['previous']
    if not previous['clean_shutdown_marker_observed']:
        warnings.append('No final shutdown marker in retained previous-boot data. Abrupt power loss, incomplete retention, permissions and a shutdown hang remain alternatives; absence alone does not establish cause.')
    if not raw.get('privileged_journal'):
        warnings.append('Collected with ordinary journal access. Check raw diagnostics for system/kernel visibility; if denied, ask Claude for authorized journal access. No sudo password was attempted.')
    summary=dict(hostname=raw['hostname'],boot_id=raw['boot_id'],collected_utc=raw['collected_utc'],counts=counts,warnings=warnings,sections=sections,raw_sha256=hashlib.sha256((directory/'raw.json').read_bytes()).hexdigest(),scope='Read-only retained evidence; category matches are clues, not automatic root-cause attribution. Journals limited to last 30000 system / 10000 kernel entries and last 8MiB per command.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Pi boot diagnosis', '',f"Host: {raw['hostname']}; current boot: {raw['boot_id']}; collected {raw['collected_utc']}",'', '## Evidence gaps', '']
    lines += ['- '+s for s in warnings] or ['None detected.']
    lines += ['', '## Boot inventory', '', '```',raw['commands'].get('boots',{}).get('output',''),'```','', '## Current failed units', '']
    for name in ('failed-system','failed-user','network-units','idcs-system','idcs-user','idcs-user-properties'):
        lines+=['### '+name,'','```',raw['commands'].get(name,{}).get('output',''),'```','']
    for boot,parts in sections.items():
        lines += ['## '+boot+' boot','']
        for category,entries in parts.items():
            if not isinstance(entries,list) or category=='boot_ids':continue
            lines += ['### '+category+f" ({counts[boot].get(category,len(entries))} matches; last 60 shown)",'','```',*entries,'```','']
    (directory/'summary.md').write_text('\n'.join(lines))
    return summary


def collect(output, *, privileged=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    ssh=['ssh','-T','-F','/dev/null','-i',str(Path.home()/'.ssh/id_ed25519_lan'),'-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','idcs@192.168.0.3','python3 - '+str(int(privileged))]
    # 17 bounded commands <= 20s each; one bounded SSH collection, no retry loop.
    try:
        r=subprocess.run(ssh,input=REMOTE,text=True,capture_output=True,timeout=420)
    except subprocess.TimeoutExpired as e:
        (output/'collection-error.txt').write_text('SSH collection exceeded 420s; no service actions. '+str(e))
        raise
    (output/'ssh-stderr.txt').write_text(r.stderr)
    if r.returncode:
        (output/'collection-error.txt').write_text(f'SSH rc={r.returncode}\n'+r.stdout+r.stderr)
        raise RuntimeError('Pi collection failed; see '+str(output/'collection-error.txt'))
    raw=json.loads(r.stdout);(output/'raw.json').write_text(json.dumps(raw,indent=2)+'\n')
    for name,row in raw['commands'].items():(output/(name+'.log')).write_text(row.get('output',''))
    return summarize(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('collect');c.add_argument('--output',type=Path,required=True)
    c.add_argument('--privileged-journal',action='store_true',help='Use sudo -n for journal reads only; requires prior read authorization, never prompts')
    s=sub.add_parser('summarize');s.add_argument('directory',type=Path)
    a=p.parse_args()
    if a.action=='collect':collect(a.output,privileged=a.privileged_journal)
    else:summarize(a.directory)
    print('Wrote raw evidence and summary; no root cause is inferred from missing logs.')

if __name__=='__main__':main()
