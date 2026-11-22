"""Install deliberate desktop/menu launchers; never enable boot services."""
from pathlib import Path
import json
import os
import shlex
import shutil
import subprocess

def main():
    source=Path(__file__).resolve().parents[1]
    context=json.loads((source/'deploy/host-context.json').read_text())
    if context.get('host')!='laptop' or context.get('home')!=str(Path.home()):
        raise RuntimeError('Laptop user-session context required.')
    from tools.laptop_app import installed
    installed()
    for folder in (Path.home()/'Desktop',Path.home()/'.local/share/applications'):
        folder.mkdir(parents=True,exist_ok=True)
        for action in ('start','stop','status'):
            path=folder/('idcs-'+action+'.desktop')
            text=('[Desktop Entry]\nType=Application\nVersion=1.0\nName=IDCS '+action.title()+
                  '\nComment=IDCS laptop software console\nTerminal=false\nIcon=applications-science\nCategories=Science;\nExec='+
                  shlex.join(['/usr/bin/env','PYTHONPATH='+str(source),context['python'],'-m','tools.laptop_app',action])+'\n')
            if path.exists() and path.read_text()!=text:
                backup=path.with_name(path.name+'.before-'+source.name)
                if not backup.exists():shutil.copy2(path,backup)
            path.write_text(text);path.chmod(0o755)
            subprocess.run(['gio','set',str(path),'metadata::trusted','true'],check=True,capture_output=True,text=True,timeout=5)
    subprocess.run(['update-desktop-database',str(Path.home()/'.local/share/applications')],check=True,capture_output=True,timeout=5)
    print('Installed trusted IDCS Start, Stop and Status desktop/menu applications.')
if __name__=='__main__':main()
