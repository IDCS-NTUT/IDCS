"""Offline resident topology validation and migration receipts; never systemctl.

Plans exact fragment replacements/retirements and preserves the complete prior
inventory for rollback. This tool does not install, start, stop, enable, delete
or authorize hardware. Template planning is not an installed-state audit.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROLES = {
    'jetson': {
        'idcs-perception': ('jetson.deepstream.runtime', ('idcs-deepstream-camera','idcs-deepstream-video',
            'idcs-visual-lock-camera','idcs-visual-lock-sim')),
        'idcs-controller': ('jetson.control.resident_runtime', ('idcs-controller','idcs-controller-camera')),
        'idcs-bridge': ('jetson.motion.runtime', ('idcs-bridge',)),
        'idcs-serial': ('tools.serial_io_service', ('idcs-serial',)),
        'idcs-operator-agent': ('jetson.resident_operator', ('idcs-operator-agent',)),
        'idcs-recorder': ('tools.resident_recorder', ('idcs-recorder',)),
    },
    'pc': {
        'idcs-sim-runtime': ('pc.sim_runtime', ('idcs-sim-streamer','idcs-sim-swarm-streamer',
            'idcs-sim-visual-lock-streamer','idcs-hil-streamer')),
        'idcs-ui': ('pc.ui', ('idcs-ui','idcs-sim-ui','idcs-camera-ui')),
        'idcs-pc-mode-agent': ('pc.mode_agent', ('idcs-pc-mode-agent',)),
        'idcs-hud-relay': ('pc.hud_relay', ('idcs-hud-relay',)),
        'idcs-pc-recorder': ('tools.resident_recorder', ('idcs-sim-recorder',)),
    },
    'rpi': {
        'idcs-manual': ('rpi.runtime_control', ('idcs-manual',)),
        'idcs-operator-display': ('rpi.operator_display', ('idcs-operator-display',)),
    },
}
EXTERNAL_REPLACEMENTS = {'pc': {name+'.service':'jetson/idcs-controller.service' for name in (
    'idcs-sim-controller','idcs-sim-swarm-controller','idcs-sim-visual-lock-controller','idcs-sim-panel')}}


def unit_files(root,host,*,resident):
    folder=Path(root)/'deploy'/('resident-systemd' if resident else 'systemd')/host
    return {path.name:path.read_text(encoding='utf-8') for path in sorted(folder.iterdir())
        if path.suffix in ('.service','.target')}


def validate_topology(root):
    root=Path(root);counts={};mappings={}
    for host,roles in ROLES.items():
        old=unit_files(root,host,resident=False);new=unit_files(root,host,resident=True)
        services={name for name in new if name.endswith('.service')}
        if services!={name+'.service' for name in roles}:raise ValueError('resident role inventory differs: '+host)
        mapped=dict(EXTERNAL_REPLACEMENTS.get(host,{}))
        for name,(module,previous) in roles.items():
            for origin in previous:
                key=origin+'.service'
                if key in mapped:raise ValueError('legacy service mapped twice: '+key)
                mapped[key]=host+'/'+name+'.service'
            text=new[name+'.service']
            if f' -m {module} ' not in text or 'WorkingDirectory=@RELEASE@' not in text:
                raise ValueError('resident template owner/source differs: '+name)
            if 'IDCS_RUNTIME_TOPOLOGY=resident' not in text:raise ValueError('resident config topology absent: '+name)
            if any(value in text for value in ('IDCS-trials/','IDCS-runtime','PartOf=idcs-sim','PartOf=idcs-hil')):
                raise ValueError('legacy lifetime/source in resident template: '+name)
            dependencies=' '.join(line.split('=',1)[1] for line in text.splitlines()
                if line.startswith(('Wants=','Requires=','BindsTo=')))
            if 'idcs-serial' in dependencies:raise ValueError('software owner pulls in physical serial: '+name)
        if set(mapped)!={name for name in old if name.endswith('.service')}:
            raise ValueError('unmapped or extra legacy service: '+host)
        target=new.get('idcs-runtime.target','')
        wanted={word for line in target.splitlines() if line.startswith('Wants=') for word in line[6:].split()}
        expected=services-({'idcs-serial.service'} if host=='jetson' else set())
        if wanted!=expected:raise ValueError('resident target software membership differs: '+host)
        if host=='jetson' and 'ConditionPathExists=/run/idcs/real-bus-authorized' not in new['idcs-serial.service']:
            raise ValueError('serial activation guard absent')
        counts[host]=dict(old_services=len(mapped),resident_services=len(services))
        mappings[host]=mapped
    if sum(row['old_services'] for row in counts.values())!=26 or sum(row['resident_services'] for row in counts.values())!=13:
        raise ValueError('26-to-13 coverage differs')
    return dict(counts=counts,mappings=mappings,physical_activation=False)


def migration_plan(root,host,inventory=None):
    host='rpi' if host=='pi' else host
    if host not in ROLES:raise ValueError('unknown topology host')
    coverage=validate_topology(root);old=unit_files(root,host,resident=False);new=unit_files(root,host,resident=True)
    installed=None if inventory is None else inventory.get('units')
    if installed is not None:
        if inventory.get('role') not in (host,'pi' if host=='rpi' else host) or not isinstance(installed,dict):
            raise ValueError('inventory host/units differ')
        if set(installed)!=set(old):raise ValueError('installed inventory differs; reconcile unknown/missing units first')
        for name,item in installed.items():
            # Inactive physical names remain inactive. Neither apparent fake
            # capability nor this plan authorizes the names to be started.
            if name in ('idcs-controller.service','idcs-bridge.service','idcs-serial.service',
                    'idcs-hil.target','idcs-hil-streamer.service') and item['state'].get('ActiveState')!='inactive':
                raise ValueError('physical/HIL owner is not inactive: '+name)
    def sha(text):return hashlib.sha256(text.encode()).hexdigest()
    return dict(version=1,host=host,scope='installed inventory plan' if inventory is not None else 'template-only plan',
        coverage=coverage['counts'][host],legacy_to_resident=coverage['mappings'][host],
        add=sorted(new.keys()-old.keys()),replace=sorted(new.keys()&old.keys()),retire=sorted(old.keys()-new.keys()),
        desired={name:dict(text=text,sha256=sha(text)) for name,text in new.items()},
        rollback_inventory=inventory,baseline_template_sha256={name:sha(text) for name,text in old.items()},
        physical_activation=False,activation_ready=False,service_actions_executed=False,
        preservation='Retain all old fragments/overrides/enabled states, sources, evidence and recordings',
        gates=['Exact config/native/model review and immutable release validation',
            'Qualified software video/panel/config/endurance parity',
            'Explicit approval before using physical-named controller/bridge units even in fake mode',
            'Separately authorized real adapter and bus fencing; serial excluded from software target'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--host',choices=('pc','jetson','pi'))
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--render-dir',type=Path,help='fresh offline unit artifacts only, never an installed unit directory')
    args=parser.parse_args(argv)
    if args.inventory and not args.host:parser.error('--inventory requires --host')
    if args.render_dir and not args.host:parser.error('--render-dir requires --host')
    inventory=None if args.inventory is None else json.loads(args.inventory.read_text())
    result=validate_topology(args.root) if args.host is None else migration_plan(args.root,args.host,inventory)
    rendered=json.dumps(result,indent=2)+'\n'
    if args.output:
        # Fresh receipt only; never overwrite a retained migration/rollback plan.
        with args.output.open('x',encoding='utf-8') as stream:stream.write(rendered)
    if args.render_dir:
        from tools.deployment import render_unit
        output=args.render_dir.resolve()
        if output.name in ('system','user') or 'systemd' in output.parts:
            parser.error('refuse installed/systemd artifact destination')
        output.mkdir(exist_ok=False)
        for name,record in result['desired'].items():
            (output/name).write_text(render_unit(record['text'],args.root.resolve()),encoding='utf-8')
    print(rendered);return 0


if __name__=='__main__':raise SystemExit(main())
