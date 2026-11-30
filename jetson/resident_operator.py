"""Resident adapter for existing console target/selection behavior.

No service-mode inference. Used only when explicitly constructed by resident
startup; the legacy deployment remains unaffected until the managed cutover.
"""
import logging

from common.operator_commands import OperatorSelection
from common.pc_host import PC_NOT_READY, PC_OFFLINE
from common.control_activity import ActivityCache,ActivityEnvelope
from common.runtime_state import MotionPose,RuntimeToken,RuntimePerception
import json
from common.target_authority import CatalogCache
from jetson.operator_agent import OperatorAgent
from contextlib import contextmanager


log = logging.getLogger(__name__)


def sim_unavailable(peer):
    if peer.online():
        return None
    return PC_NOT_READY if peer.connected() else PC_OFFLINE


class PeerView:
    active_units=frozenset()
    def __init__(self,channel):self.channel=channel;self.activity=ActivityCache('sim')
    def online(self):return self.channel.online()
    def pending(self):return self.channel.pending is not None


class ResidentOperatorAgent(OperatorAgent):
    def __init__(self,config,runtime,peer,*,auxiliary=None,clock_peer=None,return_routes=None,**kwargs):
        from common.config_presence import receipt_owner
        from pathlib import Path
        self._process_owner=receipt_owner('jetson.resident_operator',Path(__file__).resolve().parents[1])
        self.runtime=runtime
        self.auxiliary=auxiliary;self._aux_sequence=0
        self.clock_peer=clock_peer
        self.return_routes=return_routes
        self._runtime_token=None
        self._pc_offline_logged_s = None
        self._idle_pc_offline = False
        super().__init__(config,pc=PeerView(peer),run=self._no_service_action,**kwargs)

    @staticmethod
    def _no_service_action(*args,**kwargs):
        raise RuntimeError('resident console does not operate service modes')

    def refresh_units(self):
        state=self.runtime.status()
        self.busy=state['busy']
        token=state['token']
        if token!=self._runtime_token:
            retired=(self._runtime_token is None
                or token['source_session']!=self._runtime_token['source_session']
                or token['tracking_revision']!=self._runtime_token['tracking_revision'])
            self._runtime_token=token
            self.pc.activity.invalidate()
            if retired:
                self.lock_track_id=self._lock_seen_s=None
                self._camera_targets=CatalogCache()
                self._roi_capable=self._roi_owns_selection=False
                self._perception_s=None;self.sequence+=1
        self.last_message=state.get('error') or self.last_message
        if self.auxiliary is not None:
            aux=self.auxiliary.status()
            if aux['completed_sequence']>self._aux_sequence:
                self._aux_sequence=aux['completed_sequence'];self.last_message=aux['message']
        return True

    def current_mode(self):
        selection=self.runtime.status()['selection']
        if selection['source']=='none':return 'standby'
        if selection['source']=='sim' and selection['scene']=='swarm':return 'sim_swarm'
        return selection['source']

    def motors_live(self):return self.runtime.status()['selection']['backend']=='real'

    def apply_profile_config(self,data):
        """Settings > Gains (hot): rebuild the camera-real and SIM-HIL profiles; the next transition uses them."""
        from jetson.control.resident import ResidentControlProfile
        camera=ResidentControlProfile.camera_from_config(data)
        hardware=(ResidentControlProfile.sim_hil_from_config(data)
                  if self.runtime.hardware_sim_profile is not None else None)
        with self.runtime.lock:
            self.runtime.camera_profile=camera
            if hardware is not None:self.runtime.hardware_sim_profile=hardware
        print(f'[resident-operator] gains for the next Enable: yaw Kp {camera.yaw_kp} pitch Kp {camera.pitch_kp} '
              f'feedforward {camera.feedforward_scale} speed {camera.rate_limit}',flush=True)

    def config_safety_proof(self):
        from common.config import ConfigError
        from common.runtime_ipc import OwnerCommand
        import uuid
        state=self.runtime.status()
        if state['busy'] is not None:raise ConfigError('runtime transition in progress')
        proof=self.runtime.transaction._call('controller',OwnerCommand(request_id=uuid.uuid4().hex,phase='status'))
        current=self.runtime.status()
        if (current['busy'] is not None or current['token']!=state['token']
                or proof.get('token')!=current['token']):
            raise ConfigError('controller safety epoch differs from applied runtime')
        return proof

    @contextmanager
    def config_restart_guard(self):
        # Do not let old deployment inventory restart legacy mode owners.
        yield 'resident managed config restart requires completed unit migration'

    def active_catalog(self):
        if self.busy is not None or self.visual_lock_active():return None
        return self._camera_targets.forward(self.clock())

    def perception_source(self):
        source=self.runtime.status()['selection']['source']
        return source if source!='none' else 'camera'

    def on_snapshot(self,snapshot):
        self.refresh_units()
        frame=snapshot.get('frame') or {}
        state=self.runtime.status()
        if (state['selection']['source']=='none'
                or frame.get('tracker_session')!=state['token']['source_session']):return
        super().on_snapshot(snapshot)

    def on_runtime_snapshot(self,payload):
        try:envelope=RuntimePerception.model_validate_json(json.dumps(payload))
        except (ValueError,TypeError):return False
        self.refresh_units();state=self.runtime.status()
        if state['busy'] is not None or envelope.token!=RuntimeToken.model_validate(state['token']):return False
        self.on_snapshot(envelope.snapshot.model_dump(mode='json'))
        return True

    def on_motion_pose(self,payload):
        pose=MotionPose.model_validate_json(payload)
        self.refresh_units()
        now=self.clock();state=self.runtime.status()
        if pose.token!=RuntimeToken.model_validate(state['token']):return False
        activity=pose.state.control_activity
        if activity is None or activity.backend!='sim':return False
        age_ns=int(now*1e9)-activity.created_monotonic_ns
        if age_ns<0:return False
        return self.pc.activity.accept(ActivityEnvelope(activity=activity,age_ms=age_ns/1e6),now)

    def selection(self):
        catalog=self.active_catalog()
        source=self.perception_source()
        session='' if catalog is None else catalog.catalog.session
        return OperatorSelection(self.sequence,self.lock_track_id,self.target_classes,
            self.selection_mode,self._lock_source if self.lock_track_id is not None else source,
            self._lock_session if self.lock_track_id is not None else session,self.authority_session)

    def handle(self,command):
        self.refresh_units()
        if command.command=='hil_panel_test':return self.runtime.panel_test()
        if command.command=='yaw_home':return self.runtime.yaw_home(command.mode)
        if command.command=='pitch_level':return self.runtime.pitch_level()
        if command.command in ('hil_enable','hil_revoke'):
            return self.runtime.request_backend('real' if command.command=='hil_enable' else 'disabled',source=command.mode)
        if command.command=='set_mode':
            ok,message=self.runtime.request(command.mode,command.scene)
            # Every mode request is attributable afterwards (an unexplained
            # SIM -> Camera switch on 2026-11-01 left no trace).
            if message not in (PC_OFFLINE, PC_NOT_READY):
                print(f'[resident-operator] set_mode mode={command.mode} scene={command.scene} '
                      f'ok={ok} {message}',flush=True)
            return ok,message
        if command.command in ('recording','clear_swarm_score'):
            if self.auxiliary is None:return self._refuse('resident recording/score adapters not configured')
            ok,message=self.auxiliary.request('recording' if command.command=='recording' else 'score',
                on=command.on,source_session=command.source_session)
            return self._accept(message) if ok else self._refuse(message)
        return super().handle(command)

    def state(self):
        self.refresh_units()
        state=super().state();runtime=self.runtime.status()
        pc_connected=self.pc.channel.connected()
        idle_offline=not pc_connected and runtime['selection']['source']!='sim'
        now = self.clock()
        if idle_offline and not self._idle_pc_offline and (
                self._pc_offline_logged_s is None or now - self._pc_offline_logged_s >= 60):
            log.info("%s", PC_OFFLINE)
            self._pc_offline_logged_s = now
        self._idle_pc_offline=idle_offline
        state.update(runtime=runtime,pc_connected=pc_connected,
            sim_unavailable=sim_unavailable(self.pc.channel),
            sim_scene=runtime['selection']['scene'] if runtime['selection']['source']=='sim' else None,
            recording=False,pc_action_pending=self.pc.pending(),
            runtime_process_owner=None if self._process_owner is None else dict(self._process_owner),
            modes=[dict(name='camera',label='Camera'),dict(name='sim',label='Simulator'),
                dict(name='standby',label='Standby')])
        if self.auxiliary is not None:
            aux=self.auxiliary.status();state.update(auxiliary=aux,recording=aux['recording'])
        if self.clock_peer is not None:state['clock_peer_online']=self.clock_peer.online()
        if self.return_routes is not None:state['return_route']=self.return_routes.status()
        catalog=self.active_catalog()
        if catalog is not None and catalog.catalog.source=='sim':state['sim_hud_session']=catalog.catalog.session
        return state


def envelope_file(data):
    """resident_hil.envelope_file, relative to the source root (the panel-test grant's travel/axes)."""
    from pathlib import Path
    value=(data.get('resident_hil') or {}).get('envelope_file') or 'deploy/hil/envelope-yaw-b-20261124-open.json'
    path=Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[1]/path


def main(argv=None):
    """Explicit candidate entry point; starts no other process or service."""
    import argparse
    import json
    from contextlib import ExitStack
    from common.config import resolve_config_paths
    from common.live_config import runtime_bundle
    from common.runtime_ipc import loopback_endpoint,tcp_endpoint
    from common.runtime_rpc import LocalOwnerRpc
    from jetson.operator_agent import AgentConfig,serve_agent
    from jetson.control.resident import ResidentControlProfile
    from jetson.runtime_menu import RuntimeMenuActions
    from jetson.runtime_mode_channel import RuntimeModeServer
    from jetson.runtime_pc_channel import RuntimePcChannel
    from jetson.runtime_pc_server import RuntimePcServer
    from jetson.runtime_transaction import RuntimeTransaction
    from jetson.runtime_auxiliary import RuntimeAuxiliary
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/base')
    parser.add_argument('--config-extra',default=None)
    for name,port in (('controller',25561),('bridge',25560),('perception',25565)):
        parser.add_argument('--'+name+'-owner',type=loopback_endpoint,default=f'tcp://127.0.0.1:{port}')
    parser.add_argument('--mode-bind',type=loopback_endpoint,default='tcp://127.0.0.1:25566')
    parser.add_argument('--source-clock-bind',type=loopback_endpoint,default='tcp://127.0.0.1:25563')
    parser.add_argument('--pose',type=loopback_endpoint,default='tcp://127.0.0.1:25558')
    parser.add_argument('--snapshots',type=loopback_endpoint,default='tcp://127.0.0.1:25564')
    parser.add_argument('--pc-aux-bind',type=lambda value:tcp_endpoint(value,bind=True),default='tcp://0.0.0.0:25569')
    parser.add_argument('--pc-clock-bind',type=lambda value:tcp_endpoint(value,bind=True),default='tcp://0.0.0.0:25574')
    parser.add_argument('--recorder-owner',type=loopback_endpoint,default='tcp://127.0.0.1:25570')
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--return-register',action='store_true',help='renew registered PC return route independently of motion')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    if args.duration_s is not None and not 0<args.duration_s<=3600:parser.error('duration must be (0,3600]')
    bundle=runtime_bundle(resolve_config_paths(args.config,args.config_extra))
    config=AgentConfig.from_config(bundle.data)
    if args.check:
        print(json.dumps(dict(resident=True,initial_source='standby',physical=False,
            pc_bind=config.pc_bind,mode_bind=args.mode_bind,source_clock_bind=args.source_clock_bind)))
        return 0
    local=LocalOwnerRpc(dict(controller=args.controller_owner,bridge=args.bridge_owner,perception=args.perception_owner))
    from common.resident_hil import enabled
    peer=RuntimePcChannel(allowed_roles={'renderer'},real_capable=enabled(bundle.data))
    def call(role,command):
        return peer.call(role,command,timeout_s=.5,include_peer=True) if role=='renderer' else local(role,command)
    from common.resident_hil import enabled
    hil_capable=enabled(bundle.data)
    from common import hil_timing;hil_timing.configure(bundle.data)  # permit length and renewal cadence
    transaction=RuntimeTransaction(call)
    hardware_sim_profile=None
    if hil_capable:
        import time
        from common.resident_hil import ConfiguredGrantReader
        from common.resident_hil_rpc import HilSerialClient
        from jetson.hil_transaction import HilRuntimeTransaction
        transaction=HilRuntimeTransaction(call,serial=HilSerialClient(),grant_reader=ConfiguredGrantReader(),
            boot_id=__import__('pathlib').Path('/proc/sys/kernel/random/boot_id').read_text().strip(),clock=time.monotonic_ns)
        hardware_sim_profile=ResidentControlProfile.sim_hil_from_config(bundle.data)
    runtime=RuntimeMenuActions(transaction,hardware_sim_profile=hardware_sim_profile,camera_profile=ResidentControlProfile.camera_from_config(
        bundle.data),sim_profile=ResidentControlProfile.from_config(
        dict(controller=bundle.data['controller']['sim']),source_clock='pc_monotonic'),
        sim_unavailable=lambda:sim_unavailable(peer),envelope_path=envelope_file(bundle.data))
    server=RuntimePcServer(peer,config.pc_bind)
    clock_peer=RuntimePcChannel(allowed_roles={'clock'})
    def expected_peer():return runtime.transaction.owner_sessions.get('renderer') or peer.peer_session
    clock_server=RuntimePcServer(clock_peer,args.pc_clock_bind,clock_endpoint=args.source_clock_bind,
        expected_peer=expected_peer)
    modes=RuntimeModeServer(runtime,args.mode_bind)
    auxiliary_peer=RuntimePcChannel(allowed_roles={'recording','score'})
    auxiliary_server=RuntimePcServer(auxiliary_peer,args.pc_aux_bind)
    recording_rpc=LocalOwnerRpc(dict(recording=args.recorder_owner))
    def remote_aux(command):
        if peer.peer_session is None or auxiliary_peer.peer_session!=peer.peer_session:
            raise RuntimeError('auxiliary peer differs from renderer process session')
        role='recording' if command.type=='RecordingCommand' else 'score'
        return auxiliary_peer.call(role,auxiliary=command,timeout_s=.5)
    auxiliary=RuntimeAuxiliary(runtime,lambda command:recording_rpc('recording',command),remote_aux,
        remote_ready=auxiliary_peer.online,pc_connected=peer.connected)
    routes=None
    if args.return_register:
        from jetson.runtime_return import RuntimeReturnRoutes
        routes=RuntimeReturnRoutes(peer,local,runtime.transaction.coordinator.session)
    with ExitStack() as stack:
        stack.callback(server.close);server.start()
        stack.callback(clock_server.close);clock_server.start()
        stack.callback(runtime.close);runtime.start()
        stack.callback(modes.close);modes.start()
        stack.callback(auxiliary_server.close);auxiliary_server.start()
        stack.callback(auxiliary.close);auxiliary.start()
        if routes is not None:stack.callback(routes.close);routes.start()
        agent=ResidentOperatorAgent(config,runtime,peer,auxiliary=auxiliary,clock_peer=clock_peer,return_routes=routes)
        return serve_agent(agent,bundle,args,resident_pose=args.pose,resident_perception=args.snapshots)


if __name__=='__main__':raise SystemExit(main())
