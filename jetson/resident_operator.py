"""Resident adapter for existing console target/selection behavior.

No service-mode inference. Used only when explicitly constructed by resident
startup; the legacy deployment remains unaffected until the managed cutover.
"""
from common.operator_commands import OperatorSelection
from common.target_authority import CatalogCache
from jetson.operator_agent import OperatorAgent


class PeerView:
    active_units=frozenset()
    def __init__(self,channel):self.channel=channel
    def online(self):return self.channel.online()
    def pending(self):return self.channel.pending is not None


class ResidentOperatorAgent(OperatorAgent):
    def __init__(self,config,runtime,peer,**kwargs):
        self.runtime=runtime
        self._runtime_token=None
        super().__init__(config,pc=PeerView(peer),run=self._no_service_action,**kwargs)

    @staticmethod
    def _no_service_action(*args,**kwargs):
        raise RuntimeError('resident console does not operate service modes')

    def refresh_units(self):
        state=self.runtime.status()
        self.busy=state['busy']
        token=state['token']
        if token!=self._runtime_token:
            self._runtime_token=token
            self.lock_track_id=self._lock_seen_s=None
            self._camera_targets=CatalogCache()
            self._roi_capable=self._roi_owns_selection=False
            self._perception_s=None;self.sequence+=1
        self.last_message=state.get('error') or self.last_message
        return True

    def current_mode(self):
        selection=self.runtime.status()['selection']
        if selection['source']=='none':return 'standby'
        if selection['source']=='sim' and selection['scene']=='swarm':return 'sim_swarm'
        return selection['source']

    def motors_live(self):return False  # This adapter cannot select a real backend.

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

    def selection(self):
        catalog=self.active_catalog()
        source=self.perception_source()
        session='' if catalog is None else catalog.catalog.session
        return OperatorSelection(self.sequence,self.lock_track_id,self.target_classes,
            self.selection_mode,self._lock_source if self.lock_track_id is not None else source,
            self._lock_session if self.lock_track_id is not None else session,self.authority_session)

    def handle(self,command):
        self.refresh_units()
        if command.command=='set_mode':
            return self.runtime.request(command.mode,command.scene)
        if command.command in ('recording','clear_swarm_score'):
            return self._refuse('resident recording/score adapters not configured')
        return super().handle(command)

    def state(self):
        self.refresh_units()
        state=super().state();runtime=self.runtime.status()
        state.update(runtime=runtime,recording=False,pc_action_pending=self.pc.pending(),
            modes=[dict(name='camera',label='Camera'),dict(name='sim',label='Simulator'),
                dict(name='standby',label='Standby')])
        catalog=self.active_catalog()
        if catalog is not None and catalog.catalog.source=='sim':state['sim_hud_session']=catalog.catalog.session
        return state
