"""Resident console transition actor, embedded in the operator-agent process.

One actor serializes transitions and lease renewal. The UI thread only queues
requests/reads immutable status; it never waits for GPU work or runs systemctl.
"""
import queue
import threading
import time
import uuid
from collections import OrderedDict

from common.runtime_state import RuntimeSelection
from common.runtime_ipc import OwnerCommand
from common.visual_roi_seed import VisualRoiMode
from jetson.control.resident import ResidentControlProfile


class RuntimeMenuActions:
    def __init__(self,transaction,*,camera_profile=None,sim_profile=None,hardware_sim_profile=None,
                 sim_unavailable=lambda: None,envelope_path=None):
        self.transaction=transaction
        self.envelope_path=envelope_path
        self.hardware_sim_profile=hardware_sim_profile
        self.sim_unavailable=sim_unavailable
        self.camera_profile=camera_profile or ResidentControlProfile()
        if self.camera_profile.source_clock!='jetson_monotonic':raise ValueError('camera profile needs local timing')
        # SIM gains come from controller.sim (resident_operator); this default
        # is the former fixed profile, kept for callers without a config.
        self.sim_profile=sim_profile or ResidentControlProfile(source_clock='pc_monotonic',coast_s=.5,idle_return_s=1.)
        if self.sim_profile.source_clock!='pc_monotonic':raise ValueError('SIM profile needs PC source timing')
        self.commands=queue.Queue(maxsize=1)
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name='resident-transitions',daemon=True)
        # last_requested outlives the transition: a refused switch can be asked for again.
        self._status=dict(**transaction.status(),busy=None,requested=None,last_requested=None)
        self.mode_requests=OrderedDict()

    def start(self):self.thread.start()

    def status(self):
        import copy
        with self.lock:
            state=copy.deepcopy(self._status)
        hil=state.get('hil')
        if hil:
            observed=hil.get('bridge_observed_ns')
            if observed is None or not 0<=self.transaction.clock()-observed<100_000_000:
                hil.update(state='UNKNOWN',actual_backend='unknown')
        if (state.get('hil') and state.get('busy') and (state.get('requested') or {}).get('backend')=='real'):
            state['hil']['state']='HIL PREPARING'
        return state

    def _hil_profiles(self):
        return (self.camera_profile,self.hardware_sim_profile)

    grant_directory=None  # panel grant directory (tests); None = PANEL_GRANT_DIR

    def _grant_covers(self,profile):
        """Soft mode, before a real-motor transition (runs on the actor thread, which owns the owner RPCs).

        Bench 2026-11-30 (run D1): Settings > Gains reached the agent after the Enable had issued the panel grant, so
        the next transition (the YOLO/ROI switch) carried a profile digest the grant did not list; the serial owner
        refused it ('bench grant runtime/profile scope differs') and every lease after ('outlives lease'). The panel
        test passed this power-up is the authorization (user 2026-11-24), so the grant is re-issued for the current
        profiles, the running session's profile and this transition's. Strict mode keeps the bench grant as is."""
        from common import soft_check
        from common.resident_hil import PanelTestGrantReader,panel_test_passed
        if soft_check.strict() or not panel_test_passed(self.transaction.boot_id,self.grant_directory):return False
        try:grant=PanelTestGrantReader(self.grant_directory)()
        except (OSError,ValueError):grant=None
        if grant is not None and profile.digest in grant.profile_digests:return False
        token=self.transaction.coordinator.token
        running=token.profile_digest if token.backend=='real' else None
        self.transaction.issue_panel_grant(self._hil_profiles(),self.envelope_path,directory=self.grant_directory,
            extra_digests=(running,profile.digest))
        print('[resident-operator] panel grant re-issued for the changed gains (panel test passed this power-up)',
              flush=True)
        return True

    def panel_test(self):
        """The guided panel test passed: real motors are authorized until power-down (soft mode)."""
        if self.hardware_sim_profile is None:return False,'resident HIL capability is OFF'
        from common import soft_check
        if soft_check.strict():return False,'strict mode: a bench grant file is required'
        try:self.transaction.issue_panel_grant(self._hil_profiles(),self.envelope_path,record=True)
        except (ValueError,RuntimeError,OSError,TimeoutError) as exc:return False,'panel-test grant refused: '+str(exc)
        return True,'panel test passed: real motors authorized until power-down'

    def yaw_home(self,step):
        """Operations > Yaw home (see HilSerialOwner.yaw_home). HIL is revoked first (motors stopped)."""
        if self.hardware_sim_profile is None:return False,'resident HIL capability is OFF'
        state=self.status()
        if state['busy'] is not None:return False,'runtime transition in progress'
        hil=state.get('hil') or {}
        if state['selection'].get('backend')=='real' or hil.get('state') in ('HIL READY','HIL ACTIVE','HIL PREPARING'):
            self.request_backend('disabled')
        try:self.transaction.serial.yaw_home(step)
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:return False,'yaw home refused: '+str(exc)
        print(f'[resident-operator] yaw_home {step} ok',flush=True)
        if step=='release':
            return True,'Yaw released: turn the camera to home by hand, then Yaw home > Set yaw home here'
        return True,'Yaw home set here (travel counts from this direction); Enable HIL when ready'

    PITCH_LEVEL_MAX_TILT_RAD=0.26  # 15 deg: level near level (the stage flexes on its coupling under load)

    def pitch_level(self,tilt_reader=None):
        """Operations > Pitch level (IMU) (user 2026-11-30): from the next Enable on, pitch 0 = level by the stage
        IMU and the pitch travel counts from level. No motion and no driver write (no 92H): the offset between the
        pitch encoder and the IMU tilt is kept for this power-up and applied to the envelope's pitch zero by the
        panel grant (hil_transaction.issue_panel_grant). HIL is revoked first (motors stopped)."""
        import json,math
        from pathlib import Path
        from common.resident_hil import write_pitch_level
        if self.hardware_sim_profile is None:return False,'resident HIL capability is OFF'
        state=self.status()
        if state['busy'] is not None:return False,'runtime transition in progress'
        hil=state.get('hil') or {}
        if state['selection'].get('backend')=='real' or hil.get('state') in ('HIL READY','HIL ACTIVE','HIL PREPARING'):
            self.request_backend('disabled')
        if tilt_reader is None:
            from jetson.motion.imu_sampler import stage_tilt as tilt_reader
        try:
            tilt=tilt_reader()
            if abs(tilt)>self.PITCH_LEVEL_MAX_TILT_RAD:
                raise ValueError(f'stage tilt {math.degrees(tilt):+.1f} deg: move pitch near level first')
            raw=(self.transaction.serial.pitch_level() or {}).get('pitch_level_raw') or {}
            if not isinstance(raw.get('raw_rad'),(int,float)):raise ValueError('no pitch encoder reading')
            axes=[a for a in json.loads(Path(self.envelope_path).read_text())['axes'] if a['axis']=='pitch']
            file_zero=float(axes[-1]['zero_rad'])
            offset=float(raw['raw_rad'])-tilt-file_zero
            write_pitch_level(self.transaction.boot_id,offset,tilt_rad=tilt,reading_rad=float(raw['raw_rad']),
                              directory=self.grant_directory)
        except (OSError,ValueError,RuntimeError,TimeoutError,KeyError,IndexError) as exc:
            return False,'pitch level refused: '+str(exc)
        print(f'[resident-operator] pitch level set: stage {math.degrees(tilt):+.2f} deg, offset '
              f'{math.degrees(offset):+.2f} deg',flush=True)
        return True,(f'Pitch level set: the camera is {math.degrees(tilt):+.1f} deg now and reads so from the next '
                     f'Enable; pitch 0 = level')

    def request_backend(self,backend,source=None):
        if self.hardware_sim_profile is None:return False,'resident HIL capability is OFF'
        from common import soft_check
        if backend=='real' and not soft_check.strict():
            # Bind to the owners running now (a restarted bridge/controller is not a refusal in soft mode).
            self.transaction.owners.clear();self.transaction.owner_sessions.clear()
            try:self.transaction.ensure_panel_grant(self._hil_profiles(),self.envelope_path)
            except (ValueError,RuntimeError,OSError,TimeoutError) as exc:return False,str(exc)
        if backend=='disabled':
            self.transaction.revoke()
            with self.lock:self._status.update(self.transaction.status())
            return True,'HIL revoked; explicit source action resumes software after confirmed stop'
        if backend!='real':return False,'unknown HIL action'
        state=self.status();selection=state['selection']
        if state['busy'] is not None:return False,'runtime transition in progress'
        if not soft_check.strict():
            # Judge 'already applied' on the bridge's state now, not a cached one (bench 2026-11-24).
            try:
                self.transaction._call('bridge',OwnerCommand(request_id=str(uuid.uuid4()),phase='status'),check_identity=False)
            except (OSError,ValueError,RuntimeError,TimeoutError):pass
            with self.lock:self._status.update(self.transaction.status())
            state=self.status();selection=state['selection']
        hil=state.get('hil') or {}
        if (not soft_check.strict() and selection.get('backend')=='real'
                and hil.get('state') not in ('HIL READY','HIL ACTIVE','HIL PREPARING')):
            # The session dropped (e.g. 'serial permit expired' while idle) but the real preset still counts as
            # applied, so a plain enable answered 'already applied' and never recovered (bench 2026-11-24).
            self.transaction.revoke('re-enable after the HIL session dropped')
            with self.lock:self._status.update(self.transaction.status())
            state=self.status();selection=state['selection']
        mode=source or selection['source']
        if mode not in ('camera','sim'):return False,'choose Camera real or SIM HIL explicitly'
        if mode=='sim' and (reason:=self.sim_unavailable()) is not None:
            return False,reason
        self.transaction.enable_request()
        return self.request(mode,selection['scene'] if mode=='sim' else None,backend='real')

    def request(self,mode,scene=None,*,processing=None,request_id=None,backend=None):
        if mode=='standby' and self.hardware_sim_profile is not None and self.status()['selection']['backend']=='real':
            self.transaction.revoke('operator standby')
        if mode not in ('camera','sim','standby'):return False,'unsupported resident preset; physical activation unavailable'
        if scene is not None and (mode!='sim' or scene not in ('single','fast','swarm')):
            return False,'scene requires Simulator / Single, Fast target or Swarm'
        with self.lock:
            if self.stop.is_set():return False,'runtime actor stopped'
            if self._status['busy'] is not None:return False,'runtime transition in progress'
            if mode=='sim' and (reason:=self.sim_unavailable()) is not None:
                return False,reason
            old=RuntimeSelection.model_validate(self._status['selection'])
            processing=old.processing if processing is None else processing
            if processing not in ('yolo','roi'):return False,'unknown processing mode'
            if mode=='standby':processing='yolo'
            if (backend is None and mode!='standby' and old.backend=='real'
                    and self.hardware_sim_profile is not None and not self.transaction.revoked.is_set()):
                backend='real'
            if backend=='real' and self.hardware_sim_profile is None:return False,'resident HIL capability is OFF'
            selection=RuntimeSelection(source='none' if mode=='standby' else mode,
                scene=scene or (old.scene if mode=='sim' else 'single'),processing=processing,
                backend='real' if backend=='real' else 'simulated' if mode=='sim' else 'disabled',
                execution='active' if backend=='real' or mode=='sim' else 'shadow')
            from common import soft_check
            live=(self._status.get('hil') or {}).get('state') in ('HIL READY','HIL ACTIVE','HIL PREPARING')
            # Soft mode: a real-motor enable always starts a fresh transition (new token: clears every latched
            # owner state); 'already applied' left a dead session in place (bench 2026-11-24).
            if (selection==old and self._status['revision']>0 and self._status['error'] is None
                    and (backend!='real' or (live and soft_check.strict()))):
                return True,'runtime preset already applied'
            # Simulator gains are explicit and independent of bench settings.
            profile=(self.hardware_sim_profile if backend=='real' and mode=='sim' else
                self.sim_profile if mode=='sim' else self.camera_profile)
            request_id=request_id or str(uuid.uuid4())
            try:request_id=str(uuid.UUID(request_id))
            except ValueError:return False,'transition request ID must be UUID'
            self._status['busy']='switching runtime'
            self._status['requested']=self._status['last_requested']=selection.model_dump()
            self.commands.put_nowait((request_id,selection,profile,None))
        return True,'runtime transition requested'

    def request_processing(self,command):
        """Queue the existing console CAS, not a second native mode owner."""
        command=VisualRoiMode.from_mapping(command)
        with self.lock:
            old=self.mode_requests.get(command.command_id)
            if old is not None:
                return (old[0]==command,'request already registered' if old[0]==command
                    else 'processing request ID/body mismatch')
            if self.stop.is_set():return False,'runtime actor stopped'
            if self._status['busy'] is not None:return False,'runtime transition in progress'
            if (self._status['selection']['source']=='none'
                    or command.tracker_session!=self._status['token']['source_session']):
                return False,'processing source session mismatch'
            selection=RuntimeSelection.model_validate(dict(self._status['selection'],processing=command.mode))
            profile=(self.hardware_sim_profile if selection.backend=='real' and selection.source=='sim' else
                self.sim_profile if selection.source=='sim' else self.camera_profile)
            self._status['busy']='switching processing'
            self._status['requested']=self._status['last_requested']=selection.model_dump()
            self.mode_requests[command.command_id]=(command,None)
            while len(self.mode_requests)>128:self.mode_requests.popitem(last=False)
            self.commands.put_nowait((command.command_id,selection,profile,command))
        return True,'processing transition requested'

    def processing_result(self,command_id):
        with self.lock:
            entry=self.mode_requests.get(command_id)
            return None if entry is None or entry[1] is None else dict(entry[1])

    def run(self):
        from common.stall_watch import StallWatch
        transaction=self.transaction
        # Permit renewal runs here every ~10 ms. A health round may rightly wait
        # 0.5 s on a slow owner (the round log names it), so only a stall past
        # every owner deadline is this loop's own.
        watch=StallWatch('resident-operator runtime',threshold_s=.75,rearm_s=.1)
        from common.gc_watch import freeze_startup;freeze_startup('coordinator')  # short full collections
        try:
            while not self.stop.is_set():
                watch.tick('queue')
                from common.gc_watch import maybe_full_collect
                maybe_full_collect(getattr(getattr(transaction.coordinator,'selection',None),'backend',None)!='real')
                try:item=self.commands.get(timeout=.01)
                except queue.Empty:item=None
                mode_error=None
                unavailable=None
                try:
                    if item is None:
                        watch.phase='maintain'
                        transaction.maintain()
                    else:
                        watch.suspend()  # a transition may rightly take seconds
                        request_id,selection,profile,mode=item
                        if mode is not None:
                            # Native revision includes source retirements and
                            # is deliberately not RuntimeToken.tracking_revision.
                            reply=transaction._call('perception',OwnerCommand(
                                request_id=str(uuid.uuid4()),phase='status'))
                            if (mode.tracker_session!=transaction.coordinator.token.source_session
                                    or reply.get('tracker_session')!=mode.tracker_session
                                    or reply.get('processing_revision')!=mode.expected_revision):
                                mode_error='stale processing session/revision'
                        if (selection.source=='sim' and transaction.coordinator.selection.source!='sim'
                                and selection.backend!='real'):
                            unavailable=self.sim_unavailable()
                        if mode_error is None and unavailable is None:
                            if selection.backend=='real':self._grant_covers(profile)
                            transaction.transition(request_id,transaction.coordinator.revision,
                                selection,profile,expected_session=transaction.coordinator.session)
                except Exception as exc:
                    transaction.error=str(exc)
                    transaction.coordinator.inhibited=True
                    if self.hardware_sim_profile is not None:transaction.revoke('runtime transaction fault: '+str(exc))
                    else:transaction._stop(str(uuid.uuid4()))
                with self.lock:
                    if item is not None and item[3] is not None:
                        mode=item[3]
                        error=mode_error or transaction.error
                        self.mode_requests[mode.command_id]=(mode,dict(ok=error is None,
                            message=error or 'processing mode applied'))
                    pending=not self.commands.empty()
                    requested=self._status['requested'] if pending else None
                    self._status=dict(**transaction.status(),busy='switching runtime' if pending else None,
                        requested=requested,last_requested=self._status.get('last_requested')
                        if unavailable is None else None)
        finally:
            watch.close()
            transaction.coordinator.inhibited=True
            transaction._stop(str(uuid.uuid4()))
            transaction.close()
            with self.lock:self._status=dict(**transaction.status(),busy=None,requested=None,
                last_requested=self._status.get('last_requested'))

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(5)
        if self.thread.is_alive():raise RuntimeError('runtime transition actor did not retire')
