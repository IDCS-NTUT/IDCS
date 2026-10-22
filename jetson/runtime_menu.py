"""Resident console transition actor, embedded in the operator-agent process.

One actor serializes transitions and lease renewal. The UI thread only queues
requests/reads immutable status; it never waits for GPU work or runs systemctl.
"""
import queue
import threading
import time
import uuid

from common.runtime_state import RuntimeSelection
from jetson.control.resident import ResidentControlProfile


class RuntimeMenuActions:
    def __init__(self,transaction,*,camera_profile=None):
        self.transaction=transaction
        self.camera_profile=camera_profile or ResidentControlProfile()
        if self.camera_profile.source_clock!='jetson_monotonic':raise ValueError('camera profile needs local timing')
        self.commands=queue.Queue(maxsize=1)
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name='resident-transitions',daemon=True)
        self._status=dict(**transaction.status(),busy=None,requested=None)

    def start(self):self.thread.start()

    def status(self):
        import copy
        with self.lock:return copy.deepcopy(self._status)

    def request(self,mode,scene=None,*,processing=None,request_id=None):
        if mode not in ('camera','sim','standby'):return False,'unsupported resident preset; physical activation unavailable'
        if scene is not None and (mode!='sim' or scene not in ('single','swarm')):
            return False,'scene requires Simulator / Single or Swarm'
        with self.lock:
            if self.stop.is_set():return False,'runtime actor stopped'
            if self._status['busy'] is not None:return False,'runtime transition in progress'
            old=self.transaction.coordinator.selection
            processing=old.processing if processing is None else processing
            if processing not in ('yolo','roi'):return False,'unknown processing mode'
            if mode=='standby':processing='yolo'
            selection=RuntimeSelection(source='none' if mode=='standby' else mode,
                scene=scene or (old.scene if mode=='sim' else 'single'),processing=processing,
                backend='simulated' if mode=='sim' else 'disabled',
                execution='active' if mode=='sim' else 'shadow')
            # Simulator gains are explicit and independent of bench settings.
            profile=(ResidentControlProfile(source_clock='pc_monotonic',coast_s=.5,idle_return_s=1.)
                if mode=='sim' else self.camera_profile)
            request_id=request_id or str(uuid.uuid4())
            try:request_id=str(uuid.UUID(request_id))
            except ValueError:return False,'transition request ID must be UUID'
            self._status['busy']='switching runtime'
            self._status['requested']=selection.model_dump()
            self.commands.put_nowait((request_id,selection,profile))
        return True,'runtime transition requested'

    def run(self):
        transaction=self.transaction
        try:
            while not self.stop.is_set():
                try:item=self.commands.get(timeout=.01)
                except queue.Empty:item=None
                try:
                    if item is None:transaction.maintain()
                    else:
                        request_id,selection,profile=item
                        transaction.transition(request_id,transaction.coordinator.revision,
                            selection,profile,expected_session=transaction.coordinator.session)
                except Exception as exc:
                    transaction.error=str(exc)
                    transaction.coordinator.inhibited=True
                    transaction._stop(str(uuid.uuid4()))
                with self.lock:
                    pending=not self.commands.empty()
                    requested=self._status['requested'] if pending else None
                    self._status=dict(**transaction.status(),busy='switching runtime' if pending else None,
                        requested=requested)
        finally:
            transaction.coordinator.inhibited=True
            transaction._stop(str(uuid.uuid4()))
            with self.lock:self._status=dict(**transaction.status(),busy=None,requested=None)

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(5)
        if self.thread.is_alive():raise RuntimeError('runtime transition actor did not retire')
