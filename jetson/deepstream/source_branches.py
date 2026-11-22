"""Isolate native input branch failures from shared inference/return owners.

Named bins remain warm during normal switches. Locked-state startup prevents a
missing camera from failing the parent's state transition. Only messages from
known input descendants are quarantined; shared/native errors remain fatal.
No automatic source recovery, synthetic frames or motion authority is added.
"""
import threading


class NativeSourceBranches:
    def __init__(self,pipeline,Gst,*,on_fault,sources=('camera','sim')):
        self.pipeline=pipeline
        self.gst=Gst
        self.bins={source:pipeline.get_by_name(source+'_ingest') for source in sources}
        if any(branch is None for branch in self.bins.values()):raise ValueError('resident input bins missing')
        self.on_fault=on_fault
        self.lock=threading.RLock()
        self.faults={}
        self.started=False
        self.closed=False
        self.probes=[]
        # Parent state changes must not synchronously acquire optional devices.
        selector=pipeline.get_by_name('source_selector')
        if selector is None:raise ValueError('resident input selector missing')
        for index,(source,branch) in enumerate(self.bins.items()):
            branch.set_locked_state(True)
            # parse-launch auto-generated bin ghost-pad names vary by Gst.
            # The requested selector input names are the explicit contract.
            pad=selector.get_static_pad(f'sink_{index}')
            if pad is None:raise ValueError('input branch output pad missing: '+source)
            self.probes.append((pad,pad.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM,self._event,source)))

    def _event(self,_pad,info,source):
        event=info.get_event()
        if event is not None and event.type==self.gst.EventType.EOS:
            # Argus can report absent capture as EOS without a Gst ERROR.
            # Never let an individual input retire the shared mux/tracker.
            self._fault(source,'input branch EOS')
            return self.gst.PadProbeReturn.DROP
        return self.gst.PadProbeReturn.OK

    def _fault(self,source,reason):
        with self.lock:
            if source not in self.faults:self.faults[source]=str(reason)
        self.on_fault(source,str(reason))

    def start(self):
        with self.lock:
            if self.closed or self.started:raise RuntimeError('input branches already started/closed')
            self.started=True
        for source,branch in self.bins.items():
            try:
                if branch.set_state(self.gst.State.PLAYING)==self.gst.StateChangeReturn.FAILURE:
                    self._fault(source,'input branch PLAYING failed')
            except Exception as exc:self._fault(source,exc)

    def handle_message(self,message):
        if message.type not in (self.gst.MessageType.ERROR,self.gst.MessageType.EOS):return False
        origin=message.src
        source=next((source for source,branch in self.bins.items()
            if origin is not None and (origin==branch or origin.has_as_ancestor(branch))),None)
        if source is None:return False
        reason='input branch EOS'
        if message.type==self.gst.MessageType.ERROR:
            error,debug=message.parse_error();reason=f'{error}: {debug}'
        self._fault(source,reason)
        # Do not set an individual bin NULL while linked to a live selector:
        # its streaming task can be waiting on that selector's clock/stream
        # lock, deadlocking state change and therefore the main bus handler.
        # The errored task is not restarted. Admission remains latched off;
        # native resources are retained until ordered whole-owner teardown.
        return True

    def status(self):
        with self.lock:return dict(started=self.started,closed=self.closed,faults=dict(self.faults))

    def prepare_shutdown(self):
        """Let the parent stop every input in GStreamer's graph order.

        Startup locks isolate optional inputs, but leaving an Argus bin PLAYING
        while the shared graph goes NULL lets capture outlive its consumers.
        Only whole-owner teardown may release these locks.
        """
        with self.lock:
            self.closed = True
        for branch in self.bins.values():
            branch.set_locked_state(False)

    def close(self):
        if self.pipeline.current_state!=self.gst.State.NULL:
            raise RuntimeError('stop shared selector before closing locked input bins')
        with self.lock:self.closed=True
        # Also supports cleanup after a failed start, before prepare_shutdown ran.
        for branch in self.bins.values():branch.set_state(self.gst.State.NULL)
        for pad,probe in self.probes:pad.remove_probe(probe)
        self.probes.clear()
