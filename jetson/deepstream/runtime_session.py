"""Source admission and asynchronous-result fencing, independent of Gst/CUDA.

The native input owner supplies prepare/apply callbacks. A ticket is captured
when a buffer enters the selected source, not when inference finishes. Old
YOLO/ROI work can therefore never be relabelled as a new source/profile epoch.
This adapter does not itself create or switch a native camera pipeline.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import threading

from common.runtime_state import RuntimePerception,RuntimeToken


@dataclass(frozen=True)
class FrameTicket:
    token:RuntimeToken
    source:str
    frame_id:int
    source_time_ns:int
    source_clock_domain:str


class ResidentPerceptionSession:
    def __init__(self,prepare_source,apply_source,*,real_capable=False):
        self.real_capable=real_capable
        self._prepare_source=prepare_source
        self._apply_source=apply_source
        self._lock=threading.RLock()
        self.prepared=None
        self.token=None
        self.selection=None
        self.receipts=OrderedDict()
        self.last_frame=-1
        self.last_source_ns=-1
        self.last_completed=-1
        self.applying=False
        self.fault=None

    def _reply(self,command):
        reply=dict(ok=True,owner='perception',pid=os.getpid(),phase=command.phase,
            request_id=command.request_id,token=None if self.token is None else self.token.model_dump(),
            prepared=None if self.prepared is None else self.prepared[0].token.model_dump(),
            applying=self.applying,fault=self.fault)
        if command.phase!='status':
            self.receipts[(command.request_id,command.phase)]=(command,reply)
            while len(self.receipts)>128:self.receipts.popitem(last=False)
        return reply

    def _commit(self,command):
        with self._lock:
            key=(command.request_id,command.phase)
            if key in self.receipts:
                body,reply=self.receipts[key]
                if body!=command:raise ValueError('request ID/body mismatch')
                return reply
            if self.applying:raise RuntimeError('source application already pending')
            if (self.prepared is None or self.prepared[0].request_id!=command.request_id
                    or self.prepared[0].token!=command.token):
                raise ValueError('matching source preparation required')
            proposal,prepared=self.prepared
            self.applying=True
        try:
            # A native reset waits for the tracker output worker. Never hold
            # the admission/publication lock across that wait: the same worker
            # may be finishing an old frame. It can now reject that frame and
            # retire normally while application remains inhibited.
            self._apply_source(prepared,command.token)
        except Exception as exc:
            with self._lock:
                self.applying=False;self.fault=str(exc)
            raise
        with self._lock:
            self.selection=proposal.selection;self.token=command.token
            self.prepared=None;self.applying=False;self.fault=None
            self.last_frame=self.last_source_ns=self.last_completed=-1
            return self._reply(command)

    def handle(self,command,*,now_ns):
        if command.token is not None and command.token.backend=='real' and not self.real_capable:
            raise ValueError('resident HIL perception capability is OFF')
        if command.phase=='commit':return self._commit(command)
        with self._lock:
            if self.applying and command.phase!='status':raise RuntimeError('source application pending')
            key=(command.request_id,command.phase)
            if key in self.receipts:
                body,reply=self.receipts[key]
                if body!=command:raise ValueError('request ID/body mismatch')
                return reply
            if command.phase=='prepare':
                if self.prepared is not None and self.prepared[0].request_id!=command.request_id:
                    raise ValueError('another source preparation pending')
                prepared=self._prepare_source(command.selection,command.token)
                self.prepared=(command,prepared)
            elif command.phase=='abort':
                if self.prepared is not None and self.prepared[0].request_id==command.request_id:
                    self.prepared=None
            elif command.phase not in ('status','stop'):
                raise ValueError('perception cannot grant motion permission')
            return self._reply(command)

    def admit(self,source,*,frame_id,source_time_ns,source_clock_domain,identity_verified):
        with self._lock:
            if (self.applying or self.fault or self.token is None
                    or self.selection.source!=source or identity_verified is not True):return None
            expected_clock='jetson_monotonic' if source=='camera' else 'pc_monotonic'
            if source_clock_domain!=expected_clock:return None
            if (type(frame_id) is not int or type(source_time_ns) is not int
                    or frame_id<0 or source_time_ns<0 or frame_id<=self.last_frame
                    or source_time_ns<=self.last_source_ns):return None
            self.last_frame,self.last_source_ns=frame_id,source_time_ns
            return FrameTicket(self.token,source,frame_id,source_time_ns,source_clock_domain)

    def complete(self,ticket,snapshot):
        with self._lock:
            if self.applying or self.fault or ticket is None or ticket.token!=self.token:return None
            frame=snapshot.frame
            if (frame.frame_id!=ticket.frame_id or frame.source_time_ns!=ticket.source_time_ns
                    or frame.source_clock_domain!=ticket.source_clock_domain
                    or frame.source_identity_verified is not True or ticket.frame_id<=self.last_completed):
                return None
            self.last_completed=ticket.frame_id
            # Rebinding only the logical session is explicit here. Every
            # actual capture/receipt/completion timestamp remains unchanged.
            frame=frame.model_copy(update={'tracker_session':ticket.token.source_session})
            return RuntimePerception(token=ticket.token,snapshot=snapshot.model_copy(update={'frame':frame}))
