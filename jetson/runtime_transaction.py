"""Resident software transition executor; no process/service/device lifecycle.

Owner calls are injected, bounded RPCs on the coordinator host. Preparing does
not interrupt the current source. All commit receipts precede the first bridge
permit; loss of this executor expires bridge permission within 100ms even if
the controller keeps producing otherwise valid 50ms intents.
"""
from __future__ import annotations

from dataclasses import asdict
import time
import uuid

from common.runtime_ipc import OwnerCommand
from jetson.control.resident import ResidentControlProfile
from jetson.runtime_coordinator import RuntimeCoordinator


class RuntimeTransaction:
    def __init__(self, call, *, coordinator=None, clock=time.monotonic_ns):
        self.call=call
        self.coordinator=coordinator or RuntimeCoordinator()
        self.clock=clock
        self.owners={}
        self.owner_sessions={}
        self.error=None
        self._shadow_health_ns=None

    def _call(self, owner, command):
        reply=self.call(owner,command)
        if not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('owner')!=owner:
            raise RuntimeError(f'{owner} refused {command.phase}: {reply}')
        if reply.get('request_id')!=command.request_id or reply.get('phase')!=command.phase:
            raise RuntimeError(f'{owner} returned an unrelated receipt')
        if not isinstance(reply.get('pid'),int) or reply['pid']<=0:
            raise RuntimeError(f'{owner} has no process identity')
        expected=self.owners.get(owner)
        if expected is not None and reply['pid']!=expected:
            raise RuntimeError(f'{owner} restarted during resident operation')
        scope=self.owner_sessions.get(owner)
        if scope is not None and reply.get('peer_session')!=scope:
            raise RuntimeError(f'{owner} process session changed during resident operation')
        return reply

    def _stop(self, request_id):
        errors=[]
        # Quiesce the producer before stopping the consumer. Try both even if
        # one owner is unreachable; bridge permission still has a local expiry.
        for owner in ('controller','bridge'):
            try:
                reply=self._call(owner,OwnerCommand(request_id=request_id,phase='stop'))
                if reply.get('inhibited') is not True:
                    raise RuntimeError('stop did not inhibit owner')
                if owner=='bridge' and (reply.get('stopped') is not True or reply.get('fault')):
                    raise RuntimeError('bridge stop was not confirmed')
            except (RuntimeError,ValueError,TimeoutError) as exc:errors.append(str(exc))
        return errors

    def transition(self, request_id, expected_revision, selection, profile:ResidentControlProfile,
                   *, expected_session):
        state=self.coordinator
        owners={'controller','bridge'}
        if selection.source!='none' or state.selection.source!='none':owners.add('perception')
        if selection.source=='sim' or state.selection.source=='sim':owners.add('renderer')
        operation=state.begin(request_id,expected_revision,selection,profile.digest,
            now_ns=self.clock(),expected_session=expected_session,owners=owners)
        if operation.phase in ('running','failed'):return self.status()
        try:
            for owner in sorted(owners):
                reply=self._call(owner,OwnerCommand(request_id=operation.request_id,phase='prepare',
                    token=operation.token,selection=selection,profile=asdict(profile)))
                if reply.get('prepared')!=operation.token.model_dump():
                    raise RuntimeError(f'{owner} did not prepare the requested token')
                self.owners[owner]=reply['pid']
                if reply.get('peer_session') is not None:self.owner_sessions[owner]=reply['peer_session']
                state.prepared(operation.request_id,owner,operation.token,now_ns=self.clock())
            errors=self._stop(operation.request_id)
            if errors:raise RuntimeError('; '.join(errors))
            if not state.stopped(operation.request_id,confirmed=True,now_ns=self.clock()):
                raise RuntimeError('transition expired before stop confirmation')
            # The bridge binds its epoch but stays inhibited until the permit.
            # Bind fake feedback first, then start the incoming renderer before
            # perception waits for fresh decoded input. Motion remains stopped;
            # the controller commits last and the permit follows every receipt.
            for owner in ('bridge','renderer','perception','controller'):
                if owner not in owners:continue
                reply=self._call(owner,OwnerCommand(request_id=operation.request_id,phase='commit',token=operation.token))
                if reply.get('token')!=operation.token.model_dump():
                    raise RuntimeError(f'{owner} did not commit the requested token')
                state.applied(operation.request_id,owner,operation.token,now_ns=self.clock())
            self.error=None
            self.owners={name:self.owners[name] for name in owners}
            self.owner_sessions={name:value for name,value in self.owner_sessions.items() if name in owners}
            self.maintain()
        except (RuntimeError,ValueError,TimeoutError) as exc:
            self.error=str(exc)
            state.fail(operation.request_id,self.error,now_ns=self.clock())
            state.inhibited=True
            self._stop(str(uuid.uuid4()))
            for owner in sorted(owners):
                try:self._call(owner,OwnerCommand(request_id=operation.request_id,phase='abort'))
                except (RuntimeError,ValueError,TimeoutError):pass
        return self.status()

    def maintain(self):
        """Call at <100ms cadence; verify every participant before renewal."""
        state=self.coordinator
        if state.pending is not None or state.selection.source=='none' or self.error is not None:return
        shadow=state.selection.execution!='active'
        if state.inhibited and not shadow:return
        if shadow and self._shadow_health_ns is not None and self.clock()-self._shadow_health_ns<100_000_000:
            return
        try:
            for owner in sorted(self.owners):
                reply=self._call(owner,OwnerCommand(request_id=str(uuid.uuid4()),phase='status'))
                if reply.get('token')!=state.token.model_dump() or reply.get('fault'):
                    raise RuntimeError(f'{owner} lost the applied runtime epoch')
                if owner=='controller' and reply.get('inhibited'):
                    raise RuntimeError('controller is inhibited')
            now=self.clock()
            if shadow:
                self._shadow_health_ns=now
                return  # Health monitoring is not a motion permit.
            reply=self._call('bridge',OwnerCommand(request_id=str(uuid.uuid4()),phase='permit',
                token=state.token,issued_ns=now,expires_ns=now+100_000_000))
            if reply.get('inhibited') is not False:
                raise RuntimeError('bridge did not accept coordinator lease')
        except (RuntimeError,ValueError,TimeoutError) as exc:
            self.error=str(exc)
            state.inhibited=True
            self._stop(str(uuid.uuid4()))

    def status(self):
        return dict(**self.coordinator.snapshot(),error=self.error,owners=dict(self.owners),
            owner_sessions=dict(self.owner_sessions))
