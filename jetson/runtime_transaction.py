"""Resident software transition executor; no process/service/device lifecycle.

Owner calls are injected, bounded RPCs on the coordinator host. Preparing does
not interrupt the current source. All commit receipts precede the first bridge
permit; loss of this executor expires bridge permission within 100ms even if
the controller keeps producing otherwise valid 50ms intents.
"""
from __future__ import annotations
from common import hil_timing

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import uuid

from common.runtime_ipc import permit_lease_ns,OwnerCommand
from common.runtime_state import RuntimeToken
from jetson.control.resident import ResidentControlProfile
from jetson.runtime_coordinator import RuntimeCoordinator


class UnconfirmedSoftwareStop(RuntimeError):
    """No write/cleanup authority to an unknown replacement can be inferred."""


class RuntimeTransaction:
    def __init__(self, call, *, coordinator=None, clock=time.monotonic_ns):
        self.call=call
        self.coordinator=coordinator or RuntimeCoordinator()
        self.clock=clock
        self.owners={}
        self.owner_sessions={}
        self.error=None
        self._shadow_health_ns=None
        self.recovery=None
        self.unconfirmed_departures={}
        self.unreconciled_renderer=None
        self._health_pool=None
        self._timing_lock=threading.Lock()
        self.rpc_timing={}

    def command(self, **values):
        return OwnerCommand(**values)

    def _call(self, owner, command,*,check_identity=True):
        started=self.clock();error=None
        try:return self._checked_call(owner,command,check_identity=check_identity)
        except Exception as exc:error=str(exc);raise
        finally:
            elapsed=self.clock()-started
            with self._timing_lock:
                key=owner+'/'+command.phase
                previous=self.rpc_timing.get(key,dict(count=0,max_ns=0,failures=0))
                self.rpc_timing[key]=dict(count=previous['count']+1,last_ns=elapsed,
                    max_ns=max(previous['max_ns'],elapsed),failures=previous['failures']+(error is not None),
                    last_error=None if error is None else error[:500])

    def _checked_call(self, owner, command,*,check_identity=True):
        reply=self.call(owner,command)
        if not isinstance(reply,dict) or reply.get('ok') is not True or reply.get('owner')!=owner:
            raise RuntimeError(f'{owner} refused {command.phase}: {reply}')
        if reply.get('request_id')!=command.request_id or reply.get('phase')!=command.phase:
            raise RuntimeError(f'{owner} returned an unrelated receipt')
        if type(reply.get('pid')) is not int or reply['pid']<=0:
            raise RuntimeError(f'{owner} has no process identity')
        peer=reply.get('peer_session')
        if peer is not None and (not isinstance(peer,str) or not 1<=len(peer)<=80):
            raise RuntimeError(f'{owner} has invalid process-session identity')
        expected=self.owners.get(owner)
        if check_identity and expected is not None and reply['pid']!=expected:
            raise RuntimeError(f'{owner} restarted during resident operation')
        scope=self.owner_sessions.get(owner)
        if check_identity and scope is not None and reply.get('peer_session')!=scope:
            raise RuntimeError(f'{owner} process session changed during resident operation')
        return reply

    def _confirmed_software_stop(self,request_id):
        try:return self._software_stop_receipts(request_id)
        except (RuntimeError,ValueError,TimeoutError) as exc:
            raise UnconfirmedSoftwareStop(str(exc)) from exc

    def _software_stop_receipts(self,request_id):
        """Query both owners before any write; never target unknown real owners."""
        if self.coordinator.selection.backend=='real':raise RuntimeError('real recovery is unavailable')
        probes={}
        for owner in ('controller','bridge'):
            reply=self._call(owner,self.command(request_id=str(uuid.uuid4()),phase='status'),check_identity=False)
            if reply.get('real_capable') is not False:
                raise RuntimeError(f'{owner} is not a proven software-only owner')
            token=reply.get('token')
            if token is not None and RuntimeToken.model_validate(token).backend=='real':
                raise RuntimeError(f'{owner} still describes real motion')
            if owner=='bridge' and reply.get('backend') not in ('disabled','simulated'):
                raise RuntimeError('bridge backend is not software-only')
            probes[owner]=reply
        receipts={}
        for owner in ('controller','bridge'):
            reply=self._call(owner,self.command(request_id=request_id,phase='stop'),check_identity=False)
            old=probes[owner]
            if (reply['pid']!=old['pid'] or reply.get('peer_session')!=old.get('peer_session')
                    or reply.get('token')!=old.get('token') or reply.get('real_capable') is not False
                    or reply.get('inhibited') is not True):
                raise RuntimeError(f'{owner} replacement/stop was not confirmed')
            if owner=='bridge' and (reply.get('stopped') is not True or reply.get('fault')):
                raise RuntimeError('software bridge recovery stop unconfirmed')
            receipts[owner]=reply
        return receipts

    def _recover_software(self,request_id):
        """Only an explicit retry may rebind peers after proven software stop."""
        receipts=self._confirmed_software_stop(request_id)
        self.recovery=dict(software_only=True,request_id=request_id,observed_ns=self.clock(),
            previous_owners=dict(self.owners),stopped_owners={name:value['pid'] for name,value in receipts.items()})
        # No permission survives this point. Fresh prepare/commit receipts must
        # bind every replacement under a new allocated epoch before any permit.
        self.owners.clear();self.owner_sessions.clear()

    def _stop(self, request_id):
        errors=[]
        # Quiesce the producer before stopping the consumer. Try both even if
        # one owner is unreachable; bridge permission still has a local expiry.
        for owner in ('controller','bridge'):
            try:
                reply=self._call(owner,self.command(request_id=request_id,phase='stop'))
                if reply.get('inhibited') is not True:
                    raise RuntimeError('stop did not inhibit owner')
                if owner=='bridge' and (reply.get('stopped') is not True or reply.get('fault')):
                    from common import soft_check
                    if soft_check.strict() or not getattr(reply,'get',None) or reply.get('real_capable') is False:
                        raise RuntimeError('bridge stop was not confirmed')
                    # Soft mode (user 2026-11-24): the stop was sent; a leftover bridge fault or missing proof warns.
                    soft_check.check('transaction_stop',f"bridge stop not confirmed ({reply.get('fault')})")
            except (RuntimeError,ValueError,TimeoutError) as exc:errors.append(str(exc))
        return errors

    def transition(self, request_id, expected_revision, selection, profile:ResidentControlProfile,
                   *, expected_session):
        state=self.coordinator
        owners={'controller','bridge'}
        if selection.source!='none' or state.selection.source!='none':owners.add('perception')
        if selection.source=='sim' or state.selection.source=='sim' or self.unreconciled_renderer is not None:
            owners.add('renderer')
        operation=state.begin(request_id,expected_revision,selection,profile.digest,
            now_ns=self.clock(),expected_session=expected_session,owners=owners)
        if operation.phase in ('running','failed'):return self.status()
        if self.error is not None:
            try:self._recover_software(operation.request_id)
            except (RuntimeError,ValueError,TimeoutError) as exc:
                self.error='software recovery refused: '+str(exc)
                state.fail(operation.request_id,self.error,now_ns=self.clock())
                return self.status()  # Do not dispatch cleanup writes to an unproven owner.
        try:
            for owner in sorted(owners):
                if owner=='renderer' and selection.source=='sim' and owner in self.unconfirmed_departures:
                    # A timed-out departure preparation may have run late. Clear
                    # only that recorded ID before a new SIM request; no generic
                    # reset, stale commit replay or automatic real permission.
                    self._call(owner,self.command(request_id=self.unconfirmed_departures[owner]['request_id'],
                        phase='abort'),check_identity=False)
                try:
                    reply=self._call(owner,self.command(request_id=operation.request_id,phase='prepare',
                        token=operation.token,selection=selection,profile=asdict(profile)),
                        check_identity=not (owner=='renderer' and state.selection.source!='sim'))
                except (RuntimeError,ValueError,TimeoutError) as exc:
                    if not (owner=='renderer' and state.selection.source=='sim' and selection.source!='sim'
                            and selection.backend=='disabled' and selection.execution=='shadow'):
                        raise
                    receipts=self._confirmed_software_stop(operation.request_id)
                    state.retire_optional_renderer(operation.request_id,operation.token,
                        confirmed_software_stop=True,reason=str(exc),now_ns=self.clock())
                    self.unconfirmed_departures[owner]=dict(request_id=operation.request_id,
                        reason=str(exc),outgoing_token=state.token.model_dump(),
                        stopped_owners={name:value['pid'] for name,value in receipts.items()})
                    owners.remove(owner)
                    continue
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
                if owner=='renderer':
                    # The remote commit can apply even if its receipt is lost,
                    # or before a later owner refuses. Keep this participant
                    # until a whole subsequent transition reconciles it; the
                    # coordinator's previous selection alone is insufficient.
                    self.unreconciled_renderer=dict(request_id=operation.request_id,
                        token=operation.token.model_dump())
                reply=self._call(owner,self.command(request_id=operation.request_id,phase='commit',token=operation.token))
                if reply.get('token')!=operation.token.model_dump():
                    raise RuntimeError(f'{owner} did not commit the requested token')
                state.applied(operation.request_id,owner,operation.token,now_ns=self.clock())
            self.error=None
            self.unreconciled_renderer=None
            self.owners={name:self.owners[name] for name in owners}
            self.owner_sessions={name:value for name,value in self.owner_sessions.items() if name in owners}
            self.unconfirmed_departures={name:value for name,value in self.unconfirmed_departures.items()
                if name not in owners}
            self.maintain()
        except (RuntimeError,ValueError,TimeoutError) as exc:
            self.error=str(exc)
            state.fail(operation.request_id,self.error,now_ns=self.clock())
            state.inhibited=True
            if not isinstance(exc,UnconfirmedSoftwareStop):
                self._stop(str(uuid.uuid4()))
                for owner in sorted(owners):
                    try:self._call(owner,self.command(request_id=operation.request_id,phase='abort'))
                    except (RuntimeError,ValueError,TimeoutError):pass
        return self.status()

    @property
    def REAL_RENEW_INTERVAL_NS(self):return hil_timing.tuning().ns('renew_interval_ms')

    def maintain(self):
        """Call at <100ms cadence; verify every participant before renewal."""
        state=self.coordinator
        if state.pending is not None or state.selection.source=='none' or self.error is not None:return
        shadow=state.selection.execution!='active'
        if state.inhibited and not shadow:return
        if shadow and self._shadow_health_ns is not None and self.clock()-self._shadow_health_ns<100_000_000:
            return
        # Real backend: a health round + renewal at most every 50 ms (6 per 300 ms permit). Every ~10 ms, the
        # status/permit calls took most of the motion owner's loop and its intents expired (rehearsal 2026-11-23).
        last=getattr(self,'_real_permit_ns',None)
        if (not shadow and state.token is not None and state.token.backend=='real' and last is not None
                and 0<=self.clock()-last<self.REAL_RENEW_INTERVAL_NS):
            return
        try:
            if self._health_pool is None:
                self._health_pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix='resident-health')
            required=[owner for owner in sorted(self.owners)
                if owner!='renderer' or state.selection.source=='sim']
            # Status-only calls are independent and thread-confined by their
            # transports. Do not serialize renderer/network/native latency into
            # the 100ms permit renewal path. ALL matching replies are still
            # required before renewal; no cached health and no longer lease.
            round_started=self.clock();latency={}
            def timed(owner):
                started=self.clock()
                try:return self._call(owner,self.command(request_id=str(uuid.uuid4()),phase='status'))
                finally:latency[owner]=self.clock()-started
            futures={owner:self._health_pool.submit(timed,owner) for owner in required}
            replies={};error=None
            for owner,future in futures.items():
                try:replies[owner]=future.result()
                except Exception as exc:
                    if error is None:error=exc
            self._log_round(round_started,latency,error)
            if error is not None:
                if self._soft_health_retry('health round',error):return
                raise error
            for owner,reply in replies.items():
                # A confirmed departing renderer is no longer a required
                # Camera participant. Optional PC loss must not stop same-host
                # preview/control while all actual active owners remain healthy.
                if owner=='renderer' and state.selection.source!='sim':continue
                if reply.get('token')!=state.token.model_dump():
                    raise RuntimeError(f'{owner} lost the applied runtime epoch')
                if reply.get('fault'):
                    from common import soft_check
                    if soft_check.strict() or state.token.backend!='real' or owner!='bridge':
                        raise RuntimeError(f'{owner} lost the applied runtime epoch')
                    from jetson.motion.backends import is_no_retry
                    if is_no_retry(reply.get('fault')):raise RuntimeError(str(reply.get('fault')))
                    # Soft mode: same epoch, the bridge holds and retries by itself (user 2026-11-24).
                    soft_check.check('bridge_fault',f"bridge reports a fault, epoch kept: {reply.get('fault')}")
                if owner=='renderer' and reply.get('render_inhibited'):
                    raise RuntimeError('renderer is inhibited')
                if owner=='controller' and reply.get('inhibited'):
                    raise RuntimeError('controller is inhibited')
            now=self.clock()
            if shadow:
                self._shadow_health_ns=now
                return  # Health monitoring is not a motion permit.
            reply=self._call('bridge',self.command(request_id=str(uuid.uuid4()),phase='permit',
                token=state.token,issued_ns=now,expires_ns=now+permit_lease_ns(state.token.backend)))
            if reply.get('inhibited') is not False:
                raise RuntimeError('bridge did not accept coordinator lease')
            if state.token.backend=='real':self._real_permit_ns=now;self._health_ok()
        except (RuntimeError,ValueError,TimeoutError) as exc:
            print(f'[runtime] stopped: {exc}',flush=True)
            self.error=str(exc)
            state.inhibited=True
            self._stop(str(uuid.uuid4()))

    SLOW_ROUND_NS=150_000_000  # half the SIM permit lease
    SOFT_HEALTH_RETRY_NS=3_000_000_000  # soft mode: failing health rounds are retried this long before stopping

    def _soft_health_retry(self,what,exc):
        """Soft mode, real backend (user 2026-11-24 'allow retry'): a failed health round skips this round's
        permit renewal (the bridge holds on the lapse and re-arms itself) and is retried; only failures lasting
        SOFT_HEALTH_RETRY_NS end the session. A 0.5 s controller stall ended it at once (bench 2026-11-24)."""
        from common import soft_check
        state=self.coordinator
        if soft_check.strict() or state.token is None or state.token.backend!='real':return False
        now=self.clock();since=getattr(self,'_health_fail_since_ns',None)
        if since is None:since=self._health_fail_since_ns=now
        if now-since>=self.SOFT_HEALTH_RETRY_NS:return False
        soft_check.check('health_retry',f'{what}: {exc} -- holding, retrying ({(now-since)/1e6:.0f} ms)')
        return True

    def _health_ok(self):self._health_fail_since_ns=None

    def _log_round(self,started,latency,error):
        """Name the owner behind a slow or failed health round (diagnostics only)."""
        elapsed=self.clock()-started
        now=time.monotonic()
        if error is None and (elapsed<self.SLOW_ROUND_NS or now<getattr(self,'_round_log_s',0.0)+1.0):return
        self._round_log_s=now
        owners=' '.join(f'{owner}={latency[owner]/1e6:.0f}ms' for owner in sorted(latency))
        print(f'[runtime] health round {elapsed/1e6:.0f} ms: {owners}'
              +('' if error is None else f'; failed: {error}'),flush=True)

    def status(self):
        with self._timing_lock:timing={key:dict(row) for key,row in self.rpc_timing.items()}
        return dict(**self.coordinator.snapshot(),error=self.error,owners=dict(self.owners),
            owner_sessions=dict(self.owner_sessions),recovery=self.recovery,
            unreconciled_renderer=self.unreconciled_renderer,
            unconfirmed_departures=dict(self.unconfirmed_departures),rpc_timing=timing)

    def close(self):
        if self._health_pool is not None:
            self._health_pool.shutdown(wait=True,cancel_futures=True)
            self._health_pool=None
