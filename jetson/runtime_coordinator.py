"""Pure, nonblocking transition state machine. No systemctl or device operations.

Participants act on the published phase and acknowledge exact tokens. A commit
is not considered applied until every required owner acknowledges it. The I/O
owner must fence motion on quiescing, failed, or coordinator-session loss.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import uuid
from common.runtime_state import RuntimeSelection, RuntimeToken


@dataclass
class Transition:
    request_id: str
    expected_revision: int
    selection: RuntimeSelection
    token: RuntimeToken
    deadline_ns: int
    owners: frozenset[str]
    phase: str = 'preparing'
    prepared: set[str] = field(default_factory=set)
    applied: set[str] = field(default_factory=set)
    error: str | None = None
    retired: dict[str,str] = field(default_factory=dict)


class RuntimeCoordinator:
    def __init__(self, *, session: str | None = None, real_capable=False):
        self.real_capable=real_capable
        self.session = session or uuid.uuid4().hex
        self.selection = RuntimeSelection()
        self.token = RuntimeToken(coordinator_session=self.session,source_session=uuid.uuid4().hex,
            source_generation=0,tracking_revision=0,backend_epoch=0,backend='disabled',profile_digest='0'*64)
        self.revision = 0
        self.pending: Transition | None = None
        self.history = OrderedDict()
        self.inhibited = True
        self.last_now_ns = -1
        self._allocated_backend_epoch = 0

    def _time(self, now_ns):
        if type(now_ns) is not int or now_ns < 0 or now_ns < self.last_now_ns:
            raise ValueError('invalid/regressed coordinator time')
        self.last_now_ns = now_ns

    def begin(self, request_id: str, expected_revision: int, selection: RuntimeSelection,
              profile_digest: str, *, now_ns: int, expected_session: str,
              timeout_ns: int = 5_000_000_000,
              owners=frozenset(('perception','controller','bridge'))) -> Transition:
        self._time(now_ns)
        if expected_session!=self.session:raise ValueError('coordinator session mismatch')
        request_id = str(uuid.UUID(request_id))
        if request_id in self.history:
            old=self.history[request_id]
            if (old.selection!=selection or old.expected_revision!=expected_revision
                    or old.token.profile_digest!=profile_digest):
                raise ValueError('request ID reused with different body')
            return old
        if self.pending is not None:raise ValueError('transition already pending')
        if type(expected_revision) is not int or expected_revision!=self.revision:
            raise ValueError('state revision mismatch')
        if type(timeout_ns) is not int or not 0<timeout_ns<=30_000_000_000:
            raise ValueError('transition timeout must be in (0,30s]')
        # Default software coordinators refuse real tokens. The opt-in HIL
        # transaction independently validates the protected physical grant.
        if selection.backend=='real' and not self.real_capable:raise ValueError('real activation is not qualified')
        owners=frozenset(owners)
        required={'controller','bridge'} | ({'perception'}
            if selection.source!='none' or self.selection.source!='none' else set())
        if selection.source=='sim' or self.selection.source=='sim':required.add('renderer')
        # A renderer may already hold a partially applied failed SIM commit
        # even when our last complete selection is Camera/Standby. Requiring
        # its receipt during explicit recovery only adds a participant; it
        # never removes the normal incoming/outgoing SIM requirements.
        if not required<=owners or not owners<=required|{'renderer','pc_viewer','pi_display'}:
            raise ValueError('required runtime participants missing or unknown')
        changed_source=(selection.source!=self.selection.source or
            selection.source=='sim' and selection.scene!=self.selection.scene)
        token=RuntimeToken(coordinator_session=self.session,
            source_session=uuid.uuid4().hex if changed_source else self.token.source_session,
            source_generation=self.token.source_generation+int(changed_source),
            tracking_revision=self.token.tracking_revision+int(selection.processing!=self.selection.processing),
            backend_epoch=self._allocated_backend_epoch+1,backend=selection.backend,profile_digest=profile_digest)
        # An epoch that may have reached a participant is never reused after
        # timeout/partial commit, even when the coordinator kept the old state.
        self._allocated_backend_epoch=token.backend_epoch
        operation=Transition(request_id,expected_revision,selection,token,now_ns+timeout_ns,owners)
        self.pending=operation
        self.history[request_id]=operation
        while len(self.history)>128:self.history.popitem(last=False)
        # Preserve current usable video during prepare, but outputs are never
        # permitted to a prepared destination before committed receipts.
        return operation

    def prepared(self, request_id, owner, token, *, now_ns):
        operation=self._match(request_id,owner,token,now_ns)
        if operation.phase!='preparing':return False
        operation.prepared.add(owner)
        if operation.prepared==operation.owners:
            operation.phase='quiescing'
            self.inhibited=True
        return True

    def stopped(self, request_id, *, confirmed: bool, now_ns: int):
        self._time(now_ns)
        self.poll(now_ns=now_ns)
        operation=self.pending
        if operation is None or operation.request_id!=request_id or operation.phase!='quiescing':
            return False
        if confirmed is not True:
            self.fail(request_id,'outgoing motion stop unconfirmed',now_ns=now_ns)
            return False
        operation.phase='committing'
        return True

    def retire_optional_renderer(self,request_id,token,*,confirmed_software_stop,reason,now_ns):
        """Quarantine an unconfirmed PC departure, never fabricate its ACK.

        Only an old software SIM -> disabled/shadow Camera/Standby handover
        may omit the outgoing data-only renderer after local fake stop proof.
        Incoming SIM and every real/backend-active transition remain strict.
        """
        self._time(now_ns);self.poll(now_ns=now_ns)
        operation=self.pending
        if (operation is None or operation.request_id!=request_id or operation.token!=token
                or operation.phase!='preparing' or 'renderer' not in operation.owners
                or self.selection.source!='sim' or self.selection.backend not in ('disabled','simulated')
                or operation.selection.source=='sim' or operation.selection.backend!='disabled'
                or operation.selection.execution!='shadow' or confirmed_software_stop is not True
                or not {'controller','bridge','perception'}<=operation.prepared):
            raise ValueError('optional renderer retirement is not qualified')
        operation.owners=frozenset(operation.owners-{'renderer'})
        operation.retired['renderer']=str(reason)[:300]
        self.inhibited=True
        if operation.prepared==operation.owners:operation.phase='quiescing'
        return True

    def applied(self, request_id, owner, token, *, now_ns):
        operation=self._match(request_id,owner,token,now_ns)
        if operation.phase!='committing':return False
        operation.applied.add(owner)
        if operation.applied==operation.owners:
            self.selection,self.token=operation.selection,operation.token
            self.revision+=1
            operation.phase='running'
            self.pending=None
            # This flag is transition inhibition only, not a panel/motor permit.
            self.inhibited=self.selection.execution!='active'
        return True

    def _match(self, request_id, owner, token, now_ns):
        self._time(now_ns)
        self.poll(now_ns=now_ns)
        operation=self.pending
        if (operation is None or operation.request_id!=request_id or owner not in operation.owners
                or token!=operation.token):raise ValueError('stale or foreign participant receipt')
        return operation

    def fail(self, request_id, reason, *, now_ns):
        self._time(now_ns)
        if self.pending is None or self.pending.request_id!=request_id:return False
        self.pending.phase='failed'
        self.pending.error=str(reason)
        self.pending=None
        self.inhibited=True
        return True

    def poll(self, *, now_ns):
        self._time(now_ns)
        if self.pending is not None and now_ns>=self.pending.deadline_ns:
            self.fail(self.pending.request_id,'transition deadline expired',now_ns=now_ns)

    def snapshot(self):
        operation=self.pending
        return dict(coordinator_session=self.session,revision=self.revision,
            selection=self.selection.model_dump(),token=self.token.model_dump(),inhibited=self.inhibited,
            transition=None if operation is None else dict(request_id=operation.request_id,
                phase=operation.phase,requested=operation.selection.model_dump(),token=operation.token.model_dump(),
                prepared=sorted(operation.prepared),applied=sorted(operation.applied),
                retired=dict(operation.retired),deadline_ns=operation.deadline_ns))
