"""Resident cutover barriers with injected host adapters, not a service CLI.

The existing one-host legacy installer cannot safely install 26 -> 13. This
protocol prevents mixed old/new owners across hosts. It deliberately provides
no SSH/systemctl adapter or implicit deployment authority: installed activation
still needs reviewed immutable releases, exact host adapters and explicit
software-only maintenance/fake-physical-name approval.
"""
from copy import deepcopy
import hashlib
import re
import threading


HOSTS=('jetson','pc','pi')
# Every stage is a whole-cohort barrier. None is an authorization to skip a host.
FORWARD=(
    ('baseline',dict(source_clean=True,config_reviewed=True,boot_reviewed=True,baseline_matches=True)),
    ('quiesce_old',dict(old_owners_absent=True)),
    ('verify_quiesced',dict(old_owners_absent=True,new_owners_absent=True)),
    ('place',dict(candidate_files_match=True,config_prepared=True,boot_links_match=True)),
    ('reload',dict(reloaded=True)),
    ('verify_placed',dict(candidate_files_match=True,config_prepared=True,boot_links_match=True,old_owners_absent=True)),
    ('start_new',dict(fake_only=True,serial_inactive=True)),
    ('verify_new',dict(owner_sources_match=True,stable=True,standby=True,authority_inhibited=True)),
    ('publish',dict(manifest_matches=True)),
)
RESTORE=(
    ('quiesce_all',dict(old_owners_absent=True,new_owners_absent=True)),
    ('verify_restore_quiesced',dict(old_owners_absent=True,new_owners_absent=True)),
    ('restore',dict(baseline_files_match=True,baseline_config_match=True,baseline_boot_links_match=True)),
    ('reload_restored',dict(reloaded=True)),
    ('verify_restored',dict(baseline_files_match=True,baseline_config_match=True,baseline_boot_links_match=True,
        old_owners_absent=True,new_owners_absent=True)),
    ('start_previous',dict(only_previous_software=True,serial_inactive=True)),
    ('verify_previous',dict(previous_sources_match=True,stable=True)),
    ('publish_restored',dict(restored_manifest_matches=True)),
)
COMMON=dict(real_permission_absent=True,physical_authority=False)


def checked_grant(value):
    if (not isinstance(value,dict) or set(value)!={'cohort_id','packages','kind','approval_ref'}
            or value['kind']!='software-only-maintenance-and-fake-unit-activation'
            or not isinstance(value['cohort_id'],str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,80}',value['cohort_id'])
            or not isinstance(value['approval_ref'],str) or not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',value['approval_ref'])
            or not isinstance(value['packages'],dict) or set(value['packages'])!=set(HOSTS)
            or any(not isinstance(item,str) or not re.fullmatch('[0-9a-f]{64}',item) for item in value['packages'].values())):
        raise ValueError('explicit exact three-host software-only scoped grant required')
    return deepcopy(value)


class Cohort:
    """One serialized coordinator; durable receipts are not fresh host proof.

    Host ``call(request)`` must recheck actual state and perform idempotent exact
    CAS operations under its own maintenance lock. A receipt is bound to this
    cohort, host, phase, package and stable operation ID. Never substitute cached
    absence/source/permission proof. Forward interruption requires rollback,
    rather than guessing which owner is safe to restart. Rollback repeats all
    barriers; partial restore cannot start any previous owner early.
    """
    def __init__(self,hosts,grant,save,*,previous=None):
        if set(hosts)!=set(HOSTS):raise ValueError('all three explicit host adapters required')
        self.hosts=dict(hosts);self.grant=checked_grant(grant);self.save=save;self._lock=threading.Lock()
        self.state=dict(version=1,grant=deepcopy(self.grant),status='prepared',phase=None,
            inflight=None,receipts=[],error=None,hardware_qualified=False,commit=None,mutations_started=False)
        if previous is not None:
            if (not isinstance(previous,dict) or previous.get('grant')!=self.grant
                    or previous.get('version')!=1 or not isinstance(previous.get('receipts'),list)
                    or previous.get('status') not in ('prepared','running','failed','accepted','restoring','restore_failed','restored')):
                raise ValueError('cohort journal does not match grant')
            self.state=deepcopy(previous)
        else:self._save()

    def _save(self):self.save(deepcopy(self.state))

    def request(self,phase,host):
        scope=f"{self.grant['cohort_id']}:{phase}:{host}:{self.grant['packages'][host]}"
        return dict(cohort_id=self.grant['cohort_id'],host=host,phase=phase,
            package_sha256=self.grant['packages'][host],request_id=hashlib.sha256(scope.encode()).hexdigest(),
            kind=self.grant['kind'])

    def _step(self,phase,expected):
        self.state.update(phase=phase)
        if phase!='baseline':self.state['mutations_started']=True
        commits=[]
        for host in HOSTS:
            request=self.request(phase,host)
            self.state.update(inflight=host);self._save()  # write-ahead, before host mutation
            reply=self.hosts[host].call(deepcopy(request))
            fields={'ok','cohort_id','host','phase','package_sha256','request_id','proof'}
            if not isinstance(reply,dict) or set(reply)!=fields or reply.get('ok') is not True:
                detail=str(reply.get('error',''))[:2000] if isinstance(reply,dict) else type(reply).__name__
                raise RuntimeError(f'{phase}/{host}: invalid/refused receipt: {detail}')
            for key in ('cohort_id','host','phase','package_sha256','request_id'):
                if reply[key]!=request[key]:raise RuntimeError(f'{phase}/{host}: foreign receipt {key}')
            proof=reply['proof']
            if not isinstance(proof,dict):raise RuntimeError(f'{phase}/{host}: proof missing')
            for key,value in (COMMON|expected).items():
                if proof.get(key) is not value:raise RuntimeError(f'{phase}/{host}: proof refused {key}')
            if phase in ('baseline','verify_new'):
                commit=proof.get('commit')
                if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):
                    raise RuntimeError(f'{phase}/{host}: full actual source commit required')
                if phase=='verify_new' and commit!=self.state.get('commit'):
                    raise RuntimeError(f'{phase}/{host}: source commit changed')
                commits.append(commit)
            self.state['receipts'].append(deepcopy(reply))
            self.state.update(inflight=None);self._save()
        if phase=='baseline':
            if len(set(commits))!=1:raise RuntimeError('candidate source commits differ across hosts')
            self.state['commit']=commits[0];self._save()

    def _run(self,steps,status,success,failure):
        if not self._lock.acquire(blocking=False):raise RuntimeError('cohort operation already running')
        try:
            if status=='running' and self.state['status']!='prepared':
                raise ValueError('forward replay forbidden; interrupted/accepted cohort requires explicit rollback')
            if status=='restoring' and self.state['status']=='prepared':
                raise ValueError('no cutover started; no service actions needed')
            self.state.update(status=status,error=None);self._save()
            try:
                for phase,proof in steps:self._step(phase,proof)
            except Exception as exc:
                self.state.update(status=failure,error=str(exc));self._save();raise
            self.state.update(status=success,phase=None,inflight=None);self._save()
            return deepcopy(self.state)
        finally:self._lock.release()

    def activate(self):return self._run(FORWARD,'running','accepted','failed')

    def rollback(self):
        # Read-only repeated rollback is not assumed: all host adapters recheck
        # current state, so an old successful journal cannot overwrite new work.
        # A refused read-only baseline never grants a reason to interrupt the
        # working old deployment. Unknown older journals take the fenced path.
        steps=RESTORE if self.state.get('mutations_started',True) else ()
        return self._run(steps,'restoring','restored','restore_failed')
