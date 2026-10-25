"""Compose reviewed resident file/lifecycle/readiness/manifest components.

No CLI, SSH discovery or implicit approval. The outer coordinator supplies
whole-cohort barriers and holds a host maintenance lock for the entire session.
Readiness functions must perform current OS/protocol/config/stability checks;
an injected adapter is not installed acceptance. Serial/real never supported.
"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import re
import threading
import time

from tools.resident_cohort import checked_grant,FORWARD,RESTORE,COMMON
from tools.resident_file_transaction import digest,record
from tools.resident_service_lifecycle import module_of


class Maintenance:
    """Exclusive host lock held across every inter-host barrier, not per call."""
    def __init__(self,path):
        self.path=Path(path);self.fd=None;self.pid=None

    def __enter__(self):
        import fcntl
        if (not self.path.is_absolute() or self.path.parent!=self.path.parent.resolve(strict=True)
                or self.path.name!='resident-maintenance.lock'):
            raise ValueError('explicit canonical resident maintenance lock required')
        if self.fd is not None:raise RuntimeError('maintenance lock already entered')
        fd=os.open(self.path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.fd=fd;self.pid=os.getpid()
            if not self.held():raise RuntimeError('maintenance lock identity unavailable')
            return self
        except BaseException:
            os.close(fd);self.fd=None;self.pid=None;raise

    def held(self):
        if self.fd is None or self.pid!=os.getpid():return False
        try:
            actual=self.path.lstat();opened=os.fstat(self.fd)
            return actual.st_nlink==opened.st_nlink==1 and (actual.st_dev,actual.st_ino)==(opened.st_dev,opened.st_ino)
        except OSError:return False

    def __exit__(self,*args):
        if self.fd is not None:os.close(self.fd)
        self.fd=None;self.pid=None


class Host:
    def __init__(self,lifecycle,grant,commit,*,prepare_files,publisher,readiness,
                 previous_readiness,review,maintenance_held,save,clock=time.monotonic_ns):
        self.lifecycle=lifecycle;self.grant=checked_grant(grant)
        if lifecycle.grant!=self.grant:raise ValueError('host/lifecycle grants differ')
        if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('full reviewed commit required')
        self.commit=commit;self.host='pi' if lifecycle.host=='rpi' else lifecycle.host
        self.prepare_files=prepare_files;self.publisher=publisher;self.readiness=readiness
        self.previous_readiness=previous_readiness;self.review=review
        self.maintenance_held=maintenance_held;self.save=save;self.clock=clock;self._lock=threading.Lock()

    def _request(self,request):
        if not isinstance(request,dict) or set(request)!={'host','cohort_id','package_sha256','kind','phase','request_id'}:
            raise ValueError('exact cohort request required')
        phase=request['phase'];package=self.grant['packages'][self.host]
        scope=f"{self.grant['cohort_id']}:{phase}:{self.host}:{package}"
        if (request['host']!=self.host or request['cohort_id']!=self.grant['cohort_id']
                or request['package_sha256']!=package or request['kind']!=self.grant['kind']
                or phase not in dict(FORWARD+RESTORE)
                or request['request_id']!=hashlib.sha256(scope.encode()).hexdigest()):
            raise ValueError('foreign cohort operation')
        if self.maintenance_held() is not True:raise RuntimeError('whole-session host maintenance lock is not held')

    def _files(self):
        if self.lifecycle.files is None:self.lifecycle.bind_files(self.prepare_files())
        return self.lifecycle.files

    def _verified(self):
        owners=self.lifecycle.verify_new()
        proof=self.readiness(owners)
        expected={'scope','ready','inhibited','real_permission','serial_active','config_ready','stable'}
        if (not isinstance(proof,dict) or not expected<=proof.keys()
                or proof['scope']!='standby-software-only'
                or any(proof[key] is not True for key in ('ready','inhibited','config_ready','stable'))
                or proof['real_permission'] is not False or proof['serial_active'] is not False):
            raise RuntimeError('complete current Standby/config/stability health refused')
        current=self.lifecycle.verify_new()
        if current!=owners:raise RuntimeError('owner changed during host qualification')
        units={name:dict(row,active=True,module=module_of(row['argv'])) for name,row in current.items()}
        return dict(host=self.host,cohort_id=self.grant['cohort_id'],package_sha256=self.grant['packages'][self.host],
            source=str(self.lifecycle.source),commit=self.commit,units=units,health=proof,
            verified_monotonic_ns=self.clock())

    def _current(self,receipt):
        current=self.lifecycle.verify_new()
        return (set(current)==set(receipt['units']) and all(
            all(row.get(key)==receipt['units'][name].get(key) for key in ('pid','start_ticks','boot_id','cwd','argv'))
            for name,row in current.items()))

    def _previous(self):
        owners=self.lifecycle.verify_previous()
        # Fresh stable source health is required, not the backup manifest's PIDs.
        proof=self.previous_readiness(owners)
        if not isinstance(proof,dict) or proof.get('stable') is not True or proof.get('previous_sources_match') is not True:
            raise RuntimeError('previous software health not confirmed')
        if self.lifecycle.verify_previous()!=owners:raise RuntimeError('previous owners changed during qualification')
        return owners

    def call(self,request):
        self._request(request)
        if not self._lock.acquire(blocking=False):raise RuntimeError('host operation already running')
        try:
            self.save(dict(request=deepcopy(request),state='inflight',physical_authority=False))
            phase=request['phase'];life=self.lifecycle;proof=dict(COMMON)
            if phase=='baseline':
                life.baseline()
                reviewed=self.review()
                if not isinstance(reviewed,dict) or any(reviewed.get(key) is not True for key in ('config_reviewed','boot_reviewed')):
                    raise RuntimeError('explicit config/boot review refused')
                proof.update(source_clean=True,config_reviewed=True,boot_reviewed=True,baseline_matches=True,commit=self.commit)
            elif phase=='quiesce_old':
                life.quiesce_old();proof.update(old_owners_absent=True)
            elif phase in ('verify_quiesced','verify_restore_quiesced'):
                life.verify_quiesced();proof.update(old_owners_absent=True,new_owners_absent=True)
            elif phase=='place':
                life.verify_quiesced();self._files().apply()
                proof.update(candidate_files_match=True,config_prepared=True,boot_links_match=True)
            elif phase in ('reload','reload_restored'):
                life.reload(candidate=phase=='reload');proof.update(reloaded=True)
            elif phase=='verify_placed':
                life.verify_quiesced();self._files().verify(candidate=True)
                proof.update(candidate_files_match=True,config_prepared=True,boot_links_match=True,old_owners_absent=True)
            elif phase=='start_new':
                life.start_new();life.confirm_fake_startup()
                proof.update(fake_only=True,serial_inactive=True)
            elif phase=='verify_new':
                receipt=self._verified()
                proof.update(owner_sources_match=True,stable=True,standby=True,authority_inhibited=True,
                    commit=self.commit,verified_receipt=receipt)
            elif phase=='publish':
                # Other hosts' verification may take seconds. Collect afresh,
                # never reuse a receipt made before the cross-host barrier.
                receipt=self._verified()
                publication=self.publisher.publish(request['request_id'],receipt,check_current_owners=self._current)
                if publication.get('published') is not True:raise RuntimeError('manifest publication unconfirmed')
                proof.update(manifest_matches=True,publication=publication)
            elif phase=='quiesce_all':
                life.quiesce_all();proof.update(old_owners_absent=True,new_owners_absent=True)
            elif phase=='restore':
                life.verify_quiesced();files=self._files()
                marker=files.config.capture().get('config-shared.json')
                files.rollback(runtime_marker_sha256=None if marker is None else digest(marker))
                proof.update(baseline_files_match=True,baseline_config_match=True,baseline_boot_links_match=True)
            elif phase=='verify_restored':
                life.verify_quiesced();self._files().verify(candidate=False)
                proof.update(baseline_files_match=True,baseline_config_match=True,baseline_boot_links_match=True,
                    old_owners_absent=True,new_owners_absent=True)
            elif phase=='start_previous':
                life.start_previous();life.confirm_fake_startup(previous=True)
                proof.update(only_previous_software=True,serial_inactive=True)
            elif phase=='verify_previous':
                self._previous();proof.update(previous_sources_match=True,stable=True)
            elif phase=='publish_restored':
                owners=self._previous()
                current=record(self.publisher.root/self.publisher.name)
                baseline=self.publisher.plan['before']
                publication_id=digest(dict(request_id=request['request_id'],before=current,previous_units=owners))
                publication=self.publisher.restore_unverified(publication_id,previous_units=owners,
                    check_current_owners=lambda previous:self.lifecycle.verify_previous()==previous,
                    candidate_record=None if current==baseline else current)
                if publication.get('published') is not True:raise RuntimeError('restored manifest publication unconfirmed')
                proof.update(restored_manifest_matches=True,publication=publication)
            # A resident previous release runs its software controller/bridge
            # until quiesce_old and again once restored; never serial/HIL.
            life.safety(allow_fake=phase in ('start_new','verify_new','publish'),
                allow_previous=phase in ('baseline','start_previous','verify_previous','publish_restored'),
                require_source=phase in dict(FORWARD))
            reply={key:value for key,value in request.items() if key!='kind'}
            reply.update(ok=True,proof=proof)
            self.save(dict(request=deepcopy(request),state='complete',reply=deepcopy(reply),physical_authority=False))
            return reply
        except Exception as exc:
            self.save(dict(request=deepcopy(request),state='failed',error=str(exc),physical_authority=False))
            raise
        finally:self._lock.release()
