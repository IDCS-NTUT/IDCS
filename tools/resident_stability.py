"""Bounded repeated health observation, not a performance/endurance claim."""
from copy import deepcopy
import time


def fingerprint(observation):
    if (not isinstance(observation,dict) or observation.get('healthy') is not True
            or not isinstance(observation.get('units'),dict) or not observation['units']
            or not isinstance(observation.get('config_digests'),dict)
            or not observation['config_digests'] or observation.get('real_permission_absent') is not True
            or observation.get('serial_inactive') is not True or observation.get('standby') is not True):
        raise RuntimeError('current software health observation refused')
    identities={}
    for name,row in observation['units'].items():
        if (not isinstance(row,dict) or type(row.get('pid')) is not int or row['pid']<=0
                or type(row.get('start_ticks')) is not int or row['start_ticks']<0
                or not isinstance(row.get('boot_id'),str) or not row['boot_id']
                or not isinstance(row.get('cwd'),str) or not row['cwd']):
            raise RuntimeError('actual owner identity missing during stability observation')
        identities[name]={key:row[key] for key in ('pid','start_ticks','boot_id','cwd')}
    return deepcopy(dict(units=identities,config_digests=observation['config_digests'],
        applied=observation.get('applied'),shared_projection_digest=observation.get('shared_projection_digest')))


def observe(read,*,duration_s=3.,interval_s=.2,clock=time.monotonic_ns,wait=time.sleep):
    """Fail immediately on loss/replacement/config change; never auto-restart.

    ``read`` must perform fresh current OS/protocol/config checks. This function
    cannot transform cached service ACKs into health evidence. Clock/wait may be
    injected for deterministic tests, never for installed acceptance.
    """
    if not 2<=duration_s<=30 or not .05<=interval_s<=1:raise ValueError('bounded stability policy required')
    duration=int(duration_s*1e9);started=clock();last=started;baseline=None;count=0;spans=[]
    while True:
        before=clock()
        if before<last:raise RuntimeError('local stability clock regressed')
        if before-last>2_000_000_000:raise RuntimeError('stability observation gap unqualified')
        result=read();current=fingerprint(result);completed=clock()
        if not 0<=completed-before<=2_000_000_000:raise RuntimeError('single health observation exceeded deadline')
        spans.append(completed-before)
        if baseline is None:baseline=current
        elif current!=baseline:raise RuntimeError('owner/config/applied state changed during stability window')
        count+=1;last=completed
        # Duration is a minimum window, not a reason to refuse healthy but
        # non-instantaneous inspections before the third sample. The per-read
        # and gap deadlines above still bound every additional observation.
        if completed-started>=duration and count>=3:
            return dict(scope='bounded-software-health-only',stable=True,samples=count,
                observed_ns=completed-started,sample_spans_ns=spans,
                verified_monotonic_ns=completed,fingerprint=baseline,last=result)
        wait(interval_s)
