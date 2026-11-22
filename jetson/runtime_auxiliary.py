"""Independent console recording/score actor, never on the motion lease lane.

Requests do not inhibit target catalogs, runtime source freshness or control.
Recording is not atomic across hosts: partial/unconfirmed outcomes remain
explicit and are reconciled by querying each actual owner, not fake rollback.
The actor also asks both recorders for their state (status only, never a
change) at start and every few seconds, so the console knows on/off after a
restart without an operator command and sees a recorder that stopped.
"""
from copy import deepcopy
import queue
import threading
import time
import uuid

from common.pc_host import PC_OFFLINE
from common.recording import RecordingCommand
from common.sim_score import ScoreResetRequest


class RuntimeAuxiliary:
    CHECK_S=5.0;UNCONFIRMED_CHECK_S=1.0

    def __init__(self,runtime,local,remote,*,remote_ready=lambda:True,
                 pc_connected=lambda:True,clock=time.monotonic):
        self.runtime,self.local,self.remote=runtime,local,remote
        self.pc_connected=pc_connected
        self.remote_ready=remote_ready;self.clock=clock;self.next_check=-float('inf')
        self.lock=threading.Lock();self.stop=threading.Event();self.commands=queue.Queue(maxsize=1)
        self.session=uuid.uuid4().hex;self.sequence=0
        self._state=dict(busy=None,recording=None,hosts={},message='',score_epoch=None,completed_sequence=0)
        self.thread=threading.Thread(target=self.run,name='resident-record-score',daemon=True)

    def start(self):self.thread.start()

    def status(self):
        with self.lock:state=deepcopy(self._state)
        return dict(state,pc_online=self.remote_ready())

    def request(self,kind,*,on=None,source_session=None):
        if kind not in ('recording','score'):return False,'unknown auxiliary operation'
        if kind=='recording' and type(on) is not bool:return False,'recording needs Boolean state'
        state=self.runtime.status()
        if kind=='score' and (state['busy'] is not None or state['selection']['source']!='sim'
                or state['selection']['scene']!='swarm' or state['selection']['backend']!='simulated'
                or source_session!=state['token']['source_session']):
            return False,'score reset requires current software Swarm source session'
        with self.lock:
            if self.stop.is_set():return False,'auxiliary actor stopped'
            if self._state['busy'] is not None:return False,'recording/score operation in progress'
            self.sequence+=1
            self._state['busy']=kind
            self.commands.put_nowait((kind,on,source_session,self.sequence))
        return True,kind+' requested'

    @staticmethod
    def checked(reply):
        if not isinstance(reply,dict) or reply.get('ok') is not True:
            raise RuntimeError('owner refused/unconfirmed: '+str(reply)[:300])
        return reply

    def _pc_optional_offline(self):
        return not self.pc_connected() and self.runtime.status()['selection']['source']!='sim'

    def recording(self,on):
        hosts={};errors=[]
        for host,call in (('jetson',self.local),('pc',self.remote)):
            if host=='pc' and self._pc_optional_offline():
                hosts[host]=dict(available=False,recording=None,reason=PC_OFFLINE)
                continue
            try:
                before=self.checked(call(RecordingCommand(request_id=uuid.uuid4().hex)))
                revision=before.get('revision')
                if type(revision) is not int or revision<0:raise ValueError('invalid recorder revision')
                reply=self.checked(call(RecordingCommand(request_id=uuid.uuid4().hex,on=on,expected_revision=revision)))
                if reply.get('recording') is not on:raise RuntimeError('recorder state disagrees with request')
                hosts[host]=dict(recording=reply['recording'],revision=reply['revision'],session=reply.get('session'),
                    healthy=reply.get('healthy'),error=reply.get('error'))
            except Exception as exc:
                hosts[host]=dict(recording=None,error=str(exc));errors.append(host+': '+str(exc))
        with self.lock:
            self._state['hosts']=hosts
            self._state['recording']=on if not errors else None
        if errors:return 'recording partial/unconfirmed; '+'; '.join(errors)
        warnings=[host+': '+str(value['error']) for host,value in hosts.items() if value.get('error')]
        return 'recording '+('on' if on else 'off')+('; retained writer fault: '+'; '.join(warnings) if warnings else '')

    def query(self):
        """Read each recorder's current state (status request only) and publish it."""
        hosts={}
        for host,call in (('jetson',self.local),('pc',self.remote)):
            if host=='pc' and self._pc_optional_offline():
                hosts[host]=dict(available=False,recording=None,reason=PC_OFFLINE)
                continue
            try:
                if host=='pc' and not self.remote_ready():raise RuntimeError('PC offline')
                reply=self.checked(call(RecordingCommand(request_id=uuid.uuid4().hex)))
                if type(reply.get('recording')) is not bool:raise RuntimeError('recorder state missing')
                hosts[host]=dict(recording=reply['recording'],revision=reply.get('revision'),session=reply.get('session'),
                    healthy=reply.get('healthy'),error=reply.get('error'))
            except Exception as exc:
                hosts[host]=dict(recording=None,error=str(exc)[:300])
        states={value['recording'] for value in hosts.values() if value.get('available') is not False}
        recording=states.pop() if len(states)==1 and None not in states else None
        with self.lock:
            if self._state['busy'] is not None:return  # a command was queued meanwhile; it reports itself
            if recording!=self._state['recording']:
                self._state['message']=('recording confirmed '+('on' if recording else 'off') if recording is not None
                    else 'recorders disagree/unconfirmed: '+', '.join(f"{host} "+('on' if value['recording'] else
                        'off' if value['recording'] is False else 'unconfirmed') for host,value in hosts.items()
                        if value.get('available') is not False))
            self._state['hosts']=hosts;self._state['recording']=recording

    def run(self):
        while not self.stop.is_set():
            try:kind,on,source,sequence=self.commands.get(timeout=.02)
            except queue.Empty:
                now=self.clock()
                if now>=self.next_check:
                    self.query()
                    unconfirmed=self.status()['recording'] is None
                    self.next_check=now+(self.UNCONFIRMED_CHECK_S if unconfirmed else self.CHECK_S)
                continue
            try:
                if kind=='recording':message=self.recording(on)
                else:
                    # Renderer independently checks current session/scene and
                    # idempotent client sequence at its frame-thread boundary.
                    request=ScoreResetRequest(source_session=source,client_session=self.session,request_id=sequence)
                    reply=self.checked(self.remote(request))
                    if (reply.get('source_session')!=source or reply.get('request_id')!=sequence
                            or type(reply.get('epoch')) is not int or reply['epoch']<0):
                        raise RuntimeError('score receipt identity mismatch')
                    with self.lock:self._state['score_epoch']=reply['epoch']
                    message='Swarm score cleared'
            except Exception as exc:message=str(exc)
            with self.lock:
                self._state['message']=message;self._state['busy']=None
                self._state['completed_sequence']=sequence
            self.next_check=self.clock()+self.CHECK_S

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(8)
        if self.thread.is_alive():raise RuntimeError('recording/score actor did not retire')
