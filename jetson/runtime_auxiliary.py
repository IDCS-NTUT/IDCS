"""Independent console recording/score actor, never on the motion lease lane.

Requests do not inhibit target catalogs, runtime source freshness or control.
Recording is not atomic across hosts: partial/unconfirmed outcomes remain
explicit and are reconciled by querying each actual owner, not fake rollback.
"""
from copy import deepcopy
import queue
import threading
import uuid

from common.recording import RecordingCommand
from common.sim_score import ScoreResetRequest


class RuntimeAuxiliary:
    def __init__(self,runtime,local,remote,*,remote_ready=lambda:True):
        self.runtime,self.local,self.remote=runtime,local,remote
        self.remote_ready=remote_ready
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

    def recording(self,on):
        hosts={};errors=[]
        for host,call in (('jetson',self.local),('pc',self.remote)):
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

    def run(self):
        while not self.stop.is_set():
            try:kind,on,source,sequence=self.commands.get(timeout=.02)
            except queue.Empty:continue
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

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(8)
        if self.thread.is_alive():raise RuntimeError('recording/score actor did not retire')
