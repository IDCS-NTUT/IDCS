"""Embedded read-only route renewal actor; independent of motion/clock work."""
import threading
import time
from common.runtime_return import ReturnRouteUpdate


class RuntimeReturnRoutes:
    def __init__(self,channel,call,owner_session):
        self.channel,self.call,self.owner_session=channel,call,owner_session
        self.stop=threading.Event();self.lock=threading.Lock();self.sequence=0
        self.reply=None;self.error=None
        self.thread=threading.Thread(target=self.run,name='resident-return-routes',daemon=True)

    def start(self):self.thread.start()

    def status(self):
        with self.lock:return dict(receipt=self.reply,error=self.error)

    def run(self):
        while not self.stop.is_set():
            peer,receiver=self.channel.registered_return()
            now=time.monotonic_ns();self.sequence+=1
            command=ReturnRouteUpdate(owner_session=self.owner_session,peer_session=peer,
                sequence=self.sequence,issued_ns=now,expires_ns=now+500_000_000,receiver=receiver)
            try:
                reply=self.call('perception',command,timeout_s=.1)
                if (reply.get('ok') is not True or reply.get('owner')!='return_route'
                        or reply.get('owner_session')!=self.owner_session
                        or reply.get('sequence')!=self.sequence
                        or reply.get('peer_session')!=peer
                        or reply.get('receiver')!=(None if receiver is None else receiver.model_dump())):
                    raise RuntimeError('return route application unconfirmed: '+str(reply))
                with self.lock:self.reply=reply;self.error=None
            except (RuntimeError,ValueError,TimeoutError) as exc:
                with self.lock:self.error=str(exc)
            self.stop.wait(.1)

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(2)
        if self.thread.is_alive():raise RuntimeError('return-route actor did not retire')
        # Native owner expires the bounded route lease, even after abrupt loss.
