"""Session-scoped read-only return routes. No video/control payload or authority."""
from collections import OrderedDict
import ipaddress
from typing import Literal
from pydantic import Field,field_validator,model_validator
from common.runtime_state import RuntimeModel


class ReturnReceiver(RuntimeModel):
    host:str
    rtp_port:int=Field(ge=1,le=65535)
    report_port:int=Field(ge=1,le=65535)

    @field_validator('host')
    @classmethod
    def literal_unicast(cls,value):
        address=ipaddress.ip_address(value)
        if address.is_unspecified or address.is_multicast or value=='255.255.255.255':
            raise ValueError('return receiver must be a literal unicast address')
        return str(address)

    @model_validator(mode='after')
    def separate_ports(self):
        if self.rtp_port==self.report_port:raise ValueError('RTP and sender-report ports must differ')
        return self


class ReturnRouteUpdate(RuntimeModel):
    type:Literal['ReturnRouteUpdate']='ReturnRouteUpdate'
    version:Literal[1]=1
    owner_session:str=Field(min_length=1,max_length=80)
    peer_session:str | None=Field(default=None,min_length=1,max_length=80)
    sequence:int=Field(ge=1)
    issued_ns:int=Field(ge=0)
    expires_ns:int=Field(ge=0)
    receiver:ReturnReceiver | None=None

    @model_validator(mode='after')
    def leased(self):
        if not 0<self.expires_ns-self.issued_ns<=1_000_000_000:
            raise ValueError('return route lease must be (0,1s]')
        if self.receiver is not None and self.peer_session is None:
            raise ValueError('return receiver needs its PC process session')
        return self


class ReturnRouteOwner:
    """One dynamic PC recipient plus protected static mirrors, no encoder reset.

    The injected apply callback changes only RTP/SR sink destinations. Exact
    duplicate updates cannot renew a lease. New coordinator sessions wait for
    old lease expiry and retire old sessions, rather than reviving stale routes.
    """
    def __init__(self,apply):
        self.apply=apply
        self.command=None
        self.receiver=None
        # Most recent retired owners only: stale commands already fail the
        # issued/expires window, so evicting the oldest cannot admit a replay.
        self.retired=OrderedDict()
        self.fault=None

    def poll(self,now_ns):
        if self.command is not None and now_ns>=self.command.expires_ns and self.receiver is not None:
            try:self.apply(None)
            except Exception as exc:
                self.fault=str(exc)
                raise
            self.receiver=None

    def update(self,command,*,now_ns):
        self.poll(now_ns)
        if not command.issued_ns<=now_ns<command.expires_ns:raise ValueError('return route update stale/future')
        if command.owner_session in self.retired:raise ValueError('retired return-route owner')
        old=self.command
        if old is not None:
            if command.owner_session==old.owner_session:
                if command.sequence<old.sequence:raise ValueError('old return route revision')
                if command.sequence==old.sequence:
                    if command!=old:raise ValueError('return route revision/body mismatch')
                    return self.status()
            else:
                if now_ns<old.expires_ns:raise ValueError('prior return route owner lease remains active')
                self.retired[old.owner_session]=None
                while len(self.retired)>64:self.retired.popitem(last=False)
        try:
            if command.receiver!=self.receiver:self.apply(command.receiver)
        except Exception as exc:
            self.fault=str(exc)
            raise
        self.receiver=command.receiver;self.command=command;self.fault=None
        return self.status()

    def status(self):
        return dict(ok=self.fault is None,owner='return_route',
            owner_session=None if self.command is None else self.command.owner_session,
            sequence=None if self.command is None else self.command.sequence,
            peer_session=None if self.command is None else self.command.peer_session,
            receiver=None if self.receiver is None else self.receiver.model_dump(),fault=self.fault)
