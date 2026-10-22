"""Narrow outbound-PC runtime protocol. No service, shell or real activation.

Peer sessions are process identities, not authentication. Transport belongs on
the existing trusted LAN. Local owner sockets remain loopback-only.
"""
from typing import Literal
from pydantic import Field,model_validator
from common.runtime_state import RuntimeModel
from common.runtime_ipc import OwnerCommand
from common.recording import RecordingCommand
from common.sim_score import ScoreResetRequest
from common.runtime_return import ReturnReceiver


class PcRuntimeTask(RuntimeModel):
    type:Literal['PcRuntimeTask']='PcRuntimeTask'
    task_id:str=Field(min_length=1,max_length=80)
    peer_session:str=Field(min_length=1,max_length=80)
    role:Literal['renderer','clock','recording','score']
    command:OwnerCommand | None=None
    auxiliary:RecordingCommand | ScoreResetRequest | None=Field(default=None,discriminator='type')
    jetson_send_ns:int | None=Field(default=None,ge=0)
    ttl_ms:int=Field(ge=1,le=1500)
    cancel:bool=False

    @model_validator(mode='after')
    def valid(self):
        if self.role=='renderer':
            if self.command is None or self.jetson_send_ns is not None or self.auxiliary is not None:
                raise ValueError('renderer needs only an owner command')
            if self.command.phase=='permit':raise ValueError('PC cannot grant motion permission')
        elif self.role=='clock':
            if self.command is not None or self.jetson_send_ns is None or self.auxiliary is not None:
                raise ValueError('clock needs only its actual Jetson send timestamp')
        elif (self.command is not None or self.jetson_send_ns is not None
                or self.role=='recording' and not isinstance(self.auxiliary,RecordingCommand)
                or self.role=='score' and not isinstance(self.auxiliary,ScoreResetRequest)):
            raise ValueError('auxiliary role needs its matching narrow command')
        return self


class PcRuntimeReceipt(RuntimeModel):
    task_id:str=Field(min_length=1,max_length=80)
    peer_session:str=Field(min_length=1,max_length=80)
    reply:dict


class PcRuntimePoll(RuntimeModel):
    type:Literal['PcRuntimePoll']='PcRuntimePoll'
    peer_session:str=Field(min_length=1,max_length=80)
    sequence:int=Field(ge=0)
    renderer_capable:bool=True
    config_ready:bool=True
    receipt:PcRuntimeReceipt | None=None
    return_receiver:ReturnReceiver | None=None

    @model_validator(mode='after')
    def scoped(self):
        if self.receipt is not None and self.receipt.peer_session!=self.peer_session:
            raise ValueError('PC receipt belongs to another process session')
        return self
