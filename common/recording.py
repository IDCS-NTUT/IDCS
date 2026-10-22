"""Persistent recorder session commands, independent of motion authority."""
from typing import Literal
from pydantic import Field
from common.runtime_state import RuntimeModel


class RecordingCommand(RuntimeModel):
    type:Literal['RecordingCommand']='RecordingCommand'
    version:Literal[1]=1
    request_id:str=Field(min_length=1,max_length=80)
    on:bool | None=None
    expected_revision:int | None=Field(default=None,ge=0)


def apply_confirmed_recording(recorder,state):
    """A missing/partial receipt must not silently stop a return-video tap."""
    if type(state) is not bool:return False
    recorder.set_recording(state)
    return True
