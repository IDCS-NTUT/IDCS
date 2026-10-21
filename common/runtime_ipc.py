"""Bounded local owner-control protocol for the resident software rollout.

This is a loopback-only maintenance/control interface, not physical authority.
"""
from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
from pydantic import Field, model_validator
from common.runtime_state import RuntimeModel, RuntimeSelection, RuntimeToken


def loopback_endpoint(value: str) -> str:
    parsed=urlsplit(value)
    if parsed.scheme!='tcp' or parsed.hostname not in ('127.0.0.1','::1') or parsed.port is None:
        raise ValueError('resident software endpoint must be explicit loopback TCP')
    return value


class OwnerCommand(RuntimeModel):
    type: Literal['ResidentOwnerCommand']='ResidentOwnerCommand'
    version: Literal[1]=1
    request_id: str=Field(min_length=1,max_length=80)
    phase: Literal['status','prepare','commit','abort','stop','permit']
    token: RuntimeToken | None=None
    selection: RuntimeSelection | None=None
    profile: dict | None=None
    issued_ns: int | None=Field(default=None,ge=0)
    expires_ns: int | None=Field(default=None,ge=0)

    @model_validator(mode='after')
    def valid(self):
        if self.phase in ('prepare','commit','permit') and self.token is None:
            raise ValueError('transition needs runtime token')
        if self.phase=='prepare' and self.selection is None:
            raise ValueError('prepare needs selection')
        if self.token is not None and self.token.backend=='real':
            raise ValueError('real backend is unavailable on software owner IPC')
        if self.phase=='permit' and (self.issued_ns is None or self.expires_ns is None
                or not 0 < self.expires_ns-self.issued_ns <= 100_000_000):
            raise ValueError('coordinator permit needs a lease of at most 100ms')
        if self.phase!='permit' and (self.issued_ns is not None or self.expires_ns is not None):
            raise ValueError('timestamps are exclusive to coordinator permits')
        return self
