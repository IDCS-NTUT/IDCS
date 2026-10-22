"""Bounded local owner-control protocol for the resident software rollout.

This is a loopback-only maintenance/control interface, not physical authority.
"""
from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
import ipaddress
import re
from pydantic import Field, model_validator
from common.runtime_state import RuntimeModel, RuntimeSelection, RuntimeToken


def network_host(value:str,*,bind=False)->str:
    """Explicit address/hostname, safe for a Gst property (no pipeline text)."""
    if not isinstance(value,str) or not value or len(value)>253:raise ValueError('invalid network host')
    try:
        address=ipaddress.ip_address(value)
        if address.is_unspecified and not bind:raise ValueError('connect needs a destination host')
        return value
    except ValueError:
        if not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?',value):
            raise ValueError('invalid network host') from None
        if value=='0.0.0.0' and not bind:raise ValueError('connect needs a destination host')
        return value


def tcp_endpoint(value:str,*,bind=False)->str:
    parsed=urlsplit(value)
    if (parsed.scheme!='tcp' or parsed.hostname is None or parsed.port is None
            or parsed.port==0 or parsed.username is not None or parsed.password is not None
            or parsed.path or parsed.query or parsed.fragment):raise ValueError('invalid TCP endpoint')
    network_host(parsed.hostname,bind=bind)
    return value


def loopback_endpoint(value: str) -> str:
    parsed=urlsplit(value)
    if parsed.scheme!='tcp' or parsed.hostname not in ('127.0.0.1','::1') or parsed.port is None:
        raise ValueError('resident software endpoint must be explicit loopback TCP')
    tcp_endpoint(value)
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
