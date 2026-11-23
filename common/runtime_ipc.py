"""Bounded local owner-control protocol for the resident software rollout.

This is a loopback-only maintenance/control interface, not physical authority.
"""
from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
import ipaddress
import re
from pydantic import Field, model_validator, ValidationInfo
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


def permit_lease_ns(backend):
    """Coordinator motion-permit lease. A simulated backend cannot move hardware,
    so it tolerates one slow owner status round (perception status reached
    125 ms; a lapsed lease latches the bridge off until the next commit:
    endurance01/02, 9 of ~41 runs). Real hardware uses the same 300 ms (user decision 2026-11-23): the
    status round plus permit call outlasted 100 ms on the loaded Jetson and revoked healthy sessions.
    This bounds only a frozen coordinator; controller intents (50 ms), serial dispatch leases (50 ms)
    and panel freshness (100 ms) are unchanged. 'disabled' keeps 100 ms."""
    if backend=='real':
        from common import hil_timing
        return hil_timing.limits().ns('permit_ms')
    return 300_000_000 if backend=='simulated' else 100_000_000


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
    def valid(self, info: ValidationInfo):
        if self.phase in ('prepare','commit','permit') and self.token is None:
            raise ValueError('transition needs runtime token')
        if self.phase=='prepare' and self.selection is None:
            raise ValueError('prepare needs selection')
        if (self.token is not None and self.token.backend=='real'
                and not (info.context or {}).get('resident_hil',False)):
            raise ValueError('real backend is unavailable on software owner IPC')
        if self.phase=='permit' and (self.issued_ns is None or self.expires_ns is None
                or not 0 < self.expires_ns-self.issued_ns <= permit_lease_ns(self.token.backend)):
            raise ValueError('coordinator permit needs a lease of at most %d ms'
                             % (permit_lease_ns(self.token.backend)//1_000_000))
        if self.phase!='permit' and (self.issued_ns is not None or self.expires_ns is not None):
            raise ValueError('timestamps are exclusive to coordinator permits')
        return self
