"""Opt-in resident HIL contracts. Importing these never accesses a device.

A protected, volatile bench grant is an attestation, not a motor command or a
substitute for hardware qualification. Nothing in this module creates it.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import stat
from typing import Literal

from pydantic import Field, model_validator, field_validator
from common.runtime_state import RuntimeModel


def enabled(config):
    section=config.get('resident_hil',{})
    if not isinstance(section,dict) and not hasattr(section,'get'):
        raise ValueError('resident_hil must be a map')
    value=section.get('enabled',False)
    if type(value) is not bool:raise ValueError('resident_hil.enabled must be a strict boolean')
    return value


def command_context(capable):
    return {'resident_hil':capable is True}


class HilAxis(RuntimeModel):
    address:int=Field(ge=1,le=255)
    axis:Literal['yaw','pitch']
    motor_sign:Literal[-1,1]
    feedback_sign:Literal[-1,1]
    gear_ratio:float=Field(gt=0,le=1000)
    counts_per_rev:int=Field(gt=0)
    steps_per_rev:int=Field(gt=0)
    zero_rad:float

    @field_validator('motor_sign','feedback_sign',mode='before')
    @classmethod
    def integer_sign(cls,value):
        if type(value) is not int:raise ValueError('explicit integer motor/feedback sign required')
        return value


class HilEnvelope(RuntimeModel):
    """No default physical limits. Bench qualification must supply every field."""
    axes:tuple[HilAxis,...]=Field(min_length=2,max_length=3)
    yaw_min:float
    yaw_max:float
    pitch_min:float
    pitch_max:float
    rate_limit:float=Field(gt=0,le=1)
    acceleration_limit:float=Field(gt=0,le=20)
    accel_byte:int=Field(ge=0,le=255)
    runtime_ms:int=Field(ge=10,le=100)
    feedback_max_age_ns:int=Field(gt=0,le=250_000_000)  # = timing_limits.feedback_max_age_ms (checked below)
    agreement_rad:float=Field(gt=0,le=.2)
    pitch_divergence_rad:float=Field(gt=0,le=.2)
    # Two-level dual-pitch twist (user 2026-11-22): above pitch_divergence_rad (steady) for longer than
    # pitch_divergence_transient_ns, or ever above pitch_divergence_hard_rad, faults. None keeps the
    # single immediate limit. The ~1 deg 'stop transients' seen on the bench were pitch A's slipping
    # coupling; after the repair A/B stayed within 0.15 deg, so bench grants should use tight values
    # (e.g. steady 0.5 deg, hard 1.0 deg) and treat a breach as a slip (see the slip monitor).
    pitch_divergence_hard_rad:float|None=Field(default=None,gt=0,le=.2)
    pitch_divergence_transient_ns:int=Field(default=100_000_000,gt=0,le=500_000_000)
    stop_margin_rad:float=Field(gt=0)
    # f5_lead (in use, user decision 2026-11-22): streamed F5 absolute targets, position +
    # rate x runtime_ms clamped inside travel; motion after the last command is bounded by
    # that lead. f6_timed: legacy F6 speed pulses bounded by the firmware timer (runtime_ms).
    actuation:Literal['f6_timed','f5_lead']='f5_lead'
    # Safety timing limits (common/hil_timing.HilLimits) bound into the grant by the drafter; the motion and
    # serial owners refuse a grant whose limits differ from their configuration (restructure 2026-11-24).
    timing_limits:dict[str,float]|None=None

    @model_validator(mode='after')
    def valid(self):
        if self.timing_limits is not None:
            from dataclasses import fields as _fields
            from common.hil_timing import HilLimits
            names={f.name for f in _fields(HilLimits)}
            if set(self.timing_limits)!=names:
                raise ValueError(f'timing_limits keys must be exactly {sorted(names)}')
            if int(self.timing_limits['feedback_max_age_ms']*1_000_000)!=self.feedback_max_age_ns:
                raise ValueError('feedback_max_age_ns differs from timing_limits.feedback_max_age_ms')
        addresses=[a.address for a in self.axes]
        if len(set(addresses))!=len(addresses) or sum(a.axis=='yaw' for a in self.axes)!=1:
            raise ValueError('one yaw and one or two individually addressed pitch axes required')
        if self.pitch_divergence_hard_rad is not None and self.pitch_divergence_hard_rad<self.pitch_divergence_rad:
            raise ValueError('hard pitch divergence limit must be at least the steady limit')
        if self.yaw_min>=self.yaw_max or self.pitch_min>=self.pitch_max or self.runtime_ms%10:
            raise ValueError('finite ordered travel limits and exact 10ms timer units required')
        numbers=(self.yaw_min,self.yaw_max,self.pitch_min,self.pitch_max,self.rate_limit,
            self.acceleration_limit,self.agreement_rad,self.pitch_divergence_rad,self.stop_margin_rad,
            *(v for a in self.axes for v in (a.gear_ratio,a.zero_rad)))
        if not all(math.isfinite(v) for v in numbers):raise ValueError('non-finite physical envelope')
        return self

    @property
    def addresses(self):return tuple(a.address for a in self.axes)

    @property
    def digest(self):
        # The default actuation is omitted so existing F6 qualification digests stay valid.
        exclude={'actuation'} if self.actuation=='f6_timed' else set()
        if self.pitch_divergence_hard_rad is None:  # unchanged legacy single-limit digests
            exclude|={'pitch_divergence_hard_rad','pitch_divergence_transient_ns'}
        return hashlib.sha256(self.model_dump_json(exclude=exclude or None).encode()).hexdigest()


class HilGrant(RuntimeModel):
    version:Literal[1]=1
    grant_id:str=Field(min_length=1,max_length=80)
    boot_id:str=Field(min_length=1,max_length=80)
    coordinator_session:str=Field(min_length=1,max_length=80)
    bridge_session:str=Field(min_length=1,max_length=80)
    serial_session:str=Field(min_length=1,max_length=80)
    panel_session:str=Field(min_length=1,max_length=80)
    # Camera + SIM HIL profiles; a soft-mode re-issue after Settings > Gains adds the running session's profile and
    # the transition's own (runtime_menu._grant_covers, bench 2026-11-30).
    profile_digests:tuple[str,...]=Field(min_length=1,max_length=4)
    calibration_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    qualification_digest:str=Field(pattern=r'^[0-9a-f]{64}$')
    envelope:HilEnvelope
    sources:tuple[Literal['sim','camera'],...]=Field(min_length=1,max_length=2)
    issued_ns:int=Field(ge=0)
    expires_ns:int=Field(ge=0)
    wiring_repaired:Literal[True]
    every_motor_answers:Literal[True]
    loaded_stop_qualified:Literal[True]

    @field_validator('wiring_repaired','every_motor_answers','loaded_stop_qualified',mode='before')
    @classmethod
    def explicit_attestation(cls,value):
        if type(value) is not bool:raise ValueError('explicit boolean bench attestation required')
        return value

    @model_validator(mode='after')
    def valid(self):
        if not 0<self.expires_ns-self.issued_ns<=PANEL_GRANT_MAX_NS:
            raise ValueError('grant must expire within 30 days')
        if (len(set(self.sources))!=len(self.sources) or
                len(set(self.profile_digests))!=len(self.profile_digests) or
                any(len(v)!=64 or any(c not in '0123456789abcdef' for c in v) for v in self.profile_digests)):
            raise ValueError('unique sources and exact profile SHA256 digests required')
        return self

    def check(self,*,boot_id,coordinator_session,bridge_session,serial_session,now_ns,token=None,source=None):
        if ((self.boot_id,self.coordinator_session,self.bridge_session,self.serial_session)!=
                (boot_id,coordinator_session,bridge_session,serial_session)
                or not self.issued_ns<=now_ns<self.expires_ns):
            raise ValueError('bench grant expired or owner/boot identity differs')
        if token is not None and (token.coordinator_session!=self.coordinator_session
                or token.profile_digest not in self.profile_digests or token.backend!='real'):
            raise ValueError('bench grant runtime/profile scope differs')
        if source is not None and source not in self.sources:raise ValueError('source outside bench grant')


PANEL_GRANT_DIR=Path('/dev/shm/idcs-hil')  # tmpfs: cleared at power-down, untouched by service restarts
PANEL_GRANT_MAX_NS=30*86400*1_000_000_000
# Parsed panel-test grants by path, keyed on the file's identity (dev, inode, mtime, size). The serial owner
# and the bridge read the grant on every tick; parsing it each time was ~30 % / ~15 % of their Python time
# (py-spy, bench 2026-11-24). The open+fstat check still runs on every call, so a new grant (a replacing write
# changes the inode/mtime) or a removed one is seen at once. HilGrant is frozen: sharing it is safe.
_PANEL_GRANT_CACHE={}


class PanelTestGrantReader:
    """Soft mode (resident_hil.tuning.strict_checks false; user 2026-11-24: 'grant at each startup: we do the
    panel test, if it passes then it holds until next power up'): the grant the coordinator issued itself when
    the guided panel test passed."""
    def __init__(self,directory=None):
        self.path=Path(directory or PANEL_GRANT_DIR)/'grant.json'

    def __call__(self):
        try:fd=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW)
        except FileNotFoundError:
            raise ValueError('panel test not passed since power-up (menu: Enable Camera real / SIM HIL runs it)') from None
        try:
            meta=os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid!=os.getuid() or meta.st_size>16384:
                raise ValueError('panel-test grant must be a small regular file of this service user')
            key=(meta.st_dev,meta.st_ino,meta.st_mtime_ns,meta.st_size)
            cached=_PANEL_GRANT_CACHE.get(self.path)
            if cached is not None and cached[0]==key:return cached[1]
            data=os.read(fd,16385)
        finally:os.close(fd)
        grant=HilGrant.model_validate_json(data)
        _PANEL_GRANT_CACHE[self.path]=(key,grant)
        return grant


class ConfiguredGrantReader:
    """The root-owned bench grant file in strict mode, the panel-test grant otherwise (decided per read)."""
    def __init__(self,directory=None):
        self.directory=directory

    def __call__(self):
        from common import soft_check
        return (GrantReader() if soft_check.strict() else PanelTestGrantReader(self.directory))()


def panel_test_passed(boot_id,directory=None):
    try:return (Path(directory or PANEL_GRANT_DIR)/'panel-test').read_text().strip()==boot_id
    except OSError:return False


def read_pitch_level(boot_id,directory=None):
    """Operations > Pitch level (IMU), soft mode: the pitch zero offset (rad, added to the envelope's pitch
    zero_rad) set this power-up, or None. Per boot like the panel test: pitch zero is the driver's power-up pose."""
    import json
    try:data=json.loads((Path(directory or PANEL_GRANT_DIR)/'pitch-level.json').read_text())
    except (OSError,ValueError):return None
    if not isinstance(data,dict) or data.get('boot_id')!=boot_id:return None
    offset=data.get('offset_rad')
    return data if isinstance(offset,(int,float)) and math.isfinite(offset) and abs(offset)<=0.5 else None


def write_pitch_level(boot_id,offset_rad,*,tilt_rad,reading_rad,directory=None):
    import json,time as _time
    if not math.isfinite(offset_rad) or abs(offset_rad)>0.5:raise ValueError(f'pitch level offset {offset_rad:.3f} rad out of range')
    _write_private(Path(directory or PANEL_GRANT_DIR)/'pitch-level.json',json.dumps(dict(boot_id=boot_id,
        offset_rad=round(offset_rad,6),tilt_rad=round(tilt_rad,6),reading_rad=round(reading_rad,6),
        set_unix=round(_time.time(),1))))


def mark_panel_test(boot_id,directory=None):
    _write_private(Path(directory or PANEL_GRANT_DIR)/'panel-test',boot_id+'\n')


def write_panel_grant(grant,directory=None):
    _write_private(Path(directory or PANEL_GRANT_DIR)/'grant.json',grant.model_dump_json())


def _write_private(path,text):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o600)
    try:os.write(fd,text.encode())
    finally:os.close(fd)
    os.replace(tmp,path)


class GrantReader:
    """Read-only root-owned tmpfs grant; no symlink, persistent restore or writes.

    The existing real-bus systemd marker is independently required. An ordinary
    operator/LAN message cannot mint or renew either prerequisite.
    """
    def __init__(self,path='/run/idcs/resident-hil-grant.json',permission='/run/idcs/real-bus-authorized'):
        self.path=Path(path);self.permission=Path(permission)

    def __call__(self):
        marker=self.permission.lstat()
        if not stat.S_ISREG(marker.st_mode) or marker.st_uid!=0 or marker.st_mode&0o137:
            raise ValueError('real-bus permission must be a protected root-owned regular file')
        for path in (self.path,):
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            try:
                meta=os.fstat(fd)
                if not stat.S_ISREG(meta.st_mode) or meta.st_uid!=0 or meta.st_mode&0o137:
                    raise ValueError('bench grant must be root-owned regular mode0600/0640')
                if meta.st_size>16384:raise ValueError('oversized bench grant/permission')
                data=os.read(fd,16385)
            finally:os.close(fd)
            if path==self.path:grant=HilGrant.model_validate_json(data)
        return grant


PANEL_FRESH_NS=100_000_000  # physical panel freshness: unchanged, strict


class HilPanelSample(RuntimeModel):
    """Physical panel evidence in Jetson receive time, never a PC override.

    The existing trusted panel link supplies its process session and advancing
    sequence; each receiver records its own time. Source age is not relabelled
    by status polls. No GPIO16 field can confer movement authority.
    """
    type:Literal['HilPanelSample']='HilPanelSample'
    panel_session:str=Field(min_length=1,max_length=80)
    sequence:int=Field(ge=0)
    received_ns:int=Field(ge=0)
    emergency:bool
    emergency_valid:bool
    auto:bool  # Legacy field name: GPIO12 FIRE CTRL master movement permission.
    auto_valid:bool
    manual:bool
    manual_valid:bool
    centred:bool
    pc_override:bool
    joystick_valid:bool

    def content_safe(self):
        """E-stop released and readable, switches readable (no freshness). pc_override (the PC panel holds
        control) is allowed since 2026-11-23: the PC and physical panels back each other up."""
        return (self.emergency_valid and self.manual_valid and (not self.manual or self.joystick_valid)
            and not self.emergency)

    def fresh(self,now_ns):
        from common import hil_timing
        return 0<=now_ns-self.received_ns<hil_timing.limits().ns('panel_fresh_ms')

    def safe(self,now_ns):
        return self.fresh(now_ns) and self.content_safe()

    def enable_ready(self,now_ns):
        """HIL enable/prepare: live safety only (link fresh, E-stop released and readable, MANUAL readable).
        User 2026-11-24: the guided startup button check confirms the switches work; nothing re-checks them
        after it (FIRE CTRL's contact is unreadable whenever its shared lamp is dark, which refused every
        enable after a passed check). Arming still needs the deliberate MANUAL/FIRE CTRL gesture."""
        return self.safe(now_ns)

    def handback(self,now_ns):
        return self.safe(now_ns) and self.joystick_valid and self.auto_valid and not self.auto and not self.manual and self.centred


def check_grant_timing(grant):
    """Refuse a grant whose bound timing limits differ from this process's configuration (or lack them)."""
    from common import hil_timing
    bound=grant.envelope.timing_limits
    if bound is None:raise ValueError('grant has no timing_limits; draft a new grant (tools/hil_grant_draft.py)')
    if {k:float(v) for k,v in bound.items()}!={k:float(v) for k,v in hil_timing.limits_dict().items()}:
        raise ValueError('grant timing limits differ from this configuration; draft a new grant')
