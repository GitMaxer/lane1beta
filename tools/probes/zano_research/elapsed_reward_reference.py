"""Detached explicit-timestamp proposal for the #26 delayed global reward law.

A caller attests actual observed exposure frame ticks, times and gain shares.
This is arithmetic only: no owner, source authenticity, chemistry call, queue
write, eligibility mutation, local weight credit, ATP settlement or executor.
The historical 1 ms frame-index law is reproduced where timestamps agree;
irregular but observed physical time is not inferred from a tick number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

_MAX_TICK=(1 << 63)-1
_MAX_TIME=float(1 << 53)
_MAX_FRAMES=1024
_MAX_ZONES=256
_MAX_ENTRIES=16384
_MAX_AGE=512.
_PEAK=64.
_DIGEST=re.compile(r"[0-9a-f]{64}\Z")


def _number(v,name,lo,hi):
    if type(v) not in (int,float):
        raise ValueError(f"invalid {name}")
    try:
        f=float(v)
    except OverflowError as exc:
        raise ValueError(f"invalid {name}") from exc
    if (not math.isfinite(f) or not lo<=v<=hi or
            (type(v) is int and int(f)!=v)):
        raise ValueError(f"invalid {name}")
    return f


def _tick(v):
    if type(v) is not int or not 1<=v<=_MAX_TICK:
        raise ValueError("invalid observed physical tick")
    return v


def _kernel(age):
    u=age/_PEAK
    return u*math.exp(1.-u)


@dataclass(frozen=True)
class ExposureFrame:
    tick: int
    time_ms: float
    # In actual observed per-frame active-zone order; absent zone != positive.
    zone_gains: tuple[tuple[int,float], ...]


@dataclass(frozen=True)
class DelayedRewardProposal:
    source_receipt_sha256: str
    exposure_tick: int
    reward_tick: int
    delay_ms: float
    terminal_trace: float
    effective_rpe: float
    priority_before: float
    priority_after: float
    elapsed_frame_ms: tuple[float,...]
    eligible_frames: int
    expired_positive_frames: int
    frame_count: int
    execution_permitted: bool=field(default=False,init=False)


def propose(frames,*,source_receipt_sha256,n_zones,reward_tick,reward_time_ms,
            rpe,priority_before):
    """Propose historical gamma-kernel global reward/queue priority, no write.

    Complete contiguous exposure tick inventory is mandatory, including known
    zero-gain frames; callers may not omit or infer time/gain. Reward time and
    tick must be separately supplied actual observations. The gap between
    exposure and reward is not simulated or interpolated. The source receipt
    is a caller-attested label, not a proof of native owner/provenance.
    """
    if type(source_receipt_sha256) is not str or _DIGEST.fullmatch(source_receipt_sha256) is None:
        raise ValueError("missing observed source receipt")
    if type(n_zones) is not int or not 1<=n_zones<=_MAX_ZONES:
        raise ValueError("invalid zone inventory")
    if type(frames) is not tuple or not 1<=len(frames)<=_MAX_FRAMES:
        raise ValueError("missing or over-budget observed frames")
    reward_tick=_tick(reward_tick)
    reward_time=_number(reward_time_ms,"reward time",0.,_MAX_TIME)
    rpe=_number(rpe,"signed reward",-1.,1.)
    priority=_number(priority_before,"prior priority",0.,float.fromhex("0x1.fffffffffffffp1023"))
    # Reconstruct the historical zone-first summation order from actual
    # frame/zone order; this is important for exact ordinary 1 ms parity.
    zones={}; times=[]; previous_tick=None; previous_time=None; entries=0
    for offset,frame in enumerate(frames):
        if type(frame) is not ExposureFrame or type(frame.zone_gains) is not tuple:
            raise ValueError("invalid explicit frame")
        tick=_tick(frame.tick)
        time=_number(frame.time_ms,"observed frame time",0.,_MAX_TIME)
        if previous_tick is not None and (tick!=previous_tick+1 or time<=previous_time):
            raise ValueError("duplicate, gap or unordered exposure frame")
        if len(frame.zone_gains)>n_zones:
            raise ValueError("zone inventory exceeds observed geometry")
        entries+=len(frame.zone_gains)
        if entries>_MAX_ENTRIES:
            raise ValueError("exposure gain budget")
        seen=set()
        for item in frame.zone_gains:
            if type(item) is not tuple or len(item)!=2:
                raise ValueError("missing explicit zone gain")
            zone,gain=item
            if type(zone) is not int or not 0<=zone<n_zones or zone in seen:
                raise ValueError("invalid or duplicate frame zone")
            seen.add(zone)
            if type(gain) is not float or not math.isfinite(gain) or not 0.<gain<=1.:
                raise ValueError("invalid captured positive gain")
            zones.setdefault(zone,{})[offset]=gain
        previous_tick=tick;previous_time=time;times.append(time)
    age=reward_time-times[-1]
    if reward_tick<=previous_tick or not 0.<age<=_MAX_AGE:
        raise ValueError("reward must follow last observed exposure within 512 ms")
    gains={}
    for offsets in zones.values():
        for offset,gain in offsets.items():
            gains[offset]=gains.get(offset,0.)+gain
    elapsed=tuple(reward_time-t for t in times)
    weighted=0.; eligible=expired=0
    for offset,gain in gains.items():
        dt=elapsed[offset]
        if not 0.<dt<=_MAX_AGE:
            expired+=1
            continue
        # Preserve the source multiplication order (gain * ratio * exp).
        u=dt/_PEAK
        weighted+=min(1.,gain)*u*math.exp(1.-u)
        eligible+=1
    if weighted<=0. or not math.isfinite(weighted):
        raise ValueError("expired or absent observed reward eligibility")
    effective=rpe*weighted/len(frames)
    after=priority*(1.+.5*effective)
    if not math.isfinite(after) or after<0.:
        raise ValueError("unrepresentable proposed priority")
    return DelayedRewardProposal(source_receipt_sha256,previous_tick,reward_tick,
                                 age,_kernel(age),effective,priority,after,
                                 elapsed,eligible,expired,len(frames))
