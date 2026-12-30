"""Explicit diagnostic clock-domain recall lease; no native authority."""
from dataclasses import dataclass
import math,re
from theta_budget import capture
from native_flat_scope import require
HEX=re.compile(r'[a-f0-9]{64}\Z')
@dataclass(frozen=True,eq=False)
class RecallLease:
    owner:object;scope:object;clock:object;source_sha:str;tick:int;token_index:int;theta_t:float;clock_config:tuple
    ids:tuple;scores:tuple;physical_cap:int
def issue(owner,scope,source_sha,clock,tick,ids,scores,physical_cap):
    z=capture(clock)
    require(owner is not None and scope is not None and type(source_sha)is str and HEX.fullmatch(source_sha)and type(tick)is int and tick>=0,'exact external live-source receipt')
    require(type(ids)is tuple and 0<len(ids)<=64 and all(type(i)is int and i>=0 for i in ids)and len(set(ids))==len(ids)and type(scores)is tuple and len(scores)==len(ids)and all(type(x)in(int,float)and math.isfinite(x)and x>=0 for x in scores),'existing actual recall identities/scores')
    require(type(physical_cap)is int and 1<=physical_cap<=4096,'bounded explicit physical expiry')
    return RecallLease(owner,scope,clock,source_sha,tick,z.index,z.t,(z.mode,z.steps,z.freq,z.dt),ids,scores,physical_cap)
def current(lease,owner,scope,source_sha,clock,tick):
    if type(lease)is not RecallLease or lease.owner is not owner or lease.scope is not scope or lease.clock is not clock or lease.source_sha!=source_sha:return False
    if type(tick)is not int or tick<lease.tick:return False
    z=capture(clock);config=(z.mode,z.steps,z.freq,z.dt)
    if config!=lease.clock_config or z.index<lease.token_index or z.t<lease.theta_t:return False
    physical=tick-lease.tick
    domain=z.index-lease.token_index if z.mode=='token'else physical
    return physical<lease.physical_cap and domain<z.steps
def legacy(lease,clock,tick):
    z=capture(clock)
    return 0<=tick-lease.tick<z.steps
