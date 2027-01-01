"""Pure prospective exact native ThetaClock gate model; no runtime effect."""
from dataclasses import dataclass
import math
from native_flat_scope import require
from ziwago.memory.dual_hippocampus import ThetaClock

@dataclass(frozen=True)
class ClockState:
    mode:str;steps:float;freq:float;dt:float;t:float;index:int;last:float;spent:bool
def capture(clock):
    require(type(clock)is ThetaClock,'actual exact native theta clock')
    z=ClockState(clock.mode,clock.cycle_steps,clock.freq_hz,clock.dt,clock.t,clock._token_index,clock._last_phase_sign,clock._retrieved_in_cycle)
    require(z.mode in ('token','baseline','fast')and all(math.isfinite(x)for x in(z.steps,z.freq,z.dt,z.t,z.last))and z.steps>0 and z.freq>0 and z.dt>0 and type(z.index)is int and z.index>=0 and type(z.spent)is bool,'bounded exact native theta clock state')
    return z
def step(z,event,spend):
    require(type(z)is ClockState and type(event)is bool and type(spend)is bool,'explicit physical event and hypothetical spend')
    if z.mode=='token':
        i=z.index+int(event);t=z.t;frac=(i%z.steps)/z.steps;theta=math.sin(2.0*math.pi*frac)
    else:
        i=z.index;t=z.t+z.dt;theta=math.sin((2.0*math.pi*z.freq*1e-3)*t)
    used=False if theta>0 and z.last<=0 else z.spent
    allowed=theta<=0 and not used
    return ClockState(z.mode,z.steps,z.freq,z.dt,t,i,theta,used or(allowed and spend)),allowed

def forecast(clock,events,spend_allowed):
    require(type(events)is tuple and 0<len(events)<=4096 and all(type(x)is bool for x in events)and type(spend_allowed)is bool,'bounded explicit physical schedule')
    root=capture(clock);z=root;rows=[]
    for i,ev in enumerate(events):
        z,allowed=step(z,ev,spend_allowed);rows.append((i,allowed,z))
    require(capture(clock)==root,'nonmutating exact clock forecast')
    return rows

def minimal_neutral(clock,cap,query_event=True):
    require(type(cap)is int and 0<=cap<=256 and type(query_event)is bool,'explicit neutral budget')
    root=capture(clock);z=root
    for i in range(cap+1):
        _,allowed=step(z,query_event,False)
        if allowed:return i
        z,_=step(z,True,True)
    return None
