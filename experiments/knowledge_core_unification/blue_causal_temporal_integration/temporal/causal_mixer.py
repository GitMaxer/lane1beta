"""Bounded 64D causal readout, detached; no native decoder/lease authority.

The full-support Walsh projection avoids assigning an original coordinate to
only one low-order moment. Gate recurrence is noncommutative in event-time,
while zones within one tick are combined without imposing causal ordering.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

D=64
ROLE_NAMES=('object','relation','context','object×relation','object×context','relation×context')
METHODS=('mixed_moment','mixed_decay','gated_state','gated_input','gated_role_null','gated_role_shuffle','innovation_gated','innovation_input','directed_lag','directed_static','cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4')

@lru_cache(maxsize=32)
def role_codes(seed:int):
    rng=np.random.default_rng(seed+991)
    code=np.stack([rng.permutation(np.r_[np.ones(8),-np.ones(8)]) for _ in ROLE_NAMES])
    code=np.frombuffer(code.tobytes(),dtype=np.float64).reshape(code.shape)
    return code

@lru_cache(maxsize=32)
def polynomial(total:int):
    u=(2*np.arange(total)+1)/total-1
    p=np.stack([np.ones(total),u,1.5*u*u-.5,2.5*u**3-1.5*u]);p/=np.maximum(np.abs(p).max(1,keepdims=True),1e-12)
    return np.frombuffer(p.tobytes(),dtype=np.float64).reshape(p.shape)

def walsh(x):
    """Orthogonal FWHT across all 64 coordinates; six 64 add/sub stages."""
    a=np.asarray(x,dtype=np.float64)
    if a.shape[-1:]!=(64,) or not np.isfinite(a).all():raise ValueError('finite 64D input required')
    a=np.array(a,copy=True)
    for h in (1,2,4,8,16,32):
        q=a.reshape(*a.shape[:-1],-1,2*h)
        l=q[...,:h].copy();r=q[...,h:].copy();q[...,:h]=l+r;q[...,h:]=l-r
    return a*.125

def block_walsh4(x):
    """Orthogonal 4-group mixing; 128 add/sub per zone instead of 384.
    Every original coordinate reaches all four distinct temporal groups.
    Independent within-group coordinates are not densely mixed.
    """
    q=np.asarray(x,dtype=np.float64)
    if q.shape[-1:]!=(64,) or not np.isfinite(q).all():raise ValueError('finite 64D input required')
    z=q.reshape(*q.shape[:-1],4,16);a,b,c,d=(z[...,i,:] for i in range(4))
    p,m=a+b,a-b;n,k=c+d,c-d
    return (np.stack([p+n,m+k,p-n,m-k],axis=-2)*.5).reshape(q.shape)

@dataclass(frozen=True)
class ClockScope:
    owner:str
    input_source:str
    revision:int
    start_tick:int
    max_ticks:int
    zones:int
    def __post_init__(self):
        if not isinstance(self.owner,str) or not self.owner or not isinstance(self.input_source,str) or not self.input_source:raise ValueError('explicit owner/source')
        if any(type(x) is not int for x in (self.revision,self.start_tick,self.max_ticks,self.zones)) or self.revision<0 or self.start_tick<0 or not 1<=self.max_ticks<=32 or not 1<=self.zones<=64:
            raise ValueError('bounded physical clock scope required')

class CausalMixer:
    """Streaming arithmetic only; caller supplies actual immutable evidence.

    Physical Window remains owner of tick, dose, source and provenance. This
    object never advances execution, selects output or consumes answer labels.
    No output until finish; incomplete/duplicate/foreign frame fails closed.
    No full trace retention. Role -1 means absent or fallback.
    """
    def __init__(self,scope:ClockScope,method='gated_state',seed=719):
        if method not in METHODS:raise ValueError('method')
        self.scope=scope;self.method=method;self.seed=seed;self._code=role_codes(seed)
        self._state=np.zeros((4,16),dtype=np.float64);self._prev=np.zeros((2,16),dtype=np.float64) if method in ('directed_lag','directed_static','innovation_gated','innovation_input') else None
        self._poly=polynomial(scope.max_ticks) if method=='mixed_moment' else None
        self._cycle=(np.zeros((4,16),dtype=float) if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4') else None)
        self._count=0;self._closed=False;self._assign=0
    def add(self,*,owner:str,input_source:str,revision:int,tick:int,frame,roles):
        s=self.scope
        if self._closed or self._count>=s.max_ticks or (owner,input_source,revision)!=(s.owner,s.input_source,s.revision) or type(tick) is not int or tick!=s.start_tick+self._count+1:
            raise ValueError('foreign, stale, duplicate or wrong physical frame')
        x=np.asarray(frame,dtype=np.float64);role=np.asarray(roles)
        if x.shape!=(s.zones,64) or role.shape!=(s.zones,) or role.dtype.kind not in 'iu' or np.any((role< -1)|(role>=len(ROLE_NAMES))) or not np.isfinite(x).all():raise ValueError('bad frame/observed roles')
        z=(block_walsh4(x) if self.method.endswith('_h4') else walsh(x)).reshape(s.zones,4,16)
        if self.method in ('gated_state','gated_input','gated_role_null','gated_role_shuffle','innovation_gated','innovation_input','directed_lag','directed_static','cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4'):
            rr=role.astype(int);known=rr>=0
            # Explicit fallback/absent metadata contributes zero in this
            # channel. Null keeps observed/not-observed distinction but
            # removes role identity. Shuffle is a fixed bijection, not a
            # true null and not claimed as independent role evidence.
            if self.method=='gated_role_null':codes=np.ones((s.zones,16))
            elif self.method=='gated_role_shuffle':codes=self._code[np.array([2,4,0,5,1,3])[rr.clip(0)]]
            else:codes=self._code[rr.clip(0)]
            z[:,3]*=codes*known[:,None]
        # A physical tick is the order unit; no causal ordering imposed on
        # zone iteration. Zone IDs are kept by the caller's receipt.
        q=z.sum(0)
        if self.method=='mixed_moment':
            u=q*self._poly[:,self._count,None]
            self._state=(u.copy() if self._count==0 else self._state+u)
        elif self.method=='mixed_decay':
            self._state=np.array([1.,.72,.45,.25])[:,None]*self._state+q
        elif self.method in ('gated_state','gated_input','gated_role_null','gated_role_shuffle','innovation_gated','innovation_input'):
            # Bounded signed gate is independent of positive global scale.
            # Both causal gate and input-gate sham do identical gate work
            # and two products + one addition per output coefficient.
            a=np.ones_like(q);b=np.ones_like(q);a[1]=.72
            if self.method in ('innovation_gated','innovation_input'):
                current=q[2:].copy();q[2:]=current-self._prev;self._prev=current
            scale=np.maximum(np.abs(q[2:]).max(axis=1,keepdims=True),1e-12)
            g=.625+.25*(q[2:]/scale)
            if self.method in ('gated_input','innovation_input'):a[2:]=.625;b[2:]=g
            else:a[2:]=g
            self._state=a*self._state+b*q
        elif self.method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4'):
            # Local late-wave scalar skew circulation. Algebraic endpoint
            # term at finish cancels translation-invariant telescoping
            # components; it is NOT a claimed physical last->first event.
            self._state[0]+=q[0];self._state[1]=.72*self._state[1]+q[1];self._state[3]+=q[3]
            h=s.max_ticks//2
            if self._count>=h:
                current=q[2]
                if self._count==h:self._cycle[:]=current
                else:
                    first,prev,lo,hi=self._cycle
                    diff=current-prev
                    self._state[2]+=prev*current*(np.abs(diff) if self.method in ('cycle_abs','cycle_abs_h4') else diff)
                    self._cycle[1]=current;self._cycle[2]=np.minimum(lo,current);self._cycle[3]=np.maximum(hi,current)
        else:
            u=q[2:].copy()
            prev=self._prev if self.method=='directed_lag' else np.roll(u,2,axis=-1)
            scale=max(float(np.abs(u).max()),float(np.abs(prev).max()),1e-12)
            signed=(u*np.roll(prev,1,axis=-1)-prev*np.roll(u,1,axis=-1))/scale
            self._prev=u.copy();q[2:]=signed
            self._state=np.array([1.,.72,.65,.65])[:,None]*self._state+q
        if not np.isfinite(self._state).all():
            self._closed=True;raise ValueError('nonfinite accumulator')
        self._count+=1
    def finish(self):
        if self._closed or self._count!=self.scope.max_ticks:raise ValueError('incomplete/closed physical window')
        self._closed=True
        if self._cycle is not None:
            first,last,lo,hi=self._cycle
            if self.method!='open_skew':
                diff=first-last
                self._state[2]+=last*first*(np.abs(diff) if self.method in ('cycle_abs','cycle_abs_h4') else diff)
            width=hi-lo;self._state[2]=np.divide(self._state[2],width*width,out=np.zeros(16),where=width>1e-12)
        out=self._state.ravel().copy()/(self.scope.max_ticks*self.scope.zones)
        if not np.isfinite(out).all():raise ValueError('nonfinite final readout')
        return out
    def storage(self):
        return {'accumulator_bytes':self._state.nbytes,'previous_direction_bytes':self._prev.nbytes if self._prev is not None else 0,
                'cycle_endpoint_extrema_bytes':self._cycle.nbytes if self._cycle is not None else 0,
                'shared_role_table_bytes':self._code.nbytes,'shared_polynomial_bytes':0 if self._poly is None else self._poly.nbytes,
                'full_tape_bytes':self.scope.max_ticks*self.scope.zones*64*8,
                'provenance_buffer_included':False}


def encode(x,roles,method,seed=719):
    a=np.asarray(x);r=np.asarray(roles)
    if a.ndim!=3 or a.shape[-1]!=64 or r.shape!=a.shape[:2]:raise ValueError('shape')
    T,Z,_=a.shape;scope=ClockScope('fixture','observed',0,0,T,Z);m=CausalMixer(scope,method,seed)
    for t in range(T):m.add(owner=scope.owner,input_source=scope.input_source,revision=scope.revision,tick=t+1,frame=a[t],roles=r[t])
    return m.finish()


def work(T,Z,method):
    # arithmetic only; no allocation, role table lookup, comparison or
    # scaling of output counted. Report matched families explicitly.
    p=64*T*Z # orthogonal projection scaling
    adds=(128 if method.endswith('_h4') else 384)*T*Z+64*T*(Z-1)
    if method=='mixed_moment':return dict(family='mixed_linear',products=p+64*T,addsub=adds+64*(T-1),divides=0)
    if method=='mixed_decay':return dict(family='mixed_linear',products=p+64*T,addsub=adds+64*T,divides=0)
    p+=16*T*Z # local observed role sign
    if method in ('gated_state','gated_input','gated_role_null','gated_role_shuffle','innovation_gated','innovation_input'):
        innovation=method in ('innovation_gated','innovation_input')
        return dict(family='matched_innovation' if innovation else 'matched_gated',products=p+(128+32)*T,addsub=adds+(64+32+(32 if innovation else 0))*T,divides=32*T,gate_max_abs_values=32*T)
    if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4'):
        late=T-T//2;edges=late-(1 if method=='open_skew' else 0)
        return dict(family=('matched_cycle_h4' if method.endswith('_h4') else 'matched_cycle') if method!='open_skew' else 'open_cycle_control',products=p+16*T+32*edges+16,
                    addsub=adds+48*T+32*edges+16,divides=16,extrema_comparisons=32*max(0,late-1),
                    edge_count=edges,algebraic_closure=int(method!='open_skew'),abs_values=16*edges if method in ('cycle_abs','cycle_abs_h4') else 0)
    return dict(family='matched_directional' ,products=p+(64+64)*T,addsub=adds+(64+32)*T,divides=32*T,direction_scale_values=64*T)

def reference_batch(x,roles,method,seed=719):
    """Independent materialized arithmetic reference (no stream object)."""
    a=np.asarray(x,dtype=np.float64);r=np.asarray(roles);T,Z,_=a.shape
    z=(block_walsh4(a) if method.endswith('_h4') else walsh(a)).reshape(T,Z,4,16)
    if method not in ('mixed_moment','mixed_decay'):
        known=r>=0;rr=r.astype(int).clip(0);code=role_codes(seed)
        codes=np.ones((T,Z,16)) if method=='gated_role_null' else (code[np.array([2,4,0,5,1,3])[rr]] if method=='gated_role_shuffle' else code[rr])
        z[:,:,3]*=codes*known[:,:,None]
    q=z.sum(1);state=np.zeros((4,16));prev=np.zeros((2,16));cycle=np.zeros((4,16))
    for t in range(T):
        current=q[t].copy()
        if method=='mixed_moment':
            v=current*polynomial(T)[:,t,None];state=v.copy() if t==0 else state+v
        elif method=='mixed_decay':state=np.array([1.,.72,.45,.25])[:,None]*state+current
        elif method.startswith('gated_') or method.startswith('innovation_'):
            if method.startswith('innovation_'):
                saved=current[2:].copy();current[2:]=saved-prev;prev=saved
            a1=np.ones_like(current);b1=np.ones_like(current);a1[1]=.72
            scale=np.maximum(np.abs(current[2:]).max(axis=1,keepdims=True),1e-12);g=.625+.25*(current[2:]/scale)
            if method in ('gated_input','innovation_input'):a1[2:]=.625;b1[2:]=g
            else:a1[2:]=g
            state=a1*state+b1*current
        elif method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4'):
            state[0]+=current[0];state[1]=.72*state[1]+current[1];state[3]+=current[3]
            if t>=T//2:
                now=current[2]
                if t==T//2:cycle[:]=now
                else:
                    first,last,lo,hi=cycle;delta=now-last
                    state[2]+=last*now*(np.abs(delta) if method in ('cycle_abs','cycle_abs_h4') else delta)
                    cycle[1]=now;cycle[2]=np.minimum(lo,now);cycle[3]=np.maximum(hi,now)
        elif method in ('directed_lag','directed_static'):
            u=current[2:].copy();v=prev if method=='directed_lag' else np.roll(u,2,axis=-1)
            scale=max(float(np.abs(u).max()),float(np.abs(v).max()),1e-12)
            current[2:]=(u*np.roll(v,1,axis=-1)-v*np.roll(u,1,axis=-1))/scale;prev=u.copy()
            state=np.array([1.,.72,.65,.65])[:,None]*state+current
        else:raise ValueError('method')
    if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4'):
        first,last,lo,hi=cycle
        if method!='open_skew':
            diff=first-last;state[2]+=last*first*(np.abs(diff) if method in ('cycle_abs','cycle_abs_h4') else diff)
        width=hi-lo;state[2]=np.divide(state[2],width*width,out=np.zeros(16),where=width>1e-12)
    return state.ravel()/(T*Z)
