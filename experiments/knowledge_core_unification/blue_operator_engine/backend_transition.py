"""Opt-in causal cost selection for equivalent TensorSketch implementations.

Not semantic operator selection. One chosen backend per page batch; only
wall time observed from that executed batch updates bounded policy state.
No cached products, no target/future/oracle. Different accumulation orders
are allowed only in explicit mathematical-tolerance mode; strict mode
requires the stated fixed backend and never substitutes automatically.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict,deque
from time import perf_counter_ns
import math,random,sys
import numpy as np
from .tensor_sketch import TensorSketch
from .tensor_physical_events import ZeroGateBinarySketch

FLOAT_MODES=('dense','event','direct','fft')
BINARY_MODES=('dense','event','direct')
POLICIES=('prior','fit_width','fit_support','analytic','adaptive','shuffled')

@dataclass(frozen=True)
class BatchBudget:
    max_pages:int=8
    max_products:int=8*512*512
    max_modeled_array_scratch:int=512*1024
    max_fft_bins:int=8*257
    def __post_init__(self):
        if any(type(v)!=int or v<1 for v in (self.max_pages,self.max_products,self.max_modeled_array_scratch,self.max_fft_bins)):
            raise ValueError('positive fixed conservative batch budgets required')

@dataclass(frozen=True)
class BatchGeometry:
    kind:str
    operators:tuple[TensorSketch,...]
    budget:BatchBudget=BatchBudget()
    def __post_init__(self):
        ops=tuple(self.operators)
        if self.kind not in ('typed','native_c','physical_binary') or not ops or any(type(x)is not TensorSketch for x in ops):raise ValueError('declared numerical input kind and exact operators required')
        p,q,m=len(ops[0].left_hash),len(ops[0].right_hash),ops[0].width
        if any((len(x.left_hash),len(x.right_hash),x.width)!=(p,q,m)for x in ops):raise ValueError('homogeneous batch geometry required')
        b=self.budget;n=len(ops)
        # Worst-case upper work/array scratch bounds for every allowed mode,
        # independent of actual support or anticipated hit. FFT bins counted
        # separately (not a claim about butterfly/instruction count).
        worst_products=n*max(p*q,m*m);worst_scratch=max(16*p*q+3*m*8,(5*m-1)*8,3*m*8+3*(m//2+1)*16,3*m*8+16*min(m*m,1024))
        if n>b.max_pages or worst_products>b.max_products or worst_scratch>b.max_modeled_array_scratch or n*(m//2+1)>b.max_fft_bins:raise ValueError('conservative batch budget exceeded')
        object.__setattr__(self,'operators',ops);object.__setattr__(self,'p',p);object.__setattr__(self,'q',q);object.__setattr__(self,'width',m)
        object.__setattr__(self,'modes',BINARY_MODES if self.kind=='physical_binary'else FLOAT_MODES)
        object.__setattr__(self,'gates',tuple(ZeroGateBinarySketch(x)for x in ops)if self.kind=='physical_binary'else ())
        object.__setattr__(self,'worst_products',worst_products);object.__setattr__(self,'worst_scratch_lower_model',worst_scratch)
    @property
    def static_bytes(self):return sum(x.nbytes for x in self.operators)+sum(x.static_bytes for x in self.gates)
    def bind(self,x,y,backend):
        if backend not in self.modes:raise ValueError('backend inadmissible for this geometry')
        if self.kind=='physical_binary':
            mode='active'if backend=='event'else backend
            return tuple(op.bind(x,y,mode)for op in self.gates)
        return tuple(op.bind_fast(x,y,backend)for op in self.operators)


def prior(geom):
    # Strong established fixed no-pair-cache controls (binary zero-gated).
    if geom.kind in ('typed',):return 'direct'
    if geom.kind=='physical_binary':return 'dense'
    return 'dense'if geom.width<=64 else'direct'

def support_class(nx,ny,p,q):
    z=nx*ny
    if z==0:return 0
    ratio=z/(p*q)
    return 1 if ratio<=.05 else 2 if ratio<=.25 else 3 if ratio<=.75 else 4

def context(geom,x,y,hot):
    nx=int(np.count_nonzero(x));ny=int(np.count_nonzero(y));b=support_class(nx,ny,geom.p,geom.q)
    n=len(geom.operators);fan=1 if n==1 else 2 if n<=4 else 3
    return (geom.kind,geom.width,geom.p,geom.q,b,fan,bool(hot)),nx,ny

def levels(k):
    kind,w,p,q,b,fan,hot=k
    return (k,(kind,w,p,q,b,fan),(kind,w,b),(kind,w))

def analytic(geom,nx,ny):
    # Transparent operation-count heuristic, not measured hardware speed.
    if nx==0 or ny==0:return 'dense'if geom.kind=='physical_binary'else'direct'
    m=geom.width;hashterms=nx+ny;pairs=min(nx,m)*min(ny,m);src=nx*ny
    costs={'direct':3*src+2*hashterms,'event':3*pairs+3*hashterms,'dense':m*m+3*hashterms+m-1}
    if 'fft'in geom.modes:costs['fft']=int(6*m*max(1.,math.log2(m)))+3*hashterms
    return min(costs,key=costs.get)

@dataclass(frozen=True)
class BatchResult:
    values:tuple[np.ndarray,...]
    backend:str
    reader_ns:int
    exploratory:bool
    feature_key:tuple|None
    measured_update_key:tuple|None
    support:tuple[int,int]|None

class BackendPolicy:
    """One fixed budgeted action per call, bounded contextual EWMA state.

    Calibrated means are supplied only from disjoint FIT owners. No held
    response from an unexecuted backend enters selection. Exploration is
    at most one every `explore_every` admitted calls (no duplicate work).
    Shuffled sham attaches the genuine measured cost to another *past*
    context, rather than a fixed bijection of contexts (which is no sham).
    """
    def __init__(self,mode,fit=None,*,allow_mathematical=False,strict_backend=None,seed=0,explore_every=16,max_contexts=128,alpha=.2):
        if mode not in POLICIES or type(allow_mathematical)!=bool or type(explore_every)!=int or explore_every<2 or type(max_contexts)!=int or max_contexts<1 or not 0<alpha<=1:
            raise ValueError('valid bounded backend policy required')
        if not allow_mathematical and strict_backend is None:raise ValueError('bitwise parity mode requires the explicitly pinned backend')
        if not allow_mathematical and mode!='prior':raise ValueError('no adaptive backend substitution in bitwise parity mode')
        if strict_backend is not None and strict_backend not in FLOAT_MODES:raise ValueError('invalid fixed backend')
        self.mode=mode;self.fit={};self._best={}
        # Prior/analytic need no FIT state. Width-static retains only the tiny
        # width table; support-static retains winners, not all measurements.
        if strict_backend is None and mode in ('fit_width','fit_support','adaptive','shuffled'):
            for k,v in ({} if fit is None else fit).items():
                k=tuple(k)
                if mode=='fit_width'and len(k)!=2:continue
                if not v or not all(np.isfinite(t)and t>0 for t in v.values()):continue
                if mode in ('fit_width','fit_support'):self._best[k]=min(v,key=v.get)
                else:self.fit[k]={b:float(t)for b,t in v.items()}
        self.allow_math=allow_mathematical;self.strict=strict_backend;self.explore_every=explore_every;self.max_contexts=max_contexts;self.alpha=float(alpha)
        self._state=OrderedDict();self._rng=random.Random(seed);self._shuffle_seed=seed;self._last=None;self.calls=0;self.explorations=0;self.updates=0;self.evictions=0
        self._history={False:deque(maxlen=8),True:deque(maxlen=8)}if mode in ('adaptive','shuffled')and strict_backend is None else{}
    @property
    def contexts(self):return len(self._state)
    @property
    def memory_lower_bound(self):
        def size(m):
            n=sys.getsizeof(m)
            for k,v in m.items():
                n+=sys.getsizeof(k)+sys.getsizeof(v)
                if isinstance(v,dict):n+=sum(sys.getsizeof(t)for t in v.values())
            return n
        return dict(static_fit=size(self.fit)+size(self._best),online_state=size(self._state),history=sum(sys.getsizeof(x)for x in self._history.values()))
    def _profile(self,k,geom,*,width_only=False):
        keys=(levels(k)[-1],)if width_only else levels(k)
        for a in keys:
            pred=self.fit.get(a,{})
            if all(b in pred for b in geom.modes):return {b:pred[b]for b in geom.modes}
        # Missing fit bin: established width/binary/typed prior, others
        # pessimistic but learnable. No evaluation oracle.
        default=prior(geom);return {b:(1e4 if b==default else 2e4)for b in geom.modes}
    def _fit_best(self,k,geom,*,width_only=False):
        keys=(levels(k)[-1],)if width_only else levels(k)
        for a in keys:
            b=self._best.get(a)
            if b in geom.modes:return b
        return prior(geom)
    def _learn_state(self,k,geom):
        a=self._state.pop(k,None)
        if a is None:a=self._profile(k,geom)
        self._state[k]=a
        while len(self._state)>self.max_contexts:self._state.popitem(last=False);self.evictions+=1
        return a
    def execute(self,geom,x,y):
        if type(geom)is not BatchGeometry:raise ValueError('budgeted registered batch geometry required')
        hot=self._last is geom
        key=None;nx=ny=None;explore=False;state=None
        if self.strict is not None:b=self.strict
        elif self.mode=='prior':b=prior(geom)
        elif self.mode=='fit_width':
            b=self._best.get((geom.kind,geom.width),prior(geom));
            if b not in geom.modes:b=prior(geom)
        else:
            key,nx,ny=context(geom,x,y,hot)
            if self.mode=='analytic':b=analytic(geom,nx,ny)
            elif self.mode=='fit_support':b=self._fit_best(key,geom)
            else:
                state=self._learn_state(key,geom);b=min(state,key=state.get)
                if (self.calls+1)%self.explore_every==0 and not (geom.kind=='physical_binary'and nx*ny==0):
                    alternatives=tuple(a for a in geom.modes if a!=b)
                    if alternatives:b=self._rng.choice(alternatives);explore=True
        if b not in geom.modes:raise ValueError('pinned backend not admissible; no substitution')
        t=perf_counter_ns();values=geom.bind(x,y,b);elapsed=perf_counter_ns()-t
        update=None
        if self.strict is None and self.mode in ('adaptive','shuffled'):
            update=key
            if self.mode=='shuffled':
                # Shuffle among past contexts with same candidate menu. Do not
                # invent feedback for an unexecuted backend or future source.
                past=self._history[key[0]=='physical_binary']
                for j in range(len(past)):
                    candidate=past[(self._shuffle_seed+self.calls*3+j)%len(past)]
                    if candidate!=key:update=candidate;break
            self._history[key[0]=='physical_binary'].append(key)
            target=state if update==key else self._learn_state(update,geom)
            actual=elapsed/max(1,len(geom.operators));target[b]=(1-self.alpha)*target[b]+self.alpha*actual;self.updates+=1
        self.calls+=1;self.explorations+=int(explore);self._last=geom
        return BatchResult(values,b,elapsed,explore,key,update,None if nx is None else(nx,ny))
