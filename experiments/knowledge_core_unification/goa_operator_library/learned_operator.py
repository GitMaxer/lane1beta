"""Opt-in A11-inspired score operators and bounded operation-budget utility.

Scores are hypotheses about a declared objective, never semantic authority.
External owner must authenticate scope/version; identifiers alone prove nothing.
No production hooks, HKB mutations, or native writes.
"""
from dataclasses import dataclass
import hashlib
import math
import numpy as np


MAX_DIM=512
MAX_ROWS=4096
MAX_DESIGN_ELEMENTS=8_000_000
MAX_NUMERIC_UNITS=100_000_000

def _matrix(x, width=None):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not a.shape[0] or not a.shape[1] or a.shape[0]>MAX_ROWS or a.shape[1]>MAX_DIM or (width is not None and a.shape[1]!=width) or not np.isfinite(a).all():
        raise ValueError('invalid_matrix')
    return a


def _vector(t,n):
    a=np.asarray(t,dtype=np.float64)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('invalid_target')
    return a


def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _ridge(x,y,lam=.05):
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)


def _orth(a):return np.linalg.qr(a,mode='reduced')[0]


def _ids(ids,n):
    if len(ids)!=n or any(type(i) is not str or not i for i in ids) or len(set(ids))!=n:raise ValueError('invalid_group_ids')
    return frozenset(ids)


@dataclass(frozen=True)
class Scope:
    source:str
    chart:str
    generation:int
    objective:str
    def __post_init__(self):
        if any(type(x) is not str or not x for x in (self.source,self.chart,self.objective)) or type(self.generation)is not int or self.generation<0:raise ValueError('invalid_scope')


@dataclass(frozen=True)
class _Operator:
    family:str
    w:np.ndarray
    u:np.ndarray
    v:np.ndarray
    @property
    def payload_bytes(self):return self.w.nbytes+self.u.nbytes+self.v.nbytes
    def predict(self,x,y):return np.c_[x,y]@self.w+np.sum((x@self.u)*(y@self.v),axis=1)


def _fit(x,y,t,r,cycles,seed):
    d=x.shape[1];rng=np.random.default_rng(seed);w=np.c_[x,y];base=_ridge(w,t)
    if not r:return _Operator('linear',_freeze(base),_freeze(np.empty((d,0))),_freeze(np.empty((d,0))))
    O=_orth(rng.normal(size=(d,min(d,2*r+2))))
    res=t-w@base;Q=_orth(x.T@(res[:,None]*(y@O)))
    _,_,V=np.linalg.svd((x@Q).T@(res[:,None]*y),full_matrices=False);v=V[:r].T
    for _ in range(cycles):
        b=_ridge(np.c_[w,(x[:,:,None]*(y@v)[:,None,:]).reshape(len(x),-1)],t)
        u=_orth(b[2*d:].reshape(d,r))
        b=_ridge(np.c_[w,(y[:,:,None]*(x@u)[:,None,:]).reshape(len(x),-1)],t)
        v,R=np.linalg.qr(b[2*d:].reshape(d,r),mode='reduced');u=u@R.T;base=b[:2*d]
    return _Operator('rank'+str(r),_freeze(base),_freeze(u),_freeze(v))


def _fixed(x,y,t,r,seed):
    # Fixed independent orthogonal bilinear axes: same rank and no fewer bytes
    # than the learned candidate. Fit only coefficients, not geometry.
    d=x.shape[1];rng=np.random.default_rng(seed)
    u=_orth(rng.normal(size=(d,r)));v=_orth(rng.normal(size=(d,r)))
    b=_ridge(np.c_[x,y,(x@u)*(y@v)],t)
    return _Operator('fixed',_freeze(b[:2*d]),_freeze(u*b[2*d:]),_freeze(v))


@dataclass(frozen=True)
class _Sketch:
    w:np.ndarray
    hx:np.ndarray
    hy:np.ndarray
    sx:np.ndarray
    sy:np.ndarray
    family:str='sketch'
    @property
    def payload_bytes(self):return sum(a.nbytes for a in (self.w,self.hx,self.hy,self.sx,self.sy))
    def design(self,x,y):
        width=len(self.w)-2*x.shape[1];a=np.zeros((len(x),width));b=np.zeros_like(a)
        for i in range(x.shape[1]):
            a[:,self.hx[i]]+=self.sx[i]*x[:,i];b[:,self.hy[i]]+=self.sy[i]*y[:,i]
        return np.c_[x,y,np.fft.irfft(np.fft.rfft(a,axis=1)*np.fft.rfft(b,axis=1),n=width,axis=1)]
    def predict(self,x,y):return self.design(x,y)@self.w


def _sketch(x,y,t,r,seed):
    d=x.shape[1];width=max(1,(2*r-2)*d) # fits rank budget incl explicit int32 hash and int8 sign
    rng=np.random.default_rng(seed)
    arr=tuple(_freeze(a) for a in (rng.integers(width,size=d,dtype=np.int32),rng.integers(width,size=d,dtype=np.int32),rng.choice([-1,1],size=d).astype(np.int8),rng.choice([-1,1],size=d).astype(np.int8)))
    tmp=_Sketch(_freeze(np.zeros(2*d+width)),*arr)
    return _Sketch(_freeze(_ridge(tmp.design(x,y),t)),*arr)

def _dataset_digest(x,y,t,ids):
    h=hashlib.sha256()
    for a in (x,y,t):h.update(str(a.shape).encode());h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
    for i in ids:h.update(len(i.encode()).to_bytes(8,'big'));h.update(i.encode())
    return h.hexdigest()


@dataclass(frozen=True)
class Score:
    status:str
    family:str
    values:tuple[float,...]=()
    reason:str=''
    numeric_reserved:int=0
    execution_permitted:bool=False
    authority_write_permitted:bool=False


class _Sealed:
    def __setattr__(self,name,value):
        if getattr(self,'_sealed',False):raise AttributeError('fit_is_frozen')
        object.__setattr__(self,name,value)


class LearnedOperator(_Sealed):
    """Immutable arrays, fit/CAL receipts, separate prospective held group IDs.

    Selection threshold uses an empirical paired CAL loss advantage (>10%
    and >2 standard errors). It is not a statistical guarantee under shift.
    """
    def __init__(self,scope,fit,cal,fit_ids,cal_ids,*,rank=2,cycles=6,seed=271):
        if type(scope)is not Scope or type(rank)is not int or not 1<=rank<=8 or type(cycles)is not int or not 1<=cycles<=16 or type(seed)is not int:raise ValueError('invalid_fit_config')
        x,y,t=fit;x=_matrix(x);d=x.shape[1];y=_matrix(y,d);t=_vector(t,len(x))
        a,b,z=cal;a=_matrix(a,d);b=_matrix(b,d);z=_vector(z,len(a))
        if len(y)!=len(x) or len(b)!=len(a) or d<rank or len(x)<max(32,4*d) or len(a)<32:raise ValueError('insufficient_independent_fit_cal')
        fids=_ids(fit_ids,len(x));cids=_ids(cal_ids,len(a))
        if fids&cids:raise ValueError('fit_cal_overlap')
        if max(len(x)*(2*d+d*rank), (2*d+d*rank)**2)>MAX_DESIGN_ELEMENTS:raise ValueError('fit_workspace_cap')
        self._scope=scope;self._ids=fids|cids;self._width=d
        self._fit_digest=_dataset_digest(x,y,t,fit_ids);self._cal_digest=_dataset_digest(a,b,z,cal_ids)
        self._linear=_fit(x,y,t,0,cycles,seed);self._fixed=_fixed(x,y,t,rank,seed)
        self._learned=_fit(x,y,t,rank,cycles,seed)
        self._sketch=_sketch(x,y,t,rank,seed+1) if rank>=2 else self._fixed
        self._limits=_freeze(np.maximum(np.max(np.abs(np.c_[x,y]),axis=0),np.max(np.abs(np.c_[a,b]),axis=0))*1.5)
        self._norm_limit=float(max(np.linalg.norm(np.c_[x,y],axis=1).max(),np.linalg.norm(np.c_[a,b],axis=1).max())*1.35)
        loss={m.family:(m.predict(a,b)-z)**2 for m in (self._linear,self._fixed,self._sketch,self._learned)}
        self._cal_loss=tuple((k,float(v.mean())) for k,v in loss.items())
        def wins(challenger,base):
            v=loss[base.family]-loss[challenger.family];n=len(v)
            return v.mean()>max(.1*loss[base.family].mean(),2*v.std(ddof=1)/np.sqrt(n),1e-12)
        self._selected=self._linear
        if wins(self._fixed,self._linear):self._selected=self._fixed
        if wins(self._sketch,self._linear) and (self._selected is self._linear or wins(self._sketch,self._selected)):self._selected=self._sketch
        if all(wins(self._learned,m) for m in (self._linear,self._fixed,self._sketch)):self._selected=self._learned
        if not all(np.isfinite(v).all() for v in loss.values()):raise ValueError('nonfinite_fit')
        self._sealed=True
    @property
    def receipt(self):
        return {'scope':self._scope,'fit_sha256':self._fit_digest,'cal_sha256':self._cal_digest,'cal_mse':self._cal_loss,'selected':self._selected.family,'payload_bytes':self._selected.payload_bytes,'baseline_payload_bytes':self._fixed.payload_bytes,'sketch_payload_bytes':self._sketch.payload_bytes,'model_payload_bytes':sum(m.payload_bytes for m in {id(m):m for m in (self._linear,self._fixed,self._sketch,self._learned)}.values()),'envelope_bytes':self._limits.nbytes+8,'training_group_count':len(self._ids),'group_id_utf8_bytes':sum(len(i.encode())+8 for i in self._ids)}
    def score(self,scope,x,y,*,held_ids,budget=None,objective_kind='candidate_ranking'):
        if type(scope)is not Scope or scope!=self._scope:return Score('refused','none',reason='stale_or_wrong_scope')
        if objective_kind!='candidate_ranking':return Score('refused','none',reason='exact_semantics_protected')
        if type(budget)is not int or not 0<=budget<=MAX_NUMERIC_UNITS:return Score('refused','none',reason='explicit_numeric_budget_required')
        try:
            x=_matrix(x,self._width);y=_matrix(y,self._width);ids=_ids(held_ids,len(x))
            if len(y)!=len(x) or ids&self._ids:raise ValueError('held_overlap_or_shape')
            d=self._width;m=self._selected
            # Declared work proxy: includes envelope, dense projections, sketch FFT proxy. Not wall time or ATP.
            units=len(x)*(12*d+(16*(len(m.w)-2*d)*(math.ceil(math.log2(max(2,len(m.w)-2*d)))+1) if type(m)is _Sketch else 4*d*m.u.shape[1]))
            if units>budget:return Score('deferred','none',reason='numeric_budget')
            a=np.c_[x,y]
            if np.any(np.abs(a)>self._limits) or np.any(np.linalg.norm(a,axis=1)>self._norm_limit):return Score('refused','none',reason='observable_shift')
            p=self._selected.predict(x,y)
            if not np.isfinite(p).all():raise ValueError('nonfinite_score')
        except (ValueError,TypeError,OverflowError):return Score('refused','none',reason='invalid_query')
        return Score('candidate_only',self._selected.family,tuple(map(float,p)),reason='calibrated_empirical_not_authority',numeric_reserved=units)


@dataclass(frozen=True)
class BudgetDecision:
    status:str
    operation:str
    extra:int
    reason:str
    execution_permitted:bool=False
    authority_write_permitted:bool=False


class AdaptiveUtility(_Sealed):
    """Paired observed improvement model for one *unchanged* operation.

    Learns only whether optional extra work is worth its stated cost; cannot
    choose a different semantic operation, authorize write, or borrow budget.
    """
    def __init__(self,scope,operation,fit,cal,fit_ids,cal_ids,*,base_cost,extra_cost,price):
        if type(scope)is not Scope or type(operation)is not str or not operation or any(type(v)is not int or v<1 for v in (base_cost,extra_cost)) or not np.isfinite(price) or price<0:raise ValueError('invalid_utility_config')
        x,t=fit;x=_matrix(x);t=_vector(t,len(x));a,z=cal;a=_matrix(a,x.shape[1]);z=_vector(z,len(a));f=_ids(fit_ids,len(x));c=_ids(cal_ids,len(a))
        if f&c or len(x)<32 or len(a)<32:raise ValueError('utility_split')
        self.scope=scope;self.operation=operation;self.base_cost=base_cost;self.extra_cost=extra_cost;self._ids=f|c
        self._w=_freeze(_ridge(np.c_[np.ones(len(x)),x],t));p=np.c_[np.ones(len(a)),a]@self._w
        self._cost=float(price)*extra_cost;self._margin=float(np.quantile(np.abs(z-p),.9));self._max=_freeze(np.maximum(np.abs(x).max(axis=0),np.abs(a).max(axis=0))*1.5)
        take=p>self._cost+self._margin;gain=np.where(take,z-self._cost,0.);self._enabled=bool(gain.mean()>max(2*gain.std(ddof=1)/np.sqrt(len(gain)),1e-12));self._digests=(_dataset_digest(x,x,t,fit_ids),_dataset_digest(a,a,z,cal_ids))
        self._sealed=True
    def decide(self,scope,operation,x,*,held_id,budget,protected=False):
        def out(status,extra,reason):return BudgetDecision(status,self.operation,extra,reason)
        if type(scope)is not Scope or scope!=self.scope or operation!=self.operation:return out('refused',0,'stale_or_semantics_changed')
        if type(budget)is not int or not self.base_cost<=budget<=MAX_NUMERIC_UNITS or type(protected)is not bool or type(held_id)is not str or not held_id or held_id in self._ids:return out('refused',0,'invalid_budget_or_split')
        if protected or budget<self.base_cost+self.extra_cost or not self._enabled:return out('base_only',0,'protected_budget_or_cal')
        try:a=_matrix(np.asarray(x)[None,:],len(self._w)-1)
        except (ValueError,TypeError):return out('base_only',0,'invalid_features')
        if np.any(np.abs(a)>self._max):return out('base_only',0,'observable_shift')
        p=(np.c_[np.ones(1),a]@self._w).item()
        return out('candidate_only',self.extra_cost,'calibrated_utility') if np.isfinite(p) and p>self._cost+self._margin else out('base_only',0,'no_advantage')


@dataclass(frozen=True,slots=True)
class LearnedScoreCall:
    operator:LearnedOperator
    scope:Scope
    x:object
    y:object
    held_ids:tuple[str,...]
    budget:int
    objective_kind:str='candidate_ranking'


@dataclass(frozen=True,slots=True)
class UtilityCall:
    utility:AdaptiveUtility
    scope:Scope
    operation:str
    x:object
    held_id:str
    budget:int
    protected:bool=False


def dispatch_learned(call):
    """Explicit typed adapter for unified dispatcher; no automatic substitution."""
    if type(call)is LearnedScoreCall and type(call.operator)is LearnedOperator and type(call.held_ids)is tuple:
        return call.operator.score(call.scope,call.x,call.y,held_ids=call.held_ids,budget=call.budget,objective_kind=call.objective_kind)
    if type(call)is UtilityCall and type(call.utility)is AdaptiveUtility:
        return call.utility.decide(call.scope,call.operation,call.x,held_id=call.held_id,budget=call.budget,protected=call.protected)
    return Score('refused','none',reason='explicit_learned_call_required')
