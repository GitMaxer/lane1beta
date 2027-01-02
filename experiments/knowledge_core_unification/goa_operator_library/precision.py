"""A18-inspired, conservative CPU numeric rank with bounded precision fallback.

Numeric intervals are NOT source/factual confidence. Inputs must be current-
qualified by the caller; this module never asserts that qualification.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np

MAX_DIM=512
MAX_CANDIDATES=4096
MAX_WORK=100_000_000

@dataclass(frozen=True)
class NumericBudget:
    units:int
    def __post_init__(self):
        if type(self.units)is not int or not 0<=self.units<=MAX_WORK:raise ValueError("bounded numeric units required")

@dataclass(frozen=True)
class Interval:
    identity:str
    lower:float
    upper:float
    precision:str

@dataclass(frozen=True)
class NumericRank:
    request_pin:str
    status:str
    winner:str|None
    possible:tuple[str,...]
    intervals:tuple[Interval,...]
    work:int
    fp32_scores:int=0
    fp64_scores:int=0
    execution_permitted:bool=False
    write_permitted:bool=False
    factual_match_verified:bool=False

@dataclass(frozen=True)
class NumericVerification:
    ok:bool
    reason:str
    work:int

def _validate(q,keys,identities,pin):
    if type(pin)is not str or not pin or type(identities)is not tuple or not 1<=len(identities)<=MAX_CANDIDATES or len(set(identities))!=len(identities) or any(type(v)is not str or not v for v in identities):
        raise ValueError("explicit numeric candidate inventory and pin")
    q=np.asarray(q,dtype=np.float64);k=np.asarray(keys,dtype=np.float64)
    if q.ndim!=1 or not 1<=len(q)<=MAX_DIM or k.shape!=(len(identities),len(q)) or not np.isfinite(q).all() or not np.isfinite(k).all():raise ValueError("bounded finite numeric inventory")
    return q,k

def _gamma(n,u):
    return n*u/(1-n*u)

def _pass(q,k,ids,dtype):
    """Ordinary NumPy CPU arithmetic, no TF32/reduced accumulation.
    Bound cast/multiply/sum via gamma and outward-rounded FP64 magnitude
    bound. Non-normal input casts/products and overflow refuse this pass.
    """
    info=np.finfo(dtype);u=info.eps/2;d=len(q)
    with np.errstate(over="ignore",under="ignore",invalid="ignore"):
        a=q.astype(dtype);b=k.astype(dtype)
        if not np.isfinite(a).all() or not np.isfinite(b).all():return None
        if np.any((q!=0)&(np.abs(a)<info.tiny)) or np.any((k!=0)&(np.abs(b)<info.tiny)):return None
        p=b*a
        if not np.isfinite(p).all() or np.any((b!=0)&(a!=0)&(np.abs(p)<info.tiny)):return None
        s=np.sum(p,axis=1,dtype=dtype).astype(np.float64)
        # Use generous absolute-underflow term for cancellation/subnormal
        # partial sums; reject nonfinite/near-overflow magnitude.
        mag=np.sum(np.abs(k)*np.abs(q),axis=1,dtype=np.float64)
        mag=np.nextafter(mag*(1+_gamma(2*d+8,np.finfo(np.float64).eps/2))+np.finfo(np.float64).tiny*(4*d+8),np.inf)
        if not np.isfinite(s).all() or not np.isfinite(mag).all() or np.any(mag>info.max/8):return None
        err=np.nextafter(mag*_gamma(2*d+8,u)+info.tiny*(4*d+8),np.inf)
        lo=np.nextafter(s-err,-np.inf);hi=np.nextafter(s+err,np.inf)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():return None
    return tuple(Interval(i,float(l),float(h),np.dtype(dtype).name)for i,l,h in zip(ids,lo,hi,strict=True))

def _possible(intervals,minimum=False):
    if not intervals:return ()
    if minimum:
        best=min(x.upper for x in intervals)
        return tuple(x.identity for x in intervals if x.lower<=best)
    best=max(x.lower for x in intervals)
    return tuple(x.identity for x in intervals if x.upper>=best)

def interval_rank(intervals,*,request_pin,minimum=False)->NumericRank:
    """Rank caller-supplied bounded score intervals, no provenance promotion."""
    if type(request_pin)is not str or not request_pin or type(minimum)is not bool or type(intervals)is not tuple or not 1<=len(intervals)<=MAX_CANDIDATES or any(type(x)is not Interval or type(x.identity)is not str or not x.identity or not math.isfinite(x.lower)or not math.isfinite(x.upper)or x.lower>x.upper for x in intervals)or len({x.identity for x in intervals})!=len(intervals):raise ValueError("valid scoped interval inventory required")
    p=_possible(intervals,minimum)
    return NumericRank(request_pin,"unique_numeric_candidate" if len(p)==1 else "ambiguous_numeric_candidates",p[0]if len(p)==1 else None,p,intervals,2*len(intervals))

def adaptive_dot_rank(q,keys,identities,*,request_pin,budget:NumericBudget,mode="fp64")->NumericRank:
    """CPU conditional numeric rank; FP64 is deliberate default (A18).
    Adaptive FP32 only on explicit request; re-evaluate surviving candidates
    in FP64. No default CPU speed claim, exact tie remains unresolved.
    Logical units reserve element casts/products/sums/bounds, not device energy.
    """
    if type(budget)is not NumericBudget or mode not in ("fp64","adaptive"):raise ValueError("explicit precision mode/budget")
    q,k=_validate(q,keys,identities,request_pin);work=0;f32=f64=0;last=()
    def out(status,possible=(),winner=None):
        return NumericRank(request_pin,status,winner,possible,last,work,f32,f64)
    def run(ids,indices,dtype):
        nonlocal work,f32,f64
        fee=len(ids)*(12*len(q)+12)+2*len(q)
        if work+fee>budget.units:return None,"deferred_precision_budget"
        work+=fee
        if dtype is np.float32:f32+=len(ids)
        else:f64+=len(ids)
        r=_pass(q,k[indices],ids,dtype)
        return r,"numeric_model_unqualified"if r is None else"ok"
    survivors=identities;idx=list(range(len(identities)))
    if mode=="adaptive":
        r,why=run(survivors,idx,np.float32)
        if why=="deferred_precision_budget":return out(why,survivors)
        if r is not None:
            last=r;survivors=_possible(r)
            if len(survivors)==1:return out("unique_numeric_candidate",survivors,survivors[0])
            pos={x:i for i,x in enumerate(identities)};idx=[pos[x]for x in survivors]
    r,why=run(survivors,idx,np.float64)
    if r is None:return out(why,survivors)
    # Preserve all earlier excluded intervals, replacing only recomputed ones.
    updated={x.identity:x for x in last};updated.update({x.identity:x for x in r})
    last=tuple(updated[x]for x in identities)
    p=_possible(last)
    return out("unique_numeric_candidate"if len(p)==1 else"ambiguous_numeric_candidates",p,p[0]if len(p)==1 else None)

def verify_dot_rank(q,keys,identities,result:NumericRank,*,request_pin,budget:NumericBudget)->NumericVerification:
    """Independent exact rational witness for supplied binary64 values.
    Separate logical work cap; no claim that rational bit-cost equals work.
    """
    q,k=_validate(q,keys,identities,request_pin)
    if type(result)is not NumericRank or result.request_pin!=request_pin or result.execution_permitted or result.write_permitted or result.factual_match_verified:return NumericVerification(False,"wrong_receipt",0)
    if type(result.intervals)is not tuple or type(result.possible)is not tuple or len(set(result.possible))!=len(result.possible) or any(v not in identities for v in result.possible)or any(type(x)is not Interval or x.identity not in identities or not math.isfinite(x.lower)or not math.isfinite(x.upper)or x.lower>x.upper for x in result.intervals)or len({x.identity for x in result.intervals})!=len(result.intervals):return NumericVerification(False,"malformed_numeric_receipt",0)
    fee=len(identities)*(2*len(q)+3)+len(q)
    if type(budget)is not NumericBudget or fee>budget.units:return NumericVerification(False,"verification_cap",0)
    qx=tuple(Fraction.from_float(float(v))for v in q)
    truth={a:sum((x*Fraction.from_float(float(y))for x,y in zip(qx,row,strict=True)),Fraction(0))for a,row in zip(identities,k,strict=True)}
    if any(x.identity not in truth or not Fraction.from_float(x.lower)<=truth[x.identity]<=Fraction.from_float(x.upper)for x in result.intervals):return NumericVerification(False,"interval_violation",fee)
    best=max(truth.values());maxima={a for a,v in truth.items()if v==best}
    if not maxima<=set(result.possible):return NumericVerification(False,"excluded_exact_maximum",fee)
    if result.winner is not None and (result.status!="unique_numeric_candidate"or maxima!={result.winner}or set(result.possible)!={result.winner}or len(result.intervals)!=len(identities)):return NumericVerification(False,"false_unique_numeric_winner",fee)
    if result.status=="unique_numeric_candidate"and result.winner is None:return NumericVerification(False,"missing_winner",fee)
    return NumericVerification(True,"numeric_only_exact_reference",fee)
