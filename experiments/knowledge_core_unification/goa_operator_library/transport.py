"""A08/A13-inspired conditional partial orthogonal transport.

Uses only supplied correspondence rows, never invents anchors or reads HKB.
For any coefficient vector c and any orthogonal R with ||X_i R - Y_i||<=eps_i:
 |<qR,y> - <cY,y>| <= (||q-cX|| + sum |c_i| eps_i) ||y||.
The coefficients may be approximate; exact rational residuals and outward
norms give a conservative interval for binary64 supplied values. It is not
proof that R, correspondence or error bounds are empirically valid.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from .precision import Interval,interval_rank,NumericBudget

MAX_ANCHORS=64
MAX_DIM=512
MAX_CANDIDATES=4096

@dataclass(frozen=True)
class Correspondence:
    identity:str
    source:tuple[float,...]
    target:tuple[float,...]
    error_radius:float
    source_pin:str
    target_pin:str

@dataclass(frozen=True)
class TransportResult:
    request_pin:str
    status:str
    witness_ids:tuple[str,...]
    coefficients:tuple[float,...]
    intervals:tuple[Interval,...]
    winner:str|None
    possible:tuple[str,...]
    work:int
    execution_permitted:bool=False
    write_permitted:bool=False
    factual_match_verified:bool=False

def _f(x):return Fraction.from_float(float(x))
def _sqrt_up(v):
    if v<0:raise ValueError("negative squared norm")
    if v==0:return Fraction(0)
    try:x=math.sqrt(float(v))
    except OverflowError:raise ValueError("numeric range")
    if not math.isfinite(x):raise ValueError("numeric range")
    # float(v) underflow may round to zero despite exact positive fraction.
    if x==0:x=math.nextafter(0.0,math.inf)
    # A finite bounded input is required; very extreme values refused.
    if _f(x)*_f(x)<v:
        x=math.nextafter(x,math.inf)
        if not math.isfinite(x) or _f(x)*_f(x)<v:raise ValueError("sqrt enclosure unavailable")
    return _f(x)

def _outward(x,upper):
    try:v=float(x)
    except OverflowError:raise ValueError("numeric range")
    if not math.isfinite(v):raise ValueError("numeric range")
    if (upper and _f(v)<x)or(not upper and _f(v)>x):v=math.nextafter(v,math.inf if upper else -math.inf)
    if not math.isfinite(v):raise ValueError("numeric range")
    return v

def _input(rows,q,keys,identities,pin):
    if type(pin)is not str or not pin or type(rows)is not tuple or not 1<=len(rows)<=MAX_ANCHORS or any(type(r)is not Correspondence for r in rows)or len({r.identity for r in rows})!=len(rows):raise ValueError("bounded explicit correspondence rows")
    if any(type(r.identity)is not str or not r.identity or type(r.source_pin)is not str or not r.source_pin or type(r.target_pin)is not str or not r.target_pin or type(r.source)is not tuple or type(r.target)is not tuple or not math.isfinite(r.error_radius)or r.error_radius<0 for r in rows):raise ValueError("explicit correspondence pins and radii")
    if type(identities)is not tuple or not 1<=len(identities)<=MAX_CANDIDATES or len(set(identities))!=len(identities)or any(type(x)is not str or not x for x in identities):raise ValueError("bounded candidate inventory")
    x=np.asarray([r.source for r in rows],dtype=np.float64);y=np.asarray([r.target for r in rows],dtype=np.float64)
    q=np.asarray(q,dtype=np.float64);k=np.asarray(keys,dtype=np.float64)
    if q.ndim!=1 or not 1<=len(q)<=MAX_DIM or x.shape!=(len(rows),len(q))or y.shape!=x.shape or k.shape!=(len(identities),len(q))or any(not np.isfinite(a).all() for a in (x,y,q,k)):raise ValueError("finite same-dimensional transport inventory")
    if any(np.abs(a).max()>1e6 for a in (x,y,q,k))or any(r.error_radius>1e6 for r in rows):raise ValueError("bounded numeric range")
    return x,y,q,k

def _exact_intervals(rows,q,k,ids,c):
    """Exact Fractions for the supplied binary64 tuple; geometric premise conditional."""
    cc=tuple(_f(z)for z in c);d=len(q)
    r=tuple(_f(q[j])-sum((a*_f(w.source[j])for a,w in zip(cc,rows,strict=True)),Fraction(0))for j in range(d))
    res=_sqrt_up(sum((a*a for a in r),Fraction(0)))
    eps=sum((abs(a)*_f(w.error_radius)for a,w in zip(cc,rows,strict=True)),Fraction(0))
    cy=tuple(sum((a*_f(w.target[j])for a,w in zip(cc,rows,strict=True)),Fraction(0))for j in range(d))
    out=[]
    for identity,key in zip(ids,k,strict=True):
        kk=tuple(_f(z)for z in key)
        center=sum((a*b for a,b in zip(cy,kk,strict=True)),Fraction(0))
        radius=(res+eps)*_sqrt_up(sum((a*a for a in kk),Fraction(0)))
        out.append(Interval(identity,_outward(center-radius,False),_outward(center+radius,True),"conditional_binary64_rational"))
    return tuple(out)

def _fee(n,d,k):return 8*n*d+8*k*d+10*n+12*k+8*d

def bounded_transport(rows,q,keys,identities,*,request_pin,budget:NumericBudget,max_witnesses:int)->TransportResult:
    """Fixed explicit witness inventory; reserve least-squares and interval cost.

    For subspace coverage choose actual rows upstream; this operator does no
    acquisition. It refuses excess rows instead of silently truncating.
    """
    if type(budget)is not NumericBudget or type(max_witnesses)is not int or not 1<=max_witnesses<=MAX_ANCHORS:raise ValueError("bounded witness/numeric budget")
    x,y,q,k=_input(rows,q,keys,identities,request_pin);ids=tuple(r.identity for r in rows);work=0
    def out(status,coeff=(),intervals=(),winner=None,possible=identities):
        return TransportResult(request_pin,status,ids,coeff,intervals,winner,possible,work)
    if len(rows)>max_witnesses:return out("deferred_witness_budget")
    n,d=x.shape
    # Declared conservative shape reservation for local SVD solve, not CPU
    # instructions/time. Exact fraction bit complexity separately not modeled.
    reservation=16*max(n,d)*min(n,d)**2+_fee(n,d,len(k))+2*len(k)
    if reservation>budget.units:return out("deferred_numeric_budget")
    work=reservation
    try:
        c=np.linalg.lstsq(x.T,q,rcond=None)[0]
        if not np.isfinite(c).all()or np.abs(c).max()>1e6:return out("unqualified_transport_coefficients")
        intervals=_exact_intervals(rows,q,k,identities,c)
    except (ValueError,np.linalg.LinAlgError,OverflowError):return out("unqualified_numeric_transport")
    rank=interval_rank(intervals,request_pin=request_pin)
    return out("conditional_unique_numeric_candidate"if rank.winner is not None else"conditional_ambiguous_numeric_candidates",tuple(map(float,c)),intervals,rank.winner,rank.possible)

def verify_transport(rows,q,keys,identities,result:TransportResult,*,request_pin,budget:NumericBudget):
    """Independent literal recomputation of the conditional bound.

    Reconstruct exact residual/center from the supplied coefficient witness;
    no refitting, no source authentication and no assertion that R exists.
    """
    _,_,q,k=_input(rows,q,keys,identities,request_pin)
    if type(result)is not TransportResult or result.request_pin!=request_pin or result.witness_ids!=tuple(r.identity for r in rows)or result.execution_permitted or result.write_permitted or result.factual_match_verified:return False,0
    if len(result.coefficients)!=len(rows)or any(not math.isfinite(c)or abs(c)>1e6 for c in result.coefficients):return False,0
    fee=_fee(len(rows),len(q),len(k))+2*len(k)
    if fee>budget.units:return False,0
    # Independent row-first accumulation, exact supplied binary64 arithmetic.
    residual=list(map(_f,q));center=[Fraction(0)]*len(q);noise=Fraction(0)
    for row,coef in zip(rows,result.coefficients,strict=True):
        c=_f(coef);noise+=abs(c)*_f(row.error_radius)
        for j,(a,b)in enumerate(zip(row.source,row.target,strict=True)):
            residual[j]-=c*_f(a);center[j]+=c*_f(b)
    radius_base=_sqrt_up(sum((z*z for z in residual),Fraction(0)))+noise
    expected=[]
    for name,key in zip(identities,k,strict=True):
        kk=list(map(_f,key));mid=sum((z*v for z,v in zip(center,kk,strict=True)),Fraction(0))
        rad=radius_base*_sqrt_up(sum((v*v for v in kk),Fraction(0)))
        expected.append(Interval(name,_outward(mid-rad,False),_outward(mid+rad,True),"conditional_binary64_rational"))
    rank=interval_rank(tuple(expected),request_pin=request_pin)
    return (result.intervals==tuple(expected)and result.possible==rank.possible and result.winner==rank.winner and result.status==("conditional_unique_numeric_candidate"if rank.winner is not None else"conditional_ambiguous_numeric_candidates")),fee
