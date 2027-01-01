"""Detached common exact FP32 per-slot total: paired finite ULP knapsacks.

Every finite FP32 number is an integer multiple of 2^-149. Integer sums and
squared distortions are exact, not floating tolerances. Explicit anchor-only
or offline-witness scope: never adapt a causal route using treated outcomes.
"""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from numbers import Integral
from math import gcd
import numpy as np

UNIT_EXP=149
DEFAULT_MAX_SHIFT=Fraction(1,2**22)


def units(v):
    n,d=float(v).as_integer_ratio()
    return n<<(UNIT_EXP-(d.bit_length()-1))


def rational(u):return Fraction(u,2**UNIT_EXP)


def _limit(v,lo,hi):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or not lo<=v<=hi:raise ValueError('bounded integer')
    return int(v)


def _pin(a):
    return sha256(repr((a.dtype.str,a.shape)).encode()+a.tobytes(order='C')).hexdigest()


def _check(x,q):
    a=np.asarray(x);d=np.asarray(q)
    if a.dtype!=np.float32 or d.dtype!=np.float32 or a.size!=d.size or not 1<=a.size<=4096 or not np.isfinite(a).all() or not np.isfinite(d).all() or np.any(d<0):raise ValueError('finite FP32 current x and nonnegative target, equal bounded coordinate count')
    return a,d


def _realizes(x,v):
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        return bool(np.float32(np.float32(x+v)-x)==v)


def _options(x,q,radius):
    v=q;w=q;vs={0:q}
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        for k in range(1,radius+1):
            v=np.nextafter(v,np.float32(np.inf));w=np.nextafter(w,np.float32(0));vs[k]=v;vs[-k]=w
    origin=units(q)
    return tuple((k,float(v),units(v)-origin) for k,v in sorted(vs.items()) if v>0 and np.isfinite(v) and _realizes(x,v))


def _dp(x,q,radius,shift_units,state_limit):
    ids=np.flatnonzero(q>0)
    if len(ids)>14:raise ValueError('at most 14 active branch coordinates')
    opts=[_options(x[i],q[i],radius) for i in ids]
    if any(not v for v in opts):return {},0,'empty_coordinate'
    # Possible suffix offset bounds prune only states unable to reach the
    # predeclared total-shift interval. No feasible endpoint is removed.
    lo=[0]*(len(opts)+1);hi=lo.copy()
    for i in range(len(opts)-1,-1,-1):
        lo[i]=lo[i+1]+min(o[2] for o in opts[i]);hi[i]=hi[i+1]+max(o[2] for o in opts[i])
    if lo[0]>shift_units or hi[0]<-shift_units:return {},0,'outside_total_shift'
    dp={0:(0,(),())};peak=1
    for i,row in enumerate(opts):
        nxt={}
        for s,(cost,seq,values) in dp.items():
            for k,v,off in row:
                total=s+off
                if total+lo[i+1]>shift_units or total+hi[i+1]<-shift_units:continue
                c=(cost+off*off,seq+(k,),values+(v,))
                if total not in nxt or c[:2]<nxt[total][:2]:nxt[total]=c
                if len(nxt)>state_limit:return {},len(nxt),'bounded_refusal'
        peak=max(peak,len(nxt));dp=nxt
        if not dp:break
    return dp,peak,'complete'


@dataclass(frozen=True)
class CommonDose:
    scope: str
    status: str
    reason: str
    target: Fraction
    common: Fraction | None
    squared_distortion: Fraction | None
    radius: int
    max_total_shift: Fraction
    states: tuple[int,int]
    attainable: tuple[int,int]
    overlap: int
    x_pins: tuple[str,str]
    q_pins: tuple[str,str]
    shapes: tuple[tuple[int,...],tuple[int,...]]
    payloads: tuple[bytes,bytes] | None
    steps: tuple[tuple[int,...],tuple[int,...]] | None
    lattice_certificate: tuple[Fraction,Fraction] | None = None

    @property
    def allocations(self):
        if self.payloads is None:return None
        return tuple(np.frombuffer(b,dtype=np.float32).reshape(s) for b,s in zip(self.payloads,self.shapes))

    def verify_current(self,arm,x,q):
        """Verify already pinned current input only; never recompute a route.

        Even a successful verification is not by itself a causal authorization.
        An offline witness cannot authorize execution.
        """
        arm=_limit(arm,0,1);a,d=_check(x,q)
        if self.scope!='anchor_only' or self.payloads is None or (_pin(a),_pin(d))!=(self.x_pins[arm],self.q_pins[arm]):raise ValueError('not an admitted identical anchor input')
        out=self.allocations[arm];flat=out.ravel()
        if self.common is None or abs(self.common-self.target)>self.max_total_shift or self.steps is None:raise ValueError('invalid common target bound')
        ids=d.ravel()>0
        offsets=tuple(map(int,flat[ids].view(np.uint32).astype(np.int64)-d.ravel()[ids].view(np.uint32).astype(np.int64)))
        if offsets!=self.steps[arm] or any(abs(k)>self.radius for k in offsets):raise ValueError('invalid ULP witness')
        if not np.array_equal(flat>0,d.ravel()>0) or not all(_realizes(v,u) for v,u in zip(a.ravel(),flat)) or rational(sum(units(u) for u in flat))!=self.common:raise ValueError('invalid common dose')
        return out


def allocate_common(xa,qa,xb,qb,*,scope,radius=16,max_total_shift=DEFAULT_MAX_SHIFT,state_limit=100000):
    """Nearest common exactly attained sum, conditional minimum distortion.

    Objective lexicographic: minimum |common - predeclared target|, minimum
    joint real squared perturbation, smaller signed common shift, then each
    arm's lexicographic ULP step sequence in physical coordinate order.
    A complete empty intersection is a mathematical refusal within declared
    constraints; a state-limit refusal is explicitly not an infeasibility proof.
    Both target sums must match before solve; zero/positive supports immutable.
    """
    if scope not in ('anchor_only','offline_witness'):raise ValueError('explicit non-causal planning scope')
    radius=_limit(radius,0,32);state_limit=_limit(state_limit,1,100000)
    if type(max_total_shift) is not Fraction or not 0<=max_total_shift<=Fraction(1,1024):raise ValueError('predeclared bounded exact rational total-shift limit')
    shift_units=int(max_total_shift*2**UNIT_EXP)  # floor preserves exact rational bound
    a,qa=_check(xa,qa);b,qb=_check(xb,qb);pins=(_pin(a),_pin(b));qpins=(_pin(qa),_pin(qb));shapes=(qa.shape,qb.shape)
    af=a.ravel();bf=b.ravel();u=qa.ravel();v=qb.ravel();target_a=sum(units(x) for x in u);target_b=sum(units(x) for x in v)
    if u.size!=v.size:raise ValueError('paired physical coordinate count mismatch')
    if target_a!=target_b:raise ValueError('predeclared treatment/sham total mismatch')
    if np.count_nonzero(u)!=np.count_nonzero(v) or np.count_nonzero(u)>14:raise ValueError('unmatched or excessive positive-support cardinality')
    target=rational(target_a)
    def out(status,reason,states=(0,0),attainable=(0,0),overlap=0,common=None,cost=None,payloads=None,steps=None,certificate=None):
        if (_pin(a),_pin(b))!=pins or (_pin(qa),_pin(qb))!=qpins:raise RuntimeError('input changed during solve')
        return CommonDose(scope,status,reason,target,common,cost,radius,max_total_shift,states,attainable,overlap,pins,qpins,shapes,payloads,steps,certificate)
    # Exact unperturbed target gives global optimum at zero shift and zero loss.
    if all(_realizes(x,d) for x,d in zip(af,u)) and all(_realizes(x,d) for x,d in zip(bf,v)):
        return out('exact_target','zero_distortion_optimum',(1,1),(1,1),1,target,Fraction(0),(u.tobytes(),v.tobytes()),((0,)*int(np.count_nonzero(u)),(0,)*int(np.count_nonzero(v))))
    da,sa,ra=_dp(af,u,radius,shift_units,state_limit)
    db,sb,rb=_dp(bf,v,radius,shift_units,state_limit)
    states=(sa,sb);attainable=(len(da),len(db))
    if 'bounded_refusal' in (ra,rb):return out('bounded_refusal','state_limit_not_infeasibility',states,attainable)
    common=da.keys()&db.keys()
    if not common:
        # Optional compact exact arithmetic obstruction: attainable offsets in
        # each arm lie in a modular coset. Incompatible residues prove no
        # intersection of these declared sets, not of all possible increments.
        cert=None
        if da and db:
            ma,mb=min(da),min(db)
            ga=gcd(*(a-ma for a in da));gb=gcd(*(b-mb for b in db));g=gcd(ga,gb)
            if g and (ma-mb)%g:cert=(rational(g),rational((ma-mb)%g))
        return out('no_common_total',f'complete_empty_intersection:{ra}/{rb}',states,attainable,certificate=cert)
    shift=min(common,key=lambda s:(abs(s),da[s][0]+db[s][0],s,da[s][1],db[s][1]))
    c1,k1,v1=da[shift];c2,k2,v2=db[shift]
    o1=u.copy();o2=v.copy();o1[u>0]=v1;o2[v>0]=v2
    for x,q,o in ((af,u,o1),(bf,v,o2)):
        if not np.array_equal(q>0,o>0) or not all(_realizes(t,d) for t,d in zip(x,o)) or sum(units(d) for d in o)!=target_a+shift:raise RuntimeError('invalid DP witness')
    return out('exact_target' if shift==0 else 'nearest_common','exact_integer_dp',states,attainable,len(common),rational(target_a+shift),Fraction(c1+c2,2**(2*UNIT_EXP)),(o1.tobytes(),o2.tobytes()),(k1,k2))
