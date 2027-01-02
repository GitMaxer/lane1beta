"""Constructive hypothetical missing-facet set ambiguity, never a source claim."""
from dataclasses import dataclass,field
from fractions import Fraction as F
from hashlib import sha256
from ..hkb.contract import encode
from .directed_score_bounds import PreparedDirectedScore,triangle_extrema,_inside,_cross,_poly,_outward,_f
from .triangular_facet_geometry import TriangleEnvelope
from .candidate_set_calibration import CandidateSetCalibration
from .interval_candidate_set import lift_candidate_set
from .fast_correlated_interval_set import lift_fast_correlated_candidate_set

@dataclass(frozen=True)
class MissingSetWitness:
    candidate:str
    low_completion:tuple
    high_completion:tuple
    low_possible:tuple
    low_guaranteed:tuple
    high_possible:tuple
    high_guaranteed:tuple
    low_intervals:tuple
    high_intervals:tuple
    binding_sha:str
    witness_bytes:int
    execution_permitted:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)

def _bary(p,v):
    a,b,c=v;u=tuple(b[k]-a[k]for k in range(2));w=tuple(c[k]-a[k]for k in range(2));z=tuple(p[k]-a[k]for k in range(2))
    den=_cross(u,w);t=_cross(z,w)/den;h=_cross(u,z)/den
    return (1-t-h,t,h)
def triangle_extremizers(vertices,a,l):
    low,high=triangle_extrema(vertices,a,l)
    choices=[(v,tuple(F(int(k==i))for k in range(3)))for i,v in enumerate(vertices)]
    for i in range(3):
        j=(i+1)%3;v,w=vertices[i],vertices[j];d=tuple(w[k]-v[k]for k in range(2))
        A=sum((a[k]*d[k]**2 for k in range(2)),F(0));B=sum(((2*a[k]*v[k]+l[k])*d[k]for k in range(2)),F(0))
        if A>0:
            t=max(F(0),min(F(1),-B/(2*A)));p=tuple(v[k]+t*d[k]for k in range(2))
            choices.append((p,tuple((1-t if k==i else t if k==j else F(0))for k in range(3))))
    if all(z>0 for z in a):
        s=tuple(-l[k]/(2*a[k])for k in range(2))
        if _inside(s,vertices):choices.append((s,_bary(s,vertices)))
    lo=next(b for p,b in choices if _poly(p,a,l)==low);hi=next(b for p,b in choices if _poly(p,a,l)==high)
    assert sum(lo)==sum(hi)==1 and min(lo)>=0 and min(hi)>=0
    return low,high,lo,hi

def _wire_bary(v):return tuple((z.numerator,z.denominator)for z in v)

def missing_set_witness(prepared,calibration,*,candidates,cells,known,set_engine='independent',memo=None):
    if type(prepared)is not PreparedDirectedScore or type(calibration)is not CandidateSetCalibration or type(candidates)is not tuple or type(cells)is not tuple or type(known)is not tuple or not 1<=len(candidates)==len(cells)==len(known)<=32 or set_engine not in ('independent','correlated_fast'):
        raise ValueError('bounded missing witness inventory')
    if calibration.threshold is None:return None
    if memo is not None:
        from .missing_witness_memo import MissingWitnessMemo
        if type(memo)is not MissingWitnessMemo:raise ValueError('explicit call-local witness memo')
        memo.begin(prepared,cells)
    d=prepared.D//2;missing=[];bounds=[]
    for c,mask in zip(cells,known):
        if type(c)is not TriangleEnvelope or type(mask)is not tuple or len(mask)!=d or len(c.depths)!=d or any(type(v)is not bool for v in mask)or any(not v and k!=0 for v,k in zip(mask,c.depths)):
            raise ValueError('missing facet must be actual full simplex')
        v=prepared.facet_vertices(c)if memo is None else None;rep=[]
        for i,k in enumerate(mask):
            if k:continue
            lo,hi,b0,b1=triangle_extremizers(v[i],prepared.a[2*i:2*i+2],prepared.l[2*i:2*i+2])if memo is None else memo.extrema(i)
            rep.append((i,(hi-lo)/prepared.D,b0,b1))
        missing.append(tuple(rep));bounds.append(prepared.bounds(c)if memo is None else memo.bounds(c))
    if not any(w>0 for row in missing for _,w,_,_ in row):return None
    width=tuple(sum((w for _,w,_,_ in row),F(0))for row in missing)
    def scenario(i,low):
        lo=[];hi=[];completion=[]
        for j,c in enumerate(candidates):
            minimum=(j==i)==low
            a,b=bounds[j].lower,bounds[j].upper
            if minimum:b=_outward(_f(b)-width[j],1)
            else:a=_outward(_f(a)+width[j],-1)
            lo.append(a);hi.append(b)
            completion.extend((c,k,_wire_bary(x if minimum else y))for k,_,x,y in missing[j])
        lift=lift_candidate_set if set_engine=='independent'else lift_fast_correlated_candidate_set
        s=lift(calibration,candidates=candidates,lower=tuple(lo),upper=tuple(hi))
        return s,tuple(completion),tuple(zip(lo,hi))
    for i,c in enumerate(candidates):
        a,ca,ia=scenario(i,True);b,cb,ib=scenario(i,False)
        if c in a.guaranteed_numeric_inclusion and c not in b.possible:
            doc=dict(version='goa.hypothetical-missing-set-witness.v1',cal=calibration.identity_sha,candidate=c,mode=set_engine,
                     cells=tuple((z.depths,z.codes,mask)for z,mask in zip(cells,known)),query=tuple(_wire_bary((x,))[0]for x in prepared.x),
                     theta=tuple(_wire_bary((x,))[0]for x in prepared.theta),mean=tuple(_wire_bary((x,))[0]for x in prepared.mean),scale=tuple(_wire_bary((x,))[0]for x in prepared.scale),
                     low_completion=ca,high_completion=cb,low_intervals=ia,high_intervals=ib,low_possible=a.possible,low_guaranteed=a.guaranteed_numeric_inclusion,high_possible=b.possible,high_guaranteed=b.guaranteed_numeric_inclusion)
            wire=encode(doc)
            return MissingSetWitness(c,ca,cb,a.possible,a.guaranteed_numeric_inclusion,b.possible,b.guaranteed_numeric_inclusion,ia,ib,sha256(wire).hexdigest(),len(wire))
    return None
