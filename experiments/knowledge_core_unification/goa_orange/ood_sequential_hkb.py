"""Source-current OOD qualification before optional B read; exact CSA49 serving."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .exact_scope import exact_region_equal,exact_region_sha
from .multichart_hkb import MultiQuery,_matched,_groups
from .sequential_chart_hkb import SequentialProof,SequentialResult,_fit_current,_scope,_packet,_serve_requalified
from .ood_sequential import fit_support,calibrate_support,METHODS,choose_support
from .benchmark_wisdm_interspace import weights
from dataclasses import replace

@dataclass(frozen=True)
class OODProof:
    base:SequentialProof
    fit_regions:tuple[int,...] # explicitly declared numerical FIT grouping, not verified semantic facts
    method:str
    support_sha:str
    gate:object
    proof_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class OODResult:
    status:str
    proof:OODProof|None=None
    serving:SequentialResult|None=None
    proof_sha:str|None=None
    support_calls:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _derived(p,r,m,regions,method):
    if type(regions)is not tuple or len(regions)!=len(p.fit)or any(type(v)is not int for v in regions)or len(set(regions))<2 or method not in METHODS:raise ValueError('explicit FIT numerical region grouping')
    inv=(*p.fit,*p.cal);ps=tuple(_matched(z,inv,k)for z,k in zip(r,('source_a','source_b','target'),strict=True))
    if any(v is None for v in ps):raise ValueError('missing current support')
    n=len(p.fit);g=np.asarray(_groups(tuple(zip(*ps,strict=True)),inv));A,B,Y=(np.asarray([v.coordinate for v in z])for z in ps)
    s=fit_support(A[:n],B[:n],Y[:n],g[:n],np.asarray(regions));gate=calibrate_support(m,s,A[n:],B[n:],Y[n:],g[n:],tuple(v.anchor for v in p.cal),method)
    if gate.active:
        pick,_,_=choose_support(m,s,gate,A[n:],tuple(v.anchor for v in p.cal),len(p.cal)//2);w=weights(g[n:]);mean=weights(g[:n])@Y[:n];baseline=np.mean(((Y[n:][pick]-mean)/m.target_scale)**2,axis=1);err=np.mean(((m.both(A[n:][pick],B[n:][pick])-Y[n:][pick])/m.target_scale)**2,axis=1)
        if float(w[pick]@err)>.95*max(float(w[pick]@baseline),1e-12):gate=replace(gate,active=False)
    digest=sha256(encode(dict(version='goa.ood-conditional.v1',namespace=p.namespace,base=p.model_sha,exact_support=tuple(exact_region_sha(v)for v in r),fit_regions=regions,support=s.digest,method=method,gate=dict(threshold=gate.threshold,cal_gain=gate.cal_gain,cal_random_gain=gate.cal_random_gain,cal_fraction=gate.cal_fraction,cal_rejected_fraction=gate.cal_rejected_fraction,cal_groups=gate.cal_groups,active=gate.active)))).hexdigest()
    return s,gate,digest

def acquire_ood(body,specs,fit,cal,fit_regions,*,method='shift_supported'):
    if type(body)is not KnowledgeBody or method not in METHODS:return OODResult('invalid_policy')
    journal=len(body._journal)
    try:r,m,g,first,cost=_fit_current(body,specs,fit,cal,'gain',.5)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return OODResult('invalid_support')
    if m is None:return OODResult('invalid_support',**cost)
    p=SequentialProof(body._owner.namespace,r,fit,cal,'gain',.5,m.digest,g,first)
    try:s,gate,digest=_derived(p,r,m,fit_regions,method)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return OODResult('invalid_simulated_shift_support',**cost)
    if len(body._journal)!=journal:return OODResult('owner_changed',**cost)
    return OODResult('numeric_model_only',OODProof(p,fit_regions,method,s.digest,gate,digest),proof_sha=digest,**cost)

def serve_ood_current(body,proof,queries,*,max_second_reads):
    if type(body)is not KnowledgeBody or type(proof)is not OODProof or type(proof.base)is not SequentialProof or body._owner.namespace!=proof.base.namespace or type(max_second_reads)is not int or max_second_reads<0 or type(queries)is not tuple or not queries or any(type(q)is not MultiQuery for q in queries)or len({q.anchor for q in queries})!=len(queries):return OODResult('invalid_owner_proof')
    p=proof.base;journal=len(body._journal)
    try:
        specs=tuple(r.spec for r in p.support)
        if p.method!='gain'or p.fraction!=.5 or _scope(specs,p.fit,p.cal)!=specs or {q.anchor for q in queries}&{v.anchor for v in (*p.fit,*p.cal)}:raise ValueError('scope or query overlap')
        role=_packet(specs[0].packets[0],specs[0])[1];Akeys=[]
        for q in queries:
            raw,rr=_packet(q.source_a,specs[0])
            if rr!=role:raise ValueError('wrong first query role')
            Akeys.append(raw)
        if len(set(Akeys))!=len(Akeys):raise ValueError('duplicate first query')
        r,m,g,first,cost=_fit_current(body,specs,p.fit,p.cal,p.method,p.fraction)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return OODResult('invalid_scope_or_query')
    if any(not exact_region_equal(a,b)for a,b in zip(p.support,r,strict=True)):return OODResult('stale_support',**cost)
    if m is None or m.digest!=p.model_sha or g!=p.gate or first!=p.first_qualified:return OODResult('forged_or_changed_model',**cost)
    try:s,gate,digest=_derived(p,r,m,proof.fit_regions,proof.method)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return OODResult('invalid_shift_support',**cost)
    if (s.digest,gate,digest)!=(proof.support_sha,proof.gate,proof.proof_sha):return OODResult('forged_or_changed_gate',**cost)
    def score_selection(A):
        score,ok=s.evaluate(m,A,gate.method);return ok&(score>=gate.threshold)&gate.active,score
    out=_serve_requalified(body,p,queries,max_second_reads,journal,specs,role,Akeys,r,m,first,cost,score_selection)
    # Forecast/source receipts identical to CSA49 for identical actually read
    # source set; the distinct policy proof is separately attached here.
    return OODResult(out.status,serving=out,proof_sha=digest,support_calls=out.support_calls,receipt_bytes=out.receipt_bytes)
