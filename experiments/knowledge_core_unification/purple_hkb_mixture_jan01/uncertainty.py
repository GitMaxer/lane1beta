"""Experimental, bounded uncertainty and residual gates over actual HKB M.

All geometry is proposal-only. Source factual lane is independently
verified and never used to set a candidate score or grant an action.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
import itertools,math
from types import MappingProxyType
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import Query,name,integer,encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.body import Frame
from experiments.knowledge_core_unification.microfield.geometry import VERTICES

@dataclass(frozen=True)
class Feature:
    method:str
    status:str
    best:tuple|None
    score:float|None
    margin:float|None
    entropy:float|None
    coverage:float
    ranked:tuple
    mixture_gain:float
    mixture:tuple
    numeric_condition:float
    numeric_residual:float
    iterations:int
    recurrent_agreement:bool
    convergence:bool

@dataclass(frozen=True)
class Policy:
    max_score:float
    min_margin:float
    max_entropy:float
    max_mix_gain:float
    min_coverage:float=.5
    enabled:bool=True
    def __post_init__(self):
        require(type(self.enabled)is bool and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for k,v in vars(self).items() if k!="enabled"),"finite calibrated policy")

@dataclass(frozen=True)
class ReadFrame:
    generation:str
    epoch:int
    query_sha:str
    source_fact:object
    reason:str
    proposal:tuple|None
    evidence_candidates:tuple
    residual:tuple
    candidate_entropy:float|None
    calibration:object
    execution_permitted:bool=field(default=False,init=False)
    source_authority:bool=field(default=False,init=False)
    version:str=field(default="hkb.uncertainty_read.v1",init=False)
    def wire(self):return encode(asdict(self))

def accept(f,p):
    if not p.enabled or f.status!="scored" or f.best is None:return False
    return (f.score<=p.max_score and f.margin>1e-8 and f.margin>=p.min_margin and f.entropy<=p.max_entropy and
            f.mixture_gain<=p.max_mix_gain and f.coverage>=p.min_coverage)

def _vector(level,p):
    # Metric from exact content_search, including level (not inferred).
    return np.r_[np.asarray(p)@VERTICES/np.sqrt(6), level/(63*np.sqrt(2))]

class BatchBank:
    """One trusted immutable M generation, bounded in-query bank only.

    Temporary vector fields decoded from selected pages once for multiple
    query cues. This is not a persistent prototype store: build and discard
    per batch. Caller may retain Python objects experimentally; no write API.
    """
    def __init__(self,seal,expected_owner,location,predicate,from_role,to_role,*,max_pages=64,max_slots=64):
        require(type(seal)is SealedMemory,"exact sealed source")
        m=seal.memory;self.seal=seal;self.owner=expected_owner
        self.location=(name(location[0]),name(location[1]),integer(location[2]))
        self.roles=tuple(map(name,(predicate,from_role,to_role)))
        require(type(max_pages)is int and 1<=max_pages<=256 and type(max_slots)is int and 1<=max_slots<=256,"bounded batch")
        self.storage={};self.conditions={};self.proofs={};self.status=self._live()
        if self.status:return
        roles=m.owner.roles.get(predicate)
        if roles is None or (from_role,to_role) not in (roles,roles[::-1]) or predicate not in m.predicates:
            self.status="unknown_schema";return
        count=0
        prefix=(*self.location,predicate,from_role)
        # Completeness relative to current trusted Atlas source journal, not
        # merely a self-consistent rehashed M directory. Independently collect
        # incidence keys from current raw active rows; per-key compare actual
        # indexed read to exhaustive source read before admitting its field.
        expected=set()
        for pin,row in self.owner._active.values():
            if not self.owner._atlas.current(self.owner._owner,pin):
                self.status="interference";return
            for key in self.owner._keys(row):
                if key[:5]==prefix:expected.add(key+(to_role,))
        if len(expected)>2*max_slots:self.status="budget";return
        source_fields={}
        for key in sorted(expected):
            q=_probe(key)
            f=factual(self.owner,q);a=f.evidence
            exhaustive=self.owner.read(q.wire(),exhaustive=True)
            def same_frame(frame):
                return (frame.status,frame.identity,frame.anchor,frame.events,frame.groups,frame.pins,frame.intervals,frame.facets)
            if a.status=="budget_exhausted":self.status="budget";return
            if same_frame(a)!=same_frame(exhaustive):self.status="interference";return
            if f.paired.rows:source_fields[key]=f
        for p in m.pages:
            slots=[s for s in p.slots if s.key[:5]==prefix and s.key[6]==to_role]
            if not slots:continue
            count+=1
            if count>max_pages or len(self.storage)+len(slots)>max_slots:
                self.status="budget";self.storage={};self.conditions={};self.proofs={};return
            # Reconstruct full actual HKB page through existing implementation.
            fields=p.unbind(m.seed)
            if fields is None:
                self.status="interference";self.storage={};self.conditions={};self.proofs={};return
            A=p.design(m.seed);x,_,rank,s=np.linalg.lstsq(A,p.vector,rcond=1e-12)
            cond=float(s[0]/s[-1]);res=float(np.max(np.abs(A@x-p.vector)))
            if rank!=A.shape[1] or cond>32 or res>1e-8:
                self.status="interference";self.storage={};self.conditions={};self.proofs={};return
            for slot in slots:
                f=source_fields.get(slot.key)
                if f is None:self.status="interference";self.storage={};self.conditions={};self.proofs={};return
                # Match complete source geometry, not merely digest/pins.
                vals=fields[slot.key]
                if (f.evidence.status!="observed" or Slot.from_facts(slot.key,f)!=slot
                    or tuple((i,l) for i,l,_ in f.paired.rows)!=tuple((i,l) for i,l,_ in vals.rows)
                    or not np.allclose([w for i,l,w in f.paired.rows],[w for i,l,w in vals.rows],rtol=0,atol=1e-8)):
                    self.status="interference";self.storage={};self.conditions={};self.proofs={};return
                self.storage[slot.key]=vals
                self.conditions[slot.key]=(cond,res)
                self.proofs[slot.key]=(slot.proof,tuple(f.evidence.pins))
        if set(self.storage)!=set(source_fields):
            self.status="interference";self.storage={};self.conditions={};self.proofs={};return
        self.status=self._live() or ("ready" if self.storage else "unknown")
        self.storage=MappingProxyType(self.storage);self.conditions=MappingProxyType(self.conditions);self.proofs=MappingProxyType(self.proofs)
    def _live(self):
        s=self.seal;m=s.memory
        if m.owner is not self.owner:return "foreign"
        if not m.current():return "stale"
        if (m.pages is not s._pages or m.epoch!=s._epoch or m.generation!=s._generation or
            m.owner._owner.namespace!=s._namespace or not m.content_current()):
            return "interference"
    def score(self,cue,method):
        require(type(cue)is Field and method in ("scalar","robust","recurrent"),"typed cue and method")
        cue=Field(tuple((i,l,tuple(w)) for i,l,w in cue.rows))
        def empty(status):return Feature(method,status,None,None,None,None,0.,(),0.,(),0.,0.,0,False,False)
        unavailable=self._live()
        if unavailable:return empty(unavailable)
        if self.status!="ready":return empty(self.status)
        if not cue.rows:return empty("unknown_cue")
        nr=len(cue.rows);keys=[];scalar=[];rows=[];valid=[];vectors=[]
        q=np.stack([_vector(l,w) for _,l,w in cue.rows])
        for key,f in sorted(self.storage.items()):
            d,c,n=distance(cue,f)
            if d is None or c<.5:continue
            mapping={i:_vector(l,w) for i,l,w in f.rows}
            mask=np.array([i in mapping for i,l,w in cue.rows]); vec=np.stack([mapping.get(i,np.zeros(q.shape[1])) for i,l,w in cue.rows])
            residual=np.sum((q-vec)**2,axis=1)
            keys.append(key);scalar.append(d);rows.append(residual);valid.append(mask);vectors.append(vec)
        if not keys:return empty("unknown")
        scalar=np.asarray(scalar);R=np.asarray(rows);known=np.asarray(valid);X=np.asarray(vectors)
        coverage=known.mean(1)
        # Exact scalar score; robust sqrt loss downweights one discordant facet.
        root=np.sqrt(np.maximum(R,0.))
        robust=(root*known).sum(1)/known.sum(1)+1.-coverage
        scores=scalar if method=="scalar" else robust
        iters=0;agreement=True;converged=True
        if method=="recurrent":
            # Bounded proposal-only IRLS feedback. Posterior-weighted expected
            # residual controls reliability; no external answer or source target.
            weights=np.ones(nr);prev=int(np.argmin(scores));stable=0
            for step in range(4):
                scaled=(scores-scores.min())/.035
                posterior=np.exp(-scaled);posterior/=posterior.sum()
                expected=(posterior[:,None]*(R*known+(~known)*.5)).sum(0)
                reliable=1./np.sqrt(.015+expected);reliable/=reliable.mean()
                weights=.5*weights+.5*reliable
                scores=(root*known*weights).sum(1)/(known*weights).sum(1)+1.-coverage
                winner=int(np.argmin(scores));stable=stable+1 if winner==prev else 0
                prev=winner;iters=step+1
                if stable>=2:break
            agreement=prev==int(np.argmin(robust));converged=stable>=2
        order=sorted(range(len(keys)),key=lambda i:(float(scores[i]),-float(coverage[i]),keys[i]))
        top=order[0]
        margin=float(scores[order[1]]-scores[top]) if len(order)>1 else 1.
        prob=np.exp(-(scores-scores[top])/.04);prob/=prob.sum()
        entropy=float(np.clip(-np.sum(prob*np.log(np.maximum(prob,1e-300)))/np.log(len(prob)),0,1)) if len(prob)>1 else 0.
        # Enumerate candidate pairs from bounded 8-item shortlist; retain
        # each separate hypothesis and mixture coefficients as uncertainty only.
        pool=sorted(set(order[:8])|set(np.argsort(scalar)[:8]));best_gain=0.;best_mix=()
        for a,b in itertools.combinations(pool,2):
            overlap=known[a]&known[b]
            if overlap.sum()<max(3,math.ceil(.75*nr)):continue
            aa=X[a,overlap];bb=X[b,overlap];qq=q[overlap]
            v=aa-bb;den=float(np.sum(v*v))
            if den<.01*overlap.sum():continue
            alpha=float(np.sum((qq-bb)*v)/den)
            if not .2<=alpha<=.8:continue
            # Compare pair vs its strongest single member on identical facets,
            # and require the mixture to beat the global exact candidate on
            # coverage-matched objective. No best-candidate identity is a target.
            fitted=alpha*aa+(1-alpha)*bb
            d1=float(np.mean(np.sum((qq-aa)**2,axis=1)))
            d2=float(np.mean(np.sum((qq-bb)**2,axis=1)))
            mix=float(np.mean(np.sum((qq-fitted)**2,axis=1)))
            gain=min(d1,d2)-mix
            if gain>best_gain and mix+(1.-overlap.mean())<=scalar.min()+1e-10:
                best_gain=gain;best_mix=(keys[a],keys[b],alpha,mix)
        ranked=tuple((keys[i],float(scores[i]),float(coverage[i]),self.proofs[keys[i]][0]) for i in order)
        cond,res=self.conditions[keys[top]]
        unavailable=self._live()
        if unavailable:return empty(unavailable)
        return Feature(method,"scored" if converged else "nonconverged",keys[top],float(scores[top]),margin,entropy,float(coverage[top]),ranked,best_gain,best_mix,cond,res,iters,agreement,converged)
    def read(self,cue,method,policy,*,fact_packet=None,fact_frame=None):
        require(type(policy)is Policy,"calibrated policy")
        m=self.seal.memory
        f=self.score(cue,method)
        query_sha=sha256(encode([self.location,self.roles,cue.rows,m.generation,method])).hexdigest()
        source=None
        if fact_packet is not None or fact_frame is not None:
            # This is an independently authorized, actual typed source read,
            # not a geometric proposal converted into an observation.
            if (self._live() is None and type(fact_packet)is bytes and type(fact_frame)is Frame
                and self.owner.current(fact_packet,fact_frame)):
                source=asdict(fact_frame)
        allowed=accept(f,policy);reason=f.status if f.status!="scored" else (
            "proposal_only" if allowed else "policy_disabled" if not policy.enabled else "ambiguous_tie" if f.margin<=1e-8 else "ambiguous_residual" if f.mixture_gain>policy.max_mix_gain
            else "uncertain")
        evidence=tuple((k,score,c,proof,self.proofs[k][1]) for k,score,c,proof in f.ranked[:4]) if f.ranked else ()
        return ReadFrame(m.generation,m.epoch,query_sha,source,reason,f.best if allowed else None,
                         evidence,(f.score,f.margin,f.mixture_gain,f.mixture,f.numeric_condition,f.numeric_residual,f.iterations,f.recurrent_agreement,f.convergence),
                         f.entropy,asdict(policy))
