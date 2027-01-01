"""Frame-bound exact multi-orientation HKB geometry candidate certificate.

No query authority, factual read delegation or mutation. All route alternatives
retain own cue and results. Decode overlapping pages once; source-attested
candidate pins are checked against the live Atlas. No route averaging.
"""
from bisect import bisect_left,bisect_right
from dataclasses import dataclass,field,asdict
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,name,integer,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.content_search import Hit,distance
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry

@dataclass(frozen=True)
class Route:
    location: tuple
    predicate: str
    from_role: str
    to_role: str
    cue: Field
    def __post_init__(self):
        require(type(self.location) is tuple and len(self.location)==3,"location")
        a,b,t=self.location
        object.__setattr__(self,"location",(name(a),name(b),integer(t)))
        for k in ("predicate","from_role","to_role"):object.__setattr__(self,k,name(getattr(self,k)))
        require(type(self.cue) is Field,"typed cue")
        object.__setattr__(self,"cue",Field(tuple((i,l,tuple(w)) for i,l,w in self.cue.rows)))
    def args(self):return (self.location,self.predicate,self.from_role,self.to_role,self.cue)
    def wire(self):return self.args()[:-1]+(self.cue.rows,)

@dataclass(frozen=True)
class Outcome:
    status: str
    hits: tuple=()
    candidate: tuple|None=None
    eligible: int=0
    tied: int=0

@dataclass(frozen=True)
class Certificate:
    status: str
    route_outputs: tuple
    generation: str
    epoch: int
    request_sha: str
    source_proofs: tuple
    selected: tuple|None
    pages_considered: int
    pages_decoded: int
    route_page_pairs: int
    execution_permitted: bool=field(default=False,init=False)
    source_authority: bool=field(default=False,init=False)
    version: str=field(default="hkb.route_certificate.v1",init=False)
    def wire(self):
        """For downstream Yellow/Blue inspection, not a read/write lease."""
        return encode(asdict(self))

def _policy(top_k,max_pages,min_coverage,min_margin,max_score,level_weight):
    require(type(top_k)is int and 1<=top_k<=16 and type(max_pages)is int and 1<=max_pages<=256,"bounded budget")
    require(all(type(x) in (float,int) and np.isfinite(x) and 0<=x<=1 for x in (min_coverage,min_margin,max_score,level_weight)),"metric policy")

class Session:
    def __init__(self,seal,expected_owner):
        require(type(seal) is SealedMemory,"exact sealed source")
        self.seal=seal
        self.owner=expected_owner
    def _live(self):
        s=self.seal;m=s.memory
        if m.owner is not self.owner:return "foreign"
        if not m.current():return "stale"
        if (m.pages is not s._pages or m.epoch!=s._epoch or m.generation!=s._generation or
            m.owner._owner.namespace!=s._namespace or not m.content_current()):
            return "interference"
    def _verify_proofs(self,outputs,routes,level_weight):
        proofs={};source_fields={}
        for output,route in zip(outputs,routes):
            for hit in output.hits:
                if hit.address not in proofs:
                    f=factual(self.owner,_probe(hit.address))
                    slot=Slot.from_facts(hit.address,f)
                    if f.evidence.status!="observed" or not f.paired.rows or slot.proof!=hit.proof:
                        return None
                    proofs[hit.address]=(hit.address,slot.proof,tuple(f.evidence.pins))
                    source_fields[hit.address]=f.paired
                score,coverage,n=distance(route.cue,source_fields[hit.address],level_weight)
                if (score is None or abs(score-hit.distance)>1e-8 or coverage!=hit.coverage or
                    n!=hit.support or proofs[hit.address][1]!=hit.proof):
                    return None
        return tuple(sorted(proofs.values()))
    def query(self,routes,*,top_k=4,max_pages=64,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5,
              reference_geometry=None, adaptive=False):
        require(type(adaptive)is bool and (not adaptive or reference_geometry is not None),"adaptive requires scalar geometry")
        require(type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),"bounded route tuple")
        require(len(set(encode(r.wire()) for r in routes))==len(routes),"duplicate routes")
        _policy(top_k,max_pages,min_coverage,min_margin,max_score,level_weight)
        m=self.seal.memory
        pin=sha256(encode([tuple(r.wire() for r in routes),top_k,max_pages,min_coverage,min_margin,max_score,level_weight,m.generation,m.epoch])).hexdigest()
        def finish(status,outputs=(),proofs=(),selected=None,considered=0,decoded=0,pairs=0):
            return Certificate(status,tuple(outputs),m.generation,m.epoch,pin,proofs,selected,considered,decoded,pairs)
        unavailable=self._live()
        if unavailable:return finish(unavailable)
        kw=dict(top_k=top_k,max_pages=max_pages,min_coverage=min_coverage,min_margin=min_margin,max_score=max_score,level_weight=level_weight)
        # Shared preflight collects compatible slot sets and charges union-page budget.
        # Include every relevant page with any overlapping facet even if coverage insufficient.
        s=self.seal; union={}; statuses=[None]*len(routes); associations=0
        for ri,r in enumerate(routes):
            if not r.cue.rows:statuses[ri]="unknown_cue";continue
            roles=m.owner.roles.get(r.predicate)
            if roles is None or (r.from_role,r.to_role) not in (roles,roles[::-1]) or r.predicate not in m.predicates:
                statuses[ri]="unknown_schema";continue
            prefix=(*r.location,r.predicate,r.from_role)
            first=max(0,bisect_left(s._starts,prefix,key=lambda k:k[:5])-1)
            end=bisect_right(s._starts,prefix,key=lambda k:k[:5])
            for i in range(first,end):
                p=m.pages[i]
                lo=bisect_left(p.slots,prefix,key=lambda x:x.key[:5]);hi=bisect_right(p.slots,prefix,key=lambda x:x.key[:5])
                overlapping=[slot for slot in p.slots[lo:hi] if slot.key[:5]==prefix and slot.key[6]==r.to_role and slot.mask&r.cue.mask]
                if not overlapping:continue
                selected=[slot for slot in overlapping if (slot.mask&r.cue.mask).bit_count()/len(r.cue.rows)>=min_coverage]
                if i not in union:union[i]={}
                union[i][ri]=selected;associations+=1
                if len(union)>max_pages:return finish("budget")
        considered=len(union)
        out=[None]*len(routes);decoded=0
        if reference_geometry is not None:
            require(type(reference_geometry) is SearchGeometry and reference_geometry.seal is s,"exact scalar baseline")
            if adaptive:
                groups={}
                for ri,r in enumerate(routes):groups.setdefault(r.args()[:-1],[]).append(ri)
                shared={ri for group in groups.values() if len(group)>1 for ri in group}
            else:shared=set()
            for ri,r in enumerate(routes):
                if ri in shared:continue
                res=bounded_search(s,*r.args(),geometry=reference_geometry,**kw).result
                if res.status in ("stale","interference","budget"):return finish(res.status)
                decoded+=res.decoded_pages
                out[ri]=Outcome(res.status,res.hits,res.candidate,res.eligible,res.tied)
        else:shared=set(range(len(routes)))
        if shared:
            hits=[[] for _ in routes]
            for ordinal, per_route in sorted(union.items()):
                if not any(slots for ri,slots in per_route.items() if ri in shared):continue
                recovered=m.pages[ordinal].unbind(m.seed);decoded+=1
                if recovered is None:return finish("interference")
                for ri,slots in per_route.items():
                    if ri not in shared:continue
                    for slot in slots:
                        score,coverage,n=distance(routes[ri].cue,recovered[slot.key],level_weight)
                        if score is None or coverage<min_coverage:return finish("interference")
                        hits[ri].append(Hit(slot.key,score,coverage,n,slot.proof))
            for ri in shared:
                rows=hits[ri]
                if statuses[ri]:out[ri]=Outcome(statuses[ri]);continue
                rows=sorted(rows,key=lambda h:(h.distance,-h.coverage,h.address))
                if not rows:out[ri]=Outcome("unknown");continue
                best=rows[0];ties=sum(x.distance-best.distance<=max(min_margin,1e-8) for x in rows)
                status="distance_abstain" if best.distance>max_score else "ambiguous" if ties>1 else "candidate_only"
                out[ri]=Outcome(status,tuple(rows[:top_k]),best.address if status=="candidate_only" else None,len(rows),ties)
        unavailable=self._live()
        if unavailable:return finish(unavailable)
        proofs=self._verify_proofs(out,routes,level_weight)
        if proofs is None:return finish("interference")
        unavailable=self._live()
        if unavailable:return finish(unavailable)
        # Distinct uncalibrated branch scores never select a global winner.
        # Unknown schema/cue are unqualified branches: no unique proposal.
        candidates=[(i,x.candidate) for i,x in enumerate(out) if x.status=="candidate_only"]
        if any(x.status in ("unknown_schema","unknown_cue") for x in out):status="unqualified"
        elif any(x.status=="ambiguous" for x in out) or len(candidates)>1:status="ambiguous"
        elif len(candidates)==1:status="candidate_only"
        elif all(x.status=="unknown" for x in out):status="unknown"
        else:status="distance_abstain"
        return finish(status,out,proofs,candidates[0] if status=="candidate_only" else None,considered,decoded,associations)

    def verify_current(self,prior,routes,**policy):
        """Recompute, do not accept caller-constructed certificate as authority."""
        if type(prior)is not Certificate:return False
        return prior==self.query(routes,**policy) and prior.status not in ("stale","foreign","interference","budget","unqualified")
