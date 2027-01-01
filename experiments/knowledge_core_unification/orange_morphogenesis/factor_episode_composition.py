"""M454 strict prospective factor-episode router (detached archive audit).

Train-only source labels fit a small declared algebraic family; *real
observed native content*, not expected training labels alone, determines
eligible historical skill episodes. The plan returns source/episode
identities, not answer tokens, and grants no native execution permission.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json

def pin(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _visible(v):
    try:v=tuple(v)
    except TypeError as e:raise ValueError('bounded five visible source factors') from e
    if len(v)!=5 or any(type(x)is not int or not 0<=x<3 for x in v):raise ValueError('bounded five visible source factors')
    return v

def _canonical_role_payload(query,roles,supports):
    # Plans are untrusted public dataclasses; do not rely on arbitrary
    # caller-supplied equality methods or scalar coercion for capability checks.
    return (type(query)is tuple and len(query)==5 and all(type(x)is int and 0<=x<3 for x in query)
        and type(roles)is tuple and len(roles)==2 and all(type(x)is str for x in roles)
        and type(supports)is tuple and len(supports)==2
        and all(type(s)is tuple and all(type(x)is str for x in s)for s in supports))

def _features(v,role):return v[role*2],v[role*2+1],v[4],1

def _predict(w,v,role):return sum(a*b for a,b in zip(w,_features(v,role)))%3

def _fit(rows,role):
    fits=[w for w in product(range(3),repeat=4) if all(_predict(w,r.visible,role)==r.labels[role] for r in rows)]
    return fits[0] if len(fits)==1 else None

@dataclass(frozen=True)
class Episode:
    identity:str
    visible:tuple
    labels:tuple
    observed_roles:tuple
    cleanup:tuple
    receipt_sha:str
    def __post_init__(self):
        object.__setattr__(self,'visible',_visible(self.visible))
        for k in ('labels','observed_roles','cleanup'):object.__setattr__(self,k,tuple(getattr(self,k)))
        if (type(self.identity)is not str or not self.identity or len(self.labels)!=2 or any(type(x)is not int or not 0<=x<3 for x in self.labels)
            or len(self.observed_roles)!=2 or any(type(x)is not bool for x in self.observed_roles) or not self.cleanup
            or any(type(x)is not int or x<0 for x in self.cleanup) or type(self.receipt_sha)is not str or len(self.receipt_sha)!=64 or any(x not in '0123456789abcdef' for x in self.receipt_sha)):
            raise ValueError('explicit source label and native episode witness')

@dataclass(frozen=True)
class EpisodePlan:
    source_owner:str
    generation:str
    cue:tuple
    episodes:tuple
    role_support:tuple
    execution_permitted:bool=False

class FactorEpisodeRouter:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable episode owner')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable episode owner')
        object.__delattr__(self,key)
    def __init__(self,rows,*,source_owner):
        rows=tuple(rows)
        if not rows or any(type(r)is not Episode for r in rows) or len({r.identity for r in rows})!=len(rows) or len({r.receipt_sha for r in rows})!=len(rows) or len({r.visible for r in rows})!=len(rows):
            raise ValueError('independent source/episode receipts required')
        if type(source_owner)is not str or not source_owner:raise ValueError('explicit source owner')
        self.rows=rows;self.owner=source_owner;self.generation=pin([source_owner,[vars(r) for r in rows]])
        self.models=tuple(_fit(rows,i)for i in range(2))
        # Unseen source contexts must be predicted with unique train-only
        # coefficients on the other contexts before any held request.
        self.context_checks=tuple(tuple(self._context_ok(i,c)for c in range(3))for i in range(2));self._sealed=True
    def _context_ok(self,i,c):
        fit=[r for r in self.rows if r.visible[4]!=c];held=[r for r in self.rows if r.visible[4]==c]
        if not fit or not held:return False
        # A completely held context leaves the context coefficient
        # identifiable if both remaining levels are present.
        w=_fit(fit,i)
        return w is not None and all(_predict(w,r.visible,i)==r.labels[i]for r in held)
    def plan(self,visible,*,expected_owner,expected_generation):
        v=_visible(visible)
        if type(expected_owner)is not str or type(expected_generation)is not str or expected_owner!=self.owner or expected_generation!=self.generation:raise ValueError('current exact source episode owner')
        if any(w is None for w in self.models) or not all(all(x)for x in self.context_checks):return None
        candidates=[]
        for i,w in enumerate(self.models):
            code=_predict(w,v,i)
            eligible=[r for r in self.rows if r.labels[i]==code and r.observed_roles[i]]
            if len({r.visible for r in eligible})<2:return None
            # At least two independently observed successful training
            # episodes. Prefer same factor/context, then content-independent ID.
            eligible.sort(key=lambda r:(sum(a!=b for a,b in zip(_features(v,i),_features(r.visible,i))),r.identity))
            candidates.append(eligible)
        pair=next(((r,s)for r in candidates[0]for s in candidates[1]if r.receipt_sha!=s.receipt_sha),None)
        if pair is None:return None
        return EpisodePlan(self.owner,self.generation,v,tuple(r.identity for r in pair),tuple(tuple(r.identity for r in eligible)for eligible in candidates))
    def verify(self,plan):
        if type(plan)is not EpisodePlan or plan.execution_permitted is not False or type(plan.source_owner)is not str or type(plan.generation)is not str or not _canonical_role_payload(plan.cue,plan.episodes,plan.role_support):return False
        try:return self.plan(plan.cue,expected_owner=plan.source_owner,expected_generation=plan.generation)==plan
        except ValueError:return False

    def rebind(self,plan,*,old):
        """Conservative new-generation proof only when local support is identical."""
        if type(old)is not FactorEpisodeRouter or old.owner!=self.owner or not old.verify(plan):
            raise ValueError('verified previous episode owner required')
        current=self.plan(plan.cue,expected_owner=self.owner,expected_generation=self.generation)
        if current is None or old.models!=self.models or old.context_checks!=self.context_checks or (current.episodes,current.role_support)!=(plan.episodes,plan.role_support):
            raise ValueError('episode or support changed; explicit requalification required')
        # IDs alone cannot substitute a different actual receipt.
        before={r.identity:r for r in old.rows};after={r.identity:r for r in self.rows}
        if any(before[k]!=after[k]for role in current.role_support for k in role):
            raise ValueError('source episode bytes changed')
        return current
