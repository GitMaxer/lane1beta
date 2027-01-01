"""M460: source-owned role plan from actual independent acquisition receipts.

The source geometry is the declared affine mod-3 family fit *only* to the
TRAIN source observations. The physical bank holds separate, independently
acquired single-role prompts that were actually expressed by the owner.
The selector receives visible factors and returns historical prompt IDs,
not target tokens or desired output lengths. These leases are research-only.
"""
from dataclasses import dataclass
from itertools import product
from .factor_episode_composition import _visible,_features,_predict,pin,_canonical_role_payload

@dataclass(frozen=True)
class SourceExample:
    visible:tuple
    labels:tuple
    identity:str
    def __post_init__(self):
        object.__setattr__(self,'visible',_visible(self.visible));object.__setattr__(self,'labels',tuple(self.labels))
        if type(self.identity)is not str or not self.identity or len(self.labels)!=2 or any(type(x)is not int or not 0<=x<3 for x in self.labels):raise ValueError('observed source factor categories')

@dataclass(frozen=True)
class AcquiredRole:
    role:int
    code:int
    prompt_id:str
    source_case:str
    visible:tuple
    receipt_sha:str
    def __post_init__(self):
        object.__setattr__(self,'visible',_visible(self.visible))
        if type(self.role)is not int or self.role not in (0,1) or type(self.code)is not int or self.code not in (0,1,2) or type(self.prompt_id)is not str or not self.prompt_id or type(self.source_case)is not str or not self.source_case or type(self.receipt_sha)is not str or len(self.receipt_sha)!=64 or any(x not in 'abcdef0123456789'for x in self.receipt_sha):raise ValueError('actual native acquisition receipt required')

@dataclass(frozen=True)
class ReadbackPlan:
    owner:str
    generation:str
    query:tuple
    roles:tuple
    supports:tuple
    execution_permitted:bool=False

class SourceRoleReadbackBank:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable role bank')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable role bank')
        object.__delattr__(self,key)
    def __init__(self,rows,acquired,*,owner,source_sha):
        rows=tuple(rows);acquired=tuple(acquired)
        if not rows or any(type(r)is not SourceExample for r in rows) or len({r.identity for r in rows})!=len(rows):raise ValueError('independent source examples')
        if any(type(r)is not AcquiredRole for r in acquired) or len({r.prompt_id for r in acquired})!=len(acquired) or len({r.receipt_sha for r in acquired})!=len(acquired):raise ValueError('independent physical skill receipts')
        if type(owner)is not str or not owner or type(source_sha)is not str or len(source_sha)!=64 or any(x not in 'abcdef0123456789'for x in source_sha):raise ValueError('exact owner/source identity required')
        lookup={r.identity:r for r in rows}
        if any(r.source_case not in lookup or r.visible!=lookup[r.source_case].visible or r.code!=lookup[r.source_case].labels[r.role] for r in acquired):raise ValueError('physical role must match known source observation')
        def fit(rr,role):
            models=[w for w in product(range(3),repeat=4)if all(_predict(w,r.visible,role)==r.labels[role]for r in rr)]
            return models[0]if len(models)==1 else None
        self.owner=owner;self.source_sha=source_sha;self.rows=rows;self.acquired=acquired
        self.model=tuple(fit(rows,i)for i in range(2))
        checks=[]
        for i in range(2):
            fold=[]
            for c in range(3):
                w=fit(tuple(r for r in rows if r.visible[4]!=c),i);held=tuple(r for r in rows if r.visible[4]==c)
                fold.append(bool(held)and w is not None and all(_predict(w,r.visible,i)==r.labels[i]for r in held))
            checks.append(tuple(fold))
        self.checks=tuple(checks)
        self.generation=pin([owner,source_sha,[vars(r)for r in rows],[vars(r)for r in acquired]])
        self._sealed=True
    def plan(self,visible,*,owner,generation):
        v=_visible(visible)
        if type(owner)is not str or type(generation)is not str or owner!=self.owner or generation!=self.generation:raise ValueError('stale or foreign role acquisition bank')
        if not all(all(x)for x in self.checks)or any(w is None for w in self.model):return None
        supports=[]
        for i,w in enumerate(self.model):
            code=_predict(w,v,i)
            rr=[r for r in self.acquired if r.role==i and r.code==code]
            if len({r.source_case for r in rr})<2 or len({r.visible[4]for r in rr})<2:return None
            rr.sort(key=lambda r:(sum(a!=b for a,b in zip(_features(v,i),_features(r.visible,i))),r.prompt_id))
            supports.append(tuple(r.prompt_id for r in rr))
        return ReadbackPlan(self.owner,self.generation,v,tuple(r[0]for r in supports),tuple(supports))
    def verify(self,plan):
        if type(plan)is not ReadbackPlan or plan.execution_permitted is not False or type(plan.owner)is not str or type(plan.generation)is not str or not _canonical_role_payload(plan.query,plan.roles,plan.supports):return False
        try:return self.plan(plan.query,owner=plan.owner,generation=plan.generation)==plan
        except ValueError:return False
