"""Conservative admission of parent-only known-mask restriction memory.
Counts parent model, directory, payload and current derived basis arrays.
The cold source journal is shared by both arms and reported separately.
"""
from dataclasses import dataclass
from ..hkb.contract import require
from .adaptive import _live,_full_cost
from .lazy_restriction import LazyRestrictionMemory
from .orthogonal import OrthoMemory

@dataclass(frozen=True)
class Decision:
    full_bytes:int
    lazy_persistent_bytes:int
    lazy_with_basis_bytes:int
    selected:str
    minimum_saving:float
    inactive_catalog_bytes:int

def _cost(body,predicates,charts,width,seed,limit,residual_limit,minimum_saving,lazy=None):
    if lazy is None:
        lazy=LazyRestrictionMemory.acquire(body,predicates,charts,width=width,seed=seed,limit=limit,residual_limit=residual_limit)
    else:lazy=lazy.refresh()
    a=lazy.allocation()
    full=_full_cost(body,predicates,width,seed,_live(body,predicates))
    persisted=sum(a[k] for k in ("payload","directory","chart_bytes","generation_and_epoch"))
    with_basis=persisted+a["derived_basis_array_bytes"]
    choose=with_basis<=(1-minimum_saving)*full
    d=Decision(full,persisted,with_basis,"lazy" if choose else "full",minimum_saving,
               0 if choose else sum(c.nbytes() for c in charts))
    return lazy if choose else OrthoMemory.acquire(body,predicates,width=width,seed=seed),d

@dataclass(frozen=True)
class LazyPolicyMemory:
    backend:object
    charts:tuple
    limit:int
    residual_limit:int
    minimum_saving:float
    decision:Decision
    @classmethod
    def acquire(cls,body,predicates,charts,*,width=256,seed=9413,limit=32,residual_limit=0,minimum_saving=.03):
        require(type(minimum_saving)is float and 0<=minimum_saving<1,"byte threshold")
        predicates=tuple(sorted(predicates))
        b,d=_cost(body,predicates,charts,width,seed,limit,residual_limit,minimum_saving)
        return cls(b,charts,limit,residual_limit,minimum_saving,d)
    def refresh(self):
        b=self.backend
        require(b._same_owner(),"owner replaced")
        if not all(c.current() for c in self.charts):
            # No stale chart-derived M; use exact raw full representation and
            # require explicit new chart qualification for compression.
            o=OrthoMemory.acquire(b.owner,b.predicates,width=b.width,seed=b.seed)
            a=o.allocation();cost=sum(a[k] for k in ("payload","directory","generation_and_epoch"))
            return LazyPolicyMemory(o,(),self.limit,self.residual_limit,self.minimum_saving,
                                    Decision(cost,0,0,"full",self.minimum_saving,sum(c.nbytes() for c in self.charts)))
        new,d=_cost(b.owner,b.predicates,self.charts,b.width,b.seed,self.limit,self.residual_limit,self.minimum_saving,
                    lazy=b if type(b)is LazyRestrictionMemory else None)
        return LazyPolicyMemory(new,self.charts,self.limit,self.residual_limit,self.minimum_saving,d)
