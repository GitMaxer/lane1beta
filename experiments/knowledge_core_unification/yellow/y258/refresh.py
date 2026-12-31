"""Conservative source-local reuse of a qualified cohort on current HKB M.
No second owner, no reliance on a caller's changed-key list, no stale read.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y254.cohort import Coupling

def _page_pin(page):
    h=sha256(encode([(s.key,s.mask,s.proof) for s in page.slots]));h.update(page.signal)
    return h.hexdigest()
def _inventory(body,key):
    # All variants of every event on the address, not just winning or prior pins.
    ids=body._postings.get(key[:6],{});out=[]
    for eid,count in sorted(ids.items()):
        ev=body._atlas.event(body._owner,eid);rows=body._members_of(ev)
        out.append((eid,count,ev.status,tuple(sorted(_receipt(p) for p,_ in rows))))
    return tuple(out)
def _snapshot(m,keys):
    body=m.owner;pages={}
    for page in m.pages:
        digest=None
        for slot in page.slots:
            if slot.key in keys:
                if digest is None:digest=_page_pin(page)
                pages[slot.key]=digest
    if len(pages)!=len(keys):return None
    caps=(body._owner.namespace,tuple(sorted(body.roles.items())),body._minimum,body._fast,body._deep,
          tuple((k[5],body._anchors[k[5]].digest) for k in keys))
    return caps,tuple((k,pages[k],_inventory(body,k)) for k in keys)

@dataclass(frozen=True)
class Cache:
    plan:Coupling
    fit:tuple
    cal:tuple
    snapshot:tuple
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return sha256(encode(['yellow.cohort-source-reuse.v1',self.plan._seal,self.fit,self.cal,self.snapshot])).hexdigest()

    @classmethod
    def compile(cls,memory,fit,cal,left,right):
        plan=Coupling.compile(memory,fit,cal,left,right)
        if plan is None:return None
        after=_snapshot(memory,fit+cal)
        if after is None or not plan.current():return None
        out=cls(plan,fit,cal,after);object.__setattr__(out,'_seal',out.fingerprint())
        return out

    def refresh(self,memory):
        """Return (new current cache, reuse/fallback status); never serve old plan."""
        if type(memory) is not Memory or memory.owner is not self.plan.memory.owner or (memory.width,memory.seed,memory.predicates)!=(self.plan.memory.width,self.plan.memory.seed,self.plan.memory.predicates):
            raise ValueError('same HKB owner and binding layout required')
        if not memory.current() or not memory.content_current():return None,'invalid_memory'
        if not self._seal or self._seal!=self.fingerprint() or self.plan._seal!=self.plan.fingerprint() or not self.plan.memory.content_current():
            return None,'invalid_prior'
        after=_snapshot(memory,self.fit+self.cal)
        if after is not None and after==self.snapshot and memory.current():
            # Previously verified exact page bytes + all current Atlas inventories unchanged.
            # Reissue the immutable learned statistic to the *new* generation, not old M.
            plan=replace(self.plan,memory=memory);object.__setattr__(plan,'_seal',plan.fingerprint())
            out=Cache(plan,self.fit,self.cal,after);object.__setattr__(out,'_seal',out.fingerprint())
            return (out,'reused') if plan.current() else (None,'stale')
        out=Cache.compile(memory,self.fit,self.cal,*self.plan.facets)
        return out,'full_revalidated' if out is not None else 'refused'
