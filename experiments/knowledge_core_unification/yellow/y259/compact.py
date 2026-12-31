"""Streaming receipt/page manifest for source-local cohort reuse.
Same proof as Y258, SHA-256 commitments instead of duplicate receipt tables.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y254.cohort import Coupling
from ..y258.refresh import _page_pin,_inventory

def manifest(memory,keys):
    body=memory.owner;wanted=set(keys);pages={}
    for page in memory.pages:
        digest=None
        for slot in page.slots:
            if slot.key in wanted:
                if digest is None:digest=_page_pin(page)
                pages[slot.key]=digest
    if len(pages)!=len(keys):return None
    h=sha256(b'yellow.cohort.manifest.v1')
    def part(value):
        data=encode(value);h.update(len(data).to_bytes(8,'little'));h.update(data)
    part((body._owner.namespace,tuple(sorted(body.roles.items())),body._minimum,body._fast,body._deep))
    for k in keys:
        part((k,body._anchors[k[5]].digest,pages[k],_inventory(body,k)))
    return h.hexdigest()

@dataclass(frozen=True)
class Compact:
    plan:Coupling
    manifest:str
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return sha256(encode(['yellow.cohort.compact.v1',self.plan._seal,self.manifest])).hexdigest()

    def splits(self):
        n=sum(sum(r) for r in self.plan.counts);keys=tuple(k for k,_ in self.plan.witnesses)
        if len(keys)!=n+self.plan.val_count:raise ValueError('cohort count mismatch')
        return keys[:n],keys[n:]

    @classmethod
    def compile(cls,memory,fit,cal,left,right):
        plan=Coupling.compile(memory,fit,cal,left,right)
        if plan is None:return None
        digest=manifest(memory,fit+cal)
        if digest is None or not plan.current():return None
        out=cls(plan,digest);object.__setattr__(out,'_seal',out.fingerprint())
        return out

    def refresh(self,memory):
        if type(memory) is not Memory or memory.owner is not self.plan.memory.owner or (memory.width,memory.seed,memory.predicates)!=(self.plan.memory.width,self.plan.memory.seed,self.plan.memory.predicates):
            raise ValueError('same HKB owner and binding layout required')
        if not memory.current() or not memory.content_current():return None,'invalid_memory'
        if not self._seal or self._seal!=self.fingerprint() or self.plan._seal!=self.plan.fingerprint() or not self.plan.memory.content_current():
            return None,'invalid_prior'
        fit,cal=self.splits();digest=manifest(memory,fit+cal)
        if digest is not None and digest==self.manifest and memory.current():
            plan=replace(self.plan,memory=memory);object.__setattr__(plan,'_seal',plan.fingerprint())
            out=Compact(plan,digest);object.__setattr__(out,'_seal',out.fingerprint())
            return (out,'reused') if plan.current() else (None,'stale')
        out=Compact.compile(memory,fit,cal,*self.plan.facets)
        return out,'full_revalidated' if out is not None else 'refused'
