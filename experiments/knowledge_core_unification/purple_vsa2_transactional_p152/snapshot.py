"""Atomic research snapshot of source lanes and numerical sense pages."""
from dataclasses import dataclass
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_incremental_pages_p150.refresh import Refresh
from ..purple_vsa2_incremental_codebook_p151.reuse import Reuse
from ..purple_vsa2_domain_alias_p139.alias import Aware,AliasMemory
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,_pin
from ..purple_vsa2_context_consensus_p125.multi import Candidate

@dataclass(frozen=True,init=False)
class Snapshot:
    plan:Plan
    batch:Batch
    revision:int
    parent:str|None
    pin:str
    @classmethod
    def _build(cls,lanes,m,aliases,width,seed,previous):
        if type(m) is not SenseMemory or type(aliases) is not AliasMemory:raise ValueError('typed current evidence')
        g,l,d,s,j=lanes
        old=previous.plan.aware.base if previous is not None else None
        numeric=Refresh.compile(m,width,seed,old);a=Aware(numeric,aliases)
        pins=(g.digest,l.digest,d.digest,s.digest,j.digest,a.pin)
        p=Plan(g,l,d,s,j,a,pins) # verifies global independent source lanes before result
        c=Reuse.compile(numeric,previous.batch.code if previous is not None else None)
        b=Batch(p,c);revision=0 if previous is None else previous.revision+1;parent=None if previous is None else previous.pin
        pin=_pin(('P152',revision,parent,p.digest,c.pin))
        obj=object.__new__(cls)
        for k,v in dict(plan=p,batch=b,revision=revision,parent=parent,pin=pin).items():object.__setattr__(obj,k,v)
        return obj
    @classmethod
    def create(cls,lanes,m,aliases,width,seed):return cls._build(lanes,m,aliases,width,seed,None)
    def advance(self,lanes,m,aliases,*,expected_current):
        if expected_current!=self.pin:raise ValueError('stale snapshot parent')
        old=self.plan.aware.base
        # Must not reuse a source/group revoked in a preceding snapshot. The
        # ordinary immutable memory API enforces revision/retirement; here check
        # that caller did not silently discard existing tombstones.
        for before,after in zip((self.plan.lexical,self.plan.domain,self.plan.scope,self.plan.connector, self.plan.aware.memory,self.plan.aware.aliases),(*lanes[1:],m,aliases)):
            if not set(before.retired)<=set(after.retired):raise ValueError('retirement lineage rollback')
        return self._build(lanes,m,aliases,old.width,old.seed,self)
    def read(self,rows,*,expected_current):
        if expected_current!=self.pin:return [Candidate('stale_lane') for _ in rows],0
        return self.batch.read(rows,expected_pins=self.plan.pins,expected_plan=self.plan.digest,expected_code=self.batch.code.pin)
