"""M83 exact prepared bounded batch for source-qualified state-goal owner.
Verify complete immutable snapshot once per batch against trusted current
pins. Snapshot is not itself a revocation channel.
"""
from dataclasses import dataclass,field
from .intervention_geometry import _pin,Prediction
from .goal_context_owner import Owner,Registry,verify,_read_verified
@dataclass(frozen=True)
class PreparedGoalContext:
    owner:Owner
    registry:Registry
    owner_pin:str
    registry_pin:str
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('prepared-goal-context.v1',self.owner_pin,self.registry_pin,self.owner.digest(),self.registry.digest()))
    def read_many(self,queries,*,expected_owner,expected_registry,expected_plan):
        if type(queries)is not tuple or not 1<=len(queries)<=4096 or any(type(q)is not tuple or len(q)!=3 or type(q[2])is not bool for q in queries):raise ValueError('bounded frame/cue/strict batch')
        actual=self.digest()
        if self._seal!=actual or actual!=expected_plan or self.owner_pin!=expected_owner or self.registry_pin!=expected_registry:return tuple(Prediction('foreign_generation',None) for _ in queries)
        return tuple(_read_verified(self.owner,self.registry,f,q,strict=s) for f,q,s in queries)
def prepare(owner,registry,*,expected_owner,expected_registry):
    verify(owner,registry,expected_owner,expected_registry)
    p=PreparedGoalContext(owner,registry,expected_owner,expected_registry);object.__setattr__(p,'_seal',p.digest());return p
