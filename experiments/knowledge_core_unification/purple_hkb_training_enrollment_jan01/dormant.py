"""An inert retained descriptor. It can never produce a hypothesis itself."""
from dataclasses import dataclass

@dataclass(frozen=True,slots=True)
class Dormant:
    observer:object
    feature:int
    spec:object
    descriptor:bytes
    reason:str='retired; external current-source requalification required'
    retired:bool=True
    def current(self):return False
    def advance(self,prior,transition):
        return dict(status='retired_explicit_requalification',reason=self.reason,source_replayed=False)
    def requalify(self):
        raise ValueError('dormant recovery requires explicit independent current guard')
