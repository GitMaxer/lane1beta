"""Inert retained feature/scope checkpoint descriptor, never a hypothesis."""
from dataclasses import dataclass
@dataclass(frozen=True,slots=True)
class DormantFeature:
    view:object
    feature:int
    spec:object
    descriptor:bytes
    retired:bool=True
    def current(self):return False
