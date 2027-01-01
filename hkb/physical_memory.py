"""Conservative, read-only views over the organism's physical interpretations."""
from dataclasses import dataclass, replace
import numpy as np
from .registry import LawIndex, LawRecord


@dataclass(frozen=True)
class PhysicalMemory:
    """Append outcomes, preserve objections, never replace an observation."""
    history: tuple = ()
    excluded: frozenset = frozenset()

    def learn(self, plan, read, isolated_read):
        decision = plan.confirm(read, isolated_read)
        if any(d.key == decision.key for d in self.history):
            return self
        return replace(self, history=self.history+(decision,))

    def without(self, source):
        """Withdraw a provenance group across all scientific readings at once."""
        if not any(source in d.origin.groups for d in self.history):
            raise ValueError("unknown source")
        return replace(self, excluded=self.excluded | {source})

    def affected(self, source):
        return tuple(d for d in self.history if source in d.origin.groups)

    def resolve(self, base):
        candidates = [d for d in self.history
                      if d.plan.study.coordinate.laws[0] == base
                      and not self.excluded.intersection(d.origin.groups)]
        withdrawn = {d.previous for d in candidates if d.status == "revoked"}
        active = [d for d in candidates if d.previous and d.previous not in withdrawn
                  and d.status == "conditional" and d.revision is not None]
        # Never settle divergent versions by arrival order.
        return active[0] if len(active) == 1 else None

    @property
    def index(self):
        parents = {d.plan.study.coordinate.laws[0] for d in self.history}
        return LawIndex(LawRecord.numerical(d.revision)
                        for law in parents if (d := self.resolve(law)))

    def predict(self, panel):
        if not panel.blind:
            raise ValueError("need a masked target")
        current = self.resolve(panel.law)
        return current.predict(panel) if current else np.array(panel.base)
