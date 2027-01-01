"""Pre-outcome choice. No retry/fallback based on measured transaction result."""
from dataclasses import dataclass
from .bulk import transact
from ..purple_delta_source_20270101.persistent import leaves

@dataclass(frozen=True)
class Policy:
    threshold:float
    calibrated_on:tuple
    def __post_init__(self):
        if not (0.<=self.threshold<=1.01):
            raise ValueError("invalid threshold")
    def select(self,pair,changes=None,*,group=None):
        if (changes is None)==(group is None):
            raise ValueError("exactly one transaction kind")
        active_tiles=sum(1 for _ in leaves(pair.source.root,pair.source.depth))
        touched=(pair.source.group_tiles(group) if group is not None
                 else tuple(sorted({event[0][0] for event in changes})))
        fraction=len(touched)/max(active_tiles,1)
        return ("bulk" if fraction>=self.threshold else "delta"),fraction
    def transact(self,pair,changes,expected_head,*,group=None):
        data=tuple(changes) if changes is not None else None
        route,fraction=self.select(pair,data,group=group)
        if route=="bulk":out,metrics=transact(pair,data,expected_head,group=group)
        elif group is not None:out,metrics=pair.revoke_group(group,expected_head)
        else:out,metrics=pair.transact(data,expected_head)
        return out,dict(metrics,route=route,touched_fraction=fraction)
