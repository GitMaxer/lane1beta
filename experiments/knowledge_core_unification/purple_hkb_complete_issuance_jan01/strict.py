"""Strict complete source issuance, including the actual Atlas event index.

Use this boundary for downstream candidate extraction rather than the earlier
posting-only CompleteSeal alone. The older implementation remains reproducible
as a historical comparator. No mutation, external signature, native action or
fact promotion; owner/process integrity is still trusted inside one epoch.
"""
from .complete import CompleteSeal,CompleteSession
from .interval import query as interval_query
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.inventory import validate_atlas_inventory


def issue(memory,owner):
    epoch=owner._atlas.epoch
    metadata=validate_atlas_inventory(owner)
    complete=CompleteSeal.issue(memory,owner)
    require(complete.epoch==epoch==owner._atlas.epoch and complete.current(),'concurrent source mutation')
    return complete,metadata.metrics


class StrictSession:
    """Strict owner issuance plus numerically guarded candidate-only interface.

    Live evidence inventory is checked at issuance. A legitimate source change
    advances epoch and retires the session; current checks do not claim defense
    from arbitrary post-issue process memory modification. Use the separately
    tested exclusive owner gate for transactional incremental reissuance.
    """
    def __init__(self,sealed,owner):
        epoch=owner._atlas.epoch
        inventory=validate_atlas_inventory(owner)
        self.complete=CompleteSession(sealed,owner)
        require(self.complete.issued.epoch==epoch==owner._atlas.epoch and self.complete.current(),'concurrent source mutation')
        self._metrics=tuple(sorted(inventory.metrics.items()))
    @property
    def metrics(self):return dict(self._metrics)
    def current(self):return self.complete.current()
    def query(self,routes,**policy):
        require(self.current(),'stale strict issuance')
        return interval_query(self.complete,routes,**policy)
