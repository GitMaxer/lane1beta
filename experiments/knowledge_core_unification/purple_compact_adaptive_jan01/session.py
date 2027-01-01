"""Adaptive research decoder as a strictly subordinate sole-M read session."""
from ..hkb.contract import require
from ..hkb.affine_capacity import _valid_key
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_compact_sole_jan01.gate import CompactIssued
from ..purple_compact_sole_jan01.carrier import page_valid
from ..purple_compact_walsh_jan01.session import WalshSession
from .decoder import AdaptiveDecoder

class AdaptiveSession(WalshSession):
    def __init__(self,issued,decoder):
        require(type(issued)is CompactIssued and type(decoder)is AdaptiveDecoder,'qualified sole adaptive session')
        self.issued=issued;self.decoder=decoder;decoder.bind(issued)
    def current(self):return super().current()and self.decoder.bound(self.issued)
    def _decode(self,page):
        m=self.issued.memory
        return self.decoder.decode(page)if page_valid(page,m.owner,m.policy)else None
    def _observation_ready(self):
        # Only structural request counters change here. Actual read/proposal
        # still runs the original full current check before AND after decode.
        # Avoid a redundant third full M scan purely for workload observation.
        i=self.issued;g=i.gate
        return self.decoder.bound(i)and g.issued is i and g.pending is None and g.guard.current()
    def read_batch(self,keys):
        if self._observation_ready()and type(keys)is tuple and 0<len(keys)<=256:
            index=self.issued.memory._index
            pages=[index[k]for k in keys if _valid_key(k)and k in index]
            self.decoder.observe(self.issued,pages)
        return super().read_batch(keys)
    def propose(self,routes,**policy):
        if self._observation_ready()and type(routes)is tuple and all(type(r)is Route for r in routes):
            pages=set();m=self.issued.memory
            for r in routes:
                prefix=(*r.location,r.predicate,r.from_role)
                for i,p in enumerate(m.pages):
                    if any(s.key[:5]==prefix and s.key[6]==r.to_role and s.mask&r.cue.mask for s in p.slots):pages.add(i)
            if len(pages)<=policy.get('max_pages',64):self.decoder.observe(self.issued,pages)
        return super().propose(routes,**policy)
