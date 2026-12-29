"""Experimental source-relative angular gap, on attested resident input anchors.

For unit anchors a_i and unit query q, (q·a_i-q·a_j)/||a_i-a_j||
is signed normal distance to the equal-cosine decision plane. The minimum
over ALL rivals is the relevant boundary, not necessarily raw runner-up.
No change to the original native recurrence, anchor bank or default policy.
"""
from __future__ import annotations

import math
import torch

MIN_SEPARATION=1e-8
KINDS=("relative","bisector")


def geometry_metrics(ranks,separations):
    """Minimum across every rival; ambiguous duplicate fails closed."""
    if len(ranks)<2:
        return dict(valid=False,reason="insufficient_rivals",relative=None,bisector=None,
                    min_separation=None,relative_rival=None,bisector_rival=None)
    winner,score=ranks[0]
    pairs=[]
    for eid,v in ranks[1:]:
        delta=float(separations[eid]);gap=float(score-v)
        if not math.isfinite(delta) or delta<0 or not math.isfinite(gap):
            raise ValueError("Nonfinite or invalid source geometry")
        pairs.append((eid,gap,delta))
    smallest=min(p[2] for p in pairs)
    if smallest<=MIN_SEPARATION:
        return dict(valid=False,reason="near_duplicate_anchor",relative=None,bisector=None,
                    min_separation=smallest,relative_rival=None,bisector_rival=None)
    if any(p[1]<=0 for p in pairs):
        return dict(valid=False,reason="nonunique_top",relative=None,bisector=None,
                    min_separation=smallest,relative_rival=None,bisector_rival=None)
    rel,ri=min((g/d,eid) for eid,g,d in pairs)
    bis,bi=min((g/math.sqrt(2*d),eid) for eid,g,d in pairs)
    return dict(valid=True,reason="strict_top",relative=rel,bisector=bis,
                min_separation=smallest,relative_rival=ri,bisector_rival=bi)


def geometry_choose(ranks,metrics,policy):
    if not metrics["valid"] or len(ranks)<2:return None
    eid,score=ranks[0];gap=score-ranks[1][1]
    if score<policy.threshold or gap<=0 or gap<policy.margin:return None
    return eid if metrics[policy.geometry_kind]>=policy.geometry_threshold else None


class AnchorGeometry:
    """Bounded closed-scope separation witness; all scores remain exact raw cosine."""
    def __init__(self,owner,active):
        self.ids=tuple(sorted(active))
        ledger=owner.cam_sensory_anchors
        self.ledger_ids=frozenset(ledger)
        self.bank_count=len(owner.episodes)
        self.dht_ids=frozenset(owner.vsa_dht.episodes_vsa)
        self.refs=tuple((eid,active[eid][0],active[eid][1],active[eid][1]["input"],
                         active[eid][1]["input"]._version,owner.episodes[active[eid][0]])
                        for eid in self.ids)
        if self.ids:
            unit=torch.stack([r[3].detach().double() for r in self.refs])
            unit=unit/unit.norm(dim=1,keepdim=True)
            self.delta=(1.-(unit@unit.T).clamp(-1.,1.)).tolist()
        else:self.delta=[]

    def metrics_for_rank(self,ranks):
        if len(ranks)<2:return geometry_metrics(ranks,{})
        idx=self.ids.index(ranks[0][0])
        return geometry_metrics(ranks,{eid:self.delta[idx][j] for j,eid in enumerate(self.ids)})

    def radial(self,ranks,metrics):
        from .cam_sensory_radial import radial_metrics
        if not ranks:return radial_metrics(ranks,{},metrics)
        idx=self.ids.index(ranks[0][0])
        return radial_metrics(ranks,{eid:self.delta[idx][j] for j,eid in enumerate(self.ids)},metrics)

    def scan(self,owner,q):
        from .cam_sensory_anchor import _cos,_rank
        ledger=owner.cam_sensory_anchors
        if (frozenset(ledger)!=self.ledger_ids or len(owner.episodes)!=self.bank_count
            or frozenset(owner.vsa_dht.episodes_vsa)!=self.dht_ids
            or any(ledger.get(eid) is not entry or entry.get("input") is not ref
                   or ref._version!=version or owner.episodes[i] is not row
                   for eid,i,entry,ref,version,row in self.refs)):
            return [],dict(valid=False,reason="stale_geometry_scope",relative=None,bisector=None,
                    min_separation=None,relative_rival=None,bisector_rival=None)
        ranks=_rank({eid:_cos(q,ref) for eid,_,_,ref,_,_ in self.refs},self.ids)
        if len(ranks)<2:return ranks,geometry_metrics(ranks,{})
        idx=self.ids.index(ranks[0][0])
        return ranks,geometry_metrics(ranks,{eid:self.delta[idx][j] for j,eid in enumerate(self.ids)})
