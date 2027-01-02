"""Source-local context metric branches for external witness corrections.

A source revision in one branch invalidates that context, not independent
other contexts. Positive-share mixtures with stale branches refuse in full;
zero-share branches are neither consulted nor advertised in output lineage.
A correction must be explicitly refitted from exact current HKB observations;
no stale shared basis or prior correction is implicitly reused.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..goa_orange_geometry.geometry import _contexts
from .localized_metric import LocalizedMetric
from .witnessed_metric import WitnessedMetricSession,_independent
from .atlas_query import AtlasQueryBatch,AtlasQueryResult,rank_atlas_batch


@dataclass(frozen=True,eq=False)
class LocalEffectFamily:
    branches:tuple[WitnessedMetricSession,...]
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        bs=tuple(self.branches)
        if not 1<=len(bs)<=16 or any(type(b)is not WitnessedMetricSession or len(b.contexts)!=1 for b in bs):raise ValueError('bounded single-context witnessed branches required')
        a=bs[0]
        if len({b.contexts[0]for b in bs})!=len(bs) or any(b.body is not a.body or b.atlas.digest!=a.atlas.digest or b.transform.digest!=a.transform.digest or (b.predicate,b.axis,b.unit)!=(a.predicate,a.axis,a.unit)for b in bs):raise ValueError('one current external HKB chart and distinct contexts required')
        _independent(tuple(s for b in bs for s in b.sets),all(b.strict for b in bs));object.__setattr__(self,'branches',bs)
        LocalizedMetric(tuple(b.model for b in bs))

    @property
    def contexts(self):return tuple(b.contexts[0]for b in self.branches)
    @property
    def model(self):return LocalizedMetric(tuple(b.model for b in self.branches))

    def refit_context(self,context,fit,cal,*,rank,seed=0,reserve=0,min_relative_gain=.02):
        if context not in self.contexts:raise ValueError('unknown local context')
        i=self.contexts.index(context);old=self.branches[i]
        new=WitnessedMetricSession.fit(old.body,old.atlas,old.transform,fit,cal,contexts=(context,),predicate=old.predicate,axis=old.axis,unit=old.unit,rank=rank,seed=seed,reserve=reserve,min_relative_gain=min_relative_gain,strict=old.strict)
        return LocalEffectFamily(self.branches[:i]+(new,)+self.branches[i+1:])

    def rank(self,anchors,queries,*,shares,region_filter=None,candidate_sets=None):
        qs=tuple(queries)
        if not qs or len(qs)>64 or len(set(qs))!=len(qs) or type(anchors)is not tuple or not anchors or len(anchors)>4096 or len(set(anchors))!=len(anchors):raise ValueError('bounded unique queries/candidates required')
        if candidate_sets is not None:
            if type(candidate_sets)is not tuple or len(candidate_sets)!=len(qs) or any(type(s)is not tuple or not s or len(set(s))!=len(s)for s in candidate_sets) or set().union(*(set(s)for s in candidate_sets))!=set(anchors):raise ValueError('explicit scoped candidate union required')
        c=_contexts(shares,len(self.branches));c=np.broadcast_to(c,(len(qs),len(self.branches)))
        first=self.branches[0];fresh={};calls=inspected=0
        for i,b in enumerate(self.branches):
            if np.any(c[:,i]>0):
                ok,n,k=b._fresh_effects();fresh[i]=ok;calls+=n;inspected+=k
        good=[j for j in range(len(qs))if all(fresh[i]for i in np.flatnonzero(c[j]>0))]
        out=[AtlasQueryResult('stale_context_effect_evidence',map_digest=first.transform.digest)for _ in qs]
        if good:
            ss=None if candidate_sets is None else tuple(candidate_sets[j]for j in good)
            selected=anchors if ss is None else tuple(dict.fromkeys(k for s in ss for k in s))
            result=rank_atlas_batch(first.body,first.atlas,first.transform,selected,tuple(qs[j]for j in good),metric=self.model,shares=c[good],region_filter=region_filter,candidate_sets=ss)
            calls+=result.hkb_calls;inspected+=result.hkb_inspected
            for j,r in zip(good,result.results):
                sets=[s for i in np.flatnonzero(c[j]>0)for s in self.branches[i].sets]
                pp={p for s in sets for w in s.receipts for p in w.pins+w.coordinate_pins};rr={role for s in sets for w in s.receipts for role in (w.roles,)+w.coordinate_roles};ee={w.evidence_id for s in sets for w in s.receipts}
                out[j]=replace(r,candidates=tuple(replace(x,pins=tuple(sorted(set(x.pins)|pp)),roles=tuple(sorted(set(x.roles)|rr)),metric_evidence=tuple(sorted(set(x.metric_evidence)|ee)))for x in r.candidates))
        return AtlasQueryBatch(tuple(out),calls,inspected)
