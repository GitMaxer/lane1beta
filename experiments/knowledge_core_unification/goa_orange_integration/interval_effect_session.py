"""HKB-bound interval-censored candidate geometry, exact interval semantics."""
from dataclasses import dataclass,field,replace
import numpy as np
from ..goa_orange_geometry.geometry import ContextMetric,ProductChart,EffectBatch
from .interval_metric import fit_interval,score
from .witnessed_metric import ObservationSet,_qualify_map,_observations,_independent,_sha
from .atlas_query import AtlasQueryBatch,AtlasQueryResult,rank_atlas_batch


@dataclass(frozen=True,eq=False)
class IntervalEffectSession:
    body:object
    atlas:object
    transform:object
    fit_observations:ObservationSet
    cal_observations:ObservationSet
    model:ContextMetric
    midpoint_diagnostic:ContextMetric
    endpoint_diagnostics:tuple[ContextMetric,ContextMetric]
    calibrated:bool
    cal_scores:tuple[tuple[str,float],...]
    setup_calls:int
    setup_inspected:int
    execution_permitted:bool=field(default=False,init=False)

    @classmethod
    def fit(cls,body,atlas,transform,fit,cal,*,contexts,predicate,axis,unit,dims,ridge=.0001,min_relative_gain=.02):
        if not np.isfinite(min_relative_gain)or not 0<=min_relative_gain<1:raise ValueError('valid independent CAL gate required')
        calls,inspected=_qualify_map(body,atlas,transform);context=tuple(contexts)
        kw=dict(predicate=predicate,axis=axis,unit=unit,interval_bounds=True)
        a=_observations(body,atlas,transform,context,fit,**kw);b=_observations(body,atlas,transform,context,cal,**kw);_independent((a,b),True)
        chart=ProductChart(tuple(dims),(0.,)*len(dims));m=fit_interval(chart,a.batch,ridge=ridge);mid=ContextMetric.fit(chart,a.batch.midpoint_diagnostic(),ridge=ridge)
        prior=ContextMetric(chart,np.ones_like(m.weights),transform.digest,a.batch.evidence_ids)
        endpoint=lambda values:ContextMetric.fit(chart,EffectBatch(a.batch.left,a.batch.right,a.batch.context,values,a.batch.evidence_ids,a.batch.source_groups,transform.digest),ridge=ridge)
        low,high=endpoint(a.batch.low),endpoint(a.batch.high)
        ms,cs,ls,hs,ps=(score(x,b.batch)for x in (m,mid,low,high,prior))
        # A broad interval that every baseline satisfies provides no independent
        # evidence of benefit. Midpoint control does not become an HKB fact.
        promoted=ms<(1-min_relative_gain)*min(cs,ls,hs,ps)
        return cls(body,atlas,transform,a,b,m,mid,(low,high),promoted,(('interval',ms),('midpoint',cs),('low_endpoint',ls),('high_endpoint',hs),('prior',ps)),calls+a.calls+b.calls,inspected+a.inspected+b.inspected)

    def rank(self,anchors,queries,*,shares,candidate_sets=None):
        qs=tuple(queries)
        if not qs or len(qs)>64 or len(set(qs))!=len(qs):raise ValueError('bounded unique queries required')
        if not self.calibrated:return AtlasQueryBatch(tuple(AtlasQueryResult('interval_no_qualified_gain',map_digest=self.transform.digest)for _ in qs),0,0)
        rr=self.fit_observations.receipts+self.cal_observations.receipts;calls=inspected=0;ok=True
        for w in rr:
            f=self.body.read(w.request.packet);calls+=1;inspected+=f.inspected
            if _sha(f.wire())!=w.frame_sha:ok=False
        if not ok:return AtlasQueryBatch(tuple(AtlasQueryResult('stale_interval_evidence',map_digest=self.transform.digest)for _ in qs),calls,inspected)
        batch=rank_atlas_batch(self.body,self.atlas,self.transform,anchors,qs,metric=self.model,shares=shares,candidate_sets=candidate_sets)
        pp={p for w in rr for p in w.pins+w.coordinate_pins};roles={r for w in rr for r in (w.roles,)+w.coordinate_roles};ids={w.evidence_id for w in rr}
        out=tuple(replace(r,candidates=tuple(replace(v,pins=tuple(sorted(set(v.pins)|pp)),roles=tuple(sorted(set(v.roles)|roles)),metric_evidence=tuple(sorted(set(v.metric_evidence)|ids)))for v in r.candidates))for r in batch.results)
        return AtlasQueryBatch(out,calls+batch.hkb_calls,inspected+batch.hkb_inspected)
