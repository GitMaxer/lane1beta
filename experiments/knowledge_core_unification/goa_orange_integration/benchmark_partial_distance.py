"""G17 conditional interval ranking without filling unknown HKB dimensions."""
import json
from dataclasses import replace
from statistics import median
from time import perf_counter
import numpy as np
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from ..goa_orange.cross_space import extract
from .partial_distance import rank_partial_conditional


def run():
    rows=[]
    for seed in (3109,3137,3163):
        for ds,dt in ((6,4),(4,6),(8,12)):
            body,spec,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,ranks=(1,2),tolerance=.045,min_cal_coverage=.3).candidate;assert m is not None
            before=body.dumps();results=[]
            # This does NOT read held actual target data. Query anchors are
            # observed stable CAL geometry, explicit epsilon hypotheses only.
            for epsilon in (0.,.045):
                for query in c[:3]:
                    start=perf_counter();r=rank_partial_conditional(body,a,m,h,query,epsilon=epsilon);ms=(perf_counter()-start)*1000
                    results.append((epsilon,query,r,ms))
            # Detached audit AFTER conditional selection, not a feature input.
            truth=extract(body,(replace(spec[1],packets=spec[1].packets[len(f)+len(c):]),));target=truth.region('target')
            for epsilon,query,r,ms in results:
                x=np.asarray(a.region('target').point(query).coordinate);dist={k:float(np.sum((np.asarray(target.point(k).coordinate)-x)**2))for k in h};winner=min(dist,key=dist.get)
                covers=int(sum(v.bounds.lower<=dist[v.anchor]<=v.bounds.upper for v in r.candidates))
                rows.append(dict(seed=seed,source_width=ds,target_width=dt,epsilon=epsilon,query=query,candidates=len(r.candidates),covered_true=covers,possible=len(r.possible_winners),true_winner_possible=winner in r.possible_winners,separated=r.conditional_winner is not None,separated_correct=r.conditional_winner==winner if r.conditional_winner else None,hkb_calls=r.hkb_calls,held_audit_calls=truth.hkb_calls,ms=ms,unknown_rank=int(m.map.unknown_target_rank)))
            assert body.dumps()==before
    summary={}
    for e in (0.,.045):
        rr=[r for r in rows if r['epsilon']==e];summary[str(e)]=dict(queries=len(rr),candidate_intervals=sum(r['candidates']for r in rr),true_distance_covered=sum(r['covered_true']for r in rr),true_winner_possible=sum(r['true_winner_possible']for r in rr),separated=sum(r['separated']for r in rr),median_possible=median(r['possible']for r in rr),hkb_calls=sum(r['hkb_calls']for r in rr),median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual HKB KnowledgeBody.read/Frame synthetic rank-limited fixture. Conditional geometry bounds assume overlap error <= explicitly declared epsilon and target inside conservative simplex product ball. Epsilon scenario is not a guaranteed held error; coverage audit reads held target data after selection. Full oracle nearest not available to partial reader. No mean filling, no fact, no graph, no native claim.',rows=rows,summary=summary)

if __name__=='__main__':print(json.dumps(run(),indent=2))
