"""G18 simplex tightening vs conservative ball, same observed partial inputs."""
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
            for epsilon in (0.,.045):
                for query in c[:3]:
                    out={};tim={}
                    for method in ('ball','simplex'):
                        start=perf_counter();out[method]=rank_partial_conditional(body,a,m,h,query,epsilon=epsilon,method=method);tim[method]=(perf_counter()-start)*1000
                    results.append((epsilon,query,out,tim))
            truth=extract(body,(replace(spec[1],packets=spec[1].packets[len(f)+len(c):]),));target=truth.region('target')
            for e,query,out,tim in results:
                x=np.asarray(a.region('target').point(query).coordinate);dist={k:float(np.sum((np.asarray(target.point(k).coordinate)-x)**2))for k in h};winner=min(dist,key=dist.get);ball={p.anchor:p.bounds for p in out['ball'].candidates};new={p.anchor:p.bounds for p in out['simplex'].candidates};assert set(new)<=set(ball)
                for k,v in new.items():assert v.lower>=ball[k].lower-1e-10 and v.upper<=ball[k].upper+1e-10
                rows.append(dict(seed=seed,source_width=ds,target_width=dt,epsilon=e,ball_count=len(ball),simplex_count=len(new),strict_narrowed=sum(v.lower>ball[k].lower+1e-10 or v.upper<ball[k].upper-1e-10 for k,v in new.items()),median_width_ratio=median((v.upper-v.lower)/max(1e-20,ball[k].upper-ball[k].lower)for k,v in new.items()),ball_covered=sum(v.lower<=dist[k]<=v.upper for k,v in ball.items()),simplex_covered=sum(v.lower<=dist[k]<=v.upper for k,v in new.items()),ball_possible=len(out['ball'].possible_winners),simplex_possible=len(out['simplex'].possible_winners),ball_winner_possible=winner in out['ball'].possible_winners,simplex_winner_possible=winner in out['simplex'].possible_winners,simplex_separated=out['simplex'].conditional_winner is not None,ball_calls=out['ball'].hkb_calls,simplex_calls=out['simplex'].hkb_calls,ball_ms=tim['ball'],simplex_ms=tim['simplex']))
            assert body.dumps()==before
    summary={}
    for e in (0.,.045):
        rr=[r for r in rows if r['epsilon']==e];summary[str(e)]=dict(queries=len(rr),candidate_intervals=sum(r['simplex_count']for r in rr),strict_narrowed=sum(r['strict_narrowed']for r in rr),median_width_ratio=median(r['median_width_ratio']for r in rr),ball_covered=sum(r['ball_covered']for r in rr),simplex_covered=sum(r['simplex_covered']for r in rr),ball_possible=median(r['ball_possible']for r in rr),simplex_possible=median(r['simplex_possible']for r in rr),simplex_winner_possible=sum(r['simplex_winner_possible']for r in rr),simplex_separated=sum(r['simplex_separated']for r in rr),median_time_ratio=median(r['simplex_ms']/r['ball_ms']for r in rr))
    return dict(caveat='Same actual HKB API partial fixture and epsilon assumptions as G17. Product simplex propagation with outward float slack, no formal floating certificate, no meanfill or native evidence. Target truth audit after candidate geometry only.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
