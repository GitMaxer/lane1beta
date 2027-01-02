"""G19 actual calls and oracle audit on independent controlled HKB fixtures."""
from time import perf_counter
from statistics import median
import json
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .active_target_read import acquire

def run():
    rows=[]
    for seed in (3721,3761,3793):
        for ds,dt in ((6,4),(4,6),(8,12)):
            b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6)
            m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
            assert m
            r=tuple(zip(h,s[1].packets[len(f)+len(c):],strict=True));before=b.dumps()
            for query in c[:3]:
                for budget in (1,3,6):
                    candidates=[]
                    # No target truth used for any ordering.
                    for policy in ('overlap','fixed','random'):
                        start=perf_counter();res=acquire(b,a,m,query,r,budget=budget,policy=policy,seed=seed+budget);ms=1000*(perf_counter()-start)
                        assert len(res.ranked)==budget and res.status=='observed_subset_only'
                        candidates.append((policy,res,ms))
                    start=perf_counter();full=acquire(b,a,m,query,r,budget=len(r),policy='fixed');full_ms=1000*(perf_counter()-start)
                    for policy,res,ms in candidates:
                        rows.append(dict(seed=seed,ds=ds,dt=dt,query=query,budget=budget,policy=policy,hit=res.ranked[0].anchor==full.ranked[0].anchor,regret=res.ranked[0].distance-full.ranked[0].distance,hkb_calls=res.hkb_calls,inspected=res.hkb_inspected,target_calls=res.target_calls,ms=ms,oracle_calls=full.hkb_calls,oracle_ms=full_ms))
                assert b.dumps()==before
    summary={}
    for budget in (1,3,6):
        for policy in ('overlap','fixed','random'):
            rr=[r for r in rows if r['budget']==budget and r['policy']==policy]
            summary[f'{policy}/{budget}']=dict(queries=len(rr),hits=sum(r['hit']for r in rr),mean_regret=sum(r['regret']for r in rr)/len(rr),median_calls=median(r['hkb_calls']for r in rr),median_ms=median(r['ms']for r in rr),median_oracle_calls=median(r['oracle_calls']for r in rr),median_oracle_ms=median(r['oracle_ms']for r in rr))
    return dict(caveat='Actual HKB API, synthetic geometry, held target read oracle only after order selection. All observed subsets candidate-only, no full winner or language claim. Report target-only and total including projection qualification separately.',summary=summary,rows=rows)

if __name__=='__main__':print(json.dumps(run(),indent=2))
