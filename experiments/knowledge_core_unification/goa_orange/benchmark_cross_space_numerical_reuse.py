"""G35 compare G34 exact union reads with/without local numeric reconstruction reuse."""
from dataclasses import replace
from statistics import median
from time import perf_counter
import json
from ..goa_orange_integration.test_overlap_fusion import fusion_world
from .cross_space_ranked import align_ranked,project_ranked_many_current

def run():
    rows=[]
    for seed in (6089,6101,6131,6151,6173,6197):
        b,s,a,m,h,y=fusion_world(seed,mode='parallel')
        m2=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert m2;before=b.dumps()
        for policy,req in (('same_map',((m[0],h[:6]),(m[0],h[3:9]),(m[0],h[6:]))),('shared_support',((m[0],h[:6]),(m2,h[3:9]),(m[1],h[6:]))),('six_calls',((m[0],h[:6]),(m[0],h[3:9]),(m2,h[:6]),(m2,h[3:9]),(m[1],h[:6]),(m[1],h[3:9])))):
            t=perf_counter();old=project_ranked_many_current(b,a,req,reuse_numerical=False);old_ms=(perf_counter()-t)*1000
            t=perf_counter();new=project_ranked_many_current(b,a,req);new_ms=(perf_counter()-t)*1000
            assert old.results==new.results and old.hkb_calls==new.hkb_calls and old.hkb_inspected==new.hkb_inspected and old.serial_equivalent_calls==new.serial_equivalent_calls
            assert b.dumps()==before
            rows.append(dict(seed=seed,policy=policy,exact=sum(len(x.points)for x in new.results),calls=new.hkb_calls,old_rebuilds=old.numerical_rebuilds,new_rebuilds=new.numerical_rebuilds,old_ms=old_ms,new_ms=new_ms))
    summary={}
    for policy in ('same_map','shared_support','six_calls'):
        r=[x for x in rows if x['policy']==policy]
        summary[policy]=dict(exact=sum(x['exact']for x in r),calls=sum(x['calls']for x in r),old_rebuilds=sum(x['old_rebuilds']for x in r),new_rebuilds=sum(x['new_rebuilds']for x in r),median_speed=median(x['old_ms']/x['new_ms']for x in r))
    return dict(caveat='Call-local numerical exact check reuse only after each support digest matched current. Same HKB reads, no authority or facts cached between calls. Actual controlled source fixture, no general latency claim.',summary=summary,rows=rows)

if __name__=='__main__':print(json.dumps(run(),indent=2))
