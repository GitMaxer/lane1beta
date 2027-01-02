"""G34 current within-call union source reads, no authority cache."""
from time import perf_counter
from dataclasses import replace
from statistics import median
import json
from ..goa_orange_integration.test_overlap_fusion import fusion_world
from .cross_space_ranked import align_ranked,project_ranked_current,project_ranked_many_current

def run():
    rows=[]
    for seed in (5953,5981,6007,6029,6043,6067):
        b,s,a,m,h,y=fusion_world(seed,mode='parallel')
        m2=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert m2;before=b.dumps()
        for policy,req in (('same_map',((m[0],h[:6]),(m[0],h[3:9]),(m[0],h[6:]))),('shared_support',((m[0],h[:6]),(m2,h[3:9]),(m[1],h[6:]))),('six_calls',((m[0],h[:6]),(m[0],h[3:9]),(m2,h[:6]),(m2,h[3:9]),(m[1],h[:6]),(m[1],h[3:9])))):
            t=perf_counter();batch=project_ranked_many_current(b,a,req);batch_ms=1000*(perf_counter()-t)
            t=perf_counter();serial=[project_ranked_current(b,a,*q)for q in req];serial_ms=1000*(perf_counter()-t)
            assert batch.results==tuple(replace(x,hkb_calls=0,hkb_inspected=0)for x in serial)and b.dumps()==before
            rows.append(dict(seed=seed,policy=policy,exact=sum(len(x.points)for x in batch.results),calls=batch.hkb_calls,serial_calls=batch.serial_equivalent_calls,inspected=batch.hkb_inspected,serial_inspected=sum(x.hkb_inspected for x in serial),batch_ms=batch_ms,serial_ms=serial_ms))
    summary={}
    for policy in ('same_map','shared_support','six_calls'):
        rr=[r for r in rows if r['policy']==policy];summary[policy]=dict(exact=sum(r['exact']for r in rr),calls=sum(r['calls']for r in rr),serial_calls=sum(r['serial_calls']for r in rr),median_speed=median(r['serial_ms']/r['batch_ms']for r in rr))
    return dict(caveat='Actual HKB controlled fixture, same current atlas and explicit map/anchor scoped union. Only identical canonical packet reads shared; each request reconstructs strict map and source lineage independently. No persistent read cache or independent-vote claim.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
