"""G36 actual same-atlas query and projection union versus G33."""
from statistics import median
from time import perf_counter
import json
import numpy as np
from ..goa_orange.cross_space_ranked import align_ranked
from .test_overlap_fusion import fusion_world
from .overlap_product_atlas import OverlapFactor,rank_overlap_product

def run():
    rows=[]
    for seed in (6211,6221,6247,6263,6277,6299):
        b,s,a,m,h,y=fusion_world(seed,mode='parallel')
        m2=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert m2;before=b.dumps()
        for policy,ms in (('shared_support',(m[0],m2)),('disjoint_support',m)):
            factors=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(ms));q=m[0].validation_anchors[:3]
            shares=np.array([[1.,0.],[0.,1.],[.3,.7]]);scopes=(h[:8],h[3:11],h[4:]);union=tuple(dict.fromkeys(k for p in scopes for k in p))
            t=perf_counter();old=rank_overlap_product(b,factors,union,q,shares,candidate_sets=scopes);old_ms=(perf_counter()-t)*1000
            t=perf_counter();new=rank_overlap_product(b,factors,union,q,shares,candidate_sets=scopes,share_current_reads=True);new_ms=(perf_counter()-t)*1000
            assert old.results==new.results and b.dumps()==before
            assert new.hkb_calls==sum(v[1]for v in new.factor_calls)+sum(v[2]for v in new.shared_calls)
            rows.append(dict(seed=seed,policy=policy,exact=sum(len(x.candidates)for x in new.results),old_calls=old.hkb_calls,new_calls=new.hkb_calls,old_inspected=old.hkb_inspected,new_inspected=new.hkb_inspected,old_ms=old_ms,new_ms=new_ms,shared=new.shared_calls))
    summary={}
    for policy in ('shared_support','disjoint_support'):
        r=[x for x in rows if x['policy']==policy]
        summary[policy]=dict(exact=sum(x['exact']for x in r),old_calls=sum(x['old_calls']for x in r),new_calls=sum(x['new_calls']for x in r),median_speed=median(x['old_ms']/x['new_ms']for x in r))
    return dict(caveat='Actual HKB controlled fixture, explicit same-atlas group only. Shared source reads not independent votes; conditional overlap scores, exact direct G33 equivalent. Aggregate shared call accounting; no persistent cache/authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
