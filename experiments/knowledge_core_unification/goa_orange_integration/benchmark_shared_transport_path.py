"""G42 exact shared path support qualification on explicit same-atlas path."""
from statistics import median
from time import perf_counter
import json
from ..goa_orange.cross_space_ranked import align_ranked
from .test_partial_transport_path import transport_world
from .partial_transport_path import transport_partial

def run():
    rows=[]
    for seed in (6857,6871,6883,6907,6917,6947):
        b,s,a,m,h,y=transport_world(seed,mode='mixed');before=b.dumps()
        m2=align_ranked(a,'b','c',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert m2
        for policy,path in (('shared_support',(m[0],m2)),('disjoint_support',m)):
            cfg=dict(overlap_errors=(.005,.005),intermediate_radii=(1.2,))
            t=perf_counter();old=transport_partial(b,a,path,h,**cfg);old_ms=(perf_counter()-t)*1000
            t=perf_counter();new=transport_partial(b,a,path,h,share_current_reads=True,**cfg);new_ms=(perf_counter()-t)*1000
            assert old.status==new.status and old.points==new.points and b.dumps()==before
            rows.append(dict(seed=seed,policy=policy,exact=len(new.points),old_calls=old.hkb_calls,new_calls=new.hkb_calls,old_inspected=old.hkb_inspected,new_inspected=new.hkb_inspected,old_ms=old_ms,new_ms=new_ms))
        # Adverse stale first support: union may have already read later
        # chart; exact refusal preserved but bill every current read.
        b.revoke(a.region('a').point(m[0].fit_anchors[0]).pins[0])
        old=transport_partial(b,a,m,h);new=transport_partial(b,a,m,h,share_current_reads=True)
        assert old.status==new.status and old.points==new.points
        rows.append(dict(seed=seed,policy='stale_first',exact=len(new.points),old_calls=old.hkb_calls,new_calls=new.hkb_calls,old_inspected=old.hkb_inspected,new_inspected=new.hkb_inspected,old_ms=None,new_ms=None))
    summary={}
    for policy in ('shared_support','disjoint_support','stale_first'):
        r=[x for x in rows if x['policy']==policy]
        summary[policy]=dict(exact=sum(x['exact']for x in r),old_calls=sum(x['old_calls']for x in r),new_calls=sum(x['new_calls']for x in r),median_speed=median(x['old_ms']/x['new_ms']for x in r)if policy!='stale_first'else None)
    return dict(caveat='Actual HKB controlled path, later hops request already qualified FIT anchors only, no held target/intermediate. Shared support not independent witness. Exact conditional output and refusal; union may read extra on stale first support, separate default.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
