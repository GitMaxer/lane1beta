"""G26 complementary partial charts, exact HKB controlled source worlds."""
from dataclasses import replace
from statistics import median
from time import perf_counter
import json
import numpy as np
from ..goa_orange.cross_space import extract
from ..goa_orange.cross_space_ranked import project_ranked_current
from .test_overlap_fusion import fusion_world
from .overlap_fusion import fuse_overlap

def run():
    rows=[]
    for seed in (4919,4931,4967,4993,5003,5021):
        for mode,shift in (('complementary',0.),('parallel',0.),('near_parallel',0.),('parallel',.05),('complementary',.05)):
            b,s,a,m,h,y=fusion_world(seed,mode,shift);before=b.dumps()
            start=perf_counter();r=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.);ms=1000*(perf_counter()-start)
            # Held target source was NOT read by fusion; exact audit afterward.
            truth=extract(b,(replace(s[2],packets=s[2].packets[60:]),));assert np.allclose([truth.region('target').point(k).coordinate for k in h],y,rtol=0,atol=2e-15)
            statuses={};rank=[];unknown=[];errors=[];res=[];cond=[]
            for x,z in zip(r.points,y,strict=True):
                statuses[x.status]=statuses.get(x.status,0)+1
                if x.unknown_rank is not None:
                    q=np.asarray(x.basis);unknown.append(x.unknown_rank);rank.append(len(q));errors.append(float(np.linalg.norm(np.asarray(x.coordinates)-q@z)))
                if x.residual is not None:res.append(x.residual)
                if x.condition is not None:cond.append(x.condition)
            rows.append(dict(seed=seed,mode=mode,held_shift=shift,statuses=statuses,admitted=len(errors),union_ranks=rank,unknown_ranks=unknown,overlap_error_rms=float(np.sqrt(np.mean(np.square(errors))))if errors else None,max_residual=max(res)if res else None,max_condition=max(cond)if cond else None,hkb_calls=r.hkb_calls,held_audit_calls=truth.hkb_calls,ms=ms))
            assert b.dumps()==before
    summary={}
    for mode,shift in (('complementary',0.),('parallel',0.),('near_parallel',0.),('parallel',.05),('complementary',.05)):
        rr=[r for r in rows if r['mode']==mode and r['held_shift']==shift];st={}
        for r in rr:
            for k,v in r['statuses'].items():st[k]=st.get(k,0)+v
        er=[r['overlap_error_rms']for r in rr if r['admitted']]
        summary[f'{mode}/{shift}']=dict(statuses=st,admitted=sum(r['admitted']for r in rr),ranks=sorted(set(x for r in rr for x in r['union_ranks'])),unknown_ranks=sorted(set(x for r in rr for x in r['unknown_ranks'])),median_overlap_error=median(er)if er else None,median_calls=median(r['hkb_calls']for r in rr),median_ms=median(r['ms']for r in rr))
    return dict(caveat='Controlled exact-isometric synthetic charts through actual HKB API, disjoint mapped support groups. Consensus residual and conditioning are geometric diagnostics only, not source truth. Full rank still a conditional hypothesis, especially corrupted complementary observations.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
