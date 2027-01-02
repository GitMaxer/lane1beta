"""Actual HKB typed read counts and strict partial rank-2 CAL qualification."""
from dataclasses import replace
from time import perf_counter
import json
import numpy as np
from .anchor_acquisition import acquire_hkb,METHODS
from .cross_space import extract
from .cross_space_ranked import project_ranked_current
from .test_anchor_acquisition import fixture


def run():
    out=[]
    for seed in (31,37,41,43,47,53):
        for width in (4,8):
            b,s,f,c,h,setup,x,y=fixture(seed,width=width,nfit=30,ncal=6,nheld=12)
            before=b.dumps();arms=[]
            for budget in (10,20,len(f)):
                for method in (METHODS if budget<len(f)else ('prefix',)):
                    for repeat in range(3 if method=='random'else 1):
                        t=perf_counter();p=acquire_hkb(b,*s,f,c,budget,method=method,seed=seed+repeat*100003,ranks=(2,),tolerance=.045,min_cal_coverage=.15);ms=1000*(perf_counter()-t)
                        m=p.alignment.candidate if p.alignment else None
                        project=None if m is None else project_ranked_current(b,p.atlas,m,h)
                        assert p.target_reads==budget+len(c)
                        assert set(h).isdisjoint(v.anchor for v in p.atlas.region('target').points)
                        arms.append((budget,method,repeat,p,m,project,ms))
            # Commit actual partial predictions before separate target audit.
            from hashlib import sha256
            commit=sha256(json.dumps([(a,z,r,None if q is None else [v.overlap_coordinates for v in q.points])for a,z,r,_,_,q,_ in arms],separators=(',',':')).encode()).hexdigest()
            audit=extract(b,(replace(s[1],packets=s[1].packets[len(f)+len(c):]),));ar=audit.region('target')
            for budget,method,repeat,p,m,project,ms in arms:
                errors=[];unknown=None
                if m is not None:
                    unknown=m.map.unknown_target_rank
                    for anchor,row in zip(h,project.points,strict=True):
                        assert row.status=='partial_overlap_candidate';expected=(np.asarray(ar.point(anchor).coordinate)-m.map.origin)@m.map.Q.T
                        errors.append(float(np.linalg.norm(expected-row.overlap_coordinates)))
                out.append(dict(seed=seed,width=width,budget=budget,method='full'if budget==len(f)else method,repeat=repeat,status=p.status,
                    setup_reads=setup.hkb_calls,setup_bytes=setup.receipt_bytes,source_reads=p.source_reads,target_reads=p.target_reads,
                    source_bytes=p.source_bytes,target_bytes=p.target_bytes,source_inspected=p.source_inspected,target_inspected=p.target_inspected,
                    planner_ms=p.plan.planner_ms,setup_fit_ms=ms,rank=p.plan.rank,condition=p.plan.condition,logdet=p.plan.logdet,
                    fit_components=None if p.alignment is None else p.alignment.fit_components,cal_components=None if p.alignment is None else p.alignment.validation_components,
                    map_qualification_reads=0 if project is None else project.hkb_calls,map_qualification_inspected=0 if project is None else project.hkb_inspected,
                    target_unknown_rank=unknown,held_projected_errors=errors,held_correct=sum(v<=.045 for v in errors),held_total=len(h),audit_reads=audit.hkb_calls,
                    audit_bytes=audit.receipt_bytes,prediction_commitment=commit,execution_permitted=False))
            assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-anchor-acquisition.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
