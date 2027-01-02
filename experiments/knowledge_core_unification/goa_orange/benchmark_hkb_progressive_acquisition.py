"""Actual HKB typed progressive acquisition versus fixed strong controls."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
from .anchor_acquisition import acquire_hkb,METHODS
from .progressive_acquisition import acquire_progressive_hkb
from .cross_space import extract
from .cross_space_ranked import project_ranked_current
from .test_anchor_acquisition import fixture


def run():
    out=[]
    for seed in (31,37,41,43,47,53):
        for width in (4,8):
            b,s,f,cv,h,setup,x,y=fixture(seed,width=width,nfit=60,ncal=12,nheld=12);d,c=cv[:6],cv[6:]
            before=b.dumps();arms=[];start=perf_counter();p=acquire_progressive_hkb(b,*s,f,d,c,stages=(10,20,40),seed=seed,ranks=(2,),min_cal_coverage=.15,target_read_cap=52);ms=1000*(perf_counter()-start)
            m=p.alignment.candidate if p.alignment else None;proj=None if m is None else project_ranked_current(b,p.atlas,m,h)
            arms.append(dict(method='adaptive_d_opt',budget=p.fit_target_reads,repeat=0,status=p.status,plan=p.plan,model=m,projection=proj,source_reads=p.source_reads,
                source_bytes=p.source_bytes,fit_target_reads=p.fit_target_reads,fit_target_bytes=p.fit_target_bytes,dev_reads=p.dev_target_reads,dev_bytes=p.dev_target_bytes,
                cal_reads=p.cal_target_reads,cal_bytes=p.cal_target_bytes,inspected=p.inspected,ms=ms,final_fit_ms=p.final_fit_ms,
                stages=[dict(budget=v.budget,new_target_reads=v.new_target_reads,status=v.development_status,qualified=v.development_qualified,fit_ms=v.fit_ms,validation_overlap_max=v.validation_overlap_max,
                     validation_coverage=v.validation_coverage,baseline_gain=v.baseline_gain)for v in p.stages]))
            for budget in (10,20,40,len(f)):
                for method in (METHODS if budget<len(f)else ('prefix',)):
                    for repeat in range(3 if method=='random'else 1):
                        t=perf_counter();q=acquire_hkb(b,*s,f,c,budget,method=method,seed=seed+repeat*100003,ranks=(2,),tolerance=.045,min_cal_coverage=.15);ms=1000*(perf_counter()-t)
                        m=q.alignment.candidate if q.alignment else None;proj=None if m is None else project_ranked_current(b,q.atlas,m,h)
                        assert q.target_reads==budget+len(c)
                        arms.append(dict(method='full'if budget==len(f)else method,budget=budget,repeat=repeat,status=q.status,plan=q.plan,model=m,projection=proj,
                            source_reads=q.source_reads,source_bytes=q.source_bytes,fit_target_reads=budget,fit_target_bytes=None,dev_reads=0,dev_bytes=0,
                            cal_reads=len(c),cal_bytes=None,target_bytes=q.target_bytes,inspected=q.source_inspected+q.target_inspected,ms=ms,final_fit_ms=None,stages=[]))
            # Commitment before held target audit. DEV and final CAL never
            # become target truth for held projection.
            commit=sha256(json.dumps([(a['method'],a['budget'],a['repeat'],None if a['projection'] is None else [v.overlap_coordinates for v in a['projection'].points])for a in arms],separators=(',',':')).encode()).hexdigest()
            audit=extract(b,(replace(s[1],packets=s[1].packets[len(f)+len(cv):]),));ar=audit.region('target')
            for a in arms:
                m=a.pop('model');q=a.pop('projection');pl=a.pop('plan');errors=[]
                if m is not None:
                    assert q.status=='candidate_only'
                    for anchor,row in zip(h,q.points,strict=True):
                        assert row.status=='partial_overlap_candidate';expected=(np.asarray(ar.point(anchor).coordinate)-m.map.origin)@m.map.Q.T
                        errors.append(float(np.linalg.norm(expected-row.overlap_coordinates)))
                if a['method']=='adaptive_d_opt':a['target_bytes']=a['fit_target_bytes']+a['dev_bytes']+a['cal_bytes']
                out.append(dict(**a,seed=seed,width=width,setup_reads=setup.hkb_calls,setup_bytes=setup.receipt_bytes,plan_ms=pl.planner_ms,
                    target_reads=a['fit_target_reads']+a['dev_reads']+a['cal_reads'],map_qualification_reads=0 if q is None else q.hkb_calls,
                    unknown_target_rank=None if m is None else m.map.unknown_target_rank,held_projected_errors=errors,held_correct=sum(v<=.045 for v in errors),
                    held_total=len(h),audit_reads=audit.hkb_calls,audit_bytes=audit.receipt_bytes,prediction_commitment=commit,execution_permitted=False))
            assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-progressive-acquisition.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
