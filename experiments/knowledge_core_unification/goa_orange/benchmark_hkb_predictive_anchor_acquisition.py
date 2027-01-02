"""Actual HKB typed query-local acquisition. Two explicit shifted query patches."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
from .anchor_acquisition import acquire_hkb,ObservedSourceQuery,METHODS
from .cross_space import extract
from .cross_space_ranked import project_ranked_current
from .test_anchor_acquisition import fixture


def run():
    out=[]
    for seed in (31,37,41,43):
        for width in (4,8):
            for bias in (0,width-1):
                b,s,f,c,h,setup,x,y=fixture(seed,width=width,nfit=30,ncal=6,nheld=12,query_bias_axis=bias);before=b.dumps()
                query=tuple(ObservedSourceQuery(k,s[0].packets[len(f)+len(c)+i])for i,k in enumerate(h));arms=[]
                qreceipts={r.packet:r for k in h for r in setup.region('source').point(k).evidence}
                qreceipt_bytes=sum(len(r.packet)+len(r.frame.wire())for r in qreceipts.values())
                for budget in (10,20,len(f)):
                    for method in (('a_opt',*METHODS)if budget<len(f)else ('prefix',)):
                        for repeat in range(3 if method=='random'else 1):
                            t=perf_counter();p=acquire_hkb(b,*s,f,c,budget,method=method,seed=seed+repeat*100003,ranks=(2,),tolerance=.045,min_cal_coverage=.15,predictive_queries=query);ms=1000*(perf_counter()-t)
                            m=p.alignment.candidate if p.alignment else None;q=None if m is None else project_ranked_current(b,p.atlas,m,h)
                            assert p.target_reads==budget+len(c);assert set(h).isdisjoint(v.anchor for v in p.atlas.region('target').points)
                            arms.append((budget,method,repeat,p,m,q,ms))
                commitment=sha256(json.dumps([(a,z,r,None if q is None else [v.overlap_coordinates for v in q.points])for a,z,r,_,_,q,_ in arms],separators=(',',':')).encode()).hexdigest()
                audit=extract(b,(replace(s[1],packets=s[1].packets[len(f)+len(c):]),));ar=audit.region('target')
                for budget,method,repeat,p,m,q,ms in arms:
                    errors=[]
                    if m is not None:
                        assert q.status=='candidate_only'
                        for k,v in zip(h,q.points,strict=True):
                            expected=(np.asarray(ar.point(k).coordinate)-m.map.origin)@m.map.Q.T;errors.append(float(np.linalg.norm(expected-v.overlap_coordinates)))
                    out.append(dict(seed=seed,width=width,query_bias_axis=bias,budget=budget,method='full'if budget==len(f)else method,repeat=repeat,status=p.status,
                        setup_reads=setup.hkb_calls,setup_bytes=setup.receipt_bytes,source_reads=p.source_reads,target_reads=p.target_reads,
                        source_bytes=p.source_bytes,target_bytes=p.target_bytes,source_inspected=p.source_inspected,target_inspected=p.target_inspected,
                        query_rows=p.plan.query_rows,query_bytes=p.plan.query_bytes,query_source_receipt_reads=len(qreceipts),query_source_receipt_bytes=qreceipt_bytes,query_trace_before=p.plan.query_trace_before,query_trace_after=p.plan.query_trace_after,
                        query_max_leverage=p.plan.query_max_leverage,rank=p.plan.rank,condition=p.plan.condition,logdet=p.plan.logdet,selected=p.plan.selected,
                        planner_ms=p.plan.planner_ms,setup_fit_ms=ms,map_qualification_reads=0 if q is None else q.hkb_calls,
                        target_unknown_rank=None if m is None else m.map.unknown_target_rank,held_projected_errors=errors,held_correct=sum(v<=.045 for v in errors),
                        held_total=len(h),audit_reads=audit.hkb_calls,audit_bytes=audit.receipt_bytes,prediction_commitment=commitment,execution_permitted=False))
                assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-predictive-anchor-acquisition.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
