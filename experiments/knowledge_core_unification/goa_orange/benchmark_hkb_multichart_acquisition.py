"""Controlled actual HKB two typed source charts, current requalification."""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
from .multichart_hkb import acquire_multichart_hkb,project_multichart_batch_current
from .cross_space import extract
from .test_multichart_acquisition import fixture


def run():
    out=[]
    for seed in (41,43):
        for width in (4,8):
            for mode in ('complementary','redundant'):
                b,s,f,c,q,setup,a,z,y=fixture(seed,width,mode=mode);before=b.dumps();arms=[]
                for budget in (10,20,len(f)):
                    for method in (('a_opt','d_opt','farthest','random')if budget<len(f)else ('prefix',)):
                        t=perf_counter();p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,budget,method=method,seed=seed,rank=2,tolerance=.35,min_coverage=.15);ms=1000*(perf_counter()-t)
                        assert p.target_reads==budget+len(c)
                        for outcome in p.models:
                            proof=outcome.proof;project=None if proof is None else project_multichart_batch_current(b,proof,q)
                            if proof is not None:assert set(v.anchor for v in q).isdisjoint(x.anchor for x in proof.target_support.points)
                            arms.append((budget,method,p,outcome,project,ms))
                digest=sha256(json.dumps([(a,z,o.name,None if q is None else [v.overlap for v in q.points])for a,z,_,o,q,_ in arms],separators=(',',':')).encode()).hexdigest()
                audit=extract(b,(replace(s[2],packets=s[2].packets[len(f)+len(c):]),));ar=audit.region('target')
                for budget,method,p,o,project,ms in arms:
                    errors=[];unknown=None;proof=o.proof
                    if proof is not None:
                        assert project.status=='candidate_only';unknown=proof.model.unknown_target_rank
                        expected=proof.model.target_overlap(np.asarray([ar.point(v.anchor).coordinate for v in q]));actual=np.asarray([v.overlap for v in project.points]);errors=list(map(float,np.linalg.norm(expected-actual,axis=1)))
                    out.append(dict(seed=seed,width=width,mode=mode,budget=budget,method='full'if budget==len(f)else method,model=o.name,status=o.status,
                        setup_reads=setup.hkb_calls,setup_bytes=setup.receipt_bytes,source_reads=p.source_reads,target_reads=p.target_reads,
                        source_bytes=p.source_bytes,target_bytes=p.target_bytes,source_inspected=p.source_inspected,target_inspected=p.target_inspected,
                        planner_ms=p.plan.planner_ms,setup_fit_family_ms=ms,fit_family_ms=p.fit_ms,map_bytes=o.map_bytes,fit_loss=o.fit_loss,
                        query_trace_after=p.plan.query_trace_after,cal_error=o.cal_error,cal_coverage=o.cal_coverage,cal_gain=o.cal_gain,
                        selected_idx=p.plan.selected,fit_group_components=None if proof is None else len(set(proof.fit_components)),cal_group_components=None if proof is None else len(set(proof.cal_components)),
                        current_read_calls=0 if project is None else project.hkb_calls,current_inspected=0 if project is None else project.hkb_inspected,
                        current_refit_ms=0 if project is None else project.refit_ms,unknown_target_rank=unknown,held_projected_errors=errors,held_correct=sum(v<=.35 for v in errors),
                        held_total=len(q),audit_reads=audit.hkb_calls,audit_bytes=audit.receipt_bytes,prediction_commitment=digest,execution_permitted=False))
                assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-multichart-acquisition.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
