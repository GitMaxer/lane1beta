"""Actual HKB typed source agreement and revised-query boundary."""
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
from .test_multichart_acquisition import fixture
from .test_cross_space import witness
from .multichart_hkb import acquire_multichart_hkb,project_multichart_batch_current
from .multichart_hkb_agreement import compare_hkb_agreement_current
from .cross_space import extract


def run():
    rows=[]
    for seed in (41,43,47):
        for width in (4,8):
            for mode in ('complementary','redundant'):
                b,s,f,c,q,setup,a,z,y=fixture(seed,width,ncal=12,cal_cluster=4,mode=mode);p=acquire_multichart_hkb(b,s[:2],s[2],f,c,q,20,tolerance=.35,min_coverage=.15);proof={v.name:v.proof for v in p.models}
                res=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],q)
                if proof['fusion_equal'] is None or proof['single_A'] is None or proof['single_B'] is None:
                    assert res.status=='agreement_unqualified_or_scope_mismatch';rows.append(dict(seed=seed,width=width,mode=mode,status=res.status,source_reads=p.source_reads,target_reads=p.target_reads,cal_actor_groups=3,cal_rows=12,
                        hkb_calls=res.hkb_calls,refit_ms=res.refit_ms,joint_qualified=proof['joint'] is not None,execution_permitted=False));continue
                direct=project_multichart_batch_current(b,proof['fusion_equal'],q);assert direct.status=='candidate_only';before=b.dumps()
                first=len(f)+len(c);changed=z[first].copy();changed[0]+=.06
                for j in range(2):b.write(witness('sourceB',f'sourceB:{first}',f'ent{first}',changed,f'witness:{first}:{j}',labels=s[1].labels,source=f'sourceB:{first}:{j}',revision=1),expected_prior=0)
                after=compare_hkb_agreement_current(b,proof['single_A'],proof['single_B'],proof['fusion_equal'],q);assert after.status==res.status;assert res.gate==after.gate
                assert res.rows[1:]==after.rows[1:];assert b.dumps()!=before
                commit=sha256(json.dumps(([v.overlap for v in direct.points],[(v.status,v.overlap,v.discrepancy)for v in res.rows],[(v.status,v.overlap,v.discrepancy)for v in after.rows]),separators=(',',':')).encode()).hexdigest()
                audit=extract(b,(replace(s[2],packets=s[2].packets[len(f)+len(c):]),));ar=audit.region('target');expected=proof['fusion_equal'].model.target_overlap(np.asarray([ar.point(v.anchor).coordinate for v in q]));actual=np.asarray([v.overlap for v in direct.points]);err=np.mean((actual-expected)**2,axis=1)
                accepted=[i for i,v in enumerate(res.rows)if v.status=='agreement_candidate_only'];rows.append(dict(seed=seed,width=width,mode=mode,status=res.status,source_reads=p.source_reads,target_reads=p.target_reads,cal_actor_groups=3,cal_rows=12,
                    hkb_calls=res.hkb_calls,refit_ms=res.refit_ms,diagnostic_hkb_calls=direct.hkb_calls,diagnostic_refit_ms=direct.refit_ms,after_hkb_calls=after.hkb_calls,
                    cal_threshold=res.gate.threshold,cal_gain=res.gate.cal_gain,cal_groups=res.gate.cal_groups,active=res.gate.active,discrepancies=[v.discrepancy for v in res.rows],held_numeric_errors=list(map(float,err)),
                    served=len(accepted),served_mse=None if not accepted else float(np.mean(err[accepted])),held_mse=float(np.mean(err)),first_changed_before=res.rows[0].discrepancy,first_changed_after=after.rows[0].discrepancy,
                    unchanged_rows=len(q)-1,audit_reads=audit.hkb_calls,prediction_commitment=commit,execution_permitted=False))
    return rows

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-multichart-agreement.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
