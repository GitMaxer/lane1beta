"""Actual HKB rank certificate parity under test-only numeric substitution."""
import json
from time import perf_counter
from unittest.mock import patch
from .cross_space_ranked import align_ranked,project_ranked_current,prepare_ranked,project_ranked_prepared_current
from .test_cross_space_ranked import rectangular_world
from .grouped_rank_fast import select_grouped_rank_fast

def run(*,broad_only=False):
    rows=[]
    cases=[]
    if not broad_only:
        for seed in (619,631):
            for ds,dt in ((6,4),(8,12),(64,64),(64,128)):
                for cluster in (2,3):
                    for shift in (False,True):cases.append((seed,ds,dt,cluster,shift,True,1.5,.008))
    for seed in (619,631):
        for scale in (.5,1.,1.5):
            for noise in (.025,.06):
                for shift in (False,True):cases.append((seed,6,4,2,shift,False,scale,noise))
    for seed,ds,dt,cluster,shift,intrinsic,scale,noise in cases:
        b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,
                    low_intrinsic=intrinsic,noise=noise,fit_cluster=cluster,cal_shift=shift,scale=scale)
        kw=dict(fit_anchors=f,validation_anchors=c,ranks=(1,2,3),
                tolerance=.08,min_cal_coverage=.20)
        before=b.dumps();t0=perf_counter()
        ref=align_ranked(a,"source","target",**kw);strict_ms=1000*(perf_counter()-t0)
        seen=[]
        def new(*args,**kwargs):
            val=select_grouped_rank_fast(*args,**kwargs);seen.append(val);return val.selection
        # Test-only replacement; production current-source
        # selector and qualification remain unchanged.
        t0=perf_counter()
        with patch("experiments.knowledge_core_unification.goa_orange.cross_space_ranked.select_rank_family",side_effect=new):
            trial=align_ranked(a,"source","target",**kw)
        group_ms=1000*(perf_counter()-t0)
        assert len(seen)==1 and ref.status==trial.status
        assert ref.validation_overlap_max==trial.validation_overlap_max
        assert ref.validation_coverage==trial.validation_coverage
        assert ref.baseline_gain==trial.baseline_gain
        row=dict(seed=seed,source_width=ds,target_width=dt,cluster=cluster,cal_shift=shift,
                 low_intrinsic=intrinsic,scale=scale,noise=noise,status=ref.status,strict_ms=strict_ms,group_ms=group_ms,
                 fallback=seen[0].fallback_reason,certificate_digest=None,
                 actual_current_points=0,stale_rejected=False)
        assert b.dumps()==before
        if ref.candidate is not None:
            p,q=ref.candidate,trial.candidate
            assert p.digest==q.digest and p.support_digest==q.support_digest
            assert p.fit_group_scores==q.fit_group_scores
            lhs=project_ranked_current(b,a,p,h[:2]);rhs=project_ranked_current(b,a,q,h[:2])
            assert lhs==rhs and lhs.status=="candidate_only"
            prep=prepare_ranked(b,a,q);assert prep.status=="prepared_numerical_only"
            assert project_ranked_prepared_current(b,a,prep.prepared,h[:2])==rhs
            assert b.dumps()==before
            row.update(certificate_digest=p.digest,actual_current_points=len(lhs.points),
                       current_hkb_calls=lhs.hkb_calls,unknown_rank=p.map.unknown_target_rank)
            b.revoke(a.region("target").point(f[0]).pins[0])
            stale=project_ranked_current(b,a,q,h[:2])
            assert stale.status=="stale_support_hkb"
            assert project_ranked_prepared_current(b,a,prep.prepared,h[:2])==stale
            row["stale_rejected"]=True
        rows.append(row)
    return rows

if __name__=="__main__":
    print(json.dumps(dict(version="goa.grouped-rank-hkb-receipts.v1",rows=run()),sort_keys=True,indent=2))
