"""Unequal-width source-current HKB ranked overlap A/B.

True HKB reader and receipts; synthetic declared independent observations
with target complement independent of source. FIT/CAL/HELD groups separated.
Dense ridge is a strong larger/equal memory control; partial isometry uses
same factor bytes. Compare only internal full approximation diagnostics;
actual current projection output contains no full target field.
"""
from __future__ import annotations

from dataclasses import replace
from statistics import median
from time import perf_counter
import json

import numpy as np

from .cross_space import extract,requalify
from .cross_space_ranked import align_ranked,project_ranked_current,prepare_ranked,project_ranked_prepared_current
from .benchmark_wisdm_interspace import grouped_select
from .test_cross_space_ranked import rectangular_world


TOL=.045


def panel(seed,ds,dt,scale,shift):
    nfit,ncal,nh=24,8,24
    b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=nfit,ncal=ncal,nhold=nh,
                 scale=scale,cal_shift=shift,noise=.025)
    before=b.dumps()
    src,dst=a.region("source"),a.region("target")
    assert not set(h)&{p.anchor for p in dst.points}
    X,Y=(np.array([r.point(k).coordinate for k in f])for r in (src,dst))
    VX,VY=(np.array([r.point(k).coordinate for k in c])for r in (src,dst))
    HX=np.array([src.point(k).coordinate for k in h])
    groups=np.arange(len(X))
    t0=perf_counter();M,t,frac=grouped_select(X,Y,groups)
    affine_s=perf_counter()-t0
    dense_val=float(np.max(np.linalg.norm(VX@M+t-VY,axis=1)))
    row=dict(seed=seed,source_width=ds,target_width=dt,scale=scale,cal_shift=shift,
             fit=nfit,cal=ncal,held=nh,atlas_hkb_calls=a.hkb_calls,atlas_receipt_bytes=a.receipt_bytes,
             dense=dict(map_bytes=M.nbytes+t.nbytes,fraction=frac,cal_full_max=dense_val,fit_s=affine_s))
    candidates={}
    for name,kind,frac_grid in (("ranked_ridge","ridge",(0.,.001,.01,.05,.1,.25,.5,1.)),
                                 ("ranked_isometry","isometry",(0.,))):
        t0=perf_counter()
        q=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                     ranks=(2,),fractions=frac_grid,kind=kind,tolerance=TOL)
        wall=perf_counter()-t0
        data=dict(status=q.status,fit_components=q.fit_components,cal_components=q.validation_components,
                  cal_overlap_max=q.validation_overlap_max,cal_coverage=q.validation_coverage,
                  cal_gain=q.baseline_gain,fit_s=wall)
        if q.candidate:
            m=q.candidate
            # 8 source predictions, HKB support/current point read only.
            requested=h[:8]
            t0=perf_counter()
            batch=project_ranked_current(b,a,m,requested);batch_s=perf_counter()-t0
            assert batch.status=="candidate_only"
            t0=perf_counter()
            scalar=[project_ranked_current(b,a,m,(k,))for k in requested]
            scalar_s=perf_counter()-t0
            assert batch.points==tuple(r.points[0]for r in scalar)
            whole=requalify(b,a,regions=("source","target"))
            assert whole.current
            assert len(batch.points)==len(requested)
            p=np.asarray([r.overlap_coordinates for r in batch.points])
            expected=HX[:8]@m.map.P
            np.testing.assert_allclose(p,expected,rtol=0,atol=1e-14)
            # Exact same target basis for a strong dense comparison;
            # dense also predicts complete target diagnostic (not authority).
            val_observed,_=m.map.target_parts(VY)
            dense_overlap=(VX@M+t-m.map.origin)@m.map.Q.T
            dense_cal_overlap=float(np.max(np.linalg.norm(dense_overlap-val_observed,axis=1)))
            data.update(rank=m.map.effective_rank,unknown_rank=m.map.unknown_target_rank,
                         map_bytes=m.map.map_bytes,certificate_digest=m.digest,
                         batch_calls=batch.hkb_calls,scalar_calls=sum(r.hkb_calls for r in scalar),
                         full_region_calls=whole.hkb_calls,batch_s=batch_s,scalar_s=scalar_s,
                         exact_batch_parity=len(requested),dense_cal_overlap_max=dense_cal_overlap)
            candidates[name]=m
        row[name]=data
    # Evaluation-only read of target-held observations, never a support
    # query or projection dependency.
    target_eval=extract(b,(replace(s[1],packets=s[1].packets[nfit+ncal:]),))
    y=np.array([target_eval.region("target").point(k).coordinate for k in h])
    row["evaluation_calls"]=target_eval.hkb_calls
    row["dense"]["held_full_rmse"]=float(np.sqrt(np.mean(np.sum((HX@M+t-y)**2,axis=1))))
    row["FIT_target_mean_held_rmse"]=float(np.sqrt(np.mean(np.sum((Y.mean(0)-y)**2,axis=1))))
    for name,m in candidates.items():
        z,u=m.map.target_parts(y)
        predicted=HX@m.map.P
        dense_overlap=(HX@M+t-m.map.origin)@m.map.Q.T
        residual=y-m.map.origin
        data=row[name]
        data.update(held_overlap_rmse=float(np.sqrt(np.mean(np.sum((predicted-z)**2,axis=1)))),
                    dense_same_overlap_rmse=float(np.sqrt(np.mean(np.sum((dense_overlap-z)**2,axis=1)))),
                    unknown_energy_fraction=float(np.sum(u*u)/np.sum(residual*residual)),
                    held_full_approx_rmse_diagnostic=float(np.sqrt(np.mean(np.sum((m.map.predict(HX)-y)**2,axis=1)))))
        assert all(not hasattr(p,"approximate_full")for p in project_ranked_current(b,a,m,h[:1]).points)
    # Numerical-only prepare plus three distinct scoped batches. Count
    # preparation's own exact HKB support reads as well as every use.
    prepared=None
    if "ranked_ridge" in candidates:
        m=candidates["ranked_ridge"]
        t0=perf_counter();prep=prepare_ranked(b,a,m);prepare_s=perf_counter()-t0
        assert prep.status=="prepared_numerical_only"
        prepared=prep.prepared
        strict_s=cached_s=0.;strict_calls=cached_calls=0;parity=0
        for i in range(3):
            block=h[i*8:(i+1)*8]
            if (i+seed)%2:
                t0=perf_counter();q=project_ranked_current(b,a,m,block);strict_s+=perf_counter()-t0
                t0=perf_counter();p=project_ranked_prepared_current(b,a,prepared,block);cached_s+=perf_counter()-t0
            else:
                t0=perf_counter();p=project_ranked_prepared_current(b,a,prepared,block);cached_s+=perf_counter()-t0
                t0=perf_counter();q=project_ranked_current(b,a,m,block);strict_s+=perf_counter()-t0
            assert p==q
            strict_calls+=q.hkb_calls;cached_calls+=p.hkb_calls;parity+=len(p.points)
        row["prepared"]=dict(prepare_s=prepare_s,prepare_calls=prep.hkb_calls,
                strict_s=strict_s,cached_s=cached_s,strict_calls=strict_calls,
                cached_calls=cached_calls,exact_parity=parity,
                speedup_reuse_only=strict_s/cached_s,
                speedup_including_prepare=strict_s/(prepare_s+cached_s))
    assert b.dumps()==before
    # Scoped revision stress after all immutable benchmark reads. Only
    # known support and requested query changes can invalidate their claims.
    m=candidates.get("ranked_ridge")
    if m is not None:
        protected=project_ranked_current(b,a,m,(h[1],)).points[0]
        b.revoke(src.point(h[-1]).pins[0])
        assert project_ranked_current(b,a,m,(h[1],)).points[0]==protected
        b.revoke(src.point(h[0]).pins[0])
        affected=project_ranked_current(b,a,m,(h[0],h[1]))
        assert affected.points[0].status=="stale_projected_point"and affected.points[1]==protected
        b.revoke(dst.point(c[0]).pins[0])
        stale=project_ranked_current(b,a,m,(h[1],))
        assert stale.status=="stale_support_hkb"
        assert project_ranked_prepared_current(b,a,prepared,(h[1],))==stale
        row["locality_stress_checks"]=4
    return row


def summarize(rows):
    out=[]
    for ds,dt in ((6,4),(4,6),(8,12)):
        for scale,shift in ((1.,False),(1.5,False),(1.5,True)):
            r=[x for x in rows if x["source_width"]==ds and x["target_width"]==dt
               and x["scale"]==scale and x["cal_shift"]==shift]
            model={}
            for key in ("ranked_ridge","ranked_isometry"):
                q=[x for x in r if "rank"in x[key]]
                model[key]=dict(qualified=len(q),
                     rank_min=None if not q else min(x[key]["rank"]for x in q),
                     rank_max=None if not q else max(x[key]["rank"]for x in q),
                     map_bytes=None if not q else q[0][key]["map_bytes"],
                     median_held_overlap_rmse=None if not q else median(x[key]["held_overlap_rmse"]for x in q),
                     dense_same_overlap_median_rmse=None if not q else median(x[key]["dense_same_overlap_rmse"]for x in q),
                     full_approx_median_rmse=None if not q else median(x[key]["held_full_approx_rmse_diagnostic"]for x in q),
                     dense_full_median_rmse=None if not q else median(x["dense"]["held_full_rmse"]for x in q),
                     unknown_energy_fraction=None if not q else median(x[key]["unknown_energy_fraction"]for x in q),
                     batch_calls=sum(x[key]["batch_calls"]for x in q),
                     scalar_calls=sum(x[key]["scalar_calls"]for x in q),
                     full_region_calls=sum(x[key]["full_region_calls"]for x in q),
                     exact_batch_parity=sum(x[key]["exact_batch_parity"]for x in q),
                     median_batch_speedup=None if not q else median(x[key]["scalar_s"]/x[key]["batch_s"]for x in q))
            out.append(dict(source_width=ds,target_width=dt,scale=scale,cal_shift=shift,
                            panels=len(r),dense_map_bytes=r[0]["dense"]["map_bytes"],models=model))
    return out


if __name__=="__main__":
    rows=[panel(seed,ds,dt,scale,shift)for seed in (771,779,783,799)
          for ds,dt in ((6,4),(4,6),(8,12))for scale,shift in ((1.,False),(1.5,False),(1.5,True))]
    print(json.dumps(dict(version="goa.cross-space-ranked.v1",rows=rows,summary=summarize(rows)),
                     sort_keys=True,indent=2,allow_nan=False))
