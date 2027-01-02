"""Controlled HKB robust context-map benchmark with source-qualified inputs.

Every model sees the same predeclared FIT-only proposals and independent CAL.
All test target packets are absent from atlas and queried only for scoring.
Clean, fit-only contextual changes, CAL changes, unseen held-context changes.
"""
from __future__ import annotations

from dataclasses import asdict,replace
from statistics import median
from time import perf_counter
import json

import numpy as np

from ..hkb.contract import encode
from .cross_space import align,extract
from .cross_space_robust import align_consensus,fit_consensus,project_consensus_current
from .test_cross_space import world


TOL=.045
PROPOSALS=64
N_HELD=24
MODES=("clean","fit_exceptions","cal_exception","held_exception")
SEEDS=(7103,7109,7121,7127,7151,7159)


def metrics(pred,truth,n_exceptions):
    residual=np.linalg.norm(pred-truth,axis=1)
    pair=np.linalg.norm(pred[:,None,:]-truth[None,:,:],axis=2)
    return dict(rms=float(np.sqrt(np.mean(residual**2))),
                nearest=int(np.sum(np.argmin(pair,axis=1)==np.arange(len(truth)))),
                large=int(np.sum(residual>TOL)),
                held_exception_large=int(np.sum(residual[:n_exceptions]>TOL)),
                held_exception_count=n_exceptions,
                held_regular_large=int(np.sum(residual[n_exceptions:]>TOL)))


def panel(seed,d,mode):
    nfit=2*d+5; ncal=5
    ne=nfit//4 if mode!="clean" else 0
    nh=6 if mode=="held_exception" else 0
    body,specs,a,f,c,h,*_=world(seed,width=d,nfit=nfit,ncal=ncal,nhold=N_HELD,
                noise=.006,fit_exceptions=ne,held_exceptions=nh,
                contradiction=mode=="cal_exception",target_training_only=True)
    before=body.dumps()
    atlas=extract(body,tuple(r.spec for r in a.regions if r.spec.key in ("left","right")))
    source,target=atlas.region("left"),atlas.region("right")
    assert not set(h)&{p.anchor for p in target.points}
    X,Y=(np.array([r.point(k).coordinate for k in f]) for r in (source,target))
    VX,VY=(np.array([r.point(k).coordinate for k in c]) for r in (source,target))
    HX=np.array([source.point(k).coordinate for k in h])
    truth_ids=set(f[:ne])
    row=dict(seed=seed,width=d,mode=mode,fit=nfit,fit_exception_count=ne,
             held_exception_count=nh,held=N_HELD,cal=ncal,atlas_calls=atlas.hkb_calls,
             atlas_receipt_bytes=atlas.receipt_bytes)
    results={}
    proposals={}
    for variant,kind,bound,budget,fraction in (
        ("plain_rigid","rigid",False,1,1.),
        ("rigid","rigid",True,PROPOSALS,.65),
        ("rigid_unpruned","rigid",False,PROPOSALS,.65),
        ("ols","ols",False,PROPOSALS,.65),
        ("ridge","ridge",False,PROPOSALS,.65)):
        t0=perf_counter()
        fit=fit_consensus(X,Y,tolerance=TOL,minimum_fraction=fraction,max_hypotheses=budget,
                          seed=seed,pair_bound=bound,kind=kind,ridge_fraction=.01)
        wall=perf_counter()-t0
        data=dict(fit_status=fit.status,hypotheses=fit.hypotheses,
                  solver_calls=fit.solver_calls,pair_pruned=fit.pair_pruned,
                  pair_table_bytes=fit.pair_table_bytes,
                  wall_s=wall,rank_refusals=fit.rank_refusals,refits=fit.refits,
                  map_bytes=8*(d*d+d),admitted=False)
        if fit.status=="candidate_only":
            W,T=np.asarray(fit.matrix),np.asarray(fit.translation)
            val=np.linalg.norm(VX@W+T-VY,axis=1)
            detected=set(f)-{f[i] for i in fit.members}
            data.update(cal_max=float(np.max(val)),admitted=bool(np.max(val)<=TOL),
                        fit_exceptions_detected=len(detected&truth_ids),
                        false_exclusions=len(detected-truth_ids),
                        excluded=len(detected))
            proposals[variant]=(fit,HX@W+T)
        results[variant]=data
    # Pruned/unpruned must produce the exact same numerical model or refusal.
    p,u=results["rigid"],results["rigid_unpruned"]
    assert p["fit_status"]==u["fit_status"] and p["admitted"]==u["admitted"]
    assert p["solver_calls"]+p["pair_pruned"]==u["solver_calls"]
    if "rigid" in proposals:
        a,b=proposals["rigid"][0],proposals["rigid_unpruned"][0]
        assert a.members==b.members and a.matrix==b.matrix and a.translation==b.translation
        assert np.array_equal(proposals["rigid"][1],proposals["rigid_unpruned"][1])
    # Exact same qualified result through the real HKB candidate interface.
    t0=perf_counter()
    robust=align_consensus(atlas,"left","right",fit_anchors=f,validation_anchors=c,
                           tolerance=TOL,calibration_tolerance=TOL,seed=seed,
                           max_hypotheses=PROPOSALS)
    row["robust_contract_s"]=perf_counter()-t0
    assert (robust.status=="candidate_only")==p["admitted"]
    if robust.candidate:
        t0=perf_counter()
        projected=project_consensus_current(body,atlas,robust.candidate,h)
        row["robust_project_s"]=perf_counter()-t0
        assert projected.status=="candidate_only"
        actual=np.asarray([x.coordinate for x in projected.points])
        oracle=proposals["rigid"][1]
        np.testing.assert_allclose(actual,oracle,rtol=0,atol=1e-14)
        row.update(projection_max_error=float(np.max(np.abs(actual-oracle))),
                   robust_project_calls=projected.hkb_calls,
                   robust_certificate_bytes=len(encode(asdict(robust.candidate))),
                   base_certificate_bytes=len(encode(asdict(robust.candidate.base))),
                   robust_map_bytes=robust.candidate.map_bytes)
    ev=extract(body,(replace(specs[1],packets=specs[1].packets[nfit+ncal:]),))
    row["eval_calls"]=ev.hkb_calls
    truth=np.array([ev.region("right").point(k).coordinate for k in h])
    for key,(fit,pred) in proposals.items():
        results[key]["held_diagnostic"]=metrics(pred,truth,nh)
    assert body.dumps()==before
    row["models"]=results
    return row


def summarize(rows):
    groups=[]
    for mode in MODES:
        r=[x for x in rows if x["mode"]==mode]
        methods={}
        for m in r[0]["models"]:
            accepted=[x for x in r if x["models"][m]["admitted"]]
            fitted=[x for x in r if x["models"][m]["fit_status"]=="candidate_only"]
            methods[m]=dict(qualified=len(accepted),fit_candidates=len(fitted),
               all_held=sum(x["held"] for x in r),
               correct_qualified=sum(x["models"][m]["held_diagnostic"]["nearest"] for x in accepted),
               held_large_qualified=sum(x["models"][m]["held_diagnostic"]["large"] for x in accepted),
               fit_true_exceptions_all=sum(x["fit_exception_count"] for x in r),
               fit_true_exceptions_detected_qualified=sum(x["models"][m]["fit_exceptions_detected"] for x in accepted),
               false_exclusions_qualified=sum(x["models"][m]["false_exclusions"] for x in accepted),
               held_exceptions_total_qualified=sum(x["held_exception_count"] for x in accepted),
               unknown_held_exception_large_qualified=sum(x["models"][m]["held_diagnostic"]["held_exception_large"] for x in accepted),
               regular_held_large_qualified=sum(x["models"][m]["held_diagnostic"]["held_regular_large"] for x in accepted),
               solver_calls=sum(x["models"][m]["solver_calls"] for x in r),
               pair_pruned=sum(x["models"][m]["pair_pruned"] for x in r),
               fit_median_ms=1000*median(x["models"][m]["wall_s"] for x in r),
               rms_median_qualified=None if not accepted else median(x["models"][m]["held_diagnostic"]["rms"] for x in accepted))
        groups.append(dict(mode=mode,panels=len(r),models=methods))
    return groups


def main():
    rows=[panel(seed,d,m) for seed in SEEDS for d in (2,4,8) for m in MODES]
    print(json.dumps(dict(version="goa.cross-space.robust.benchmark.v1",
                          groups=summarize(rows),panels=rows),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
