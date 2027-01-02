"""Reproduce the detached atlas A/B using true HKB reads, controlled worlds.

World source groups are synthetic declared independent witnesses. Their
qualification exercises the repository's contract, not external authenticity.
No held target query appears in the fit/calibration atlas. The evaluation read
is separate. Equal-width/equal-map-bytes affine Euclidean regression is a
strong baseline. Every model sees the same fit data, calibration data and HKB
budget; the no-orientation and translation baselines use fewer parameters.
"""
from __future__ import annotations

from dataclasses import replace
from statistics import median
from time import perf_counter
import json

import numpy as np

from .cross_space import extract, align, project_current, project_batch_current
from .test_cross_space import world


def rms(a, b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))


def score(pred, truth):
    d2 = np.sum((pred[:, None, :] - truth[None, :, :])**2, axis=2)
    return dict(rms=rms(pred, truth),
                nearest_correct=int(np.sum(np.argmin(d2, axis=1)==np.arange(len(truth)))),
                n=len(truth))


def ridge_fit(X,Y,fraction):
    xc,yc = X.mean(0),Y.mean(0)
    a,b = X-xc,Y-yc
    d = X.shape[1]
    scale = float(np.trace(a.T@a)/d)
    if fraction:
        W = np.linalg.solve(a.T@a + fraction*scale*np.eye(d), a.T@b)
    else:
        W = np.linalg.lstsq(a,b,rcond=None)[0]
    return np.vstack((W,yc-xc@W))


def select_fit_only_ridge(X,Y):
    # Strong Euclidean competitor; hyperparameter selection on fit-only
    # leave-one-out panels, leaving the independent validation set untouched.
    choices=(0.,.001,.01,.05,.1,.25,.5,1.)
    scores=[]
    for f in choices:
        errors=[]
        for i in range(len(X)):
            keep=np.arange(len(X))!=i
            M=ridge_fit(X[keep],Y[keep],f)
            errors.append(np.sum((np.r_[X[i],1.]@M-Y[i])**2))
        scores.append(float(np.mean(errors)))
    f=choices[int(np.argmin(scores))]
    return ridge_fit(X,Y,f),f


def bench(seed, width, noise):
    nfit, ncal, ntest = width+3, 5, 24
    b, specs, atlas, f, c, h, *_ = world(seed, width=width, nfit=nfit, ncal=ncal,
                                          nhold=ntest, noise=noise,
                                          target_training_only=True)
    before = b.dumps()
    # Restrict atlas to two explicit domain requests. Timing excludes authored
    # fixture construction and includes source-current HKB reads.
    t0 = perf_counter()
    atlas = extract(b, tuple(r.spec for r in atlas.regions if r.spec.key in ("left","right")))
    extract_s = perf_counter()-t0
    src, dst = atlas.region("left"), atlas.region("right")
    assert not set(h) & {p.anchor for p in dst.points}
    tol = .08
    t0 = perf_counter()
    alignment = align(atlas, "left", "right", fit_anchors=f, validation_anchors=c,
                      tolerance=tol)
    align_s = perf_counter()-t0
    # All baselines use this exact same matrix, not separately acquired facts.
    X, Y = (np.array([r.point(k).coordinate for k in f]) for r in (src,dst))
    VX, VY = (np.array([r.point(k).coordinate for k in c]) for r in (src,dst))
    HX = np.array([src.point(k).coordinate for k in h])
    shift = Y.mean(0)-X.mean(0)
    # Ordinary unrestricted affine least-squares baseline with exactly the
    # same d*d+d parameter count as the rigid map.
    t0 = perf_counter()
    affine = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
    affine_s = perf_counter()-t0
    affine_cal = np.c_[VX,np.ones(len(VX))] @ affine
    affine_cal_max = float(np.max(np.linalg.norm(affine_cal-VY,axis=1)))
    affine_fit_max = float(np.max(np.linalg.norm(np.c_[X,np.ones(len(X))]@affine-Y,axis=1)))
    t0=perf_counter()
    ridge, ridge_lambda=select_fit_only_ridge(X,Y)
    ridge_s=perf_counter()-t0
    ridge_cal_max=float(np.max(np.linalg.norm(np.c_[VX,np.ones(len(VX))]@ridge-VY,axis=1)))
    ridge_fit_max=float(np.max(np.linalg.norm(np.c_[X,np.ones(len(X))]@ridge-Y,axis=1)))
    row = dict(seed=seed,width=width,noise=noise,fit=nfit,cal=ncal,held=ntest,
               extract_calls=atlas.hkb_calls,extract_inspected=atlas.hkb_inspected,
               geometry_bytes=atlas.coordinate_bytes,receipt_bytes=atlas.receipt_bytes,
               extract_s=extract_s,align_s=align_s,affine_fit_s=affine_s,
               affine_bytes=affine.nbytes,affine_cal_max=affine_cal_max,
               affine_fit_max=affine_fit_max,
               affine_admitted=max(affine_cal_max,affine_fit_max)<=tol,
               ridge_bytes=ridge.nbytes,ridge_lambda=ridge_lambda,ridge_fit_s=ridge_s,
               ridge_cal_max=ridge_cal_max,ridge_fit_max=ridge_fit_max,
               ridge_admitted=max(ridge_cal_max,ridge_fit_max)<=tol,
               rigid_status=alignment.status)
    if alignment.candidate is not None:
        m = alignment.candidate
        t0 = perf_counter()
        batch = project_batch_current(b,atlas,m,h)
        batch_s = perf_counter()-t0
        assert batch.status=="candidate_only"
        # Run identical 24 scalar projections as exact control, and verify
        # complete per-point lineage/coordinates against the batched outputs.
        t0 = perf_counter()
        solo = [project_current(b,atlas,m,k) for k in h]
        solo_s = perf_counter()-t0
        assert all(p == replace(s,hkb_calls=0,hkb_inspected=0)
                   for p,s in zip(batch.points,solo,strict=True))
        row.update(rigid_bytes=m.nbytes,rigid_cal_max=m.validation_max,
                   batch_calls=batch.hkb_calls,batch_inspected=batch.hkb_inspected,
                   solo_calls=sum(p.hkb_calls for p in solo),
                   batch_s=batch_s,solo_s=solo_s,
                   exact_batch_parity=len(h))
        assert m.nbytes==affine.nbytes==ridge.nbytes
        P = np.asarray([p.coordinate for p in batch.points])
    else:
        P = None
    # Evaluation-only independent query of held target positions. Its HKB
    # costs are reported separately and never used in map qualification.
    eval_spec = replace(specs[1], packets=specs[1].packets[nfit+ncal:])
    ev = extract(b,(eval_spec,))
    truth = np.asarray([ev.region("right").point(k).coordinate for k in h])
    row.update(eval_calls=ev.hkb_calls,
               identity=score(HX,truth),translation=score(HX+shift,truth),
               affine=score(np.c_[HX,np.ones(len(HX))] @ affine,truth),
               ridge=score(np.c_[HX,np.ones(len(HX))] @ ridge,truth),
               rigid=None if P is None else score(P,truth))
    assert b.dumps()==before
    return row


def main():
    rows=[bench(seed,d,n) for seed in (116,227,338,449,550,661) for d in (2,4,8)
          for n in (0.,.012)]
    groups=[]
    for d in (2,4,8):
        for noise in (0.,.012):
            r=[x for x in rows if x["width"]==d and x["noise"]==noise]
            q=[x for x in r if x["rigid"] is not None]
            groups.append(dict(width=d,noise=noise,panels=len(r),rigid_admitted=len(q),
               affine_admitted=sum(x["affine_admitted"] for x in r),
               ridge_admitted=sum(x["ridge_admitted"] for x in r),
               qualified_nearest={m:sum(x[m]["nearest_correct"] for x in r
                   if (x["rigid_status"]=="candidate_only" if m=="rigid" else x[m+"_admitted"]))
                   for m in ("affine","ridge","rigid")},
               total_held_all=sum(x["held"] for x in r),
               rms_median={m:median([x[m]["rms"] for x in q]) for m in
                           ("identity","translation","affine","ridge","rigid")} if q else {},
               nearest_on_admitted={m:sum(x[m]["nearest_correct"] for x in q) for m in
                           ("identity","translation","affine","ridge","rigid")},
               total_held_on_admitted=sum(x["held"] for x in q),
               batch_vs_solo_calls=None if not q else q[0]["solo_calls"]/q[0]["batch_calls"],
               median_batch_speedup=None if not q else median([x["solo_s"]/x["batch_s"] for x in q]),
               exact_batch_parity=sum(x.get("exact_batch_parity",0) for x in q),
               map_bytes=None if not q else q[0]["rigid_bytes"]))
    print(json.dumps(dict(version="goa.cross-space.benchmark.v1",groups=groups,panels=rows),
                     sort_keys=True, indent=2, allow_nan=False))


if __name__=="__main__":
    main()
