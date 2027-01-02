"""GEO19 compact same-point residual covariance; actor group calibration."""
from __future__ import annotations
import argparse,json,math,time
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import (SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,fit_cross,predict,rmse,timed)
from .predictive_geometry_uncertainty import (rank_group_max,fit_shape,coverage)
from .lowrank_predictive_covariance import (residual_covariance,spectral_init,factor_em,gaussian_objective)

PANELS=tuple(zip((190901,190907,190913,190921,190927,190933),'BCFHLQ'))
CONTROL=('global_sphere','global_diag','global_block3','global_full')
MODES=CONTROL+tuple(f'{mode}{rank}' for rank in (1,2,3) for mode in ('spectral','factor'))


def one_view(actors,acts,ds,seed,omit,src):
    target='watch'if src=='phone'else'phone'
    people=np.random.default_rng(seed).permutation(np.unique(actors))
    fit=np.isin(actors,people[:19])&(acts!=omit)
    cal=np.isin(actors,people[19:39])&(acts!=omit)
    held=np.isin(actors,people[39:])
    g,gc,gh=actors[fit],actors[cal],actors[held];o=acts[held]==omit
    if tuple(len(np.unique(a)) for a in (g,gc,gh))!=(19,20,12):raise ValueError("disjoint source groups")
    x=ds[src+'_invariant'];y=ds[target+'_invariant']
    xf,xc,xh=x[fit],x[cal],x[held];yf,yc,yh=y[fit],y[cal],y[held]
    m,lam,oof,point_choices=fit_cross(xf,yf,g);sy=m[3]
    rf=(yf-oof)/sy;rc=(yc-predict(m,xc))/sy;rh=(yh-predict(m,xh))/sy
    C=residual_covariance(rf,g);rows={}
    for mode in MODES:
        start=time.perf_counter();status=None;prep=None;parity=None
        if mode in CONTROL:
            shape=fit_shape(mode,xf,rf,g)
            setup=(time.perf_counter()-start)*1e3
            sc,_,_=shape.statistics(xc,rc);sh,_,_=shape.statistics(xh,rh)
            q,k,n=rank_group_max(sc,gc)
            half=shape.predicted_region(xh,q)[1];logvol=shape.predicted_region(xh,q)[2][0]
            score_ms=timed(lambda:shape.statistics(xh,rh));region_ms=timed(lambda:shape.predicted_region(xh,q))
            coeffs=shape.coeffs;packed=[a.tolist() for a in shape.packed]
            mat=shape.cov[0];ch=np.linalg.cholesky(mat)
            obj=float(np.sum(np.log(np.diag(ch)))+.5*np.trace(np.linalg.solve(ch.T,np.linalg.solve(ch,C))))
            # strong exact control: decode once, direct solve only no diagnostics overhead.
            direct_ms=timed(lambda:np.linalg.norm(np.linalg.solve(ch,rh.T),axis=0))
            memory=shape.nbytes;direct_prepared=ch.nbytes
            temporary=mat.nbytes+ch.nbytes+rh.nbytes
        else:
            rank=int(mode[-1])
            if mode.startswith('factor'):shape,status=factor_em(C,rank)
            else:shape=spectral_init(C,rank)
            setup=(time.perf_counter()-start)*1e3
            t=time.perf_counter();prep=shape.prepare();prepare_ms=(time.perf_counter()-t)*1e3
            sc=prep.scores(rc);sh=prep.scores(rh)
            q,k,n=rank_group_max(sc,gc);half,logvol=prep.region(len(rh),q)
            coeffs=len(shape.diagonal)+shape.factors.size;memory=shape.nbytes;packed=[shape.diagonal.tolist(),shape.factors.tolist()]
            obj=gaussian_objective(C,shape)
            mat=shape.dense;ch=np.linalg.cholesky(mat)
            direct_cal=np.linalg.norm(np.linalg.solve(ch,rc.T),axis=0)
            direct=np.linalg.norm(np.linalg.solve(ch,rh.T),axis=0)
            q_direct,_,_=rank_group_max(direct_cal,gc)
            exact=np.array_equal(sh<=q,direct<=q_direct)
            np.testing.assert_allclose(sc,direct_cal,rtol=1e-11,atol=1e-11)
            np.testing.assert_allclose(sh,direct,rtol=1e-11,atol=1e-11)
            np.testing.assert_allclose(prep.logdet,np.linalg.slogdet(mat)[1],rtol=1e-11,atol=1e-11)
            np.testing.assert_allclose(half,np.broadcast_to(q*np.sqrt(np.diag(mat)),rh.shape),rtol=1e-13,atol=1e-13)
            if not exact:raise AssertionError("calibrated held membership mismatch")
            parity=dict(max_score_error=float(max(np.max(abs(sc-direct_cal)),np.max(abs(sh-direct)))),radius_error=abs(q-q_direct),logdet_error=abs(prep.logdet-np.linalg.slogdet(mat)[1]),exact_held_members=len(sh),cal_scores_within_tolerance=len(sc),prepared_bytes=prep.nbytes,prepare_ms=prepare_ms,prepared_score_ms=timed(lambda:prep.scores(rh)),prepared_region_ms=timed(lambda:prep.region(len(rh),q)))
            score_ms=timed(lambda:shape.score(rh));region_ms=timed(lambda:shape.region(len(rh),q));direct_ms=timed(lambda:np.linalg.norm(np.linalg.solve(ch,rh.T),axis=0));direct_prepared=ch.nbytes
            # named temporary arrays z, residual, posterior, Gram; not process peak.
            temporary=2*rh.nbytes+len(rh)*rank*8+rank*rank*8
        if not np.isfinite(q) or q<=0:raise ValueError("finite CAL geometry")
        excess=np.maximum(sh/q-1,0)
        rows[mode]=dict(q=q,rank_index=k,cal_groups=n,coefficients=coeffs,numeric_bytes=memory,packed=packed,fit_objective=obj,fit= status,fit_ms=setup,parity=parity,held=coverage(sh,gh,q,o),cal=coverage(sc,gc,q,np.zeros(len(gc),bool)),log_volume=float(logvol),mean_coordinate_halfwidth=float(np.mean(half)),mean_excess=float(np.mean(excess)),omitted_excess=float(np.mean(excess[o])),coordinate_envelope=float(np.mean(np.all(np.abs(rh)<=half,axis=1))),held_score_ms=score_ms,held_region_ms=region_ms,direct_prepared_score_ms=direct_ms,direct_prepared_bytes=direct_prepared,temporary_named_numeric_bytes=temporary)
    c=rows['global_block3'];r=rows['factor1'];f=rows['global_full']
    group_delta=r['held']['known_group'][0]-c['held']['known_group'][0]
    row_delta=r['held']['known_row']-c['held']['known_row']
    vol_delta=r['log_volume']-c['log_volume']
    promotion=group_delta>=-1 and row_delta>=-.02 and vol_delta<0
    return dict(seed=seed,omitted_activity=omit,source_device=src,target_device=target,fit_groups=people[:19].tolist(),cal_groups=people[19:39].tolist(),held_groups=people[39:].tolist(),fit_rows=len(g),cal_rows=len(gc),held_rows=len(gh),held_omitted_rows=int(o.sum()),point=dict(ridge=lam,fit_choices=point_choices,held_rmse=rmse(rh,gh),known_rmse=rmse(rh,gh,~o),omitted_rmse=rmse(rh,gh,o),mean_rmse=rmse((yh-m[2])/sy,gh)),modes=rows,rank1_gate=dict(pass_gate=promotion,group_delta=group_delta,row_delta=row_delta,log_volume_delta=vol_delta,log_volume_vs_full=r['log_volume']-f['log_volume']))


def summary(panels):
    out={}
    for mode in MODES:
        rr=[p['modes'][mode] for p in panels]
        out[mode]=dict(numeric_bytes=rr[0]['numeric_bytes'],known_groups=sum(r['held']['known_group'][0] for r in rr),all_groups=sum(r['held']['all_group'][0] for r in rr),group_count=sum(r['held']['known_group'][1] for r in rr),known_rows=float(np.mean([r['held']['known_row'] for r in rr])),omitted_rows=float(np.mean([r['held']['omitted_row'] for r in rr])),log_volume=float(np.mean([r['log_volume'] for r in rr])),fit_objective=float(np.mean([r['fit_objective'] for r in rr])),mean_excess=float(np.mean([r['mean_excess'] for r in rr])),omitted_excess=float(np.mean([r['omitted_excess'] for r in rr])),fit_ms=float(np.mean([r['fit_ms'] for r in rr])),held_score_ms=float(np.mean([r['held_score_ms'] for r in rr])),held_region_ms=float(np.mean([r['held_region_ms'] for r in rr])),direct_prepared_score_ms=float(np.mean([r['direct_prepared_score_ms'] for r in rr])))
        if rr[0]['parity']:
            out[mode].update(exact_held_members=sum(r['parity']['exact_held_members'] for r in rr),cal_scores_within_tolerance=sum(r['parity']['cal_scores_within_tolerance'] for r in rr),max_score_error=max(r['parity']['max_score_error'] for r in rr),prepared_bytes=rr[0]['parity']['prepared_bytes'],prepared_score_ms=float(np.mean([r['parity']['prepared_score_ms'] for r in rr])))
        if rr[0]['fit']:
            out[mode].update(converged=sum(r['fit']['converged'] for r in rr),max_iterations=max(r['fit']['iterations'] for r in rr))
    return dict(panels=len(panels),held_rows=sum(p['held_rows'] for p in panels),cal_rows=sum(p['cal_rows'] for p in panels),held_omitted_rows=sum(p['held_omitted_rows'] for p in panels),rank1_promotions=sum(p['rank1_gate']['pass_gate'] for p in panels),modes=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--descriptors',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO19_LOWRANK_UNCERTAINTY_RESULTS.json'));a=parser.parse_args()
    actors,acts,ds=load(a.descriptors);panels=[]
    for seed,omit in (PANELS[:1]if a.quick else PANELS):
        for src in ('phone','watch'):
            r=one_view(actors,acts,ds,seed,omit,src);panels.append(r);print(seed,omit,src,r['rank1_gate'],flush=True)
    obj=dict(scope='Compact inferred target geometry, same-point actor-group conformal known support only, not HKB authority or observed target.',source_sha256=SOURCE_SHA,source_inner_sha256=INNER_SHA,extractor_sha256=EXTRACT_SHA,source_pairs=len(actors),quick=a.quick,panels=panels,summary=summary(panels))
    a.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
