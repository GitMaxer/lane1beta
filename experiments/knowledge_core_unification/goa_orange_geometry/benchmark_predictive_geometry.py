"""GEO18 cross-device source-group predictive uncertainty, no native claim."""
from __future__ import annotations
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
from .predictive_geometry_uncertainty import (group_weights,rank_group_max,fit_shape,coverage,nearest_distance)

SOURCE_SHA='3ee85c653d6b731fb064af9e78f4e5c632aa4bf60f9d24569a3f9af41813fafc'
INNER_SHA='1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695'
EXTRACT_SHA='54d75dbc014a3ebb2d40e537d6311d09bcd09066b2e3016228bf3cb0af71ef24'
PANELS=tuple(zip((180901,180907,180913,180921,180927,180933),'AEGKPS'))
RIDGES=(.01,.1,1.,10.)
MODES=('global_sphere','global_diag','global_block3','global_full','conditional_sphere','conditional_diag','conditional_full')


def load(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError("pinned WISDM extracted descriptor bytes")
    dat=json.loads(raw)
    if dat['version']!='goa.wisdm-descriptor.v1' or dat['inner_sha']!=INNER_SHA:raise ValueError("source version")
    rows=dat['rows'];pairs=set()
    out={d:[] for d in ('phone_invariant','phone_raw','watch_invariant','watch_raw')}
    actors=[];acts=[]
    for r in rows:
        a=int(r['person']);k=r['activity']
        if not (1600<=a<=1650 and k in 'ABCDEFGHIJKLMOPQRS') or (a,k) in pairs:raise ValueError("unique paired activity")
        pairs.add((a,k));actors.append(a);acts.append(k)
        for d in ('phone','watch'):
            t=r[d+'_times']
            if len(t)!=2 or not isinstance(t[0],int) or not isinstance(t[1],int) or t[1]-t[0]<10_000_000_000:raise ValueError("nonoverlap device-local timestamps")
            for rep in ('raw','invariant'):
                x=np.array(r[d+'_'+rep],float)
                if x.shape!=(2,12) or not np.isfinite(x).all():raise ValueError("paired device descriptor")
                out[d+'_'+rep].append(x.mean(0))
    return np.array(actors),np.array(acts),{k:np.stack(v) for k,v in out.items()}


def scale(x,g):
    w=group_weights(g);m=w@x;s=np.sqrt(w@((x-m)**2));s=np.maximum(s,1e-8)
    return m,s


def fit_point(x,y,g,ridge):
    mx,sx=scale(x,g);my,sy=scale(y,g)
    u=(x-mx)/sx;v=(y-my)/sy;w=group_weights(g)
    B=np.linalg.solve((u*w[:,None]).T@u+ridge*np.eye(u.shape[1]),(u*w[:,None]).T@v)
    return mx,sx,my,sy,B


def predict(model,x):
    mx,sx,my,sy,B=model
    return ((x-mx)/sx@B)*sy+my


def fit_cross(x,y,g):
    # FIT-only cross-fitted predictions; no actor leakage within folds.
    _,ys=scale(y,g);w=group_weights(g);choices=[]
    for ridge in RIDGES:
        oof=np.empty_like(y)
        for actor in np.unique(g):
            test=g==actor
            m=fit_point(x[~test],y[~test],g[~test],ridge);oof[test]=predict(m,x[test])
        error=float(np.sqrt(w@np.mean(((oof-y)/ys)**2,axis=1)))
        choices.append((error,ridge,oof))
    err,lam,oof=min(choices,key=lambda a:(a[0],a[1]))
    return fit_point(x,y,g,lam),lam,oof,[(a,b) for a,b,_ in choices]


def rmse(r,g,mask=None):
    if mask is not None:r,g=r[mask],g[mask]
    return float(np.sqrt(group_weights(g)@np.mean(r*r,axis=1))) if len(r) else None


def timed(fn,n=3):
    return min((lambda t: (fn(),(time.perf_counter()-t)*1e3)[1])(time.perf_counter()) for _ in range(n))


def run_panel(actors,acts,ds,seed,omit,src):
    target='watch' if src=='phone' else 'phone'
    people=np.random.default_rng(seed).permutation(np.unique(actors))
    fit=np.isin(actors,people[:19])&(acts!=omit)
    cal=np.isin(actors,people[19:39])&(acts!=omit)
    held=np.isin(actors,people[39:])
    g,gc,gh=actors[fit],actors[cal],actors[held];o=acts[held]==omit
    if tuple(len(np.unique(a)) for a in (g,gc,gh))!=(19,20,12):raise ValueError("disjoint actor support")
    x=ds[src+'_invariant'];y=ds[target+'_invariant'];raw=ds[src+'_raw']
    xf,xc,xh=x[fit],x[cal],x[held];yf,yc,yh=y[fit],y[cal],y[held]
    start=time.perf_counter();m,lam,oof,scores=fit_cross(xf,yf,g);fit_ms=(time.perf_counter()-start)*1e3
    mr,lamr,_,point_raw_scores=fit_cross(raw[fit],yf,g)
    mx,sx,my,sy,B=m
    rf=(yf-oof)/sy;rc=(yc-predict(m,xc))/sy;rh=(yh-predict(m,xh))/sy
    if not np.all(np.isfinite(rh)):raise ValueError("finite inferred residual")
    rr=(yh-predict(mr,raw[held]))/sy
    rm=(yh-my)/sy
    # Guard depends only on source representation, never observed missing target.
    zf=(xf-mx)/sx;zc=(xc-mx)/sx;zh=(xh-mx)/sx
    dc=nearest_distance(zf,zc);dh=nearest_distance(zf,zh)
    support_q,ks,ns=rank_group_max(dc,gc)
    accept=dh<=support_q
    out={}
    log_ball=6*math.log(math.pi)-math.lgamma(7)
    for mode in MODES:
        start=time.perf_counter();s=fit_shape(mode,xf,rf,g);setup_ms=(time.perf_counter()-start)*1e3
        start=time.perf_counter();sc,ldc,diagc=s.statistics(xc,rc);q,k,n=rank_group_max(sc,gc);cal_ms=(time.perf_counter()-start)*1e3
        if not np.isfinite(q) or q<=0:raise ValueError("finite positive calibration radius")
        sh,ld,diag=s.statistics(xh,rh)
        _,halfwidth,logvolume=s.predicted_region(xh,q)
        np.testing.assert_allclose(logvolume,log_ball+12*math.log(q)+.5*ld,rtol=0,atol=2e-13)
        np.testing.assert_array_equal(halfwidth,q*diag)
        excess=np.maximum(sh/q-1,0)
        c=coverage(sh,gh,q,o);ca=coverage(sh,gh,q,o,accept)
        out[mode]=dict(covariance_bytes=s.coeffs*8,shape_bytes=s.nbytes,shape_reserved_pair_budget_bytes=max(s.nbytes,200) if mode in ('global_block3','conditional_diag') else s.nbytes,gate=s.threshold,coefficients=[a.tolist() for a in s.packed],q=q,rank=k,cal_groups=n,
          cal=coverage(sc,gc,q,np.zeros(len(gc),bool)),held=c,held_support_accepted=ca,
          median_log_volume=float(np.median(logvolume)),mean_log_volume=float(np.mean(logvolume)),
          omitted_median_log_volume=float(np.median(logvolume[o])),known_median_log_volume=float(np.median(logvolume[~o])),
          mean_excess=float(np.mean(excess)),omitted_mean_excess=float(np.mean(excess[o])),
          coordinate_envelope_coverage=float(np.mean(np.all(np.abs(rh)<=q*diag,axis=1))),
          mean_coordinate_halfwidth=float(np.mean(q*diag)),fit_ms=setup_ms,calibration_ms=cal_ms,
          held_predicted_region_ms=timed(lambda:s.predicted_region(xh,q)),held_observed_residual_score_ms=timed(lambda:s.statistics(xh,rh)),score_output_temporary_bytes=sh.nbytes+ld.nbytes+diag.nbytes,
          max_covariance_workspace_bytes=144*8*len(s.packed))
    w=out['conditional_diag'];passed=True;comparisons={}
    for control in ('global_block3','global_full'):
        v=out[control];a,b=w['held']['known_group'][0],v['held']['known_group'][0]
        delta=w['held']['known_row']-v['held']['known_row']
        volume=w['median_log_volume']-v['median_log_volume']
        good=a>=b-1 and delta>=-.02 and volume<0
        comparisons[control]=dict(known_group_delta=a-b,known_row_delta=delta,log_volume_delta=volume,pass_gate=good);passed=passed and good
    return dict(seed=seed,omitted_activity=omit,source_device=src,target_device=target,fit_groups=people[:19].tolist(),cal_groups=people[19:39].tolist(),held_groups=people[39:].tolist(),fit_rows=len(g),cal_rows=len(gc),held_rows=len(gh),held_omitted_rows=int(o.sum()),
      point=dict(ridge=lam,raw_ridge=lamr,fit_cross_scores=scores,raw_cross_scores=point_raw_scores,retained_numeric_bytes=sum(a.nbytes for a in m),fit_ms=fit_ms,held_rmse=rmse(rh,gh),known_rmse=rmse(rh,gh,~o),omitted_rmse=rmse(rh,gh,o),raw_rmse=rmse(rr,gh),mean_rmse=rmse(rm,gh),accepted_rmse=rmse(rh,gh,accept),held_read_ms=timed(lambda:predict(m,xh))),
      support=dict(q=support_q,rank=ks,groups=ns,accepted=int(accept.sum()),omitted_accepted=int(np.sum(accept&o)),numeric_raw_fit_vector_bytes=zf.nbytes,max_temporary_distance_bytes=zh.shape[0]*zf.shape[0]*zh.shape[1]*8,held_distance_ms=timed(lambda:nearest_distance(zf,zh))),modes=out,comparison=comparisons,conditional_pass=passed)


def summarize(panels):
    def av(vals):return float(np.mean(vals))
    out={}
    for mode in MODES:
        rows=[p['modes'][mode] for p in panels]
        out[mode]=dict(known_group_covered=sum(r['held']['known_group'][0] for r in rows),known_group_count=sum(r['held']['known_group'][1] for r in rows),all_group_covered=sum(r['held']['all_group'][0] for r in rows),
           known_row_coverage=av([r['held']['known_row'] for r in rows]),omitted_row_coverage=av([r['held']['omitted_row'] for r in rows]),mean_median_log_volume=av([r['median_log_volume'] for r in rows]),mean_excess=av([r['mean_excess'] for r in rows]),omitted_mean_excess=av([r['omitted_mean_excess'] for r in rows]),
           accepted_known_coverage=av([r['held_support_accepted']['known_row'] for r in rows]),accepted_omitted_coverage=av([r['held_support_accepted']['omitted_row'] for r in rows if r['held_support_accepted']['omitted_row'] is not None]),mean_score_ms=av([r['held_observed_residual_score_ms'] for r in rows]))
    return dict(panels=len(panels),held_rows=sum(p['held_rows'] for p in panels),held_omitted_rows=sum(p['held_omitted_rows'] for p in panels),
                point={k:av([p['point'][k] for p in panels]) for k in ('held_rmse','known_rmse','omitted_rmse','raw_rmse','mean_rmse','accepted_rmse')},support_accepted=sum(p['support']['accepted'] for p in panels),support_omitted_accepted=sum(p['support']['omitted_accepted'] for p in panels),
                conditional_pass=sum(p['conditional_pass'] for p in panels),modes=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--descriptors',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO18_PREDICTIVE_GEOMETRY_RESULTS.json'));a=parser.parse_args()
    actors,acts,ds=load(a.descriptors);panels=[]
    for seed,omit in (PANELS[:1] if a.quick else PANELS):
        for src in ('phone','watch'):
            r=run_panel(actors,acts,ds,seed,omit,src);panels.append(r);print(seed,omit,src,r['conditional_pass'],flush=True)
    obj=dict(scope='Inferred activity-average target device descriptor only, never observed fact; actor-group max calibration only on known activity support, no OOD guarantee.',source_sha256=SOURCE_SHA,source_inner_sha256=INNER_SHA,extractor_sha256=EXTRACT_SHA,source_pairs=len(actors),quick=a.quick,panels=panels,summary=summarize(panels))
    a.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
