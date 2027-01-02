"""GEO37 actual WISDM source-query trust-zone revision, equal read/byte controls."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .benchmark_source_observation_value import load_windows
from .benchmark_predictive_geometry import SOURCE_SHA,INNER_SHA,EXTRACT_SHA
from .predictive_geometry_uncertainty import group_weights
from .trust_region_view_revision import (D,BANDWIDTHS,RIDGES,STEPS,scale,fit_backend,fit_theta,residual_proposal,zone_fit,source_gate,apply_metric,apply_residual,mse,trust_choice)

PANELS=tuple(zip((370901,370907,370913,370921,370927,370933),'BEIMOS','ACFHLQ'))
EVIDENCE=('actual','no_new','matched','shuffled')
BACKENDS=('neighbor','krr')

def timing(fn,n=1):
    a=[];v=None
    for _ in range(n):
        t=time.perf_counter();v=fn();a.append((time.perf_counter()-t)*1e3)
    return float(np.median(a)),v

def digest(a):
    x=np.ascontiguousarray(a,dtype='<f8');return hashlib.sha256(x.tobytes()).hexdigest()

def point_stats(p,y,g,acts,rev,omit):
    e=np.mean((p-y)**2,axis=1)
    def part(m):
        return dict(n=int(m.sum()),actors=len(np.unique(g[m])),mse=float(group_weights(g[m])@e[m])if m.any()else None)
    a=part(np.ones(len(g),bool));a['new']=part(acts==rev);a['old']=part((acts!=rev)&(acts!=omit));a['omitted']=part(acts==omit)
    a['new_per_actor']={str(int(k)):part((acts==rev)&(g==k))['mse']for k in np.unique(g[acts==rev])}
    return a

def fit_base(X,Y,g,ox,oy,og,cx,cy,cg,oldcal,seed):
    models={};base_records={}
    for kind in BACKENDS:
        opts=[]
        for h in BANDWIDTHS:
            for lam in ((RIDGES[0],)if kind=='neighbor'else RIDGES):
                ms,b=timing(lambda:fit_backend(X,Y,g,kind,h,lam))
                p=b.predict(cx,np.zeros(D));err=mse(p,cy,cg,oldcal);opts.append((err,h,lam,b,ms))
        err,h,l,b,ms=min(opts,key=lambda x:x[0])
        t,st=fit_theta(b,ox,oy,group_weights(og),np.zeros(D))
        steps=[]
        for a in (0.,.5,1.):
            p=b.predict(cx,a*t);steps.append((mse(p,cy,cg,oldcal),a))
        e,a=min(steps,key=lambda z:(z[0],z[1]));theta=a*t
        models[kind]=(b,theta)
        base_records[kind]=dict(h=h,lambda_=l,base_fit_ms=ms,initial_credit_fit=st,initial_theta=theta.tolist(),initial_alpha=a,old_cal_mse=e,zero_metric_old_cal_mse=err,
            cal_bank_choices=[dict(mse=x[0],h=x[1],lambda_=x[2])for x in opts],initial_theta_choices=[dict(mse=x[0],alpha=x[1])for x in steps],
            bank_numeric_bytes=b.nbytes,initial_theta_bytes=theta.nbytes)
    opts=[];w=group_weights(g)
    for l in RIDGES:
        coef=np.linalg.solve(X.T@(w[:,None]*X)+l*np.eye(D),X.T@(w[:,None]*Y));p=cx@coef;opts.append((mse(p,cy,cg,oldcal),l,coef))
    e,l,coef=min(opts,key=lambda z:z[0]);models['ridge']=coef;base_records['ridge']=dict(lambda_=l,old_cal_mse=e,coef=coef.tolist(),cal_choices=[dict(mse=z[0],lambda_=z[1])for z in opts],coef_bytes=coef.nbytes)
    return models,base_records

def base_predict(models,kind,x,raw_x,my,sy):
    if kind in BACKENDS:
        b,t=models[kind];return b.predict(x,t)
    if kind=='ridge':return x@models['ridge']
    if kind=='direct':return (raw_x-my)/sy
    if kind=='mean':return np.zeros((len(x),D))
    raise ValueError('known predictor')

def match_credits(z,actors,acts,newix,matchmask,gate_all):
    selected=[]
    for i in newix:
        ii=np.flatnonzero(matchmask&(actors==actors[i]))
        if not len(ii):raise ValueError('same-actor matched observed credit missing')
        good=ii[gate_all[ii]]
        if len(good):ii=good
        ds=np.sum((z[ii]-z[i])**2,axis=1);selected.append(int(ii[np.argmin(ds)]))
    return np.asarray(selected,np.int64)

def evidence_rows(z,y,g,oldix,newix,matchix,kind):
    if kind=='no_new':return z[oldix],y[oldix],group_weights(g[oldix])
    ix=matchix if kind=='matched'else newix
    xx=z[ix];yy=y[ix].copy()
    if kind=='shuffled':
        order=np.argsort(g[ix]);p=order[np.roll(np.arange(len(ix)),1)];yy[order]=yy[p]
    wo=group_weights(g[oldix]);wn=group_weights(g[ix])
    return np.r_[z[oldix],xx],np.r_[y[oldix],yy],np.r_[.5*wo,.5*wn]

def prepare_direction(actors,acts,windows,seed,rev,omit,src):
    target='watch'if src=='phone'else'phone';people=np.random.default_rng(seed).permutation(np.unique(actors))
    bm=np.isin(actors,people[:17])&(acts!=rev)&(acts!=omit)
    om=np.isin(actors,people[17:27])&(acts!=rev)&(acts!=omit)
    nm=np.isin(actors,people[27:35])&(acts==rev);mm=np.isin(actors,people[27:35])&(acts!=rev)&(acts!=omit)
    cm=np.isin(actors,people[35:43])&(acts!=omit);hm=np.isin(actors,people[43:])
    if len(set(actors[nm]))<2 or not (acts[cm]==rev).any():raise ValueError('independent source/credit/CAL support')
    if len(set(actors[bm])|set(actors[om])|set(actors[nm])|set(actors[cm])|set(actors[hm]))!=sum(len(set(actors[m]))for m in (bm,om,nm,cm,hm)):raise AssertionError('actor leakage')
    rawx=windows[src][:,0,:];rawy=windows[target].mean(1)
    mx,sx=scale(rawx[bm],actors[bm]);my,sy=scale(rawy[bm],actors[bm]);z=(rawx-mx)/sx;y=(rawy-my)/sy
    oldcal=acts[cm]!=rev
    models,base_rec=fit_base(z[bm],y[bm],actors[bm],z[om],y[om],actors[om],z[cm],y[cm],actors[cm],oldcal,seed)
    centroid,radius,zone_opts=zone_fit(z[nm],z[cm],actors[cm],acts[cm]==rev);gate_all=source_gate(z,centroid,radius)
    newix=np.flatnonzero(nm)
    if not gate_all[newix].all():raise AssertionError('new source zone must cover observed new credits')
    oldix=np.flatnonzero(om&gate_all);fallback=False
    if not len(oldix):oldix=np.flatnonzero(om);fallback=True
    matchix=match_credits(z,actors,acts,newix,mm,gate_all)
    if not np.array_equal(actors[matchix],actors[newix])or len(matchix)!=len(newix):raise AssertionError('matched actual credit dose')
    gate=gate_all[cm];revised=acts[cm]==rev;records={};proposals={};base_cal={}
    for kind in BACKENDS+('ridge','direct','mean'):
        p=base_predict(models,kind,z[cm],rawx[cm],my,sy);base_cal[kind]=point_stats(p,y[cm],actors[cm],acts[cm],rev,omit)
    for kind in BACKENDS+('ridge',):
        base=base_predict(models,kind,z[cm],rawx[cm],my,sy)
        for method in (('metric','residual')if kind in BACKENDS else('residual',)):
            for ev in EVIDENCE:
                ex,ey,ew=evidence_rows(z,y,actors,oldix,newix,matchix,ev)
                t=time.perf_counter()
                if method=='metric':
                    b,theta=models[kind];proposal,st=fit_theta(b,ex,ey,ew,theta)
                    pred=lambda a:apply_metric(b,z[cm],theta,proposal,gate,a)
                else:
                    if kind in BACKENDS:
                        b,theta=models[kind];pred0=b.predict(ex,theta)
                    else:pred0=ex@models[kind]
                    proposal=residual_proposal(pred0,ey,ew);st=dict(converged=True)
                    pred=lambda a:apply_residual(base,proposal,gate,a)
                fit_ms=(time.perf_counter()-t)*1e3
                best,steps=trust_choice(pred,base,y[cm],actors[cm],revised,gate)
                key=f'{kind}_{method}_{ev}';proposals[key]=(kind,method,proposal,best['alpha'])
                records[key]=dict(kind=kind,method=method,evidence=ev,proposal=proposal.tolist(),proposal_sha=digest(proposal),fit=st,fit_ms=fit_ms,credit_rows=len(ex),trust=best,trust_all=steps,
                   cal=point_stats(pred(best['alpha']),y[cm],actors[cm],acts[cm],rev,omit),additional_bytes=D*8+D*8+8+8+1)
    primary=min((f'{k}_metric_actual'for k in BACKENDS),key=lambda n:records[n]['cal']['new']['mse'])
    kind=records[primary]['kind'];same=f'{kind}_residual_actual'
    credit=min((f'{kind}_metric_{e}'for e in ('no_new','matched','shuffled')),key=lambda n:records[n]['cal']['new']['mse'])
    # Strong residual/control selection includes fewer-read raw ridge, and all
    # unmodified predictors. Choices frozen before HELD target use.
    residual=min((f'{k}_residual_actual'for k in BACKENDS+('ridge',)),key=lambda n:records[n]['cal']['new']['mse'])
    base_ctrl=min(base_cal,key=lambda k:base_cal[k]['new']['mse'])
    strongest=min((residual,'base:'+base_ctrl,credit),key=lambda n:base_cal[n[5:]]['new']['mse']if n.startswith('base:')else records[n]['cal']['new']['mse'])
    return dict(models=models,base_records=base_rec,base_cal=base_cal,records=records,proposals=proposals,primary=primary,same=same,credit=credit,strongest=strongest,residual=residual,
      base_ctrl=base_ctrl,z=z,y=y,rawx=rawx,my=my,sy=sy,scales=[v.tolist()for v in (mx,sx,my,sy)],gate_all=gate_all,centroid=centroid,radius=radius,zone_opts=zone_opts,cm=cm,hm=hm,bm=bm,
      people=people.tolist(),old_credit=len(np.flatnonzero(om)),old_local=len(oldix),old_fallback=fallback,new_count=len(newix),matched_inside=int(gate_all[matchix].sum()),
      new_receipts=[(int(actors[i]),str(acts[i]))for i in newix],matched_receipts=[(int(actors[i]),str(acts[i]))for i in matchix],
      bank_count=int(bm.sum()),cal_count=int(cm.sum()),held_count=int(hm.sum()),source=src,target=target)

def held_direction(f,actors,acts,rev,omit):
    hm=f['hm'];z=f['z'][hm];y=f['y'][hm];rawx=f['rawx'][hm];g=actors[hm];a=acts[hm];gate=f['gate_all'][hm]
    old=(a!=rev)&(a!=omit);new=a==rev;protected=~gate
    base={};base_stats={}
    for k in BACKENDS+('ridge','direct','mean'):
        ms,p=timing(lambda:base_predict(f['models'],k,z,rawx,f['my'],f['sy']),3);base[k]=p
        base_stats[k]=dict(stats=point_stats(p,y,g,a,rev,omit),read_ms=ms,
          comparisons=len(z)*f['bank_count']if k in BACKENDS else 0)
    out={}
    for key,(kind,method,proposal,alpha)in f['proposals'].items():
        b0=base[kind]
        if method=='metric':
            b,t=f['models'][kind];fn=lambda step:apply_metric(b,z,t,proposal,gate,step)
        else:
            # One base bank/readout evaluation and one local vector add.
            fn=lambda step:apply_residual(base_predict(f['models'],kind,z,rawx,f['my'],f['sy']),proposal,gate,step)
        ms,p=timing(lambda:fn(alpha),3)
        if p[protected].tobytes()!=b0[protected].tobytes():raise AssertionError('gate-excluded prediction bytes changed')
        drift=np.mean((p-b0)**2,axis=1);old_d=float(group_weights(g[old])@drift[old]);mx=float(np.sqrt(np.max(drift[old])))
        full=fn(1.);actual_alpha=f['proposals'][f'{kind}_{method}_actual'][3];fixed=fn(actual_alpha)
        out[key]=dict(stats=point_stats(p,y,g,a,rev,omit),protected_rows=int(protected.sum()),protected_values=int(protected.sum())*D,
          affected_rows=int(gate.sum()),affected_changed=int(np.sum(np.any(p!=b0,axis=1)&gate)),old_drift_mse=old_d,old_max_rms=mx,
          old_drift_violations=int(np.sum(np.sqrt(drift[old])>.25)),read_ms=ms,comparisons=len(z)*f['bank_count']if kind in BACKENDS else 0,
          untrusted_alpha1=point_stats(full,y,g,a,rev,omit),fixed_actual_alpha=point_stats(fixed,y,g,a,rev,omit))
    def compare(x,b):
        xr=f['records'][x]['cal'];yr=f['base_cal'][b[5:]]if b.startswith('base:')else f['records'][b]['cal']
        xh=out[x]['stats'];yh=base_stats[b[5:]]['stats']if b.startswith('base:')else out[b]['stats']
        def part(v,w):
            k1=v['new']['mse'];k2=w['new']['mse'];gain=1-k1/k2
            wins=sum(v['new_per_actor'][k]<w['new_per_actor'][k]for k in w['new_per_actor'])
            return dict(relative_gain=gain,actors_improved=wins,actors=len(w['new_per_actor']),pass_gate=bool(gain>=.05 and wins>len(w['new_per_actor'])/2))
        c=part(xr,yr);h=part(xh,yh);return dict(cal=c,held=h,joint=c['pass_gate']and h['pass_gate'])
    primary=f['primary'];same=compare(primary,f['same']);credit=compare(primary,f['credit']);strong=compare(primary,f['strongest'])
    bkind=f['records'][primary]['kind'];old_gain=1-out[primary]['stats']['old']['mse']/base_stats[bkind]['stats']['old']['mse']
    p=f['records'][primary];promotion=bool(p['trust']['alpha']>0 and p['fit']['converged']and same['joint']and credit['joint']and strong['joint']and old_gain>=-.02)
    return dict(base=base_stats,updates=out,gate_rows=int(gate.sum()),new_gate_rows=int(np.sum(gate&new)),new_rows=int(new.sum()),old_gate_rows=int(np.sum(gate&old)),old_rows=int(old.sum()),
       omitted_gate_rows=int(np.sum(gate&(a==omit))),omitted_rows=int(np.sum(a==omit)),gates=dict(same=same,credit=credit,strongest=strong,old_relative_gain=old_gain,joint=promotion))

def panel(actors,acts,windows,seed,rev,omit):
    start=time.perf_counter();f=[prepare_direction(actors,acts,windows,seed,rev,omit,k)for k in ('phone','watch')]
    # Both role models and all CAL choices frozen. Opposite role baseline
    # re-read before/after evaluating the one-role revision, unchanged state.
    result=[]
    for i,v in enumerate(f):
        other=f[1-i];hm=other['hm'];before=base_predict(other['models'],'krr',other['z'][hm],other['rawx'][hm],other['my'],other['sy'])
        h=held_direction(v,actors,acts,rev,omit)
        after=base_predict(other['models'],'krr',other['z'][hm],other['rawx'][hm],other['my'],other['sy'])
        if before.tobytes()!=after.tobytes():raise AssertionError('opposite role protected prediction changed')
        rec={k:x for k,x in v.items()if k not in ('models','proposals','z','y','rawx','my','sy','gate_all','cm','hm','bm','centroid')}
        rec.update(centroid=v['centroid'].tolist(),held=h,opposite_role_protected_rows=len(before),opposite_role_protected_values=before.size)
        result.append(rec)
    return dict(seed=seed,revised_activity=rev,omitted_activity=omit,views=result,wall_seconds=time.perf_counter()-start)
def run(path,out,panel_index=None,resume=False):
    actors,acts,windows=load_windows(path);rows=[]
    if resume:
        old=json.loads(out.read_text());rows=old['panels']
        if old['source']!=SOURCE_SHA:raise ValueError('source changed')
    keys={r['seed']for r in rows}
    for i,(seed,rev,omit)in enumerate(PANELS):
        if (panel_index is not None and i!=panel_index)or seed in keys:continue
        r=panel(actors,acts,windows,seed,rev,omit);rows.append(r)
        obj=dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,pairs=len(actors),participants=len(np.unique(actors)),panels=rows)
        t=out.with_name(out.name+'.tmp');t.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));t.replace(out)
        print(seed,rev,omit,[(v['source'],v['primary'],v['records'][v['primary']]['trust']['alpha'],v['held']['gates'])for v in r['views']],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--descriptors',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.descriptors,args.out,args.panel,args.resume)
