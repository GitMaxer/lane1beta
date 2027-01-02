"""Fresh grouped WISDM shared-reference error benchmark."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .benchmark_local_contrastive_revision import (root_module,fit_global_models,timing,score_base,SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,ROOT_SHA,subset_inv)
from .benchmark_compact_contrastive_operator import st
from .local_contrastive_revision import make_inventory,global_score,global_features,linear_objective,D
from .predictive_geometry_uncertainty import group_weights
from .compact_contrastive_operator import certified,compress,truncate,fit_rank,rank_score,fast_score
from .shared_error_contrastive_certificate import build,certificate,importance
PANELS=tuple(zip((400101,400103,400107,400109,400113,400127),'ADF HMR'.replace(' ','')))
def exact_order(inv,t,k):
    return np.argsort(np.where(inv.mask,global_score(inv,t),np.inf),axis=1,kind='stable')[:,:k]
def original(inv,theta,bits,k):
    _,a,r,n=compress(theta,bits);s,lo,hi,win,ok=certified(inv,a,r,float(np.max(abs(theta))))
    o=np.argsort(np.where(inv.mask,s,np.inf),axis=1,kind='stable')[:,:k]
    outside=inv.mask.copy();outside[np.arange(len(s))[:,None],o]=False
    ok=np.max(hi[np.arange(len(s))[:,None],o],axis=1)<np.min(np.where(outside,lo,np.inf),axis=1)
    return s,o,ok
def evaluate(inv,t,fn,k):
    exact=global_score(inv,t);truth=np.argsort(np.where(inv.mask,exact,np.inf),axis=1,kind='stable')[:,:k]
    ms,(s,o,ok,*extra)=timing(lambda:fn(inv,k),3)
    eq=np.all(np.sort(o,axis=1)==np.sort(truth,axis=1),axis=1)
    if not np.all(eq[ok]):raise AssertionError('false shared-reference certificate')
    if extra:
        outside=inv.mask.copy();outside[np.arange(len(s))[:,None],o]=False
        observed=np.full(len(s),np.inf)
        for j in range(k):
            d=exact-exact[np.arange(len(s)),o[:,j],None]
            observed=np.minimum(observed,np.min(np.where(outside,d,np.inf),axis=1))
        if np.any(extra[0]>observed):raise AssertionError('lower boundary violation')
    def fallback():
        v=o.copy();a=~ok
        if a.any():v[a]=exact_order(subset_inv(inv,a),t,k)
        return v
    fms,final=timing(fallback,3)
    if not np.all(np.sort(final,axis=1)==np.sort(truth,axis=1)):raise AssertionError('fallback mismatch')
    kbytes=(len(inv.x)*inv.y.shape[1]*(2*D+7)*8) if extra else len(inv.x)*inv.y.shape[1]*3*8
    return dict(n=len(s),cert=int(ok.sum()),coverage=float(ok.mean()),approx_set_parity=int(eq.sum()),fallback_comparisons=int(inv.mask[~ok].sum()),cert_ms=ms,fallback_ms=fms,
       pair_comparisons=int(extra[1])if extra else None,lower_bound_violations=0,false_cert=0,rough_bound_workspace_bytes=kbytes)
def panel(g,acts,ds,seed,omit,source,root):
    people=np.random.default_rng(seed).permutation(np.unique(g))
    bm=np.isin(g,people[:27])&(acts!=omit);cm=np.isin(g,people[27:39])&(acts!=omit);hm=np.isin(g,people[39:])
    target='watch'if source=='phone'else'phone';w=group_weights(g[bm]);x=ds[source+'_invariant'];y=ds[target+'_invariant']
    xm=w@x[bm];ym=w@y[bm];xs=np.maximum(np.sqrt(w@((x[bm]-xm)**2)),1e-8);ys=np.maximum(np.sqrt(w@((y[bm]-ym)**2)),1e-8)
    X=(x-xm)/xs;Y=(y-ym)/ys
    fit,cal,held=[make_inventory(X,Y,g,acts,np.flatnonzero(m),m,seed+j)for j,m in enumerate((bm,cm,hm))]
    models,base=fit_global_models(X[bm],Y[bm],g[bm],cal,source,target,root)
    t=models['cross_full'];reg=base['cross_full']['reg'];F=global_features(fit,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
    q=minimize(linear_objective,t,args=(F,np.zeros(fit.mask.shape),fit.mask,fit.t,w,center,reg),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(D*D)+[(0.,8.)]*D,options={'maxiter':1024,'ftol':1e-10,'gtol':1e-7})
    t=q.x;models['cross_full']=t
    candidates={}
    for mode,c in models.items():candidates[mode]=(lambda i,mode=mode,c=c:score_base(i,mode,c),base[mode]['numeric_bytes'])
    # Same rank1 control, 288B; stronger full and CCA audited.
    t0=truncate(t,1);opts=[]
    for rr in (.001,.01,.1,1.):
        a,info=fit_rank(fit,t0,w,1,rr);opts.append((st(cal,rank_score(cal,a,1),omit)['actor_mrr'],a,dict(reg=rr,**info)))
    _,b,ri=max(opts,key=lambda x:x[0]);candidates['rank1']=(lambda i:rank_score(i,b,1),b.nbytes)
    f=np.concatenate((-2*fit.y,fit.y**2),axis=2)/D;ac=np.concatenate((-2*cal.y,cal.y**2),axis=2)/D;opts=[]
    for rr in (.001,.01,.1,1.):
        q0=minimize(linear_objective,np.r_[np.zeros(D),np.ones(D)],args=(f,np.zeros(fit.mask.shape),fit.mask,fit.t,w,np.r_[np.zeros(D),np.ones(D)],rr),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*D+[(0.,8.)]*D,options={'maxiter':512})
        opts.append((st(cal,ac@q0.x,omit)['actor_mrr'],q0.x))
    bias=max(opts,key=lambda a:a[0])[1];candidates['bias']=(lambda i:(np.concatenate((-2*i.y,i.y**2),axis=2)/D)@bias,bias.nbytes)
    model_records={}
    for n,(fn,nb)in candidates.items():
        ms,s=timing(lambda:fn(held),3);model_records[n]=dict(bytes=nb,cal=st(cal,fn(cal),omit),held=st(held,s,omit),held_ms=ms)
    ii=importance(t,X[bm],Y[bm]);arms={}
    # lock pre-held configuration choices; all arms reported, primary CAL selected.
    for bit in (4,8):
        arms['original'+str(bit)]=(lambda inv,k,bit=bit:original(inv,t,bit,k),compress(t,bit)[3]+8,None)
        for mode in ('block','row','column','both'):
            m=build(t,'block',bit,mode);arms[f'block{bit}_{mode}']=(lambda inv,k,m=m:certificate(inv,m,k),m.numeric_bytes,m)
        m=build(t,'column',bit,'column');arms[f'column{bit}']=(lambda inv,k,m=m:certificate(inv,m,k),m.numeric_bytes,m)
    for count in (2,4,6):
        m=build(t,'column',('mixed',count),'column',ii);arms[f'mixed{count}']=(lambda inv,k,m=m:certificate(inv,m,k),m.numeric_bytes,m)
    rec={}
    for name,(fn,nb,m)in arms.items():
        r=dict(bytes=nb,with_retained_exact=nb+t.nbytes,bit_layout=list(m.bits)if m is not None else None)
        r['cal']={str(k):evaluate(cal,t,fn,k)for k in (1,3)}
        r['cal_approx']=st(cal,fn(cal,1)[0],omit);rec[name]=r
    eligible=[n for n,r in rec.items()if r['bytes']<=312]
    primary=max(eligible,key=lambda n:(rec[n]['cal']['1']['coverage'],rec[n]['cal']['3']['coverage'],-rec[n]['bytes']))
    # Only now evaluate held.
    for name,(fn,nb,m)in arms.items():
        rec[name]['held']={str(k):evaluate(held,t,fn,k)for k in (1,3)};rec[name]['held_approx']=st(held,fn(held,1)[0],omit)
    controls=[n for n,r in model_records.items()if r['bytes']<=rec[primary]['bytes']]
    c=max(controls,key=lambda n:model_records[n]['cal']['actor_mrr'])
    return dict(seed=seed,view=source,omitted=omit,actors=people.tolist(),cal_digest=cal.digest,held_digest=held.digest,cal_comparisons=cal.comparisons,held_comparisons=held.comparisons,
        full_converged=bool(q.success),rank1=ri,models=model_records,arms=rec,primary=primary,control=c,importance=ii.tolist(),fast_exact_held_ms=timing(lambda:fast_score(held,t),5)[0])
def run(path,out):
    root=root_module();g,a,ds=load(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed,omit in PANELS:
        for view in ('phone','watch'):
            if any(r['seed']==seed and r['view']==view for r in rows):continue
            r=panel(g,a,ds,seed,omit,view,root);rows.append(r)
            out.write_text(json.dumps(dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,view,r['primary'],r['arms'][r['primary']]['held']['1']['coverage'],r['arms'][r['primary']]['held']['3']['coverage'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.out)
