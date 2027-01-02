"""Fresh grouped WISDM direct score compression experiment."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_local_contrastive_revision import (root_module,fit_global_models,stats,timing,score_base,SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,ROOT_SHA)
from .local_contrastive_revision import make_inventory,global_score,global_features,linear_objective,D
from .predictive_geometry_uncertainty import group_weights
from .compact_contrastive_operator import *
from scipy.optimize import minimize
PANELS=tuple(zip((390101,390103,390107,390109,390113,390127),'CGKLPJ'))
def st(inv,s,omit):
    a=stats(inv,s,'',omit);return {k:a[k]for k in ('n','actors','actor_mrr','top1','omitted','old','per_actor')}
def panel(g,acts,ds,seed,omit,source,root):
    people=np.random.default_rng(seed).permutation(np.unique(g))
    bm=np.isin(g,people[:27])&(acts!=omit);cm=np.isin(g,people[27:39])&(acts!=omit);hm=np.isin(g,people[39:])
    target='watch'if source=='phone'else'phone';w=group_weights(g[bm]);x=ds[source+'_invariant'];y=ds[target+'_invariant']
    xm=w@x[bm];ym=w@y[bm];xs=np.maximum(np.sqrt(w@((x[bm]-xm)**2)),1e-8);ys=np.maximum(np.sqrt(w@((y[bm]-ym)**2)),1e-8)
    X=(x-xm)/xs;Y=(y-ym)/ys
    fit,cal,held=[make_inventory(X,Y,g,acts,np.flatnonzero(m),m,seed+j)for j,m in enumerate((bm,cm,hm))]
    models,base=fit_global_models(X[bm],Y[bm],g[bm],cal,source,target,root)
    t=models['cross_full'];reg=base['cross_full']['reg']
    F=global_features(fit,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
    # Continuation on same FIT objective, no held labels.
    q=minimize(linear_objective,t,args=(F,np.zeros(fit.mask.shape),fit.mask,fit.t,w,center,reg),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(D*D)+[(0.,8.)]*D,options={'maxiter':1024,'ftol':1e-10,'gtol':1e-7})
    t=q.x;models['cross_full']=t
    candidates={}
    for mode,c in models.items():
        candidates[mode]=(lambda i,mode=mode,c=c:score_base(i,mode,c),base[mode]['numeric_bytes'])
    # Strong cheap target-only directed bias.
    a=np.concatenate((-2*fit.y,fit.y**2),axis=2)/D;ac=np.concatenate((-2*cal.y,cal.y**2),axis=2)/D
    opts=[]
    for rr in (.001,.01,.1,1.):
        q0=minimize(linear_objective,np.r_[np.zeros(D),np.ones(D)],args=(a,np.zeros(fit.mask.shape),fit.mask,fit.t,w,np.r_[np.zeros(D),np.ones(D)],rr),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*D+[(0.,8.)]*D,options={'maxiter':512})
        opts.append((st(cal,ac@q0.x,omit)['actor_mrr'],q0.x))
    bias=max(opts,key=lambda a:a[0])[1];candidates['bias']=(lambda i:(np.concatenate((-2*i.y,i.y**2),axis=2)/D)@bias,bias.nbytes)
    lowrank={}
    for r in (1,2,4,8):
        t0=truncate(t,r);opts=[]
        candidates[f'trunc{r}']=(lambda i,t0=t0,r=r:rank_score(i,t0,r),t0.nbytes)
        for rr in (.001,.01,.1,1.):
            ms,(a,info)=timing(lambda:fit_rank(fit,t0,w,r,rr));opts.append((st(cal,rank_score(cal,a,r),omit)['actor_mrr'],a,dict(reg=rr,fit_ms=ms,**info)))
        m,b,info=max(opts,key=lambda x:x[0]);lowrank[str(r)]=dict(chosen=info,all_cal=[dict(mrr=o[0],**o[2])for o in opts])
        candidates[f'train{r}']=(lambda i,b=b,r=r:rank_score(i,b,r),b.nbytes)
    out={}
    for name,(fn,n)in candidates.items():
        ms,s=timing(lambda:fn(held),5);out[name]=dict(cal=st(cal,fn(cal),omit),held=st(held,s,omit),bytes=n,held_ms=ms)
    # Exact reference uses canonical operation order. Direct fast contraction audit.
    ref={}
    for sp,inv in [('cal',cal),('held',held)]:
        ms,truth=timing(lambda:global_score(inv,t),5);fm,fs=timing(lambda:fast_score(inv,t),5)
        ref[sp]=dict(ms=ms,fast_ms=fm,fast_max_error=float(np.max(abs(truth-fs))),queries=len(inv.x),comparisons=inv.comparisons,digest=inv.digest)
    compact={}
    for bits in (4,8):
        blocks,approx,rad,n=compress(t,bits);rec=dict(bytes=n,full_retained_fallback_bytes=n+t.nbytes,radius=rad.tolist(),reference_max_scalar_bytes=8,total_compact_numeric_bytes=n+8,total_with_exact_fallback_numeric_bytes=n+t.nbytes+8)
        for sp,inv in [('cal',cal),('held',held)]:
            truth=global_score(inv,t);tw=np.argmin(np.where(inv.mask,truth,np.inf),axis=1)
            ms,(s,lo,hi,win,ok)=timing(lambda:certified(inv,approx,rad,float(np.max(abs(t)))),5)
            if np.any((truth<lo)&inv.mask)or np.any((truth>hi)&inv.mask)or np.any(win[ok]!=tw[ok]):raise AssertionError('false interval/certified winner')
            away=~ok
            def fallback():
                from .benchmark_local_contrastive_revision import subset_inv
                v=win.copy()
                if away.any():
                    q=subset_inv(inv,away);v[away]=np.argmin(np.where(q.mask,global_score(q,t),np.inf),axis=1)
                return v
            fms,v=timing(fallback,5)
            if not np.array_equal(v,tw):raise AssertionError('fallback mismatch')
            rec[sp]=dict(approx=st(inv,s,omit),certified=int(ok.sum()),n=len(ok),coverage=float(ok.mean()),winner_parity=int(np.sum(win==tw)),fallback=int(away.sum()),fallback_comparisons=int(inv.mask[away].sum()),cert_ms=ms,fallback_ms=fms,approx_ms=timing(lambda:fast_score(inv,approx),5)[0],bound_mean=float(np.mean((hi-lo)[inv.mask]/2)),actual_error=float(np.max(abs(truth-s)[inv.mask])),false=0)
        compact[str(bits)]=rec
    return dict(view=source,seed=seed,omitted=omit,actors=people.tolist(),scales_bytes=4*D*8,full_continued=bool(q.success),full_iterations=int(q.nit),lowrank=lowrank,models=out,reference=ref,compact=compact)
def run(path,out):
    root=root_module();g,a,ds=load(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed,omit in PANELS:
        for view in ('phone','watch'):
            if any(r['seed']==seed and r['view']==view for r in rows):continue
            r=panel(g,a,ds,seed,omit,view,root);rows.append(r)
            out.write_text(json.dumps(dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,numeric_memory_note='add 384 bytes source/target standardization to all operator arms; decoded 1248 bytes transient unless cached; reference maximum scalar charged separately; no external source metadata included',panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,view,r['models']['cross_full']['held']['actor_mrr'],[(k,v['held']['coverage'])for k,v in r['compact'].items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.out)
