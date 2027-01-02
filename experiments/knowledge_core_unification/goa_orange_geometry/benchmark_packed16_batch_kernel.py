"""Replayed GEO41 and newly grouped WISDM fixed16 batch certification."""
import argparse,json,tracemalloc
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .benchmark_local_contrastive_revision import (root_module,fit_global_models,SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,ROOT_SHA,timing)
from .benchmark_compact_contrastive_operator import st
from .local_contrastive_revision import make_inventory,global_score,global_features,linear_objective,D
from .predictive_geometry_uncertainty import group_weights
from .compact_contrastive_operator import fast_score
from .progressive_model_precision import encode,gap,progressive
from .packed16_batch_kernel import from_planes,prepare_groups,padded,grouped,grouped_exact
PANELS=tuple(zip((420101,420103,420107,420109,420113,420127),'ACGKPR'))
def old(inv,p,k,select=False):
    a,rad=p.decode(np.full(D+1,16));s=np.zeros(inv.mask.shape);o=np.empty((len(s),k),int);ok=np.zeros(len(s),bool);lb=np.empty(len(s))
    for i,x in enumerate(inv.x):
        ids=np.flatnonzero(inv.mask[i]);y=inv.y[i,ids]
        if select:v,b,c,l,*_=progressive(x,y,p,k,'selective1')
        else:v,b,c,l,_=gap(x,y,a,rad,p.max_ref,k)
        s[i,ids]=v;o[i]=ids[b];ok[i]=c;lb[i]=l
    return s,o,ok,lb
def mem(fn):
    tracemalloc.start();base=tracemalloc.get_traced_memory()[0];v=fn();a,b=tracemalloc.get_traced_memory();tracemalloc.stop()
    return int(max(0,b-base))
def eval_view(inv,t,p,layout,omit):
    arch=from_planes(p);ms,prep=timing(lambda:prepare_groups(inv),5)
    exact=global_score(inv,t);scores={}
    full={}
    for name,fn in [('direct',lambda:fast_score(inv,t)),('grouped',lambda:grouped_exact(prep,t))]:
        a,b=timing(fn,7);full[name]=dict(ms=a,traced_peak=mem(fn),max_error=float(np.max(abs(b[inv.mask]-exact[inv.mask]))))
    out=dict(archive_bytes=arch.bytes,normalization_bytes=384,prep_ms=ms,prep_membership_bytes=prep.membership_bytes,prep_numeric_bytes=prep.prepared_numeric_bytes,
        prep_traced_peak=mem(lambda:prepare_groups(inv)),full=full,topk={})
    for k in (1,3):
        truth=np.argsort(np.where(inv.mask,exact,np.inf),axis=1,kind='stable')[:,:k]
        old_score,old_o,old_ok,old_lb=old(inv,p,k)
        for name,fn in [('old_fixed',lambda:old(inv,p,k)),('selective',lambda:old(inv,p,k,True)),('padded',lambda:padded(inv,arch,k)),('grouped',lambda:grouped(prep,arch,k))]:
            # After the first two panels, do not repeat expensive instrumented
            # legacy Python loops: same quality check, single uninstrumented timing.
            legacy=name.startswith('old')or name=='selective'
            reps=1 if legacy else 7
            tms,(s,o,ok,l)=timing(fn,reps)
            outside=inv.mask.copy();outside[np.arange(len(s))[:,None],o]=False
            refgap=np.min(np.where(outside,exact,np.inf),axis=1)-np.max(exact[np.arange(len(s))[:,None],o],axis=1)
            if np.any(l>refgap):raise AssertionError('lower boundary violation')
            equal=np.all(np.sort(o,axis=1)==np.sort(truth,axis=1),axis=1)
            if not np.all(equal[ok]):raise AssertionError('false strict set')
            lost=old_ok&~ok;gained=ok&~old_ok
            rec=dict(ms=tms,timing_reps=reps,traced_peak=None if legacy else mem(fn),n=len(ok),certified=int(ok.sum()),old_certified=int(old_ok.sum()),lost_old=int(lost.sum()),gained=int(gained.sum()),
                approx_set_parity=int(equal.sum()),approx_mrr=st(inv,s,omit)['actor_mrr'],max_score_difference=float(np.max(abs(s[inv.mask]-old_score[inv.mask]))),
                fallback_comparisons=int(inv.mask[~ok].sum()),omitted_certified=int(ok[inv.act==omit].sum()),omitted_n=int(np.sum(inv.act==omit)),
                false=0,lower_escape=0)
            out['topk'].setdefault(str(k),{})[name]=rec
    return out
def panel(g,acts,ds,seed,omit,source,root,replay):
    people=np.random.default_rng(seed).permutation(np.unique(g))
    bm=np.isin(g,people[:27])&(acts!=omit);cm=np.isin(g,people[27:39])&(acts!=omit);hm=np.isin(g,people[39:])
    target='watch'if source=='phone'else'phone';w=group_weights(g[bm]);x=ds[source+'_invariant'];y=ds[target+'_invariant']
    xm=w@x[bm];ym=w@y[bm];xs=np.maximum(np.sqrt(w@((x[bm]-xm)**2)),1e-8);ys=np.maximum(np.sqrt(w@((y[bm]-ym)**2)),1e-8)
    X=(x-xm)/xs;Y=(y-ym)/ys
    fit,cal,held=[make_inventory(X,Y,g,acts,np.flatnonzero(m),m,seed+j)for j,m in enumerate((bm,cm,hm))]
    models,base=fit_global_models(X[bm],Y[bm],g[bm],cal,source,target,root)
    t=models['cross_full'];reg=base['cross_full']['reg'];F=global_features(fit,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
    q=minimize(linear_objective,t,args=(F,np.zeros(fit.mask.shape),fit.mask,fit.t,w,center,reg),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(D*D)+[(0.,8.)]*D,options={'maxiter':1024,'ftol':1e-10,'gtol':1e-7})
    t=q.x;ref=st(held,global_score(held,t),omit)
    if replay:
        if cal.digest!=replay['cal_digest'] or held.digest!=replay['held_digest']or abs(ref['actor_mrr']-replay['full']['held']['actor_mrr'])>1e-12:raise AssertionError('frozen GEO41 replay changed')
    layouts={}
    for layout in ('block','column'):
        p=encode(t,layout);layouts[layout]={s:eval_view(inv,t,p,layout,omit)for s,inv in [('cal',cal),('held',held)]}
    return dict(seed=seed,view=source,omitted=omit,actors=people.tolist(),replay=bool(replay),full_converged=bool(q.success),cal_digest=cal.digest,held_digest=held.digest,cal_comparisons=cal.comparisons,held_comparisons=held.comparisons,full=ref,layouts=layouts)
def run(path,prev,out):
    d=json.loads(prev.read_text());root=root_module();g,a,ds=load(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    tasks=[(r['seed'],r['omitted'],r['view'],r)for r in d['panels']]+[(seed,omit,v,None)for seed,omit in PANELS for v in ('phone','watch')]
    for seed,omit,view,replay in tasks:
        if any(r['seed']==seed and r['view']==view for r in rows):continue
        r=panel(g,a,ds,seed,omit,view,root,replay);rows.append(r)
        out.write_text(json.dumps(dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,panels=rows),separators=(',',':'),allow_nan=False))
        z=r['layouts']['block']['held'];print(seed,view,z['topk']['1']['grouped']['certified'],z['topk']['1']['grouped']['ms'],z['topk']['1']['padded']['ms'],z['full']['direct']['ms'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.previous,a.out)
