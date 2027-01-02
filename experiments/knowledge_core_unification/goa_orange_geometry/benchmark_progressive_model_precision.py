"""Fresh actor-grouped exact reference progressive bitplane experiment."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .benchmark_local_contrastive_revision import (root_module,fit_global_models,SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,ROOT_SHA,timing)
from .benchmark_compact_contrastive_operator import st
from .local_contrastive_revision import make_inventory,global_score,global_features,linear_objective,D
from .predictive_geometry_uncertainty import group_weights
from .compact_contrastive_operator import fast_score
from .progressive_model_precision import encode,direct,gap,progressive
from .shared_error_contrastive_certificate import build,certificate
PANELS=tuple(zip((410101,410103,410107,410109,410113,410127),'BEIJOS'))
POLICIES=('global','selective1','selective3','selective6','scale3')

def evaluate(inv,t,fn,k):
    truth=global_score(inv,t);scores=np.zeros_like(truth);n=len(inv.x);ok=0;parity=0;logical=0;decoded=0;rounds=0;fallback=0;ntiers=np.zeros(3,int);bound_checks=0;approx=0
    start=time.perf_counter()
    for i,x in enumerate(inv.x):
        mask=inv.mask[i];y=inv.y[i,mask];e=truth[i,mask];s,o,good,lb,rd,r,tiers,trace=fn(x,y,k)
        scores[i,mask]=s;exact=np.argsort(e,kind='stable')[:k]
        same=np.array_equal(np.sort(o),np.sort(exact));parity+=same
        outside=np.ones(len(y),bool);outside[o]=False
        true_gap=float(np.min(e[outside],initial=np.inf)-np.max(e[o]))
        if lb>true_gap:raise AssertionError('lower boundary violation')
        bound_checks+=1
        if good and not same:raise AssertionError('false strict top-k certificate')
        ok+=good;fallback+=0 if good else len(y)
        logical+=rd;decoded+=sum(tr[1]for tr in trace);rounds+=r;ntiers+=np.bincount((tiers-8)//4,minlength=3)
    elapsed=(time.perf_counter()-start)*1e3
    return dict(n=n,cert=int(ok),coverage=ok/n,approx_set_parity=int(parity),unique_read_bytes=int(logical),mean_read_bytes=logical/n,
        repeated_decode_bytes=int(decoded),mean_repeated_decode_bytes=decoded/n,mean_rounds=rounds/n,tier_counts=ntiers.tolist(),fallback_comparisons=int(fallback),
        per_query_ms=elapsed/n,approx=st(inv,scores,''),lower_boundary_checks=bound_checks,false=0)
def fixed_fn(theta,rad,maxref,bytes,tier):
    def run(x,y,k):
        s,o,b,l,_=gap(x,y,theta,rad,maxref,k)
        return s,o,b,l,bytes,1,np.full(D+1,tier),[(None,bytes)]
    return run
def prog_fn(p,policy):
    def run(x,y,k):
        s,o,b,l,rd,r,tiers,trace=progressive(x,y,p,k,policy)
        return s,o,b,l,rd,r,tiers,[(a,p.read_bytes(a))for a,*_ in trace]
    return run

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
    t=q.x;arms={}
    # GEO40 strong same-packed block8 shared absolute-error bound:
    m=build(t,'block',8,'column');a=m.coefficients();r=np.r_[m.radii[0],m.radii[-1]]
    arms['GEO40block8_colbound']=(fixed_fn(a,r,m.max_ref,m.numeric_bytes,8),m.numeric_bytes)
    for layout in ('block','column'):
        p=encode(t,layout)
        for k in (8,12,16):
            tiers=np.full(D+1,k);a,r=p.decode(tiers);n=p.read_bytes(tiers)
            arms[f'{layout}_nested{k}']=(fixed_fn(a,r,p.max_ref,n,k),n)
        for k in (12,16):
            a,r,n=direct(t,layout,k);arms[f'{layout}_direct{k}']=(fixed_fn(a,r,p.max_ref,n,k),n)
        for policy in POLICIES:
            arms[f'{layout}_{policy}']=(prog_fn(p,policy),p.bytes)
    rec={}
    for name,(fn,nb)in arms.items():
        rec[name]=dict(resident_bytes=nb,with_retained_exact=nb+t.nbytes,cal={str(k):evaluate(cal,t,fn,k)for k in (1,3)})
    primary={}
    for k in ('1','3'):
        # Select among true progressive policies only; fixed tier CAL selection separately.
        pick=lambda names:max(names,key=lambda n:(rec[n]['cal'][k]['coverage']>=.95,-rec[n]['cal'][k]['mean_read_bytes']if rec[n]['cal'][k]['coverage']>=.95 else rec[n]['cal'][k]['coverage'],rec[n]['cal'][k]['coverage'],-rec[n]['resident_bytes']))
        primary[k]=dict(progressive=pick([n for n in rec if any(n.endswith('_'+p)for p in POLICIES)]),fixed=pick([n for n in rec if not any(n.endswith('_'+p)for p in POLICIES)]))
    for name,(fn,nb)in arms.items():rec[name]['held']={str(k):evaluate(held,t,fn,k)for k in (1,3)}
    return dict(seed=seed,view=source,omitted=omit,actors=people.tolist(),cal_digest=cal.digest,held_digest=held.digest,cal_comparisons=cal.comparisons,held_comparisons=held.comparisons,
        full_converged=bool(q.success),primary=primary,arms=rec,full=dict(cal=st(cal,global_score(cal,t),omit),held=st(held,global_score(held,t),omit)),fast_exact_held_ms=timing(lambda:fast_score(held,t),5)[0])
def run(path,out):
    root=root_module();g,a,ds=load(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed,omit in PANELS:
        for view in ('phone','watch'):
            if any(r['seed']==seed and r['view']==view for r in rows):continue
            r=panel(g,a,ds,seed,omit,view,root);rows.append(r)
            out.write_text(json.dumps(dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,view,r['primary'],[(k,r['arms'][r['primary'][k]['progressive']]['held'][k]['coverage'],r['arms'][r['primary'][k]['progressive']]['held'][k]['mean_read_bytes'])for k in ('1','3')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.out)
