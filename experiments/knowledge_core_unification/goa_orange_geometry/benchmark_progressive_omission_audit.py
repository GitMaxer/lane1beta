"""Frozen selected GEO41 operators: isolate entire omitted activity held subset."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .benchmark_local_contrastive_revision import root_module,fit_global_models,load,subset_inv
from .benchmark_compact_contrastive_operator import st
from .benchmark_progressive_model_precision import evaluate,prog_fn,fixed_fn
from .local_contrastive_revision import make_inventory,global_score,global_features,linear_objective,D
from .predictive_geometry_uncertainty import group_weights
from .progressive_model_precision import encode,direct
def run(path,result,out):
    d=json.loads(result.read_text());root=root_module();g,acts,ds=load(path);rows=[]
    for panel in d['panels']:
        seed=panel['seed'];omit=panel['omitted'];source=panel['view'];target='watch'if source=='phone'else'phone';people=np.array(panel['actors'])
        bm=np.isin(g,people[:27])&(acts!=omit);cm=np.isin(g,people[27:39])&(acts!=omit);hm=np.isin(g,people[39:])
        w=group_weights(g[bm]);x=ds[source+'_invariant'];y=ds[target+'_invariant']
        xm=w@x[bm];ym=w@y[bm];xs=np.maximum(np.sqrt(w@((x[bm]-xm)**2)),1e-8);ys=np.maximum(np.sqrt(w@((y[bm]-ym)**2)),1e-8)
        X=(x-xm)/xs;Y=(y-ym)/ys
        fit,cal,held=[make_inventory(X,Y,g,acts,np.flatnonzero(m),m,seed+j)for j,m in enumerate((bm,cm,hm))]
        if cal.digest!=panel['cal_digest']or held.digest!=panel['held_digest']:raise ValueError('inventory changed')
        models,base=fit_global_models(X[bm],Y[bm],g[bm],cal,source,target,root)
        t=models['cross_full'];reg=base['cross_full']['reg'];F=global_features(fit,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
        q=minimize(linear_objective,t,args=(F,np.zeros(fit.mask.shape),fit.mask,fit.t,w,center,reg),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(D*D)+[(0.,8.)]*D,options={'maxiter':1024,'ftol':1e-10,'gtol':1e-7})
        t=q.x;sub=subset_inv(held,held.act==omit);ref=st(sub,global_score(sub,t),'')
        if abs(ref['actor_mrr']-panel['full']['held']['omitted']['actor_mrr'])>1e-12:raise AssertionError('frozen full reference changed')
        rec={}
        for k in ('1','3'):
            a=panel['primary'][k]['progressive'];layout,policy=a.split('_',1);p=encode(t,layout)
            rec[k]=dict(progressive=a,stats=evaluate(sub,t,prog_fn(p,policy),int(k)))
        rows.append(dict(seed=seed,view=source,omitted=omit,reference=ref,held_omitted=rec))
        out.write_text(json.dumps(dict(panels=rows),separators=(',',':'),allow_nan=False))
        print(seed,source,[(k,v['stats']['coverage'])for k,v in rec.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--result',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.result,a.out)
