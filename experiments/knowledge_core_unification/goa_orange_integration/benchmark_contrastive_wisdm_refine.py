"""Frozen G100 selected-reg optimizer sensitivity, same held (not replication)."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .contrastive_orientation import dataset,objective,reference,ContrastiveOrientation
from .benchmark_wisdm_phase_residual import filehash,weight,standard
from .benchmark_contrastive_wisdm import inventories
from .candidate_set_calibration import fit_candidate_set
from .benchmark_wisdm_candidate_set import assess

def run(root,meta,initial):
    p=root/meta['source_file'];assert filehash(p)==meta['source_sha']
    with np.load(p,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],S[k+'_ids']);return f['y']
    g=S['fit_g'];w=weight(g);xm,xs=standard(S['fit_x'],w);Ty=target('fit');ym,ys=standard(Ty,w)
    X={k:(S[k+'_x']-xm)/xs for k in ('fit','cal','held')};Y={'fit':(Ty-ym)/ys}
    rng=np.random.default_rng(meta['seed']+1234);Sy=Y['fit'].copy()
    for actor in sorted(set(g)):
        ids=np.flatnonzero(g==actor);shift=1+int(rng.integers(max(1,len(ids)-1)));Sy[ids]=Y['fit'][np.roll(ids,shift)]
    results={};fit={}
    for arm in ('cross_full','cross_full_shuffled'):
        old=next(v for v in initial['results']if v['planes']==32 and v['arm']==arm and v['policy']=='rank'and v['scope']=='known');info=old['fit_info'];coef=np.array(info['coefficients']);reg=info['reg']
        F,mask,t,w=dataset(X['fit'],Sy if arm.endswith('shuffled')else Y['fit'],g,'cross_full');center,bounds=reference(X['fit'].shape[1],'cross_full')
        oldloss,oldgrad=objective(coef,F,mask,t,w,center,reg);start=time.perf_counter()
        opt=minimize(objective,coef,args=(F,mask,t,w,center,reg),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':256,'ftol':1e-12,'gtol':1e-8})
        newloss,newgrad=objective(opt.x,F,mask,t,w,center,reg)
        assert newloss<=oldloss+1e-10
        def kkt(v,grad):
            lo,hi=np.asarray(bounds).T;z=grad.copy();z[(v<=lo+1e-8)&(grad>0)]=0;z[(v>=hi-1e-8)&(grad<0)]=0
            return float(np.max(np.abs(z)))
        details=dict(old_loss=oldloss,new_loss=newloss,old_kkt=kkt(coef,oldgrad),new_kkt=kkt(opt.x,newgrad),reg=reg,additional_steps=int(opt.nit),converged=bool(opt.success),refine_ms=(time.perf_counter()-start)*1000)
        m=ContrastiveOrientation('cross_full',meta['source'],meta['target'],X['fit'].shape[1],tuple(map(float,opt.x)),reg,int(opt.nit),bool(opt.success))
        fit[arm]=(m,details,old['metrics'])
    # Whole fit and frozen refinement complete before calibration/held target load.
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys
    known=np.isin(S['held_a'],meta['known'])
    for arm,(m,details,old)in fit.items():
        fn=lambda x,y:m.score(x,y,source_view=meta['source'],target_view=meta['target'])
        C,*_=inventories(fn,X['cal'],Y['cal'],S['cal_g'],np.ones(len(Y['cal']),bool),np.ones(len(Y['cal']),bool),meta['seed']+32,'cal')
        H,*_=inventories(fn,X['held'],Y['held'],S['held_g'],known,known,meta['seed']+32,'known')
        cal=fit_candidate_set(C,mode='rank');results[arm]=dict(details=details,old=old,new=assess(H,cal),model_bytes=m.model_bytes,cal_threshold=cal.threshold)
    return dict(seed=meta['seed'],source=meta['source'],results=results)
def main():
    a=argparse.ArgumentParser();a.add_argument('--initial',type=Path,required=True);a.add_argument('--shards',type=Path,required=True);x=a.parse_args()
    initial=json.loads(x.initial.read_text());manifest=json.loads((x.shards/'manifest.json').read_text())
    rows=[run(x.shards,m,next(r for r in initial['rows']if r['seed']==m['seed']and r['source']==m['source']))for m in manifest['cases']]
    print(json.dumps(dict(initial_sha=filehash(x.initial),rows=rows),indent=2))
if __name__=='__main__':main()
