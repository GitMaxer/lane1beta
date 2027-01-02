"""G137 inventory uncertainty diagnostic on unchanged G135 fixed directed model."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model,select_mrr,inventories,REGS
from .benchmark_wisdm_candidate_set import assess
from .contrastive_affine_euclidean import affine_dataset,fit_affine_euclidean
from .contrastive_orientation import dataset,fit_contrastive
from .candidate_set_calibration import fit_candidate_set,apply_candidate_set
from .inventory_rank_calibration import fit_inventory_rank,apply_inventory_rank,deterministic_subsets
SEEDS=(27601,27603,27607,27609,27611,27613)

def balanced(rows):
    groups={}
    for r in rows:
        x=np.asarray(r.distances);truth=r.candidates.index(r.observed);rank=int((x<=x[truth]).sum());groups.setdefault(r.group,[]).append((1./rank,float(rank==1)))
    v=np.asarray([np.mean(z,axis=0)for z in groups.values()])
    return dict(actor_balanced_mrr=float(v[:,0].mean()),actor_balanced_top1=float(v[:,1].mean()))

def select_directed(X,Y,g,U,V,sg,source,target,fitY,maxiter):
    if maxiter==96:return select_model(X,Y,g,U,V,sg,'cross_diagonal',source,target,fitY=fitY)
    prepared=dataset(X,fitY,g,'cross_diagonal');opts=[];t=time.perf_counter()
    for reg in REGS:
        m=fit_contrastive(X,fitY,g,mode='cross_diagonal',source_view=source,target_view=target,reg=reg,_prepared=prepared,maxiter=maxiter)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target)
        opts.append((select_mrr(fn,U,V,sg),reg,m,fn))
    best=max(opts,key=lambda z:(z[0],z[1]));return best[2],best[3],best[0],(time.perf_counter()-t)*1000

def run(root,meta,maxiter=96):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);xm,xs=standard(S['fit_x'],w);Ty=target('fit');ym,ys=standard(Ty,w)
    X={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','cal','held')};Y={'fit':(Ty-ym)/ys,'sel':(target('sel')-ym)/ys}
    source,target_view=meta['source'],meta['target'];D=X['fit'].shape[1]
    m,fn,sel,ms=select_directed(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,source,target_view,Y['fit'],96)
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys
    allc=np.ones(len(Y['cal']),bool);known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    C,cm,cc,csha=inventories(fn,X['cal'],Y['cal'],S['cal_g'],allc,allc,meta['seed'],'cal')
    relative=fit_inventory_rank(C)
    subsets=fit_inventory_rank(deterministic_subsets(C,seed=meta['seed']))
    rank=fit_candidate_set(C,mode='rank');gap=fit_candidate_set(C,mode='normalized_gap')
    rows=[]
    for scope,mask in (('known',known),('unseen',~known),('mixed',allh)):
        H,hm,hc,hsha=inventories(fn,X['held'],Y['held'],S['held_g'],mask,mask,meta['seed'],scope)
        for label,cal,guard in (('rank',rank,False),('normalized_gap',gap,False),('fractional',relative,False),('fractional_guard',relative,True),('subset_fractional',subsets,False),('subset_guard',subsets,True)):
            t=time.perf_counter();groups={};sizes=[];n=[];hits=0;refused=0;outside=0;full=0
            for z in H:
                if label in ('rank','normalized_gap'):
                    v=apply_candidate_set(cal,candidates=z.candidates,distances=z.distances);flag=None
                else:
                    v=apply_inventory_rank(cal,candidates=z.candidates,distances=z.distances,guard=guard);flag=v.size_observed
                good=z.observed in v.candidates;groups[z.group]=groups.get(z.group,True)and good
                hits+=int(good);sizes.append(len(v.candidates));n.append(len(z.candidates));full+=len(v.candidates)==len(z.candidates)
                refused+=v.status=='unqualified_inventory_full_set';outside+=flag is False
            rows.append(dict(scope=scope,arm=label,queries=len(H),groups=len(groups),groups_covered=sum(groups.values()),rows_covered=hits,
                chosen_candidates=sum(sizes),total_candidates=sum(n),full_sets=full,refused=refused,outside_size=outside,
                threshold=cal.threshold,cal_sizes=getattr(cal,'observed_sizes',()),cal_identity=cal.identity_sha,held_sha=hsha,score_ms=hm,policy_ms=(time.perf_counter()-t)*1000))
    return dict(seed=meta['seed'],source=source,model_parameters=m.coefficients,model_bytes=m.model_bytes,rows=rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path);a.add_argument('--shards',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS);a.add_argument('--maxiter',type=int,choices=(96,256),default=96);p=a.parse_args()
    if p.cache:prepare(p.cache,p.shards,seeds=SEEDS)
    if p.seed is None:return
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        if meta['seed']!=p.seed:continue
        rows.append(run(p.shards,meta,p.maxiter));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
