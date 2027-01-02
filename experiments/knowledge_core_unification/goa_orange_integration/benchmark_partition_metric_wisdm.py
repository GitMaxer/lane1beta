"""G142 convex partition-of-unity metric, fresh equal-model-budget controls."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model,select_mrr,inventories,REGS
from .benchmark_wisdm_candidate_set import assess
from .query_conditioned_metric import paired_inventory,fit_query_conditioned
from .partition_local_metric import fit_partition_metric
from .contrastive_orientation import dataset,fit_contrastive
from .candidate_set_calibration import fit_candidate_set
SEEDS=(27801,27803,27807,27809,27811,27813)

def balanced(rows):
    groups={}
    for r in rows:
        x=np.asarray(r.distances);truth=r.candidates.index(r.observed);rank=int((x<=x[truth]).sum());groups.setdefault(r.group,[]).append((1./rank,float(rank==1)))
    v=np.asarray([np.mean(z,axis=0)for z in groups.values()])
    return dict(actor_balanced_mrr=float(v[:,0].mean()),actor_balanced_top1=float(v[:,1].mean()))

def select_full(X,Y,g,U,V,sg,source,target,fitY,maxiter=128):
    prepared=dataset(X,fitY,g,'cross_full');opts=[];t=time.perf_counter()
    for reg in REGS:
        m=fit_contrastive(X,fitY,g,mode='cross_full',source_view=source,target_view=target,reg=reg,_prepared=prepared,maxiter=maxiter)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target)
        opts.append((select_mrr(fn,U,V,sg),reg,m,fn))
    best=max(opts,key=lambda z:(z[0],z[1]));return best[2],best[3],best[0],(time.perf_counter()-t)*1000

def run(root,meta,maxiter=256):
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
    rng=np.random.default_rng(meta['seed']+17601);shuffled=Y['fit'].copy();mismatch=0
    for actor in sorted(set(g)):
        ids=np.flatnonzero(g==actor);shift=1+int(rng.integers(max(1,len(ids)-1)));perm=np.roll(ids,shift);mismatch+=int((perm!=ids).sum());shuffled[ids]=Y['fit'][perm]
    arms={};m,fn,sel,ms=select_full(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,source,target_view,Y['fit'],maxiter)
    arms['full_directed']=(fn,sel,m.model_bytes,ms,dict(parameters=m.coefficients,reg=m.regularization,converged=m.converged,steps=m.steps))
    conditional=None
    for mode,sham in (('conditional',False),('conditional',True),('full_affine',False)):
        z=shuffled if sham else Y['fit'];t=time.perf_counter();prepared=paired_inventory(X['fit'],z,g);opts=[]
        for reg in REGS:
            m=fit_query_conditioned(X['fit'],z,g,mode=mode,source_view=source,target_view=target_view,reg=reg,prepared=prepared,maxiter=maxiter)
            fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target_view)
            opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),reg,m,fn))
        sel,_,m,fn=max(opts,key=lambda x:(x[0],x[1]));name=mode+('_sham'if sham else'')
        arms[name]=(fn,sel,m.model_bytes,(time.perf_counter()-t)*1000,dict(parameters=m.coefficients,reg=m.regularization,converged=m.converged,steps=m.steps))
        if mode=='conditional'and not sham:conditional=m
    assert conditional is not None
    for name,fn in (('conditional_frozen',lambda x,y:conditional.score(x,y,source_view=source,target_view=target_view,context=np.zeros_like(x))),
                    ('conditional_shuffled_context',lambda x,y:conditional.score(x,y,source_view=source,target_view=target_view,context=np.roll(x,1,axis=0)))):
        arms[name]=(fn,select_mrr(fn,X['sel'],Y['sel'],sg),conditional.model_bytes,0.,dict(parameters=conditional.coefficients,reg=conditional.regularization,converged=conditional.converged,steps=conditional.steps))
    model_partition=None
    for sham in (False,True):
        z=shuffled if sham else Y['fit'];t=time.perf_counter();prepared=paired_inventory(X['fit'],z,g);opts=[]
        for reg in REGS:
            m=fit_partition_metric(X['fit'],z,g,source_view=source,target_view=target_view,reg=reg,prepared=prepared,maxiter=maxiter)
            fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target_view)
            opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),reg,m,fn))
        sel,_,m,fn=max(opts,key=lambda x:(x[0],x[1]));name='partition'+('_sham'if sham else'')
        arms[name]=(fn,sel,m.model_bytes,(time.perf_counter()-t)*1000,dict(parameters=m.coefficients,reg=m.regularization,converged=m.converged,steps=m.steps))
        if not sham:model_partition=m
    assert model_partition is not None
    for name,fn in (('partition_frozen',lambda x,y:model_partition.score(x,y,source_view=source,target_view=target_view,context=np.zeros_like(x))),
                    ('partition_shuffled_context',lambda x,y:model_partition.score(x,y,source_view=source,target_view=target_view,context=np.roll(x,1,axis=0)))):
        arms[name]=(fn,select_mrr(fn,X['sel'],Y['sel'],sg),model_partition.model_bytes,0.,dict(parameters=model_partition.coefficients,reg=model_partition.regularization,converged=model_partition.converged,steps=model_partition.steps))
    assert all(v[2]==8*(D*D+D)for v in arms.values())
    candidates=('full_directed','full_affine','conditional','partition');eligible=[k for k in candidates if arms[k][4]['converged']]
    chosen=max(eligible,key=lambda k:(arms[k][1],-candidates.index(k)))if eligible else None
    fit_sha=sha256(json.dumps(dict(choice=chosen,arms={k:(v[1],v[2],v[4])for k,v in arms.items()}),sort_keys=True).encode()).hexdigest()
    # Target CAL and HELD accessed only after fixed selection and digest.
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys
    allc=np.ones(len(Y['cal']),bool);known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    rows=[]
    for arm,(fn,sel,size,ms,info)in arms.items():
        C,cm,cc,csha=inventories(fn,X['cal'],Y['cal'],S['cal_g'],allc,allc,meta['seed'],'cal')
        for scope,mask in (('known',known),('unseen',~known),('mixed',allh)):
            H,hm,hc,hsha=inventories(fn,X['held'],Y['held'],S['held_g'],mask,mask,meta['seed'],scope)
            for policy in ('rank','normalized_gap'):
                cal=fit_candidate_set(C,mode=policy);metrics=dict(assess(H,cal),**balanced(H))
                rows.append(dict(arm=arm,scope=scope,policy=policy,metrics=metrics,selected=arm==chosen,sel_mrr=sel,model_bytes=size,normalization_bytes=sum(v.nbytes for v in (xm,xs,ym,ys)),
                    train_ms=ms,score_ms=hm,cal_score_ms=cm,held_comparisons=hc,cal_comparisons=cc,cal_groups=len(cal.groups),calibration_sha=cal.identity_sha,held_sha=hsha,cal_score_sha=csha,info=info,sham_mismatch=mismatch if 'sham'in arm else 0))
    penalty=conditional.penalty(X['held']);part_penalty=model_partition.penalty(X['held'])
    return dict(seed=meta['seed'],source=source,dimension=D,selected=chosen,fit_sha=fit_sha,maxiter=maxiter,rows=rows,
        held_penalty_mean=float(penalty.mean()),held_penalty_std=float(penalty.std(axis=0).mean()),held_penalty_min=float(penalty.min()),held_penalty_max=float(penalty.max()),partition_penalty_mean=float(part_penalty.mean()),partition_penalty_std=float(part_penalty.std(axis=0).mean()),partition_penalty_min=float(part_penalty.min()),partition_penalty_max=float(part_penalty.max()))

def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path);a.add_argument('--shards',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS);a.add_argument('--maxiter',type=int,choices=(256,),default=256);p=a.parse_args()
    if p.cache:prepare(p.cache,p.shards,seeds=SEEDS)
    if p.seed is None:return
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        if meta['seed']!=p.seed:continue
        rows.append(run(p.shards,meta,p.maxiter));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
