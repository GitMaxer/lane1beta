"""Actor-disjoint real high-dimensional FPE local metric, matched sparse banded control."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_mrr,inventories
from .benchmark_wisdm_candidate_set import assess
from .contrastive_orientation import dataset,fit_contrastive
from .query_conditioned_metric import paired_inventory,fit_query_conditioned
from .compact_phase_partition import paired_phase_inventory,fit_compact_phase,encode_phase,gates
from .candidate_set_calibration import fit_candidate_set
SEEDS=(28001,28003,28007);REGS=(.01,.1,1.)

def balanced(rows):
    groups={}
    for r in rows:
        d=np.asarray(r.distances);truth=r.candidates.index(r.observed);rank=int((d<=d[truth]).sum())
        groups.setdefault(r.group,[]).append((1./rank,float(rank==1)))
    v=np.asarray([np.mean(z,axis=0)for z in groups.values()])
    return dict(actor_balanced_mrr=float(v[:,0].mean()),actor_balanced_top1=float(v[:,1].mean()))

def digest(m):
    return sha256(np.asarray(m.coefficients,dtype='<f8').tobytes()).hexdigest()

def run(root,meta):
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
    source,target_view=meta['source'],meta['target'];rawD=X['fit'].shape[1]
    normalizer_bytes=sum(v.nbytes for v in (xm,xs,ym,ys))
    rng=np.random.default_rng(meta['seed']+28001);perm=np.arange(len(g))
    for actor in sorted(set(g)):
        ids=np.flatnonzero(g==actor);shift=1+int(rng.integers(max(1,len(ids)-1)));perm[ids]=np.roll(ids,shift)
    mismatch=int((perm!=np.arange(len(g))).sum());arms=[]
    for mode in ('full_directed','full_affine'):
        t=time.perf_counter();opts=[];prepared=dataset(X['fit'],Y['fit'],g,'cross_full')if mode=='full_directed'else paired_inventory(X['fit'],Y['fit'],g)
        for reg in REGS:
            m=(fit_contrastive(X['fit'],Y['fit'],g,mode='cross_full',source_view=source,target_view=target_view,reg=reg,maxiter=128,_prepared=prepared)if mode=='full_directed'else
               fit_query_conditioned(X['fit'],Y['fit'],g,mode='full_affine',source_view=source,target_view=target_view,reg=reg,maxiter=128,prepared=prepared))
            fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target_view)
            opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),reg,m,fn))
        sel,_,m,fn=max(opts,key=lambda z:(z[0],z[1]))
        arms.append((rawD,mode,fn,sel,m.model_bytes,normalizer_bytes,(time.perf_counter()-t)*1000,dict(reg=m.regularization,steps=m.steps,converged=m.converged,sha=digest(m)),None,None,None))
    encoding={}
    for D in (64,256,512):
        A=np.random.default_rng(meta['seed']+D+(0 if source=='phone'else 100000)).normal(size=(D//2,rawD))*.5/np.sqrt(rawD)
        PX={k:encode_phase(v,A)for k,v in X.items()};PY={k:encode_phase(v,A)for k,v in Y.items()}
        pxm,pxs=standard(PX['fit'],w);pym,pys=standard(PY['fit'],w)
        XX={k:(v-pxm)/pxs for k,v in PX.items()};YY={k:(v-pym)/pys for k,v in PY.items()}
        encbytes=normalizer_bytes+sum(v.nbytes for v in (A,pxm,pxs,pym,pys));encoding[D]=(A,pxm,pxs,pym,pys,XX,YY)
        partition_model=None;true_prepared=paired_phase_inventory(XX['fit'],YY['fit'],g);sham_prepared=paired_phase_inventory(XX['fit'],YY['fit'][perm],g)
        for mode,sham in (('partition',False),('banded',False),('diagonal',False),('partition',True)):
            t=time.perf_counter();opts=[];z=YY['fit'][perm]if sham else YY['fit'];prepared=sham_prepared if sham else true_prepared
            for reg in REGS:
                m=fit_compact_phase(XX['fit'],z,g,mode=mode,source_view=source,target_view=target_view,reg=reg,maxiter=128,prepared=prepared)
                fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target_view)
                opts.append((select_mrr(fn,XX['sel'],YY['sel'],sg),reg,m,fn))
            sel,_,m,fn=max(opts,key=lambda z:(z[0],z[1]));label=mode+('_sham'if sham else'')
            arms.append((D,label,fn,sel,m.model_bytes,encbytes,(time.perf_counter()-t)*1000,dict(reg=m.regularization,steps=m.steps,converged=m.converged,sha=digest(m),mismatch=mismatch if sham else 0),XX,YY,m))
            if mode=='partition'and not sham:partition_model=m
        assert partition_model is not None
        for label,fn in (('partition_frozen',lambda x,y,m=partition_model:m.score(x,y,source_view=source,target_view=target_view,context=np.zeros_like(x))),
                         ('partition_shifted_context',lambda x,y,m=partition_model:m.score(x,y,source_view=source,target_view=target_view,context=np.roll(x,1,axis=0)))):
            arms.append((D,label,fn,select_mrr(fn,XX['sel'],YY['sel'],sg),partition_model.model_bytes,encbytes,0.,dict(reg=partition_model.regularization,steps=partition_model.steps,converged=partition_model.converged,sha=digest(partition_model)),XX,YY,partition_model))
        ident=lambda x,y:np.mean((x[:,None,:]-y[None,:,:])**2,axis=-1)
        arms.append((D,'phase_identity',ident,select_mrr(ident,XX['sel'],YY['sel'],sg),0,encbytes,0.,dict(converged=True),XX,YY,None))
    # All choices/params frozen before accessing actual CAL/HELD target values.
    fit_sha=sha256(json.dumps([(D,name,sel,size,info)for D,name,_,sel,size,_,_,info,_,_,_ in arms],sort_keys=True).encode()).hexdigest()
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys
    for D,(A,pxm,pxs,pym,pys,XX,YY)in encoding.items():
        for k in ('cal','held'):YY[k]=(encode_phase(Y[k],A)-pym)/pys
    allc=np.ones(len(Y['cal']),bool);known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    rows=[]
    for D,arm,fn,sel,size,encbytes,ms,info,XX,YY,m in arms:
        xx=X if XX is None else XX;yy=Y if YY is None else YY
        C,cm,cc,csha=inventories(fn,xx['cal'],yy['cal'],S['cal_g'],allc,allc,meta['seed'],'cal')
        if m is not None and m.mode=='partition':
            p=m.penalty(xx['held']);gate=gates(xx['held']);variance=dict(penalty_std=float(p.std(0).mean()),gate_entropy=float((-gate*np.log(np.maximum(gate,1e-300))).sum(1).mean()))
        else:variance={}
        for scope,mask in (('known',known),('unseen',~known),('mixed',allh)):
            H,hm,hc,hsha=inventories(fn,xx['held'],yy['held'],S['held_g'],mask,mask,meta['seed'],scope)
            for policy in ('rank','normalized_gap'):
                cal=fit_candidate_set(C,mode=policy);metrics=dict(assess(H,cal),**balanced(H))
                rows.append(dict(dimension=D,arm=arm,scope=scope,policy=policy,metrics=metrics,sel_mrr=sel,model_bytes=size,encoding_bytes=encbytes,
                    train_ms=ms,score_ms=hm,cal_score_ms=cm,held_comparisons=hc,cal_comparisons=cc,cal_groups=len(cal.groups),calibration_sha=cal.identity_sha,held_sha=hsha,cal_score_sha=csha,info=info,**variance))
    return dict(seed=meta['seed'],source=source,fit_sha=fit_sha,rows=rows)
def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path);a.add_argument('--shards',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS);p=a.parse_args()
    if p.cache:prepare(p.cache,p.shards,seeds=SEEDS)
    if p.seed is None:return
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        if meta['seed']!=p.seed:continue
        rows.append(run(p.shards,meta));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
