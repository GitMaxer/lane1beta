"""Fresh actor-held learned contrastive orientation vs strong raw controls."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..goa_orange.phase_alignment import fit_orientation
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,turns,unit,ridge,LAMS,endpoint_hash
from .benchmark_wisdm_candidate_set import assess,score
from .contrastive_orientation import dataset,fit_contrastive
from .candidate_set_calibration import RankedObservation,fit_candidate_set
SEEDS=(27101,27103,27107,27109,27111,27113)
REGS=(.001,.01,.1,1.)

def inventories(scorefn,x,y,g,mask,poolmask,seed,scope):
    rng=np.random.default_rng(seed);records=[];elapsed=0.;comparisons=0;h=sha256()
    for actor in sorted(set(g[mask])):
        q=np.flatnonzero((g==actor)&mask);ids=np.flatnonzero((g==actor)&poolmask);perm=rng.permutation(ids)
        opaque=tuple(sha256(f'{seed}:{scope}:{actor}:{i}'.encode()).hexdigest()for i in range(len(perm)))
        t=time.perf_counter();D=scorefn(x[q],y[perm]);elapsed+=(time.perf_counter()-t)*1000;comparisons+=D.size
        h.update(D.tobytes());h.update(''.join(opaque).encode())
        for qi,row in zip(q,D,strict=True):
            actual_idx=np.flatnonzero(perm==qi)
            if len(actual_idx)!=1:raise ValueError('observed match absent')
            records.append(RankedObservation(str(int(actor)),opaque,tuple(map(float,row)),opaque[int(actual_idx[0])]))
    return tuple(records),elapsed,comparisons,h.hexdigest()

def select_mrr(fn,x,y,g):
    v=[]
    for group in sorted(set(g)):
        ids=np.flatnonzero(g==group);D=fn(x[ids],y[ids]);v.append(np.mean(1./np.sum(D<=np.diag(D)[:,None],axis=1)))
    return float(np.mean(v))

def select_model(X,Y,g,U,V,sg,mode,source,target,fitY=None):
    if fitY is None:fitY=Y
    prepared=dataset(X,fitY,g,mode);options=[];t=time.perf_counter()
    for reg in REGS:
        m=fit_contrastive(X,fitY,g,mode=mode,source_view=source,target_view=target,reg=reg,_prepared=prepared,maxiter=96)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target)
        options.append((select_mrr(fn,U,V,sg),reg,m,fn))
    best=max(options,key=lambda row:(row[0],row[1]))
    return best[2],best[3],best[0],(time.perf_counter()-t)*1000

def run(root,meta):
    p=root/meta['source_file'];assert filehash(p)==meta['source_sha']
    with np.load(p,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g=S['fit_g'];sg=S['sel_g'];w=weight(g);xm,xs=standard(S['fit_x'],w);Ty=target('fit');ym,ys=standard(Ty,w)
    X={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','cal','held')};Y={'fit':(Ty-ym)/ys,'sel':(target('sel')-ym)/ys}
    norm_bytes=sum(v.nbytes for v in (xm,xs,ym,ys));source=meta['source'];target_view=meta['target']
    raw={};identity=lambda x,y:score('raw',x,y)
    raw['raw_identity']=(identity,0,0.,None)
    opts=[]
    for lam in LAMS:
        W,mx,my=ridge(X['fit'],Y['fit'],g,lam);b=my-mx@W;fn=lambda x,y,W=W,b=b:score('raw',x@W+b,y)
        opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),lam,fn))
    _,lam,fn=max(opts,key=lambda x:(x[0],x[1]));raw['raw_affine']=(fn,8*(X['fit'].shape[1]*Y['fit'].shape[1]+Y['fit'].shape[1]),0.,{'lambda':lam})
    rng=np.random.default_rng(meta['seed']+1234);Sy=Y['fit'].copy();mismatch=0
    for actor in sorted(set(g)):
        ids=np.flatnonzero(g==actor);shift=1+int(rng.integers(max(1,len(ids)-1)));perm=np.roll(ids,shift);mismatch+=int((perm!=ids).sum());Sy[ids]=Y['fit'][perm]
    for mode in ('raw_diagonal','cross_diagonal','cross_full'):
        for sham in ((False,True)if mode in ('raw_diagonal','cross_full')else(False,)):
            m,fn,sel,ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,mode,source,target_view,fitY=Sy if sham else None)
            raw[mode+('_shuffled'if sham else '')]=(fn,m.model_bytes,ms,{'reg':m.regularization,'converged':m.converged,'steps':m.steps,'select_mrr':sel,'coefficients':m.coefficients,'shuffled_rows':mismatch if sham else 0})
    # Fit all phase models before calibration / held target observations.
    phase_models={};pred_digest=sha256()
    for planes in (32,128):
        r=np.random.default_rng(meta['seed']+planes+(0 if source=='phone'else 100000));A=r.normal(size=(planes,Y['fit'].shape[1]))*.5/np.sqrt(Y['fit'].shape[1])
        XP={k:unit(turns(v,A))for k,v in X.items()};YP={k:unit(turns(v,A))for k,v in Y.items()}
        rot=fit_orientation(XP['fit'],YP['fit'],g,permute=False);XR={k:rot.apply(v)for k,v in XP.items()}
        models={}
        models['phase_identity']=(XP,lambda x,y:score('phase',x,y),0,0.,None)
        models['phase_rotor']=(XR,lambda x,y:score('phase',x,y),rot.parameter_bytes,0.,None)
        for label,px in (('phase_weighted',XP),('rotor_weighted',XR)):
            m,fn,sel,ms=select_model(px['fit'],YP['fit'],g,px['sel'],YP['sel'],sg,'phase_diagonal',source,target_view)
            models[label]=(px,fn,m.model_bytes+(rot.parameter_bytes if label=='rotor_weighted'else 0),ms,{'reg':m.regularization,'converged':m.converged,'steps':m.steps,'select_mrr':sel,'coefficients':m.coefficients})
        phase_models[planes]=(A,models)
        for px,fn,size,ms,info in models.values():
            pred_digest.update(px['held'].tobytes());pred_digest.update(json.dumps(info,sort_keys=True).encode())
    for arm,(_,size,ms,info)in raw.items():pred_digest.update(json.dumps((arm,info),sort_keys=True).encode())
    prediction_sha=pred_digest.hexdigest()
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys;known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    results=[]
    for planes,(A,models)in phase_models.items():
        phases={k:unit(turns(Y[k],A))for k in ('cal','held')}
        allmodels={k:(X,fn,size,ms,info,Y,0)for k,(fn,size,ms,info)in raw.items()}
        allmodels.update({k:(px,fn,size,ms,info,phases,A.nbytes)for k,(px,fn,size,ms,info)in models.items()})
        for arm,(px,fn,size,ms,info,targets,encoding_bytes)in allmodels.items():
            C,cm,cc,csha=inventories(fn,px['cal'],targets['cal'],S['cal_g'],np.ones(len(Y['cal']),bool),np.ones(len(Y['cal']),bool),meta['seed']+planes,'cal')
            scopes={}
            for scope,q,pool in (('known',known,known),('unseen',~known,~known),('mixed',allh,allh)):
                scopes[scope]=inventories(fn,px['held'],targets['held'],S['held_g'],q,pool,meta['seed']+planes,scope)
            for policy in ('rank','gap','normalized_gap'):
                cal=fit_candidate_set(C,mode=policy)
                for scope,(H,hm,hc,hsha)in scopes.items():
                    results.append(dict(planes=planes,arm=arm,scope=scope,policy=policy,metrics=assess(H,cal),model_bytes=size,encoding_bytes=encoding_bytes+norm_bytes,
                      train_ms=ms,fit_info=info,cal_groups=len(cal.groups),cal_threshold=cal.threshold,cal_sha=cal.identity_sha,
                      cal_cmp=cc,held_cmp=hc,cal_score_sha=csha,held_score_sha=hsha,cal_score_ms=cm,held_score_ms=hm,operational_scope=scope=='known',execution_permitted=False))
    return dict(seed=meta['seed'],source=source,prediction_sha=prediction_sha,results=results)
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.cache:prepare(a.cache,a.shards,seeds=SEEDS)
    m=json.loads((a.shards/'manifest.json').read_text());rows=[]
    for c in m['cases']:
        rows.append(run(a.shards,c));print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=m,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
