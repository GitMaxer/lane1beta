"""Fresh actor-grouped cross-view finite candidate calibration; detached only."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..goa_orange.phase_alignment import fit_orientation,fit_complex_diagonal
from .benchmark_wisdm_phase_residual import (prepare,filehash,weight,standard,turns,unit,phase_from_complex,
                                              ridge,lowrank,LAMS,endpoint_hash)
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
SEEDS=(27001,27003,27007,27009,27011,27013)

def model_fit(X,Y,g,Z,select_y,select_g,A):
    tx=turns(X,A);ty=turns(Y,A);zx,zy=unit(tx),unit(ty);P=len(A);D=X.shape[1];T=Y.shape[1]
    diag=fit_complex_diagonal(zx,zy,g);rot=fit_orientation(zx,zy,g,permute=False);prom=fit_orientation(zx,zy,g,permute=True)
    def phase(z):return unit(turns(z,A))
    arms={'phase_identity':(lambda z:phase(z),0,'phase'),
          'phase_rotor':(lambda z:rot.apply(phase(z)),rot.parameter_bytes,'phase'),
          'phase_perm':(lambda z:prom.apply(phase(z)),prom.parameter_bytes,'phase'),
          'phase_linear':(lambda z:unit(phase_from_complex(phase(z)*diag[0])[0]),P*16,'phase'),
          'raw_identity':(lambda z:z,0,'raw')}
    degree=min(D,T);rank=min(degree,max(1,(prom.parameter_bytes//8-T)//(D+T)))
    for label,r in (('rank',rank),('full',degree)):
        opts=[]
        for lam in LAMS:
            W,mx,my=ridge(X,Y,g,lam)
            if r<degree:W=lowrank(W,r)
            b=my-mx@W;score=float(weight(select_g)@np.mean((Z@W+b-select_y)**2,axis=1));opts.append((score,lam,W,b))
        _,lam,W,b=min(opts,key=lambda x:(x[0],x[1]));size=8*(T+(W.size if r==degree else r*(D+T)))
        arms['raw_'+label]=(lambda z,W=W,b=b:z@W+b,size,'raw')
        arms['phase_'+label]=(lambda z,W=W,b=b:phase(z@W+b),size,'phase')
    return arms,rank

def score(mode,x,y):
    if mode=='phase':return np.maximum(0.,1.-np.real(x.conj()@y.T)/x.shape[1])
    return np.maximum(0.,(np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)[None,:]-2*x@y.T)/x.shape[1])

def blind_inventory(pred,target,phase_target,g,a,mask,poolmask,mode,seed,scope,split):
    """Only numeric vectors enter score(); permutation/IDs independent of paired label."""
    rng=np.random.default_rng(seed);records=[];total_ms=0.;comparisons=0;h=sha256()
    for actor in sorted(set(g[mask])):
        q=np.flatnonzero((g==actor)&mask);ids=np.flatnonzero((g==actor)&poolmask)
        perm=rng.permutation(ids);opaque=tuple(sha256(f'{seed}:{scope}:{split}:{actor}:{i}'.encode()).hexdigest()for i in range(len(perm)))
        # Candidates arrive without activity labels; ground-truth inventory matching audited below.
        t=time.perf_counter();D=score(mode,pred[q],(phase_target if mode=='phase'else target)[perm]);total_ms+=(time.perf_counter()-t)*1000
        comparisons+=D.size;h.update(D.tobytes());h.update(''.join(opaque).encode())
        for qi,row in zip(q,D,strict=True):
            actual_idx=np.flatnonzero(perm==qi)
            if len(actual_idx)!=1:raise ValueError('observed match missing from explicitly paired inventory')
            actual=opaque[int(actual_idx[0])]
            records.append(RankedObservation(str(int(actor)),opaque,tuple(map(float,row)),actual))
    return tuple(records),total_ms,comparisons,h.hexdigest()

def assess(rows,cal):
    n=len(rows);hits=[];sizes=[];full=[];top=[];mrr=[];groups={};sizes_total=[];allinfo=[]
    for r in rows:
        result=apply_candidate_set(cal,candidates=r.candidates,distances=r.distances)
        good=r.observed in result.candidates;groups[r.group]=groups.get(r.group,True)and good
        x=np.asarray(r.distances);truth=r.candidates.index(r.observed);rank=int((x<=x[truth]).sum())
        hits.append(good);sizes.append(len(result.candidates));sizes_total.append(len(r.candidates));full.append(len(result.candidates)==len(r.candidates))
        top.append(rank==1);mrr.append(1/rank);allinfo.append(len(result.candidates)<=len(r.candidates)/2)
    return dict(rows=n,actor_groups=len(groups),actors_covered=sum(groups.values()),rows_covered=sum(hits),top1=sum(top),mrr=float(np.mean(mrr)),
                total_candidates=sum(sizes_total),selected_candidates=sum(sizes),full_sets=sum(full),half_or_less=sum(allinfo))
def run_case(root,meta,planes):
    p=root/meta['source_file'];assert filehash(p)==meta['source_sha']
    with np.load(p,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    w=weight(S['fit_g']);xm,xs=standard(S['fit_x'],w);ym,ys=standard(target('fit'),w)
    Z={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','cal','held')};Y=(target('fit')-ym)/ys
    rng=np.random.default_rng(meta['seed']+planes+(0 if meta['source']=='phone'else 100000));A=rng.normal(size=(planes,Y.shape[1]))*.5/np.sqrt(Y.shape[1])
    arms,rank=model_fit(Z['fit'],Y,S['fit_g'],Z['sel'],(target('sel')-ym)/ys,S['sel_g'],A)
    buffer={};dig=sha256();times={}
    for name,(pred,size,mode)in arms.items():
        t=time.perf_counter();buffer[name]={k:pred(Z[k])for k in ('cal','held')};times[name]=(time.perf_counter()-t)*1000
        for v in buffer[name].values():dig.update(v.tobytes())
    prediction_sha=dig.hexdigest()
    # Candidate observations are read after query predictions have been committed.
    CY=(target('cal')-ym)/ys;HY=(target('held')-ym)/ys
    phase_c=unit(turns(CY,A));phase_h=unit(turns(HY,A));known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    result=[]
    for arm,(_,size,mode)in arms.items():
        seed=meta['seed']+planes
        C,cm,cc,csha=blind_inventory(buffer[arm]['cal'],CY,phase_c,S['cal_g'],S['cal_a'],np.ones(len(CY),bool),np.ones(len(CY),bool),mode,seed,'known','cal')
        scopes={}
        for scope,q,pool in (('known',known,known),('unseen',~known,~known),('mixed',allh,allh)):
            scopes[scope]=blind_inventory(buffer[arm]['held'],HY,phase_h,S['held_g'],S['held_a'],q,pool,mode,seed,scope,'held')
        for policy in ('rank','gap','normalized_gap'):
            cal=fit_candidate_set(C,mode=policy)
            for scope,(H,hm,hc,hsha)in scopes.items():
                result.append(dict(arm=arm,policy=policy,scope=scope,metrics=assess(H,cal),model_bytes=size,
                    encoding_bytes=(A.nbytes if mode=='phase'else 0)+sum(v.nbytes for v in (xm,xs,ym,ys)),rank_budget=rank,
                    cal_groups=len(cal.groups),cal_rank=cal.order_rank,cal_threshold=cal.threshold,cal_sha=cal.identity_sha,
                    cal_candidate_comparisons=cc,held_candidate_comparisons=hc,cal_score_sha=csha,held_score_sha=hsha,
                    predict_ms=times[arm],cal_score_ms=cm,held_score_ms=hm,operational_scope=scope=='known',execution_permitted=False))
    return dict(seed=meta['seed'],source=meta['source'],planes=planes,prediction_sha=prediction_sha,results=result)
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.cache:prepare(a.cache,a.shards,seeds=SEEDS)
    m=json.loads((a.shards/'manifest.json').read_text());rows=[]
    for c in m['cases']:
        for n in (32,128):rows.append(run_case(a.shards,c,n))
    print(json.dumps(dict(manifest=m,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
