"""Prospective synthetic component probes; not semantic/native generation."""
from __future__ import annotations
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
from temporal_readout import Tape,encode,unit_work,METHODS

TASKS=('order','amplitude','role_relation','context_order')
SEEDS=(28101,28103,28109,28111,28117,28119,28123,28129)
LAMBDA=(0.01,.1,1.,10.)

def group(world,source,n=8):
    rng=np.random.default_rng(world*100+source);proto_rng=np.random.default_rng(world)
    # Global observed-role basis, source-specific nuisance. Distinct source
    # groups never repeat source noise or base pattern across splits.
    a,b=proto_rng.normal(size=(2,64));a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    nuisance=rng.normal(size=64);nuisance/=np.linalg.norm(nuisance)
    tapes=[];ys=[];pair_ids=[]
    for i in range(n):
        u=a+.24*nuisance+.035*rng.normal(size=64)
        v=b+.24*nuisance+.035*rng.normal(size=64)
        # Second wave has two local oriented packets repeated in contiguous
        # ticks, paired reversal leaves exact sum and amplitude unchanged.
        first=.16*rng.normal(size=(4,2,64))+ .18*nuisance
        zone_noise=.05*rng.normal(size=(2,64));u0=u+zone_noise[0];u1=.6*u+zone_noise[1];v0=.6*v+zone_noise[0];v1=v+zone_noise[1]
        block_a=np.tile(np.stack([u0,u1])[None],(2,1,1));block_b=np.tile(np.stack([v0,v1])[None],(2,1,1))
        sbase=np.concatenate([first,block_a,block_b])
        for amp,rel,ctx in itertools.product((-1,1),repeat=3):
            # rel determines which observable typed role carries which
            # content; does not inject target into readout. A role-only
            # statistic is identical across both relation classes.
            ra=np.full((2,2),0 if rel==1 else 1);rb=np.full((2,2),1 if rel==1 else 0)
            roles=np.r_[np.full((4,2),-1),ra,rb]
            for order in (-1,1):
                idx=np.arange(8) if order==1 else np.r_[np.arange(4),np.arange(6,8),np.arange(4,6)]
                zz=sbase[idx]
                rr=roles[idx]
                if source>=6:
                    # Shifted support: preserve the packet-total amplitude and
                    # within-pair sum, but move each packet to one of two
                    # irregular positions. The first/second roles remain
                    # ordered; gaps are retained. The position choice is
                    # shared between paired counterfactual rows (source,i).
                    jr=np.random.default_rng(world*10000+source*100+i)
                    positions=sorted(jr.choice(np.arange(4,8),2,replace=False))
                    zz=np.zeros_like(zz);rr=np.full_like(rr,-1);zz[:4]=sbase[:4];rr[:4]=-1
                    zz[positions[0]]=sbase[idx[4:6]].sum(0);zz[positions[1]]=sbase[idx[6:8]].sum(0)
                    rr[positions[0]]=roles[idx[4]];rr[positions[1]]=roles[idx[6]]
                scale=0.65 if amp==-1 else 1.35
                tapes.append(Tape(zz*scale,rr,tuple(range(100,108)),float(ctx)))
                ys.append([order,amp,rel,order*ctx]);pair_ids.append((i,amp,rel,ctx))
    return tapes,np.array(ys),pair_ids

def fit(x,y,calx,caly):
    m=x.mean(0);s=np.maximum(x.std(0),1e-8)
    xx=(x-m)/s;cc=(calx-m)/s
    xx=np.c_[xx,np.ones(len(xx))];cc=np.c_[cc,np.ones(len(cc))]
    gram=xx.T@xx;rhs=xx.T@y
    chosen=[];weights=[]
    for j in range(y.shape[1]):
        candidates=[]
        for lam in LAMBDA:
            reg=np.eye(xx.shape[1])*lam;reg[-1,-1]=0
            w=np.linalg.solve(gram+reg,rhs[:,j]);err=float(np.mean((cc@w-caly[:,j])**2))
            candidates.append((err,lam,w))
        _,lam,w=min(candidates,key=lambda a:(a[0],a[1]));chosen.append(lam);weights.append(w)
    return (m,s,np.stack(weights,axis=1)),chosen

def predict(model,x):
    m,s,w=model;return np.where(np.c_[(x-m)/s,np.ones(len(x))]@w>=0,1,-1)

def run():
    reports=[]
    for seed in SEEDS:
        groups={s:group(seed,s) for s in range(8)}
        splits={'FIT':(0,1),'CAL':(2,3),'HELD':(4,5),'SHIFT':(6,7)}
        def combine(which):
            gs=[groups[s] for s in splits[which]]
            return [x for g in gs for x in g[0]],np.concatenate([g[1] for g in gs])
        data={k:combine(k) for k in splits}
        # Exact paired-order same raw sum, no order leak in labels or splits.
        for tape in groups.values():
            ts,y,_=tape
            for i in range(0,len(ts),2):
                if not np.allclose(ts[i].x.sum((0,1)),ts[i+1].x.sum((0,1)),rtol=0,atol=2e-14):raise AssertionError('paired control lost sum')
                if y[i,0]!=-y[i+1,0]:raise AssertionError('different order expected')
        results=[]
        for method in METHODS:
            encoded={};elapsed=[]
            for part,(ts,labels) in data.items():
                start=time.perf_counter();features=np.stack([encode(t,method) for t in ts]);elapsed.append(time.perf_counter()-start)
                encoded[part]=(features,labels)
            model,lam=fit(*encoded['FIT'],*encoded['CAL'])
            acc={part:{name:float(a) for name,a in zip(TASKS,(predict(model,x)==y).mean(0))} for part,(x,y) in encoded.items()}
            preds=predict(model,encoded['HELD'][0]);truth=encoded['HELD'][1]
            pair_both={k:int(((preds[::2,j]==truth[::2,j])&(preds[1::2,j]==truth[1::2,j])).sum()) for j,k in enumerate(TASKS)}
            sp=predict(model,encoded['SHIFT'][0]);st=encoded['SHIFT'][1]
            shift_both={k:int(((sp[::2,j]==st[::2,j])&(sp[1::2,j]==st[1::2,j])).sum()) for j,k in enumerate(TASKS)}
            results.append(dict(method=method,accuracies=acc,held_both_order_pairs=pair_both,shift_both_order_pairs=shift_both,held_rows=len(truth),held_pairs=len(truth)//2,selected_lambda=lam,kernel_work=unit_work(8,2,method),encoding_wall_seconds=sum(elapsed)))
        reports.append(dict(seed=seed,source_splits={k:list(v) for k,v in splits.items()},rows_each=len(data['HELD'][0]),results=results))
    totals={}
    for method in METHODS:
        rs=[x for w in reports for x in w['results'] if x['method']==method]
        totals[method]={k:float(np.mean([r['accuracies']['HELD'][k] for r in rs])) for k in TASKS}
        totals[method]['SHIFT']={k:float(np.mean([r['accuracies']['SHIFT'][k] for r in rs])) for k in TASKS}
        totals[method]['mean_encoding_wall_ms']=1000*float(np.sum([r['encoding_wall_seconds'] for r in rs]))/(sum(r['held_rows'] for r in rs)*4)
        totals[method]['held_order_both_correct']=sum(r['held_both_order_pairs']['order'] for r in rs)
        totals[method]['held_order_pairs']=sum(r['held_pairs'] for r in rs)
        totals[method]['shift_order_both_correct']=sum(r['shift_both_order_pairs']['order'] for r in rs)
    return dict(status='detached_synthetic_component_probes',native_ticks=0,seeds=SEEDS,models_per_method=4,
        weights_per_method=64*4+4,fit_standardizer_scalars=128,output_width=64,totals=totals,worlds=reports)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(),indent=2,allow_nan=False))
