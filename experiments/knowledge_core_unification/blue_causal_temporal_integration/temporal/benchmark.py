"""Fresh source-disjoint adversarial moment-null and role-binding probes."""
from __future__ import annotations
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from causal_mixer import encode as new_encode,METHODS,work

PROBES=('linear_partition_null8','all_moments_null16','role_binding')
SEEDS=(28301,28303,28307,28309,28313,28319,28321,28327)
FRESH_SEEDS=(28501,28511,28517,28523,28529,28531,28537,28541)
OPT_SEEDS=(28601,28603,28607,28609,28611,28613,28617,28619)
PRIOR=('sum_unit','sum_raw','bin4','moment4','random4','role_context','directed_local')
P8=np.array([1,-3,3,-1],dtype=np.int64)
P16=np.array([0,0,-1,5,-10,10,-5,1],dtype=np.int64)

def integer_moments(p,K=3):
    return [int(np.dot(p,np.arange(len(p),dtype=np.int64)**k)) for k in range(K+1)]

def prior_loader(folder):
    sys.path.insert(0,str(folder));import temporal_readout as prior
    return prior

def data_group(seed,source,probe,n=8):
    rng=np.random.default_rng(seed*1000+source*83+PROBES.index(probe));g=np.random.default_rng(seed+PROBES.index(probe)*100003)
    t=8 if probe!='all_moments_null16' else 16;h=t//2
    base_dir=g.normal(size=64);base_u=g.normal(size=64);base_v=g.normal(size=64)
    if probe=='linear_partition_null8':
        # Original implementation's exact linear-moment feature partition,
        # not selected from outcomes. Fresh direction remains in the same
        # 16-coordinate nullspace at each independent owner/source.
        p=np.random.default_rng(719).permutation(64);mask=np.zeros(64);mask[p[16:32]]=1.;base_dir*=mask
    else:mask=np.ones(64)
    base_dir/=np.linalg.norm(base_dir);base_u/=np.linalg.norm(base_u);base_v/=np.linalg.norm(base_v)
    source_noise=rng.normal(size=64);source_noise/=np.linalg.norm(source_noise)
    rows=[];labels=[]
    for i in range(n):
        first=.05*rng.normal(size=(h,2,64))+.10*source_noise
        late=.15*rng.normal(size=(2,64))+.18*source_noise
        x0=np.concatenate([first,np.tile(late[None],(h,1,1))]);role0=np.ones((t,2),dtype=np.int8);role0[:h]=-1
        if probe=='role_binding':
            # Equal temporal arrays and role histograms in the pair. Only
            # the observable role-to-content binding is swapped. No labels
            # appear in the readout except physical role evidence supplied.
            u=base_u+.25*source_noise+.04*rng.normal(size=64);v=base_v+.25*source_noise+.04*rng.normal(size=64)
            x0[h:,0]+=u;x0[h:,1]+=v
            for polarity in (1,-1):
                roles=role0.copy();roles[h:,0]=0 if polarity==1 else 1;roles[h:,1]=1 if polarity==1 else 0
                rows.append((x0.copy(),roles));labels.append(polarity)
            continue
        d=(base_dir+.17*source_noise*mask+.035*rng.normal(size=64)*mask);d/=np.linalg.norm(d)
        amp=float(rng.uniform(.25,.55) if source<6 else rng.uniform(.12,.75))
        if probe=='linear_partition_null8':pp=P8.astype(float)
        else:
            # Finite fifth difference, exact zero moments degree 0..4.
            # Fresh SHIFT support moves inside the later 8-tick segment;
            # shift does not change mathematical moment null.
            pp=np.zeros(8);off=2 if source<6 else int(rng.integers(0,3));pp[off:off+6]=P16[2:]
        if source>=8 and probe=='all_moments_null16':pp=np.roll(pp,int(rng.integers(0,8)))
        pp=pp/max(abs(pp))
        for polarity in (1,-1):
            x=x0.copy();pattern=pp if polarity==1 else pp[::-1]
            # Same baseline, amplitude, norm, role and summed sequence.
            # Both physical zones receive distinct but fixed scaling.
            x[h:,0]+=amp*pattern[:,None]*d;x[h:,1]+=.65*amp*pattern[:,None]*d
            rows.append((x,role0.copy()));labels.append(polarity)
    return rows,np.array(labels,dtype=np.int8)

def fixture_exact(probe):
    x=np.zeros((8 if probe=='linear_partition_null8' else 16,2,64));h=len(x)//2
    # Nonzero shared first wave, a single deliberately selected coordinate.
    p=np.random.default_rng(719).permutation(64);coord=int(p[16]);x[:h,0,coord]=.25
    g=(P8 if probe=='linear_partition_null8' else P16).astype(float);eps=.125
    a=x.copy();b=x.copy();a[h:,0,coord]=eps*g;b[h:,0,coord]=eps*g[::-1]
    r=np.zeros(x.shape[:2],dtype=int)
    return (a,r),(b,r),coord,integer_moments(g.astype(np.int64)),integer_moments(g[::-1].astype(np.int64))

def get_feature(sample,method,prior):
    x,role=sample
    if method.startswith('prior_'):
        t=prior.Tape(x,role,tuple(range(1,len(x)+1)),None)
        return prior.encode(t,method[6:])
    return new_encode(x,role,method)

def linear_probe(x,y,calx,caly):
    m=x.mean(0);s=np.maximum(x.std(0),1e-8);xx=np.c_[(x-m)/s,np.ones(len(x))];cc=np.c_[(calx-m)/s,np.ones(len(calx))]
    gram=xx.T@xx;rhs=xx.T@y
    vals=[]
    for lam in (.01,.1,1.,10.):
        reg=np.eye(65)*lam;reg[-1,-1]=0.;w=np.linalg.solve(gram+reg,rhs);vals.append((float(np.mean((cc@w-caly)**2)),lam,w))
    _,lam,w=min(vals,key=lambda z:(z[0],z[1]));return (m,s,w),lam

def evaluate(model,x,y):
    m,s,w=model;score=np.c_[(x-m)/s,np.ones(len(x))]@w;p=np.where(score>=0,1,-1)
    both=int(((p[::2]==y[::2])&(p[1::2]==y[1::2])).sum());dist=np.linalg.norm(x[::2]-x[1::2],axis=1)
    return dict(rows=len(y),pairs=len(y)//2,accuracy=float((p==y).mean()),both_correct=both,
                score_order_correct=int((score[::2]>score[1::2]).sum()),pair_distance_gt1e_10=int((dist>1e-10).sum()),
                pair_distance_min=float(dist.min()),pair_distance_mean=float(dist.mean()))

def run(prior,stage='b'):
    if stage=='c':methods=('prior_moment4','prior_random4','prior_role_context','innovation_gated','cycle_skew','cycle_abs','cycle_skew_h4','cycle_abs_h4')
    elif stage=='b':methods=tuple('prior_'+x for x in PRIOR)+tuple(m for m in METHODS if not m.endswith('_h4'))
    else:methods=tuple('prior_'+x for x in PRIOR)+tuple(m for m in METHODS if not (m.startswith('cycle_') or m=='open_skew'))
    exact=[]
    seeds=OPT_SEEDS if stage=='c' else FRESH_SEEDS if stage=='b' else SEEDS
    for probe in PROBES[:2]:
        a,b,coord,m1,m2=fixture_exact(probe);out={m:float(np.linalg.norm(get_feature(a,m,prior)-get_feature(b,m,prior))) for m in methods}
        exact.append(dict(probe=probe,coordinate=coord,integer_moments=m1,reverse_integer_moments=m2,feature_l2=out))
        if out['prior_moment4']>1e-12:raise AssertionError('counterexample missed prior moment null')
    worlds=[]
    for seed in seeds:
        for probe in PROBES:
            splits={'FIT':(0,1),'CAL':(2,3),'HELD':(4,5),'SHIFT':(6,7)}
            if stage in ('b','c') and probe=='all_moments_null16':splits['CYCLIC']=(8,9)
            groups=[data_group(seed,s,probe) for s in range(2*len(splits))]
            parts={k:([x for s in ss for x in groups[s][0]],np.concatenate([groups[s][1] for s in ss])) for k,ss in splits.items()}
            rows=[]
            for method in methods:
                start=time.perf_counter();enc={k:(np.stack([get_feature(x,method,prior) for x in v[0]]),v[1]) for k,v in parts.items()};elapsed=time.perf_counter()-start
                model,lam=linear_probe(*enc['FIT'],*enc['CAL']);metrics={k:evaluate(model,*v) for k,v in enc.items()}
                t,z,_=parts['FIT'][0][0][0].shape
                budget=prior.unit_work(t,z,method[6:]) if method.startswith('prior_') else work(t,z,method)
                rows.append(dict(method=method,lambda_cal=lam,metrics=metrics,work=budget,encoding_wall_seconds=elapsed))
            worlds.append(dict(seed=seed,probe=probe,source_split=splits,results=rows))
    totals={}
    for probe in PROBES:
        totals[probe]={}
        for method in methods:
            rs=[r for w in worlds if w['probe']==probe for r in w['results'] if r['method']==method];totals[probe][method]={}
            for part in (('HELD','SHIFT','CYCLIC') if stage in ('b','c') and probe=='all_moments_null16' else ('HELD','SHIFT')):
                items=[r['metrics'][part] for r in rs];totals[probe][method][part]=dict(rows=sum(i['rows'] for i in items),pairs=sum(i['pairs'] for i in items),accuracy=float(np.mean([i['accuracy'] for i in items])),both_correct=sum(i['both_correct'] for i in items),score_order_correct=sum(i['score_order_correct'] for i in items),pair_distance_gt1e_10=sum(i['pair_distance_gt1e_10'] for i in items))
    return dict(status='synthetic_component_probe_no_native_gain',native_ticks=0,stage=stage,seeds=seeds,output_width=64,readout_weights=65,fit_standardizer_scalars=128,
                exact_counterexamples=exact,totals=totals,worlds=worlds)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=('a','b','c'),default='b');a=p.parse_args();a.output.write_text(json.dumps(run(prior_loader(a.prior.resolve()),a.stage),indent=2,allow_nan=False))
