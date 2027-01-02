import json,sys,time,lzma,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'blue_causal_temporal_math'),str(ROOT/'blue_temporal_relational'),str(ROOT/'blue_wave_release')]
import benchmark as b
import causal_mixer as old
import temporal_readout as prior
from conserved import Conserved,Lane,encode,work,METHODS
ALL=('prior_moment4','prior_random4','prior_role_context','cycle_skew_h4','cycle_abs_h4')+METHODS
SEEDS=(28801,28807,28813,28817,28823,28837,28843,28859)
PROBES=b.PROBES+('two_level_zero_cycle',)
def data(seed,source,probe):
    if probe=='mixed_temporal16':return mixed_data(seed,source)
    if probe not in ('two_level_zero_cycle','noisy_two_level'):return b.data_group(seed,source,probe)
    rng=np.random.default_rng(seed*1000+source*83);g=np.random.default_rng(seed);d=g.normal(size=64);d/=np.linalg.norm(d);rows=[];labels=[]
    for i in range(8):
        base=.07*rng.normal(size=(2,64));x=np.tile(base[None,:,:],(8,1,1));x[:4]+=.03*rng.normal(size=(4,2,64));r=np.ones((8,2),dtype=np.int8);r[:4]=-1
        if probe=='noisy_two_level':
            sigma=(.001,.003,.001,.005,.002,.01,.025,.05)[source];x[4:]+=sigma*rng.normal(size=(4,2,64))
        v=d+.02*rng.normal(size=64);amp=rng.uniform(.25,.55) if source<6 else rng.uniform(.12,.75)
        for p in (1,-1):
            a=x.copy();seq=np.array([-1,-1,1,1])*p;a[4:,0]+=amp*seq[:,None]*v;a[4:,1]+=.65*amp*seq[:,None]*v;rows.append((a,r.copy()));labels.append(p)
    return rows,np.array(labels)
def mixed_data(seed,source):
    rng=np.random.default_rng(seed*1000+source*83);g=np.random.default_rng(seed);d=g.normal(size=64);d/=np.linalg.norm(d);rows=[];labels=[]
    for i in range(8):
        base=.07*rng.normal(size=(2,64));x=np.tile(base[None,:,:],(16,1,1));x[:8]+=.03*rng.normal(size=(8,2,64));r=np.ones((16,2),dtype=np.int8);r[:8]=-1
        v=d+.02*rng.normal(size=64);amp=rng.uniform(.25,.55) if source<6 else rng.uniform(.12,.75)
        if i%2==0:seq=np.array([-1]*4+[1]*4);x[8:]+=(.003 if source<6 else .03)*rng.normal(size=(8,2,64))
        else:
            seq=np.zeros(8);off=2 if source<6 else int(rng.integers(0,3));seq[off:off+6]=b.P16[2:]/10.;
        for p in (1,-1):
            a=x.copy();pp=seq if p==1 else seq[::-1];a[8:,0]+=amp*pp[:,None]*v;a[8:,1]+=.65*amp*pp[:,None]*v;rows.append((a,r.copy()));labels.append(p)
    return rows,np.array(labels)
def feat(x,r,m):
    if m.startswith('prior_'):return prior.encode(prior.Tape(x,r,tuple(range(1,len(x)+1))),m[6:])
    if m in old.METHODS:return old.encode(x,r,m)
    return encode(x,r,m)
def bench():
    worlds=[]
    for seed in SEEDS:
        for probe in PROBES:
            split={'FIT':(0,1),'CAL':(2,3),'HELD':(4,5),'SHIFT':(6,7)}
            if probe=='all_moments_null16':split['CYCLIC']=(8,9)
            groups=[data(seed,s,probe) for s in range(2*len(split))]
            parts={k:([x for s in v for x in groups[s][0]],np.concatenate([groups[s][1] for s in v])) for k,v in split.items()}
            results=[]
            for m in ALL:
                start=time.perf_counter();enc={k:(np.stack([feat(x,r,m) for x,r in v[0]]),v[1]) for k,v in parts.items()};dt=time.perf_counter()-start
                model,lam=b.linear_probe(*enc['FIT'],*enc['CAL']);metrics={k:b.evaluate(model,*v) for k,v in enc.items()};T,Z,_=parts['FIT'][0][0][0].shape
                budget=prior.unit_work(T,Z,m[6:]) if m.startswith('prior_') else old.work(T,Z,m) if m in old.METHODS else work(T,Z,m)
                results.append(dict(method=m,metrics=metrics,seconds=dt,work=budget,lambda_cal=lam))
            worlds.append(dict(seed=seed,probe=probe,split=split,results=results))
    totals={}
    for probe in PROBES:
        totals[probe]={}
        for m in ALL:
            rs=[r for w in worlds if w['probe']==probe for r in w['results'] if r['method']==m];totals[probe][m]={}
            for part in ('HELD','SHIFT','CYCLIC') if probe=='all_moments_null16' else ('HELD','SHIFT'):
                vs=[r['metrics'][part] for r in rs];totals[probe][m][part]=dict(accuracy=float(np.mean([v['accuracy'] for v in vs])),both_correct=sum(v['both_correct'] for v in vs),pairs=sum(v['pairs'] for v in vs),distance_nonzero=sum(v['pair_distance_gt1e_10'] for v in vs))
    return dict(status='synthetic only',native_ticks=0,seeds=SEEDS,output_width=64,readout_weights=65,fit_standardizer_scalars=128,totals=totals,worlds=worlds)
def archive():
    from verify_wave import load,array,check_prefix
    from grounded_replay import extract
    from actual_receipts import load_tape
    import torch
    torch.set_num_threads(1);out=[]
    folder=ROOT/'blue_wave_release'/'receipts'
    for path in sorted(folder.glob('*_raw.json.xz')):
        meta=load(folder/(path.name.split('_')[0]+'.json.xz'))
        if meta['registered_vocab']!=50257:continue
        for c,rc in zip(meta['cases'],load(path),strict=True):
            arms=rc['arms'];names=('balanced_relative','balanced_permuted') if 'balanced_relative' in arms else ('relative','permuted_amplitude');caps=[arms[k]['captures'][0] for k in names];tapes=[];counts=[]
            for cap in caps:
                x,dx,ct=load_tape(cap,extract,array,check_prefix);counts.append(ct);tapes.append((x,dx,cap['final']))
            results=[]
            for method in ALL:
                vals=[]
                for x,dx,f in tapes:
                    features=[]
                    for tape in (x,dx):
                        if method not in METHODS:features.append(feat(tape.x,tape.role,method));continue
                        scope=old.ClockScope(str(meta['seed']),f['source'],int(f['revision']),int(f['start']),len(tape.ticks),tape.x.shape[1]);m=Conserved(scope,method)
                        lookup={(d['tick'],d['zone']):d for d in f['deliveries'] if d['requested_dose']>0}
                        if len(lookup)!=len([d for d in f['deliveries'] if d['requested_dose']>0]):raise ValueError('duplicate active delivery')
                        for tick,z,r in zip(tape.ticks,tape.x,tape.role,strict=True):
                            lanes=[]
                            for i,k in enumerate(r):
                                d=lookup.get((tick,i));kind='direct' if k>=0 else 'fallback'
                                if d is None:lanes.append(Lane(scope.input_source,'absent','absent',-1,0.,0.));continue
                                if (d['record']=='source')!=(k<0):raise ValueError('role provenance mismatch')
                                lanes.append(Lane(d['source'],d['record'],kind,int(k),float(d['original_weight']),float(d['applied_weight'])))
                            m.add(owner=scope.owner,source=scope.input_source,revision=scope.revision,tick=tick,frame=z,lanes=lanes)
                        features.append(m.finish())
                    vals.append(features)
                a,bv=vals;res=dict(method=method)
                for name,aa,bb in [('actual',a[0],bv[0]),('delta',a[1],bv[1])]:
                    res[name]=dict(l2=float(np.linalg.norm(aa-bb)),relative_l2=float(np.linalg.norm(aa-bb)/max(np.linalg.norm(aa),np.linalg.norm(bb),1e-12)),block_l2=[float(np.linalg.norm(u-v)) for u,v in zip(aa.reshape(4,16),bb.reshape(4,16))])
                results.append(res)
            out.append(dict(seed=meta['seed'],case=c['key'],counts=counts,methods=results))
    if len(out)!=6:raise ValueError('incomplete archive')
    return dict(status='historical physical tape arithmetic only',new_ticks=0,pairs=6,results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('synthetic','archive'));p.add_argument('--initial',action='store_true');p.add_argument('--stress',action='store_true');p.add_argument('--split',action='store_true');a=p.parse_args()
    if a.initial:
        if a.mode!='synthetic':raise ValueError('initial synthetic panel only')
        SEEDS=(28703,28711,28723,28729,28733,28741,28747,28751);ALL=ALL[:10]
    elif a.stress:
        if a.mode!='synthetic':raise ValueError('stress synthetic panel only')
        SEEDS=(28901,28907,28909,28921,28927,28933,28939,28949);PROBES=PROBES+('noisy_two_level',);ALL=('prior_moment4','prior_random4','cycle_skew_h4','cycle_only','selector','robust_selector','soft_selector')
    elif a.split:
        if a.mode!='synthetic':raise ValueError('split synthetic panel only')
        SEEDS=(29009,29017,29021,29023,29027,29033,29059,29063);PROBES=PROBES+('noisy_two_level','mixed_temporal16');ALL=('prior_moment4','prior_random4','prior_role_context','cycle_skew_h4','selector','robust_selector','soft_selector','orthogonal_split','orthogonal_split_sham','orthogonal_permuted')
    elif a.mode=='synthetic':ALL=ALL[:13]
    res=bench() if a.mode=='synthetic' else archive()
    with lzma.open(Path(__file__).parent/(a.mode+('_initial' if a.initial else '_stress' if a.stress else '_split' if a.split else '')+'.json.xz'),'wt') as f:json.dump(res,f,indent=2,allow_nan=False)
