"""I-07: causal prefix prediction and SEM-only receptor ablations.
No target event enters prediction features. All weights and topology frozen on test.
"""
from pathlib import Path
import argparse,json,time,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from replay_integration_06 import CFG,fresh,wiring,act
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics
ROOT=Path(__file__).resolve().parent

def run(path,powers):
    start=time.perf_counter();torch.set_num_threads(1)
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=m['records'];d=s['dwell'];ticks=z['ticks'];sp=z['spikes'];chem=z['zone_state'];n=s['train_end']
        host=z['host'].copy()
    train=[i for i,r in enumerate(records) if r['phase']=='train'];test=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in train];ye=[y[i] for i in test];k=len(set(y));ids=list(range(k));assert max(records[i]['end'] for i in train)==n
    edges=[e for e in wiring(3.) if e.target<52];nets={'fixed52':fresh(edges)}
    for power in powers:nets[f'sem_{power:g}']=AdaptiveMesh(CFG,edges,adaptive=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=power),stream_ids=('org',),start_tick=1)
    streams={key:[] for key in nets};before={}
    for j,(t,a,c) in enumerate(zip(ticks,sp,chem)):
        q=act(t,c)
        for key,net in nets.items():
            if key!='fixed52' and j==n:before[key]=net.graph_digest()
            streams[key].append(net.step(a[:,None,:],q,stream_ids=('org',),**({'learn':j<n} if key!='fixed52' else {})).activity[0].copy())
    streams={key:np.stack(val) for key,val in streams.items()};graphs={}
    for key,net in nets.items():
        if key=='fixed52':continue
        assert np.array_equal(streams[key][:,:52],streams['fixed52'][:,:52]);assert net.graph_digest()==before[key]
        graphs[key]=dict(graph=net.graph(),digest=net.graph_digest(),train_sem_events=int(streams[key][:n,52:].sum()),test_sem_events=int(streams[key][n:,52:].sum()),prefix_test_events=sum(int(streams[key][records[i]['begin']:records[i]['end']-d,52:].sum()) for i in test))
    streams['host']=host;streams['zones']=sp.reshape(len(ticks),-1)
    def score(x,ablated=None):
        mu=x[train].mean(0);sd=x[train].std(0,unbiased=False).clamp_min(1e-4);x=((x-mu)/sd).clamp(-12,12);w=fit_linear(x[train],yt,k);r={'train':metrics(x[train]@w,yt),'test':metrics(x[test]@w,ye)}
        if ablated is not None:r['same_head_sem_masked']=metrics(((ablated-mu)/sd).clamp(-12,12)[test]@w,ye)
        return r
    def regularized(x,ablated=None):
        # Diagnostic nested within training data; test is untouched until final fit.
        folds=[[] for _ in range(3)]
        for k0 in range(k):
            for j,i in enumerate(i for i in train if y[i]==k0):folds[j%3].append(i)
        candidates=(.001,.01,.1,1.,10.);losses=[]
        def fit_for(tr,ev,l2,other=None):
            mu=x[tr].mean(0);sd=x[tr].std(0,unbiased=False).clamp_min(1e-4)
            transform=lambda a:((a-mu)/sd).clamp(-12,12)
            w=fit_linear(transform(x)[tr],[y[i] for i in tr],k,steps=160,l2=l2)
            return metrics(transform(x if other is None else other)[ev]@w,[y[i] for i in ev])
        for l2 in candidates:
            losses.append(sum(fit_for([i for i in train if i not in val],val,l2)['loss']*len(val) for val in folds)/len(train))
        best=candidates[int(np.argmin(losses))];result=dict(l2=best,cv_loss=losses,test=fit_for(train,test,best))
        if ablated is not None:result['same_head_sem_masked']=fit_for(train,test,best,ablated)
        return result
    results={}
    for key,f in streams.items():
        probe=TemporalProbe(f.shape[1],ids,seed=s['seed']+19);results[key]={}
        for task in ('recognition','next_token'):
            # recognition sees target; prediction sees only the two preceding tokens.
            bounds=[(r['end']-d,r['end']) if task=='recognition' else (r['begin'],r['end']-d) for r in records]
            windows=[f[a:b] for a,b in bounds];assert all(len(w)==(d if task=='recognition' else 2*d) for w in windows)
            features=torch.stack([probe.features(w,ticks[a:b],binary=key!='host') for w,(a,b) in zip(windows,bounds)]);raw=torch.from_numpy(np.stack(windows).reshape(len(windows),-1).astype(np.float32));masked=None;masked_raw=None
            if key.startswith('sem_'):
                zeroed=[w.copy() for w in windows]
                for w in zeroed:w[:,52:]=0
                masked=torch.stack([probe.features(w,ticks[a:b],binary=True) for w,(a,b) in zip(zeroed,bounds)]);masked_raw=torch.from_numpy(np.stack(zeroed).reshape(len(windows),-1).astype(np.float32))
            results[key][task]={'temporal':score(features,masked),'raw':score(raw,masked_raw)}
            if task=='next_token' and 'prefix_ids' in records[0]:results[key][task]['regularized_temporal']=regularized(features,masked)
    prior=np.bincount(yt,minlength=k)/len(yt);majority=float(np.mean(np.asarray(ye)==prior.argmax()))
    lexical=None
    if all('prefix_ids' in r for r in records):
        # Train-only backed-off count model, conditional on one of the six candidates.
        big=defaultdict(Counter);tri=defaultdict(Counter)
        for i in train:
            a,b=records[i]['prefix_ids'];big[b][y[i]]+=1;tri[a,b][y[i]]+=1
        probs=[]
        for i in test:
            a,b=records[i]['prefix_ids'];counts=tri[a,b] or big[b]
            p=np.array([counts[j]+1 for j in range(k)],dtype=np.float32);probs.append(np.log(p/p.sum()))
        lexical=metrics(torch.from_numpy(np.stack(probs)),ye)
    out=dict(frame_sha256={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in streams.items()},lexical=lexical,file=path.name,seed=s['seed'],ticks=len(ticks),n_train=len(train),n_test=len(test),graphs=graphs,results=results,majority=majority,base_identical=True,frozen_graph=True,seconds=time.perf_counter()-start)
    print(path.name,{k:(round(v['recognition']['temporal']['test']['accuracy'],3),round(v['next_token']['temporal']['test']['accuracy'],3)) for k,v in results.items()},{k:v['test_sem_events'] for k,v in graphs.items()},flush=True);return out

def task(job):return run(*job)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pattern',default='continuous06_*_center_fast_gain.npz');p.add_argument('--powers',type=float,nargs='+',default=[1.,.5,.25]);p.add_argument('--output',default='pilot_07.json');p.add_argument('--workers',type=int,default=3);a=p.parse_args();paths=sorted((ROOT/'results').glob(a.pattern));assert paths
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(task,[(p,a.powers) for p in paths]))
    (ROOT/'results'/a.output).write_text(json.dumps({'runs':r},indent=2,allow_nan=False))
