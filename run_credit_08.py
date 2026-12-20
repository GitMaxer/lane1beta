"""Functional SEM cold selection: causal prefix receipts and held-out comparisons."""
from pathlib import Path
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.functional_credit import PredictionLedger,choose,score,cold_consolidate
from ziwago.scco.memory_checkpoint import save_memory,configuration
from ziwago.scco.language_probe import metrics
from collections import Counter,defaultdict
from replay_integration_06 import CFG,wiring,act
ROOT=Path(__file__).resolve().parent

def replay(net,sp,chem,ticks,learn_until=0):
    return np.stack([net.step(x[:,None,:],act(t,c),stream_ids=('org',),learn=j<learn_until).activity[0].copy() for j,(x,c,t) in enumerate(zip(sp,chem,ticks))])

def receipts(frames,records,ticks,classes,*,last=False):
    ledger=PredictionLedger(frames.shape[1],classes,capacity=len(records))
    for i,r in enumerate(records):
        a,b,e=r['begin'],r['prefix_end'],r['end'];assert 0<=a<b<e<=len(frames)
        ledger.commit(i,int(ticks[b-1]),frames[b-1:b] if last else frames[a:b]);ledger.resolve(i,int(ticks[e-1]),int(r['target']))
    return list(ledger.receipts)

def experiment(scout,sp,chem,ticks,records,classes,discovery_end,fit_end,val_end,budget,*,last=False,l2=.1,seed=0,kind='motif'):
    replay(scout,sp[:discovery_end],chem[:discovery_end],ticks[:discovery_end],discovery_end)
    candidates=[c.slot for c in scout.banks[0]['contacts'][0].values()];allnet,allmap=cold_consolidate(scout,candidates);assert all(k==v for k,v in allmap.items())
    val_tick=records[val_end-1]['end'];bank_frames=replay(allnet,sp[:val_tick],chem[:val_tick],ticks[:val_tick]);history=receipts(bank_frames,records[:val_end],ticks[:val_tick],classes,last=last)
    fit=history[:fit_end];val=history[fit_end:];assert all(r.outcome_tick<ticks[val_tick] for r in history)
    result=choose(fit,val,scout.base_width,candidates,budget,classes,l2=l2)
    usage={c:sum(int(r.frames[:,c].sum()) for r in history) for c in candidates};frequency=sorted(candidates,key=lambda c:(-usage[c],c))[:budget]
    rng=np.random.default_rng(seed+51);shuffled=[]
    for group in (fit,val):shuffled.append([replace(r,target=int(y)) for r,y in zip(group,rng.permutation([r.target for r in group]))])
    shuffled_result=choose(*shuffled,scout.base_width,candidates,budget,classes,l2=l2)
    selections={'fixed':[],'frequency':frequency,'functional':result['selected'],'shuffled_credit':shuffled_result['selected'],'all_candidates':candidates}
    # All selection decisions fixed before test frames are consumed.
    full,_=cold_consolidate(scout,candidates);fullframes=replay(full,sp,chem,ticks);assert np.array_equal(fullframes[:val_tick],bank_frames)
    outputs={};base=scout.base_width
    for name,slots in selections.items():
        net,mapping=cold_consolidate(scout,slots);digest=net.graph_digest();f=replay(net,sp,chem,ticks);assert net.graph_digest()==digest and np.array_equal(f[:,:base],fullframes[:,:base])
        for old,new in mapping.items():assert np.array_equal(f[:,new],fullframes[:,old]),(name,old,new)
        used=list(range(base))+list(mapping.values());rows=receipts(f,records,ticks,classes,last=last)
        m=score(rows[:val_end],rows[val_end:],used,classes,l2=l2)
        outputs[name]=dict(metrics=m,slots=slots,mapping=mapping,graph=net.graph(),digest=digest,exact_projection=True,test_events=int(f[records[val_end]['begin']:,base:].sum()))
        if name=='functional' and kind=='corpus':
            save_memory(net,ROOT/'results'/f'credit08_memory_{seed}.json')
            (ROOT/'results'/f'credit08_config_{seed}.json').write_text(json.dumps(configuration(net),indent=2))
    return dict(seed=seed,kind=kind,candidate_graph=scout.graph(),usage=usage,selection=result,shuffled_selection=shuffled_result,results=outputs,ticks=len(ticks),fit=fit_end,validation=val_end-fit_end,test=len(records)-val_end,discovery_ticks=discovery_end,graph_budget=budget,physical_projection_exact=True)

def motif(seed,noise=False):
    rng=np.random.default_rng(seed);a,b,c,d,e,u,v,other=map(int,rng.permutation(8));cfg=Config(zones=2,sources_per_zone=8,populations=17,refractory_ticks=0)
    net=AdaptiveMesh(cfg,[Edge(i,i,3.) for i in range(8)],adaptive=AdaptiveConfig(level1=8,level2=1,window1=5,candidate_limit=64,selection='predictive',sketch_bins=128,min_lift=.12,sem_release_power=.25,hierarchy=False),stream_ids=('org',),start_tick=1)
    sp=[];records=[]
    def tick(ids=()):
        x=np.zeros((2,8),dtype=np.uint8);x[0,list(ids)]=1;sp.append(x)
    for phase,n in enumerate([80,80,100]):
        for y in rng.permutation([0]*(n//2)+[1]*(n//2)):
            start=len(sp);target=int(rng.integers(2)) if noise else int(y)
            tick([a if y==0 else b,d,e]);gap=int(rng.choice([1,2,3])) if phase==2 else 2
            for _ in range(gap-1):tick()
            tick([c]);boundary=len(sp)
            for _ in range(7):tick()
            tick([u if target==0 else v]);end=len(sp)
            for _ in range(7):tick()
            records.append(dict(begin=start,prefix_end=boundary,end=end,target=target))
    ticks=np.arange(1,len(sp)+1);chem=np.broadcast_to(np.array([[.8,.25,0],[.8,.25,0]]),(len(sp),2,3)).copy()
    r=experiment(net,np.stack(sp),chem,ticks,records,2,records[79]['end'],80,160,1,last=True,seed=seed,kind='noise' if noise else 'motif');r['useful_pairs']=[[a,c],[b,c]];return r

def corpus(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=[dict(r,prefix_end=r['end']-s['dwell']) for r in m['records']];sp=z['spikes'];chem=z['zone_state'];ticks=z['ticks']
    n=sum(r['phase']=='train' for r in records);cut=n*2//3;assert all(r['phase']=='train' for r in records[:n]);assert set(r['target'] for r in records[:cut])==set(range(6))
    net=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=11,level2=1,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25,hierarchy=False),stream_ids=('org',),start_tick=1)
    r=experiment(net,sp,chem,ticks,records,6,records[cut-1]['end'],cut,n,4,l2=10.,seed=s['seed'],kind='corpus')
    big=defaultdict(Counter);tri=defaultdict(Counter)
    for row in records[:n]:
        a,b=row['prefix_ids'];big[b][row['target']]+=1;tri[a,b][row['target']]+=1
    logits=[]
    for row in records[n:]:
        a,b=row['prefix_ids'];counts=tri[a,b] or big[b];p=np.array([counts[j]+1 for j in range(6)],dtype=np.float32);logits.append(np.log(p/p.sum()))
    r['lexical']=metrics(torch.from_numpy(np.stack(logits)),[row['target'] for row in records[n:]])
    return r

def job(item):
    kind,arg=item;torch.set_num_threads(1);r=corpus(Path(arg)) if kind=='corpus' else motif(arg,kind=='noise');print(kind,r['seed'],r['selection']['selected'],{k:round(v['metrics']['accuracy'],3) for k,v in r['results'].items()},flush=True);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--corpus-only',action='store_true');p.add_argument('--workers',type=int,default=3);p.add_argument('--pattern',default='continuous08_*.npz');p.add_argument('--output',default='credit_08.json');a=p.parse_args();torch.set_num_threads(1)
    seeds=[13] if a.pilot else [211,313,419,523,631];jobs=([] if a.corpus_only else [(k,s) for k in ('motif','noise') for s in seeds])+[('corpus',str(p)) for p in sorted((ROOT/'results').glob(a.pattern))]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(job,jobs))
    (ROOT/'results'/a.output).write_text(json.dumps({'runs':r},indent=2,allow_nan=False))
