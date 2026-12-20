"""Growth receipts, then separate fit, validation and held-out test. I-25 schedule
for physical streams; external outcome is synthetic task label, not a causal action.
"""
from pathlib import Path
import json,sys
import numpy as np
import torch
from analyze_order_25 import head,predict,order_stream
from ziwago.scco.consequence_genesis import ConsequenceGenesis,Outcome
from ziwago.scco.structural_anchors import compact_order_stream,losses
from replay_integration_06 import act
ROOT=Path(__file__).resolve().parent

def acquire(s,r,t,rec,y,grow,seed):
    n=int(rec[grow-1,1]);ends={int(e)-1:i for i,(_,e) in enumerate(rec[:grow])};rng=np.random.default_rng(seed+99);permuted=rng.permutation(y[:grow]);banks={k:ConsequenceGenesis(s.shape[1],start_tick=int(t[0])) for k in ('guided','receipt_frequency','random','shuffled')}
    for i in range(n):
        for k,b in banks.items():
            b.step(int(t[i]),s[i],r[i]);
            if i in ends:
                j=ends[i];b.commit(j);b.resolve(Outcome(j,int(t[i])+1,int(permuted[j] if k=='shuffled' else y[j])))
    plans={};audit={}
    for k,b in banks.items():plans[k],audit[k]=b.freeze({'receipt_frequency':'frequency','random':'random'}.get(k,'consequence'),seed=seed)
    _,g,_,_=order_stream(s[:n+1],r[:n+1],t[:n+1],n);plans['tick_frequency']=g
    # same cap, same number for matched controls (can be zero). Record raw candidate count too.
    count=len(plans['guided']);plans['receipt_frequency']=plans['receipt_frequency'][:count];plans['random']=plans['random'][:count]
    return plans,audit

def extract(s,r,t,rec,plans):
    idx=np.arange(len(s))[:,None];last=np.maximum.accumulate(np.where(s,idx,-1),axis=0);valid=(last>=0)&(idx-last<=96);q=np.take_along_axis(r,np.maximum(last,0),axis=0);age=idx-last;ends=rec[:,1]-1
    rb=np.stack([valid&(age>=lo)&(age<hi) for lo,hi in ((0,12),(12,36),(36,96))],axis=1)[ends].reshape(len(ends),-1).astype(np.uint8)
    feats={'recency':rb};checks=0
    for k,g in plans.items():
        expected=np.zeros((len(s),2*len(g)),np.uint8)
        for j,(a,b) in enumerate(g):
            ok=valid[:,a]&valid[:,b]&(q[:,a]*q[:,b]>=.18);expected[:,2*j]=ok&(last[:,a]<last[:,b]);expected[:,2*j+1]=ok&(last[:,b]<last[:,a])
        actual,visits=compact_order_stream(s,r,t,g,tuple(range(len(g))));assert np.array_equal(expected,actual);checks+=len(s)
        # constant 12 ports, even if fewer acquired pairs
        z=np.pad(actual[ends],((0,0),(0,12-actual.shape[1])));feats[k]=z;feats['combined_'+k]=np.c_[rb,z]
    return feats,checks

def fit(feats,y,grow,fit_end,val_end):
    heads={k:head(v,y,grow,fit_end) for k,v in feats.items()};val={k:report(v[fit_end:val_end],y[fit_end:val_end],heads[k]) for k,v in feats.items()};base=val['recency'];new=val['combined_guided'];admit=new['nll']<=base['nll']-.02 and new['correct']>=base['correct'];return heads,val,admit

def report(x,y,h):
    l,c=losses(predict(x,h).numpy(),y);return dict(n=len(y),correct=int(c.sum()),nll=float(l.mean()))

def evaluate(s,r,t,rec,y,grow,fit_end,val_end,seed,previous=None,mask=None):
    if previous is None:plans,audit=acquire(s,r,t,rec,y,grow,seed)
    else:plans,audit,heads,val,admit=previous
    feats,checks=extract(s,r,t,rec,plans)
    if previous is None:heads,val,admit=fit(feats,y,grow,fit_end,val_end)
    ids=np.arange(val_end,len(y));ids=ids if mask is None else ids[mask[val_end:]]
    res={k:report(v[ids],y[ids],heads[k]) for k,v in feats.items()} if len(ids) else {};res['fec']=res['combined_guided' if admit else 'recency'] if res else {}
    return dict(graphs=plans,audit=audit,validation=val,fec_admitted=admit,test=res,frame_checks=checks,test_awake=len(ids)),(plans,audit,heads,val,admit)

def controlled(seed,null=False):
    rng=np.random.default_rng(seed);rows=[];rec=[];labels=[]
    # Frequent distractor burst, randomized independent order. One task-specific pair 0,1.
    for j in range(200):
        k=int(rng.integers(2));gap=int(rng.choice([2,10] if j<140 else [20,36,60]));x=np.zeros((gap+20,12),np.uint8);x[1,k]=1;x[1+gap,1-k]=1;x[-1,2]=1
        for i in range(3,12):
            x[rng.integers(2,len(x)-1,size=4),i]=1
        b=len(rows);rows.extend(x);rec.append((b,len(rows)));labels.append(int(rng.integers(2)) if null else k)
    s=np.stack(rows);r=np.ones_like(s,float);t=np.arange(len(s));y=np.array(labels);out,_=evaluate(s,r,t,np.array(rec),y,80,120,140,seed);return dict(seed=seed,null=null,ticks=len(t),**out)

def physical(seed):
    previous=None;out={};prefix=None
    for mode in ('immediate','sleep'):
        with np.load(ROOT/'results'/f'order25_{seed}_{mode}.npz',allow_pickle=False) as d:sp,ch,t,rec,y,awake=[d[k] for k in ('spikes','zone_state','ticks','records','labels','awake')]
        e=int(rec[47,1]);p=(sp[:e],ch[:e],t[:e],rec[:48],y)
        if prefix is None:prefix=tuple(a.copy() for a in p)
        else:assert all(np.array_equal(a,b) for a,b in zip(prefix,p))
        s=sp.reshape(len(sp),-1);r=np.stack([act(ti,zi).release for ti,zi in zip(t,ch)]).repeat(64,axis=1)**.25
        run,previous=evaluate(s,r,t,rec,y,20,40,48,seed,previous,awake);out[mode]=dict(ticks=len(t),**run)
    return dict(seed=seed,historical=seed<9900,branches=out)

def run():
    torch.set_num_threads(1);return dict(controlled=[controlled(s) for s in (3401,3407,3413,3421,3433)],null=[controlled(s,True) for s in (3401,3407,3413,3421,3433)],physical=[physical(s) for s in (9701,9803,9901,10007)])
if __name__=='__main__':
    d=run();p=ROOT/'results'/'genesis_34.json';encoded=json.dumps(d,indent=2,allow_nan=False)
    if '--verify' in sys.argv:assert json.loads(encoded)==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(encoded)
    for k in ('controlled','null'):
        for v in d[k]:print(k,v['seed'],v['graphs']['guided'],v['fec_admitted'],{a:b['correct'] for a,b in v['test'].items()},flush=True)
    for v in d['physical']:
        for k,b in v['branches'].items():print(v['seed'],k,b['graphs']['guided'],b['fec_admitted'],{a:c['correct'] for a,c in b['test'].items()},flush=True)
