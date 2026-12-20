"""Verify paired interventions and offline review gate on actual observed phases."""
from pathlib import Path
import json
import numpy as np
import torch
from analyze_sleep_10 import scout,phases
from ziwago.scco.sleep_review import SleepReview,ReviewPolicy
from ziwago.scco.functional_credit import cold_consolidate
from run_credit_08 import replay
ROOT=Path(__file__).resolve().parent

def analyze():
    torch.set_num_threads(1);out=[]
    raw=json.loads((ROOT/'results/metabolic_11.json').read_text())['runs']
    for r in raw:
        seed,mode=r['seed'],r['mode']
        with np.load(ROOT/'results'/f'metabolic11_{seed}_{mode}.npz',allow_pickle=False) as z, np.load(ROOT/'results'/f'sleep10_{seed}_nrem.npz',allow_pickle=False) as old:
            n=r['train_end'];end=r['rest_end'];mdata=json.loads(z['metadata'].item());old_data=json.loads(old['metadata'].item());keys=('ticks','spikes','zone_state','host','frames');assert all(np.array_equal(z[k][:n],old[k][:n]) for k in keys);assert r['graph']==old_data['summary']['graph'];assert mdata['records'][:48]==old_data['records'][:48]
            if mode=='off': assert all(np.array_equal(z[k][:end],old[k][:end]) for k in keys)
            m=scout(r);net,_=cold_consolidate(m,r['slots']);t=z['ticks'];ch=z['zone_state'];sp=z['spikes'];f=replay(net,sp,ch,t);assert np.array_equal(f,z['frames']);p=phases(t,r['transitions']);assert np.array_equal(p[n:end],z['phases'][n:end]);rel=(ch[:,:,0]/(1+(ch[:,:,1]/.35)**2)).mean(1);mask=(p=='nrem')&(t>n)&(t<=end)
            q=SleepReview(m,ReviewPolicy());first=None;result=None
            for j in range(n,end):
                q.observe_host(int(t[j]),str(p[j]),float(rel[j]))
                if first is None and p[j]=='nrem' and rel[j]>=q.policy.min_release:
                    first=int(t[j]);result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
            if first is None:result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
            test_records=mdata['records'][48:];awake_windows=sum(bool((p[x['begin']:x['end']]=='awake').all()) for x in test_records)
            out.append(dict(seed=seed,mode=mode,paired_prefix_exact=True,replay_frames=len(f),max_nrem_release=float(rel[mask].max()) if mask.any() else None,nrem_ticks_over_065=int((mask&(rel>=.65)).sum()),test_fully_awake_windows=awake_windows,test_windows=len(test_records),review={'first_eligible_tick':first,'result':result,'state':q.state()}))
    return {'runs':out,'warning':'Offline review on historical chemistry, not a live NREM callback or measured replay energy.'}
if __name__=='__main__':
    r=analyze();(ROOT/'results/review_11.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    for x in r['runs']:print(x['seed'],x['mode'],x['max_nrem_release'],x['test_fully_awake_windows'],x['review']['result']['status'],flush=True)
