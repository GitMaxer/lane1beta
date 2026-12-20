"""Verify paired input history and replay; exercise the queue on recorded phases.
Threshold .55 is a post-hoc sensitivity control, not a deployed calibration.
"""
from pathlib import Path
import json
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.adaptive_runtime import Engram
from ziwago.scco.sleep_review import SleepReview,ReviewPolicy
from ziwago.scco.functional_credit import cold_consolidate
from replay_integration_06 import CFG,wiring
from run_credit_08 import replay
ROOT=Path(__file__).resolve().parent

def scout(summary):
    m=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=11,level2=1,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25,hierarchy=False),stream_ids=('org',),start_tick=1)
    for r in summary['graph'][0]:
        assert r['level']==0
        k=tuple(r['pair']);m.banks[0]['contacts'][0][k]=Engram(r['slot'],k,r['weight'],r['stability'],r['utility'])
    return m

def phases(ticks,events):
    # request_sleep is after its recorded tick; natural transitions occur
    # inside advance at the recorded tick, before cortical processing.
    p=np.full(len(ticks),'awake',dtype='<U5')
    for e in events:
        if e['event']=='transition':p[ticks>=e['tick']+(e['provenance']=='requested')]=e['to']
    return p

def analyze():
    torch.set_num_threads(1);out=[]
    for seed in (1559,1667):
        with np.load(ROOT/'results'/f'sleep10_{seed}_quiet.npz',allow_pickle=False) as a,np.load(ROOT/'results'/f'sleep10_{seed}_nrem.npz',allow_pickle=False) as b:
            ma,mb=(json.loads(z['metadata'].item()) for z in (a,b));n=ma['summary']['train_end']
            assert n==mb['summary']['train_end'];assert all(np.array_equal(a[k][:n],b[k][:n]) for k in ('ticks','spikes','zone_state','host','frames'));assert ma['records'][:48]==mb['records'][:48];assert ma['summary']['graph']==mb['summary']['graph']
            for mode,z,mdata in [('quiet',a,ma),('nrem',b,mb)]:
                s=mdata['summary'];m=scout(s);net,_=cold_consolidate(m,s['slots']);t=z['ticks'];ch=z['zone_state'];sp=z['spikes'];f=replay(net,sp,ch,t);assert np.array_equal(f,z['frames']);p=phases(t,s['transitions']);start=s['train_end'];end=s['rest_end'];assert np.array_equal(p[start:end],z['phases'][start:end])
                rel=(ch[:,:,0]/(1+(ch[:,:,1]/.35)**2)).mean(1);load=ch[:,:,2].mean(1);mask=(p=='nrem')&(t>start)&(t<=end)
                reviews={}
                for threshold in (.65,.55):
                    q=SleepReview(m,ReviewPolicy(min_release=threshold));first=None;result=None
                    for j in range(start,end):
                        q.observe_host(int(t[j]),str(p[j]),float(rel[j]))
                        if first is None and p[j]=='nrem' and rel[j]>=threshold:
                            first=int(t[j]);result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
                    if first is None:result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
                    path=ROOT/'results'/f'review10_{seed}_{mode}_{int(threshold*100)}.json';q.save(path);assert SleepReview.load(m,path).state()==q.state()
                    reviews[str(threshold)]={'first_eligible_tick':first,'result':result,'state':q.state()}
                test_records=mdata['records'][48:];awake_windows=sum(bool((p[r['begin']:r['end']]=='awake').all()) for r in test_records)
                out.append(dict(seed=seed,mode=mode,paired_prefix_exact=True,replay_frames=len(f),max_nrem_release=float(rel[mask].max()) if mask.any() else None,nrem_ticks_over_065=int((mask&(rel>=.65)).sum()),nrem_ticks_over_055=int((mask&(rel>=.55)).sum()),rest_load_mean=float(load[start:end].mean()),rest_load_p95=float(np.quantile(load[start:end],.95)),rest_load_over_01=int((load[start:end]>.1).sum()),rest_spikes=int(sp[start:end].sum()),test_awake_ticks=int((p[end:]=='awake').sum()),test_fully_awake_windows=awake_windows,test_windows=len(test_records),reviews=reviews))
    return {'runs':out,'warning':'Post-hoc sensitivity .55, not validated. Queues consume recorded host phase/chemical observations offline; no sleep callback or real host load accounting.'}
if __name__=='__main__':
    r=analyze();(ROOT/'results/review_10.json').write_text(json.dumps(r,indent=2,allow_nan=False));
    for s in r['runs']:print(s['seed'],s['mode'],s['max_nrem_release'],s['rest_load_mean'],s['test_fully_awake_windows'],[(k,v['result']['status'],v['state']['pending'],v['state']['selected']) for k,v in s['reviews'].items()])
