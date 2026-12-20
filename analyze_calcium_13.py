"""Paired prefix/replay audit, phase-wise measured costs, and offline review gate."""
from pathlib import Path
import json
import numpy as np
import torch
from analyze_sleep_10 import scout,phases
from ziwago.scco.sleep_review import SleepReview,ReviewPolicy
from ziwago.scco.functional_credit import cold_consolidate
from run_credit_08 import replay
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'

def analyze():
    torch.set_num_threads(1);out=[]
    runs=json.loads((R/'calcium_13.json').read_text())['runs']
    for r in runs:
        seed,mode=r['seed'],r['mode']
        with np.load(R/f'calcium13_{seed}_{mode}.npz',allow_pickle=False) as z, np.load(R/f'calcium13_{seed}_phase.npz',allow_pickle=False) as old:
            n=r['train_end'];end=r['rest_end'];mdata=json.loads(z['metadata'].item());old_data=json.loads(old['metadata'].item());keys=('ticks','spikes','zone_state','host','frames');assert all(np.array_equal(z[k][:n],old[k][:n]) for k in keys);assert r['graph']==old_data['summary']['graph'];assert mdata['records'][:48]==old_data['records'][:48]
            m=scout(r);net,_=cold_consolidate(m,r['slots']);t=z['ticks'];ch=z['zone_state'];sp=z['spikes'];f=replay(net,sp,ch,t);assert np.array_equal(f,z['frames']);p=phases(t,r['transitions']);assert np.array_equal(p[n:end],z['phases'][n:end]);rel=(ch[:,:,0]/(1+(ch[:,:,1]/.35)**2)).mean(1);mask=(p=='nrem')&(t>n)&(t<=end)
            q=SleepReview(m,ReviewPolicy());first=None;result=None
            for j in range(n,end):
                q.observe_host(int(t[j]),str(p[j]),float(rel[j]))
                if first is None and p[j]=='nrem' and rel[j]>=q.policy.min_release:
                    first=int(t[j]);result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
            if first is None:result=q.review(m,sp[:n],ch[:n],t[:n],mdata['records'][:48],32,6,4,l2=10.)
            test_records=mdata['records'][48:];awake_windows=sum(bool((p[x['begin']:x['end']]=='awake').all()) for x in test_records)
            # Effective load applied by physiology on tick k uses spikes/currents/calcium from k-1.
            # Decompose it into measured raw load and calcium, not simulated energy units.
            raw=ch[n:end,:,2].mean(1);eff=z['components'][:,5];spike=sp[n-1:end-1].sum(axis=(1,2))/(3*64*.05);calcium=eff-raw;pump=np.r_[0.,z['components'][:-1,9]];other=raw-spike-pump
            assert np.min(other)>-1e-5 and np.min(calcium)>-1e-5
            phase_stats={}
            for name in ('nrem','rem','awake'):
                ix=p[n:end]==name
                if ix.any():phase_stats[name]=dict(ticks=int(ix.sum()),mean_effective_load=float(eff[ix].mean()),spike_load=float(spike[ix].mean()),calcium_load=float(calcium[ix].mean()),other_raw_load=float(other[ix].mean()),pump_load=float(pump[ix].mean()),mean_release=float(rel[n:end][ix].mean()))
            out.append(dict(seed=seed,mode=mode,paired_prefix_exact=True,replay_frames=len(f),max_nrem_release=float(rel[mask].max()) if mask.any() else None,nrem_ticks_over_065=int((mask&(rel>=.65)).sum()),test_fully_awake_windows=awake_windows,test_windows=len(test_records),phase_stats=phase_stats,load_breakdown=dict(spike=float(spike.mean()),calcium=float(calcium.mean()),other=float(other.mean()),pump=float(pump.mean())),review={'first_eligible_tick':first,'result':result,'state':q.state()}))
    return {'runs':out,'warning':'Offline review on historical chemistry, not a live NREM callback or measured replay energy.'}
if __name__=='__main__':
    r=analyze();(R/'review_13.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    raw=json.loads((R/'calcium_13.json').read_text())['runs'];summary={'host_ticks':sum(x['ticks'] for x in raw),'exact_replay_frames':sum(x['replay_frames'] for x in r['runs']),'paired_prefix_exact':all(x['paired_prefix_exact'] for x in r['runs']),'modes':{}}
    mean=lambda seq:float(np.mean(seq))
    for mode in ('phase','calcium','calcium_costly'):
        a=[x for x in raw if x['mode']==mode];b=[x for x in r['runs'] if x['mode']==mode]
        summary['modes'][mode]=dict(wake=sum(x['awake_at_boundary'] for x in a),after_release=mean([x['after']['release'] for x in a]),after_atp=mean([x['after']['atp'] for x in a]),after_ado=mean([x['after']['ado'] for x in a]),mean_effective_load=mean([x['component_means'][5] for x in a]),spikes=sum(x['rest_zone_spikes'] for x in a),max_nrem_release=max(x['max_nrem_release'] for x in b),review_attempts=sum(x['review']['state']['attempts'] for x in b),review_selected=sum(len(x['review']['state']['selected']) for x in b),rest_ticks=[x['rest_end']-x['train_end'] for x in a],mean_ca=mean([x['component_means'][4] for x in a]),mean_removed=mean([x['component_means'][10] for x in a]),pending=sum(len(x['review']['state']['pending']) for x in b),test_fully_awake_windows=sum(x['test_fully_awake_windows'] for x in b),base_accuracy=mean([x['metrics']['base']['accuracy'] for x in a if x['metrics'] is not None]) if any(x['metrics'] for x in a) else None,sem_accuracy=mean([x['metrics']['sem']['accuracy'] for x in a if x['metrics'] is not None]) if any(x['metrics'] for x in a) else None,load_breakdown={k:mean([x['load_breakdown'][k] for x in b]) for k in ('spike','calcium','other','pump')},phase_load={p:mean([x['phase_stats'][p]['mean_effective_load'] for x in b]) for p in ('nrem','rem')})
    (R/'summary_13.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
