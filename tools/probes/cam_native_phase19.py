"""Actual native CA3 sleep/SWR with chronological and coverage/need scheduling.

Synthetic caller-attested episode traces, not living-organism physical ticks.
Same resident bank and native sleep gate; only chosen window/priority changes.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus,_episode_chronology,_provenance_adjacent,_chronology_key,_chronology_conflicts
from ziwago.research.cam_chronological_replay import ReplayPolicy,chronological_replay_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

ARMS=('native','chronological','balanced','utility')
FAMILIES=6;STEPS=4;WIDTH=64;CYCLES=12;BATCH=4

def fixture(seed,order):
    rng=np.random.default_rng(seed);patterns=[]
    for f in range(FAMILIES):
        trail=[]
        for i in range(STEPS):
            x=torch.zeros(WIDTH);x[rng.choice(WIDTH,8,replace=False)]=1;trail.append(x)
        patterns.append(trail)
    if len({data_sha256(x) for trail in patterns for x in trail})!=FAMILIES*STEPS:raise RuntimeError('Duplicate fixture source')
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=WIDTH,n_replay_batch=BATCH),seed=seed)
    schedule=[(f,i) for i in range(STEPS) for f in range(FAMILIES)] if order=='interleaved' else [(f,i) for f in range(FAMILIES) for i in range(STEPS)]
    source=data_sha256(patterns)
    for f,i in schedule:
        ec=torch.zeros(8);ec[0]=(f+1)/FAMILIES;ec[1]=(i+1)/STEPS
        chronology=dict(source_sha256=source,trajectory_id=f'fixture-train-{f}',step=i,tick=i*FAMILIES+f,previous_tick=(i-1)*FAMILIES+f if i else None)
        err=(4.,2.,.8,.4,.16,.08)[f]*(1.+.05*i)
        if not h.store_episode(ec,torch.ones(16),patterns[f][i],err,.10,chronology=chronology):raise RuntimeError('Native fixture episode store failed')
    # Explicit fixture cohorts; native alternates these via its own sampler.
    h.episode_epochs[:]=[1 if f<3 else 0 for f,i in schedule]
    if len(h.episodes)!=FAMILIES*STEPS or bool(torch.count_nonzero(h.w_ca3_seq)):raise RuntimeError('Invalid native fixture origin')
    pairs=[]
    for f in range(FAMILIES):
        for i in range(STEPS-1):
            x=patterns[f][i];y=patterns[f][i+1]
            noisy=x.clone();on=np.flatnonzero(x.numpy()>0);off=np.flatnonzero(x.numpy()==0)
            noisy[rng.choice(on,2,replace=False)]=0;noisy[rng.choice(off,2,replace=False)]=1
            pairs.append((f,i,x,noisy,y))
    return h,patterns,schedule,pairs

def score(h,pairs):
    result=[]
    for f,i,x,noisy,y in pairs:
        row=dict(family=f,step=i)
        for label,q in [('clean',x),('noisy',noisy)]:
            p=h.ca3_predict_next(q)
            tp=int(((p>0)&(y>0)).sum());fp=int(((p>0)&(y==0)).sum());fn=int(((p==0)&(y>0)).sum())
            row[label]=dict(true_positive=tp,false_positive=fp,false_negative=fn,exact=bool(torch.equal(p,y)),
                bit_correct=int((p==y).sum()),f1=float(2*tp/max(1,2*tp+fp+fn)))
        result.append(row)
    return result

def run_arm(seed,order,arm):
    h,patterns,schedule,pairs=fixture(seed,order)
    bank=data_sha256(h.episodes);weights=data_sha256([h.w_ca3,h.w_ca3_assoc]);tick=h.tick_n
    before=score(h,pairs);records=[_episode_chronology(e) for e in h.episodes];counts=Counter(_chronology_key(c) for c in records if c);conflicts=_chronology_conflicts(records)
    context=nullcontext([]) if arm=='native' else chronological_replay_trial(h,ReplayPolicy(arm),disposable=True)
    windows=[];visits=Counter();edges=Counter();receivers=[]
    def observer(ec,gain):receivers.append(dict(ec_sha256=data_sha256(ec),gain=float(gain)))
    with context as scope:
        # Exercise true gate closure first. No native replay/write callbacks.
        pre=data_sha256(h.w_ca3_seq);low=h.sleep_cycle(cortical_write=observer,adenosine=0.,ach=.1,rem=False,transition_policy='provenance_only')
        assert not low['swr_gate_open'] and not receivers and data_sha256(h.w_ca3_seq)==pre
        for j in range(CYCLES):
            report={};start=len(receivers);before_w=h.w_ca3_seq.clone()
            out=h.sleep_cycle(cortical_write=observer,adenosine=1.,ach=.1,rem=False,direction='auto',
                transition_policy='provenance_only',transition_report=report)
            ids=out['replayed'];sign=1 if out['replay_direction']=='forward' else -1
            good=[]
            for a,b in zip(ids,ids[1:]):
                if _provenance_adjacent(records[a],records[b],sign,counts,conflicts):
                    earlier,later=(a,b) if sign==1 else (b,a);edge=(schedule[earlier],schedule[later]);edges[edge]+=1;good.append([earlier,later])
            for i in ids:visits[schedule[i]]+=1
            if len(receivers)-start!=len(ids) or not out['swr_gate_open'] or report['accepted']!=len(good):
                raise RuntimeError('Native SWR provenance or callback mismatch')
            # Independently reapply only actual attested forward transitions
            # in the observed replay order, exactly the native sequence rule.
            ref=before_w
            for earlier,later in good:
                c0=h.episodes[earlier][2].mean(0);c1=h.episodes[later][2].mean(0)
                dw=torch.outer(c1,c0)/max(1.,float(c1.sum()));dw.fill_diagonal_(0.)
                ref=(ref+.03*dw).clamp(-1.,1.)
            if not torch.equal(ref,h.w_ca3_seq):raise RuntimeError('Actual native sequence update did not match proved edges')
            windows.append(dict(cycle=j,indices=ids,dir=sign,report=report,proved_edges=good,
                receiver_receipts=receivers[start:],sequence_delta_norm=float((h.w_ca3_seq-before_w).norm()),actual_sequence_update_exact=True))
        if arm!='native' and len(scope)!=CYCLES:raise RuntimeError('Incomplete scoped replay receipt')
    if data_sha256(h.episodes)!=bank or data_sha256([h.w_ca3,h.w_ca3_assoc])!=weights or h.tick_n!=tick:
        raise RuntimeError('Native replay unexpectedly changed episode bank, other CA3 weights or physical tick')
    after=score(h,pairs)
    return dict(seed=seed,order=order,arm=arm,source_sha256=runtime_source_sha256(),bank_sha256=bank,
        schedule=schedule,chronology=records,before=before,after=after,windows=windows,scoped_selection=scope,
        gate_closed_verified=True,unique_episodes=len(visits),unique_edges=len(edges),visits=[dict(family=f,step=i,count=visits[(f,i)]) for f,i in schedule],
        edges=[dict(family=f,step=i,count=edges[((f,i),(f,i+1))]) for f in range(FAMILIES) for i in range(STEPS-1)],
        actual_replay_episode_count=sum(len(w['indices']) for w in windows),actual_proven_transitions=sum(w['report']['accepted'] for w in windows),
        physical_tick_delta=h.tick_n-tick,sequence_norm=float(h.w_ca3_seq.norm()),other_weights_unchanged=True,release_permitted=False)

def aggregate(rows):
    out={}
    for order in ('interleaved','contiguous'):
        out[order]={}
        for arm in ARMS:
            r=[x for x in rows if x['order']==order and x['arm']==arm]
            q=dict(episodes=sum(x['actual_replay_episode_count'] for x in r),proven_transitions=sum(x['actual_proven_transitions'] for x in r),
                unique_edges=[x['unique_edges'] for x in r],rare_edge_counts=[sum(e['count'] for e in x['edges'] if e['family']>=4) for x in r])
            for kind in ('clean','noisy'):
                q[kind]={when:dict(mean_f1=float(np.mean([p[kind]['f1'] for x in r for p in x[when]])),
                       exact=sum(p[kind]['exact'] for x in r for p in x[when]),rare_mean_f1=float(np.mean([p[kind]['f1'] for x in r for p in x[when] if p['family']>=4])))
                       for when in ('before','after')}
            out[order][arm]=q
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or a.out.is_symlink():p.error('Unused report path')
    rows=[run_arm(seed,order,arm) for order in ('interleaved','contiguous') for seed in (17,31,53) for arm in ARMS]
    for order in ('interleaved','contiguous'):
        for seed in (17,31,53):
            r=[x for x in rows if x['seed']==seed and x['order']==order]
            assert len({x['bank_sha256'] for x in r})==1 and len({x['actual_replay_episode_count'] for x in r})==1
    s=aggregate(rows);print(json.dumps(s,indent=2),flush=True)
    with a.out.open('x') as out:json.dump(dict(status='ACTUAL_NATIVE_SWR_SYNTHETIC_PROVENANCE_NOT_ACCEPTED',source_sha256=runtime_source_sha256(),fixtures=rows,aggregate=s,release_permitted=False,G3_tested=False),out,indent=2,allow_nan=False)
if __name__=='__main__':main()
