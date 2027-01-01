"""Actual stock local comparator label audit for Y508, no source/answer features."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features,unpack,boolpair,STAT,PYR,DEN
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,unpack as tonic_unpack,BASE
NEUTRAL=tuple(range(28071,28100,2));TRAINED=tuple(range(28101,28130,2))
REFUSALS=('old_fit_refused','new_event_refused','FIT_solver_refused','FIT_native_refused','failed')
def req(c,why):
 if not c:raise ValueError(why)
def label(f):
 sp=unpack(f['spikes']);src=unpack(f['source']);req(sp.shape==(2,1,128),'native spike geometry');return [bool(z in f['active'] and (sp[z]>0).any() and (src==z).any()) for z in range(2)]
def load(path):
 raw=Path(path).read_bytes();d=json.loads(raw);seed=d['seed'];regime='neutral' if seed in NEUTRAL else 'trained';ids=NEUTRAL if regime=='neutral' else TRAINED;req(seed in ids and d['regime']==regime,'fixed regime owner');idx=ids.index(seed);cohort='fit' if idx<6 else 'cal' if idx<9 else 'held';req(d['cohort']==cohort,'explicit cohort');status=d['status'];req(status=='complete' or status in REFUSALS,'terminal native archive')
 meta=dict(owner=seed,regime=regime,cohort=cohort,status=status,archive_sha=sha256(raw).hexdigest(),physical_ticks=d['physical_ticks'],admitted=False)
 if status!='complete':return dict(meta,rows=[],episodes=[])
 req(d['admitted'] and tuple(d['stat_names'])==STAT and tuple(d['pyr_names'])==PYR and tuple(d['dendrite_names'])==DEN,'actual capture schema')
 if regime=='trained':
  req(len(d['episodes'])==3 and len(d['teaching_frames'])==40,'D-rest episodes/teaching');hist=[label(f) for f in d['teaching_frames'][-8:]];req(hist==d['rest_history'],'actual teaching history')
  final=d['fit'].get('joint_candidate',d['fit'].get('candidate'));req(final and final['fit'] and final['rollback_exact'] and final['report']['registered_vocab_count']==50257 and len(final['report']['rows'])==4 and all(r['completed_correct'] and r['learned_eos'] for r in final['report']['rows']),'native protected FIT admission')
 else:
  req(len(d['episodes'])==1 and len(d['warmup'])==8,'neutral episode/warmup');hist=[label(f) for f in d['warmup']]
 allrows=[];eps=[];valid=unknown=pre_refr_match=subset=0;stock=reach=0
 for i,ep in enumerate(d['episodes']):
  req(ep['history']==hist and (regime=='neutral' or ep['rollback_exact'] and ep['start']==d['D_clock']),'actual reset and history');n=120 if regime=='neutral' else 64;req(len(ep['rows'])==n,'captured episode length');hh=[list(v) for v in hist];rows=[]
  for j,r in enumerate(ep['rows']):
   pre=r['pre'];f=r['frame'];tick=f['tick'];req(tick==ep['start'][0]+j+1 and pre['clock']==[tick-1,tick-1] and pre['history']==hh[-8:] and pre['slot']==j%8,'exact before/current episode clock/history');ev=label(f);req(ev==r['targets'] and boolpair(r['targets']),'actual stock event');hh.append(ev)
   for z in range(2):
    l=r['local'][z];reach_label=None;local_valid=False;refr_match=None;sub=None;cost=None
    if l is not None:
     req(l['tick']==[tick,tick] and l['chem']['tick']==tick and np.all(unpack(l['inputs']['args'][3])==BASE) and np.all(unpack(l['actual_tonic'])==BASE),'actual stock tonic/no intervention')
     pr=unpack(pre['pyr_raw'][z]['refr']).reshape(-1);cr=unpack(l['current_refr']).reshape(-1);refr_match=bool(np.array_equal(pr,cr));req(refr_match==l['refr_matches_pre'],'actual pre/current refractory relation');pre_refr_match+=int(refr_match)
     p=l['plan'];
     if p is not None:
      verify(p);req(p['chem']==l['chem'] and p['tick']==tick and p['zone']==z and p['spent_before_units']==0,'hypothetical current local plan identity')
      ag=unpack(l['actual_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(l['actual_theta_eff']).reshape(-1).astype('f4');actual_s=unpack(l['actual_s']).reshape(-1)>0;g=tonic_unpack(p['gap']);s=tonic_unpack(p['stock_spike']);e=tonic_unpack(p['eligible']);local_valid=bool(np.array_equal(ag,g) and np.array_equal(actual_s,s));req(local_valid==l['comparator_valid'],'actual stock clone/current exact comparator')
      sub=bool(np.all(~e|(pr<=0)));req(sub==l['eligible_subset_pre_refr'],'pre eligible necessary control');subset+=int(sub)
      if local_valid:
       reach_label=bool(p['status']=='active_planned' and p['extra_units']>0);cost=p['extra_units'] if reach_label else None;valid+=1;req(not (reach_label and np.any(actual_s)),'reach only stock-zero')
    req(reach_label==r['reachable'][z],'independent reachability label');unknown+=int(reach_label is None);stock+=int(ev[z]);reach+=int(reach_label is True)
    q=pre_features(pre,z);q['pre_refr_any']=bool(np.any(unpack(pre['pyr_raw'][z]['refr'])<=0));rows.append(dict(episode=i,tick=tick,pre_tick=tick-1,history_end=tick-1,column=z,event=ev[z],stock_event=ev[z],reachable=reach_label,union=(bool(ev[z] or reach_label) if reach_label is not None else (True if ev[z] else None)),reach_cost_units=cost,local_valid=local_valid,refr_match=refr_match,eligible_subset=sub,pre=q))
  eps.append(dict(owner=f'{seed}:{i}',episode=i,cohort=cohort,rows=rows));allrows.extend(rows)
 if regime=='neutral':req(d['physical_ticks']==128+(20 if d['trained'] else 0),'neutral actual physical tick count')
 else:req(d['physical_ticks']==40+sum(v['report']['physical_ticks'] for v in d['fit'].values())+192,'D-rest actual physical count')
 return dict(meta,admitted=True,rows=allrows,episodes=eps,labels=dict(stock=stock,reachable=reach,valid=valid,unknown=unknown,pre_refr_match=pre_refr_match,eligible_subset=subset))

def target_panel(p,target):
 req(target in ('stock_event','reachable','union'),'explicit target head')
 # Unknown current local comparator rows are not invented as negatives. Keep
 # them in original panel denominator; model only observed valid labels.
 rr=[dict(r,event=r[target]) for r in p['rows'] if r[target] is not None];return dict(owner=p['owner'],cohort=p['cohort'],rows=rr)
