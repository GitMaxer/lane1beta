"""Equal physical history budget, equal ordered sensory exposures, different
placement of native no-token zero-input ticks. Measures natural susceptibility
without changing thresholds, chemistry, weights or current read depth.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,cmp,metrics
from reachable_scan import fork as bound_fork
from ladder_scan import fork as ladder_fork,check
SCHEDULES=('early_mass','interleaved','late_mass')
ARMS=('typed','fixed','fixed_sham','fixed_joint','fixed_joint_sham','ladder_joint','ladder_joint_sham')

def sequence(n,mode):
    if n<=0:raise ValueError('positive n')
    if mode=='early_mass':return [1]*n+[0]*n
    if mode=='late_mass':return [0]*n+[1]*n
    if mode=='interleaved':return [1,0]*n
    raise ValueError('mode')

def idle(q):
    before=int(q.chemistry.tick);old=q.life.training_active;q.life.training_active=False
    try:out=q.life.tick(q,torch.zeros(64,dtype=torch.float32),token_event=False,hippocampal_learning_override=False)
    finally:q.life.training_active=old
    frames=tuple(out.zone_event_frames);tick=int(q.chemistry.tick)
    if tick!=before+1 or tick!=int(q.moe_cortex.global_clock_tick) or len(frames)!=1 or int(frames[0].tick_id)!=tick:raise RuntimeError('not one actual idle physical clock')
    t=q.life.last_tick;return dict(spike_count=int(torch.count_nonzero(frames[0].spikes_by_zone)),observed_load=list(map(float,t['load_observed'])))

def run(seed,root,columns=2,neurons=32,quick=False):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);out=[];total=0
    try:
      for n in ((4,) if quick else (32,96)):
        for mode in SCHEDULES:
          with q.evaluation_context(strict_content=True):
            history=sequence(n,mode);i=0;hsp=0;hload=0.;dose=0.
            for s in history:
              if s:
                k=FIT[i%len(FIT)];row=_actual_tick(q,src,k,'stock');i+=1;dose+=float(torch.linalg.vector_norm(src.sensory(k))**2)
              else:row=idle(q)
              hsp+=row['spike_count'];hload+=float(np.mean(row['observed_load']));total+=1
            if i!=n or int(q.chemistry.tick)!=2*n:raise RuntimeError('history source or clock mismatch')
            anchor=phase_digest(q);cases=[];results=[]
            hist=dict(ticks=2*n,stimuli=n,idles=n,sensory_squared_dose=dose,total_spikes=hsp,mean_normalized_load=hload/(2*n),atp_mean=float(q.chemistry.zone_atp.mean()),ado_mean=float(q.chemistry.zone_ado.mean()),chemistry_phase=q.chemistry.phase)
            for k in HELD:
                arms={'typed':bound_fork(q,src,k,'typed',seed,anchor,w)}
                for m in ARMS[1:]:arms[m]=ladder_fork(q,src,k,m,seed,anchor,w)
                total+=len(arms);bs=[dict(zone=z,open=int(b['open'].sum()),up=int(b['up'].sum()),down=int(b['down'].sum())) for z,b in arms['typed']['reach'].items()]
                comparisons={m:check(arms[m],arms[m+'_sham'],arms['typed']) for m in ('fixed','fixed_joint','ladder_joint')}
                cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},bounds=bs,comparisons=comparisons))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS};b1,b2=cases[i]['typed']['reach'],cases[j]['typed']['reach'];
                if set(b1)!=set(b2) or any(not v['same_sensory'] or not v['same_route'] or v['counts']['positive_matched']!=v['counts']['common_slots'] for v in p.values()):raise RuntimeError('same cue role match')
                union=sum(int(((b1[z]['up']|b1[z]['down'])|(b2[z]['up']|b2[z]['down'])).sum()) for z in b1)
                pairs.append(dict(pair=[i,j],arms=p,unique_reachable_cells=union,base_equal=p['typed']['counts']['whole_spike_changed']==0))
            out.append(dict(n=n,schedule=mode,history=hist,cases=results,role_pairs=pairs));print('history',seed,columns,neurons,n,mode,'reach',sum(p['unique_reachable_cells']>=2 for p in pairs),[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
          if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history exact rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,actual_ticks=total,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w,panels=out)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
