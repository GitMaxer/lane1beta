"""Independent pre/current trained D-rest episode adapter, no answer features."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features,unpack,boolpair,STAT,PYR,DEN
FIT=(28001,28003,28005,28007,28009,28011);CAL=(28013,28015,28017);HELD=(28019,28021,28023,28025,28027,28029)
REFUSALS=('old_fit_refused','new_event_refused','FIT_solver_refused','FIT_native_refused','failed')
def req(c,why):
 if not c:raise ValueError(why)
def label(f):
 sp=unpack(f['spikes']);src=unpack(f['source']);req(sp.shape==(2,1,128),'native spike shape');return [bool(z in f['active'] and (sp[z]>0).any() and (src==z).any()) for z in range(2)]
def load(path):
 raw=Path(path).read_bytes();d=json.loads(raw);seed=d['seed'];req(seed in FIT+CAL+HELD and d['cohort']==('fit' if seed in FIT else 'cal' if seed in CAL else 'held'),'explicit owner cohort')
 status=d['status'];req(status=='complete' or status in REFUSALS,'terminal capture only')
 meta=dict(owner=seed,cohort=d['cohort'],status=status,archive_sha=sha256(raw).hexdigest(),physical_ticks=d['physical_ticks'],admitted=False)
 if status!='complete':
  req(not d.get('admitted',False) or status=='failed','inconsistent FIT refusal');return dict(meta,rows=[],episodes=[])
 req(d['admitted'] and d['trained'] and len(d['episodes'])==3 and tuple(d['stat_names'])==STAT and tuple(d['pyr_names'])==PYR and tuple(d['dendrite_names'])==DEN,'admitted D-rest schema')
 for k in ('D_rest_sha','D_rng_sha','frozen_weight_sha','source_field_sha','chart_sha'):
  req(isinstance(d[k],str) and len(d[k])==64,'D-rest exact pin')
 teaching=d['teaching_frames'];req(len(teaching)==40 and len(d['training'])==2 and [v['phase'] for v in d['training']]==['A','B'],'two actual teaching waves')
 ticks=[v['tick'] for v in teaching];req(ticks==list(range(ticks[0],ticks[0]+40)) and d['D_clock']==[ticks[-1],ticks[-1]],'teaching/rest clock')
 hist=[label(f) for f in teaching[-8:]];req(hist==d['rest_history'],'actual last eight teaching labels')
 final=d['fit'].get('joint_candidate',d['fit'].get('candidate'));req(final and final['fit'] and final['rollback_exact'] and final['report']['registered_vocab_count']==50257 and len(final['report']['rows'])==4 and all(r['completed_correct'] and r['learned_eos'] and r['native_surface_verified'] for r in final['report']['rows']),'native exact complete four FIT admission')
 epout=[];allrows=[]
 for i,ep in enumerate(d['episodes']):
  req(ep['context']==i and ep['rollback_exact'] and ep['start']==d['D_clock'] and ep['history']==hist and len(ep['rows'])==64,'actual independent restored episode')
  hh=[list(v) for v in hist];rows=[]
  for j,r in enumerate(ep['rows']):
   pre=r['pre'];f=r['frame'];tick=f['tick'];req(tick==d['D_clock'][0]+j+1 and pre['clock']==[tick-1,tick-1] and pre['history']==hh[-8:] and pre['context']==i and pre['slot']==j%8,'episode/session pre/current clock and actual past history')
   y=label(f);req(y==r['targets'] and boolpair(r['targets']),'actual own spike+Mesh target');hh.append(y)
   for z in range(2):rows.append(dict(episode=i,tick=tick,pre_tick=tick-1,history_end=tick-1,column=z,event=y[z],pre=pre_features(pre,z)))
  epout.append(dict(owner=f'{seed}:{i}',episode=i,cohort=d['cohort'],rows=rows));allrows.extend(rows)
 req(d['physical_ticks']==40+sum(r['report']['physical_ticks'] for r in d['fit'].values())+192,'physical counts include actual FIT/three episodes')
 return dict(meta,admitted=True,rows=allrows,episodes=epout,D_rest_sha=d['D_rest_sha'],source_field_sha=d['source_field_sha'])
