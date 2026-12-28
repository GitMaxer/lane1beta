"""Recompute native A gate and actual B availability outcomes without treating eventlessness as wrong committed tokens."""
import argparse,collections,statistics,json,gzip
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args()
def read(path):
 with (gzip.open(path,'rt')if str(path).endswith('.gz')else open(path))as f:return [json.loads(l)for l in f]
def evaluate(r):
 out={}
 for group in ('all','A_train','A_heldout','B_train','B_heldout'):
  cases=[x for x in r['rows']if group=='all'or group==x['family']+'_'+x['split']]
  if not cases:continue
  rows=[]
  for x in cases:
   assert x['native_surface_verified']
   ranks=x['full_rank'];first=ranks[0]if ranks else None;active=bool(first and first['eventful'])
   frames=[f for w in x['actual_physical_windows']for f in w['frames']]
   c=[f['tick']for f in frames if f['cortical_spikes']>0];z=[f['tick']for f in frames if f['zonal_events']is not None and f['zonal_events']>0]
   rows.append({'case_id':x['case_id'],'exact_eos':x['exact_eos'],'first_correct':x['first_correct'],'first_eventful':active,
    'immediate_eos':x['immediate_eos'],'eventless':bool(x['eventless_decisions']),'decision_ids':x['decision_ids'],'first_rank':first['rank']if active else None,
    'first_margin':first['margin']if active else None,'first_cortical_tick':min(c)if c else None,'first_zonal_tick':min(z)if z else None,
    'actual_physical_ticks':x['physical_ticks']})
  active=[x for x in rows if x['first_eventful']]
  out[group]={'cases':len(rows),'exact':sum(x['exact_eos']for x in rows),'first_available':len(active),'first_correct':sum(x['first_correct']for x in rows),
    'eventful_incorrect':sum(not x['exact_eos']for x in active),'eventless_first':len(rows)-len(active),'immediate_eos':sum(x['immediate_eos']for x in rows),
    'any_eventless':sum(x['eventless']for x in rows),'physical_ticks':sum(x['actual_physical_ticks']for x in rows),
    'mean_rank_eventful':statistics.mean(x['first_rank']for x in active)if active else None,'mean_target_margin_eventful':statistics.mean(x['first_margin']for x in active)if active else None,'rows':rows}
 return out
out=[]
for file in a.inputs:
 rs=read(file)
 if not rs:continue
 start=rs[0];seed=start['seed'];summary={'seed':seed,'status':rs[-1]['status']if rs[-1]['stage']=='summary'else 'partial','stage_counts':dict(collections.Counter(r['stage']for r in rs)),
   'initial':start['initial'],'preregister':start['preregister'],'physical_training':[],'quiet':[],'availability':[],'free':{},'A_gate':None}
 for r in rs:
  if r['stage']=='train':
   learn=r['actual_learning'];scored=[x for x in learn if x['metrics'].get('loss_status')=='scored']
   summary['physical_training'].append({'phase':r['label'],'wave':r['wave'],'declared_target_positions':r['declared_target_positions'],'actual_physical_ticks':r['physical_ticks'],
     'actual_update_calls':len(learn),'actual_updates':sum(x['actual_updated']for x in learn),'actual_scored':len(scored),
     'actual_teacher_rank1':sum(x['metrics'].get('predicted_before_update')==x['target']for x in scored),
     'EOS_argmax':sum(x['metrics'].get('predicted_before_update')==50256 for x in scored),'actual_scored_decoder_frames':sum(len(x['frames'])for x in scored),
     'durable_W_changed':r['before']['durable']['W']!=r['after']['durable']['W'],'phase_after':r['after']['phase']})
  elif r['stage']=='quiet':
   assert r['after']['clock']-r['before']['clock']==r['actual_ticks']
   summary['quiet'].append({'label':r['label'],'durable_exact':r['durable_exact'],'actual_ticks':r['actual_ticks'],'phase':r['after']['phase'],'mean_zone_ado_before':statistics.mean(r['before']['zone_ado']),'mean_zone_ado_after':statistics.mean(r['after']['zone_ado'])})
  elif r['stage']=='availability_selection':
   assert r['chosen_quiet']==(2 if r['quiet2_first_available']>r['quiet0_first_available']else 0)
   summary['availability'].append(r)
  elif r['stage']=='free':
   assert r['exact_restore'];summary['free'][r['label']]=evaluate(r)
  elif r['stage']=='A_gate':
   summary['A_gate']=r
  elif r['stage']=='summary':summary['actual_terminal']=r
 out.append(summary)
print(json.dumps({'actual_seeds':out},indent=2))
