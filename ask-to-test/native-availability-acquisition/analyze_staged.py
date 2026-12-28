"""Recompute native A gate and actual B availability outcomes without treating eventlessness as wrong committed tokens."""
import argparse,collections,statistics,json,gzip
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--first',type=Path);a=p.parse_args()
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

all_rows=[read(p)for p in a.inputs]
all_rows=[r for r in all_rows if r]
by={}
for rs in all_rows:
 start=rs[0];seed=start['seed'];st= 'A'if start['stage']=='start'else 'B'if start['stage']=='restored_A'else f"Bq{start['quiet']}"
 assert st not in by.setdefault(seed,{});by[seed][st]=rs
old=read(a.first)if a.first else None
out=[]
for seed,stages in sorted(by.items()):
 whole=[r for rows in stages.values()for r in rows];one={'seed':seed,'phases':{},'repeat_comparison':None}
 lookup={}
 for st,rs in stages.items():
  one['phases'][st]={'terminal':rs[-1]if rs[-1]['stage']=='summary'else {'status':'partial'},'training':[],
    'availability':[r for r in rs if r['stage']=='availability_selection'],'quiet':[{'label':r['label'],'durable_exact':r['durable_exact'],'ticks':r['actual_ticks'],'mean_local_ado_before':statistics.mean(r['before']['zone_ado']),'mean_local_ado_after':statistics.mean(r['after']['zone_ado'])}for r in rs if r['stage']=='quiet'],'free':{}}
  for r in rs:
   if r['stage']=='train':
    l=r['actual_learning'];scored=[x for x in l if x['metrics'].get('loss_status')=='scored']
    one['phases'][st]['training'].append({'family':r['family'],'wave':r['wave'],'actual_ticks':r['physical_ticks'],'scored':len(scored),'updates':sum(x['actual_updated']for x in l),'target_rank1_teacher':sum(x['target']==x['metrics'].get('predicted_before_update')for x in scored),'actual_scored_frames':sum(len(x['frames'])for x in scored)})
   if r['stage']=='free':
    one['phases'][st]['free'][r['label']]=evaluate(r);lookup[r['label']]=r
  if st=='A':
   one['A_gate']=next((r for r in rs if r['stage']=='A_gate'),None)
   finalA=next((r for r in rs if r['stage']=='free' and r['label']=='native-A-final'),None)
   if finalA:
    train_seq={tuple(x['feature_sha256']for x in r['full_rank'])for r in finalA['rows']if r['split']=='train' and r['full_rank']}
    one['A_heldout_feature_aliases']=[{'case_id':r['case_id'],'exact_sequence_alias_to_train':tuple(x['feature_sha256']for x in r['full_rank'])in train_seq}for r in finalA['rows']if r['split']=='heldout']
 if 'A'in stages and stages['A'][-1].get('status')=='A_gate_accepted_saved_disposable_owner' and 'B'in stages:
  assert stages['A'][-1]['owner']==stages['B'][0]['owner']
  one['exact_A_staged_restore']=True
 if 'B'in stages and stages['B'][-1].get('status')=='B_native_saved_availability_selected':
  one['exact_B_staged_restore']={}
  for k in ('Bq0','Bq2'):
   if k in stages:
    assert stages[k][0]['owner']==stages['B'][-1]['postB']
    one['exact_B_staged_restore'][k]=True
 if 'B-selected-release-off'in lookup and 'B-selected-release-on'in lookup:
  off,on=lookup['B-selected-release-off'],lookup['B-selected-release-on'];assert off['owner']==on['owner'] and off['exact_restore'] and on['exact_restore']
  q=stages['B'][-1]['chosen_postB_quiet'];same=lookup[f'B-quiet{q}-all']
  assert same['owner']==on['owner'] and same['rows']==on['rows']
  pairs=list(zip(on['rows'],off['rows'],strict=True));assert all(x['case_id']==y['case_id']for x,y in pairs)
  m=[y['full_rank'][0]['margin']-x['full_rank'][0]['margin']for x,y in pairs if x['full_rank']and y['full_rank']and x['full_rank'][0]['eventful']and y['full_rank'][0]['eventful']]
  one['release_pair']={'quiet':q,'same_exact_owner':True,'release_on_original_row_receipts_equal':True,'same_actual_decision_sequences':sum(x['decision_ids']==y['decision_ids']for x,y in pairs),'same_first_feature_sha':sum(x['full_rank']and y['full_rank']and x['full_rank'][0]['feature_sha256']==y['full_rank'][0]['feature_sha256']for x,y in pairs),'eventful_first_margin_delta_off_minus_on':{'min':min(m),'max':max(m),'mean':statistics.mean(m)}if m else None,'off':evaluate(off),'on':evaluate(on)}
 if old and old[0]['seed']==seed:
  counts=collections.Counter()
  for x in old:
   if x['stage']=='free'and x['label']in lookup:
    y=lookup[x['label']];counts['actual_free_panels_compared']+=1;counts['actual_free_rows_compared']+=len(x['rows'])
    assert x['rows']==y['rows'] and x['owner']['durable']==y['owner']['durable'], x['label']
    counts['actual_free_rows_exact']+=len(x['rows'])
   elif x['stage']=='train':
    y=next((r for r in whole if r['stage']=='train'and r['family']==x['family']and r['wave']==x['wave']),None)
    if y:
     assert x['actual_learning']==y['actual_learning'] and x['before']['durable']==y['before']['durable']and x['after']['durable']==y['after']['durable']and x['physical_ticks']==y['physical_ticks']
     counts['actual_training_waves_exact']+=1;counts['actual_training_credit_receipts_exact']+=len(x['actual_learning'])
  one['repeat_comparison']=counts
 out.append(one)
print(json.dumps({'actual_seeds':out},indent=2))
