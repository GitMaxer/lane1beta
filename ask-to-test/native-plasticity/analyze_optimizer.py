"""Recompute native optimizer study from source-derived raw decision and update receipts."""
import collections,gzip,json,statistics
from pathlib import Path
D=Path(__file__).parent/'optimizer-study';out={}
for seed in (71,83,101):
 pair={}
 for opt in ('sgd','rmsprop','rms-scaled','tangent','anchor-null','random-energy'):
  p=D/f'seed{seed}-{opt}.jsonl.gz'
  if not p.exists():continue
  with gzip.open(p,'rt')as f:rows=list(map(json.loads,f))
  stages={r['stage']:r for r in rows if r['stage']!='actual_update_geometry'};updates=[r for r in rows if r['stage']=='actual_update_geometry'];results={}
  for stage in ('after_A','after_native_B'):
   if stage not in stages:continue
   rr=stages[stage]['rows'];results[stage]={}
   for fam in 'AB':
    famrows=[r for r in rr if r['family']==fam];held=[r for r in famrows if r['split']=='heldout'];ids=[r['decision_ids']for r in famrows];ranks=[r['full_rank'][0]['rank']for r in famrows if r['full_rank'][0]['rank'] is not None]
    results[stage][fam]={'n':len(famrows),'exact':sum(r['decision_ids']==[r['target'],50256] for r in famrows),'heldout_n':len(held),'heldout_exact':sum(r['decision_ids']==[r['target'],50256]for r in held),'immediate_eos':sum(z==[50256]for z in ids),'repetition_to_budget':sum(r['finish_reason']=='token_budget' and len(set(r['decision_ids']))==1 for r in famrows),'first_correct':sum(z[:1]==[r['target']]for z,r in zip(ids,famrows)),'median_rank':statistics.median(ranks)if ranks else None,'decisions':{r['case_id']:r['decision_ids']for r in famrows}}
  trs=stages.get('native_B_train',{});pair[opt]={'status':stages.get('summary',{}).get('status','partial'),'summary':stages.get('summary'),'initial':stages['start']['initial'],'A_fit_W_sha':stages.get('sphere_A_fit',{}).get('W_sha'),'pre_B':trs.get('before'),'post_B':trs.get('after'),'physical_ticks':trs.get('physical_ticks'),'receipt':trs.get('training_receipt'),'geometry':[{k:v for k,v in x.items()if k in ('target','tick_ids','columns','rms_max','task_modulation','reported_update')}for x in updates],'all_col_norm_retraction':stages.get('norm_retraction'),'fixed_A_train_logits':stages.get('fixed_A_train_logits'),'gain_matches':[r for r in rows if r['stage']=='actual_rms_gain_match'],'projection_receipts':[r for r in rows if r['stage']=='actual_projection'],'optimizer_receipt':stages.get('optimizer_receipt'),'results':results}
 if not pair:continue
 if 'sgd'in pair and 'rmsprop'in pair:
  a,b=pair['sgd'],pair['rmsprop'];d={'initial_equal':a['initial']==b['initial'],'A_fit_equal':a['A_fit_W_sha']==b['A_fit_W_sha'],'pre_B_equal':a['pre_B']==b['pre_B'],'ticks_equal':a['physical_ticks']==b['physical_ticks'],'geometry_tick_address_equal':[r['tick_ids'] for r in a['geometry']]==[r['tick_ids']for r in b['geometry']]}
  if a['geometry']and b['geometry']:
   t=str(a['geometry'][0]['target']);assert t==str(b['geometry'][0]['target']);u=a['geometry'][0]['columns'][t];v=b['geometry'][0]['columns'][t];d.update(first_target=t,first_target_sgd_delta=u['delta_norm'],first_target_rms_delta=v['delta_norm'],observed_amplification=v['delta_norm']/max(u['delta_norm'],1e-30),predicted_denominator_gain=1/(v['rms_state']**.5+b['optimizer_receipt']['rms_eps']) if v['rms_state'] is not None and b['optimizer_receipt'] else None)
  pair['paired']=d
 out[str(seed)]=pair
print(json.dumps(out,indent=2,sort_keys=True))
