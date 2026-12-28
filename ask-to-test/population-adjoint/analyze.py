"""Recompute native audit metrics and paired owner/draw checks from compressed raw receipts."""
import collections,gzip,json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
out={}
for seed in (71,83):
 pair={}
 for law in ('stock','corrected'):
  path=ROOT/f'native-seed{seed}-{law}.jsonl.gz'
  if not path.exists():continue
  with gzip.open(path,'rt')as f:rows=[json.loads(l)for l in f]
  stages={r['stage']:r for r in rows if r['stage']!='actual_local_credit'};cr=[r for r in rows if r['stage']=='actual_local_credit'];res={}
  for method in ('stock','corrected'):
   res[method]={}
   for name in ('activity','encoder','temporal'):
    vals=[r[method][name] for r in cr];res[method][name]={'max_abs':max((v['max_abs']for v in vals),default=None),'max_directional_abs':max((v['directional_abs']for v in vals),default=None),'max_relative_l2':max((v['l2']/max(v['oracle_l2'],1e-30) for v in vals),default=None)}
  native=stages.get('after_native_B',{}).get('rows',[]);counts={}
  for fam in 'AB':
   rr=[r for r in native if r['family']==fam];counts[fam]={'n':len(rr),'exact':sum(r['decision_ids']==[r['target'],50256] for r in rr),'first_correct':sum(r['decision_ids'][:1]==[r['target']] for r in rr),'immediate_eos':sum(r['decision_ids']==[50256] for r in rr),'target_rank_first_median':statistics.median(r['full_rank'][0]['rank'] for r in rr) if rr else None}
  pair[law]={'status':stages.get('summary',{}).get('status','partial'),'audited_count':len(cr),'coordinate_counts':{k:sum(r['stock'][k]['coordinate_count']for r in cr) for k in ('activity','encoder','temporal')},'features_max_abs':max((r['features_max_abs']for r in cr),default=None),'population_norm_range':[min(r['meta']['population_norm']for r in cr),max(r['meta']['population_norm']for r in cr)]if cr else None,'errors':res,'native_free':counts,'summary':stages.get('summary'),'initial':stages['start']['initial'],'A_fit_sha':stages.get('sphere_A_fit',{}).get('W_sha'),'pre_native_B':stages.get('native_B_train',{}).get('before'),'post_native_B':stages.get('native_B_train',{}).get('after'),'training_receipt':stages.get('native_B_train',{}).get('training_receipt'),'physical_ticks':stages.get('native_B_train',{}).get('physical_ticks'),'actual_frame_shas':[r['frame_sha']for r in cr],'credit_shas':[r['credit_sha']for r in cr],'draws':stages.get('actual_training_rng',{}).get('rows')}
 if not pair:continue
 if len(pair)==2:
  a,b=pair['stock'],pair['corrected'];d={'initial_equal':a['initial']==b['initial'],'A_fit_SHA_equal':a['A_fit_sha']==b['A_fit_sha'],'pre_B_equal':a['pre_native_B']==b['pre_native_B'],'physical_ticks_equal':a['physical_ticks']==b['physical_ticks'],'frame_matches':sum(x==y for x,y in zip(a['actual_frame_shas'],b['actual_frame_shas'])),'first_frame_equal':bool(a['actual_frame_shas'] and b['actual_frame_shas'] and a['actual_frame_shas'][0]==b['actual_frame_shas'][0]),'credit_matches':sum(x==y for x,y in zip(a['credit_shas'],b['credit_shas'])),'post_numeric_components_equal':{k:a['post_native_B'][k]==b['post_native_B'][k] for k in a['post_native_B']}if a['post_native_B'] and b['post_native_B']else None}
  if a['draws'] is not None and b['draws'] is not None:
   aa={tuple(r['key']):r for r in a['draws']};bb={tuple(r['key']):r for r in b['draws']};keys=aa.keys()&bb.keys();ov=[k for k in keys if k[2]=='ou_standard_normal'];bv=[k for k in keys if k[2]=='basal_bernoulli'];d['draw_audit']={'stock_calls':len(aa),'corrected_calls':len(bb),'matched_addresses':len(keys),'stock_only':len(aa.keys()-bb.keys()),'corrected_only':len(bb.keys()-aa.keys()),'uniform_equal':sum(aa[k]['uniform_sha']==bb[k]['uniform_sha'] for k in bv),'matched_basal':len(bv),'basal_result_equal':sum(aa[k]['result_sha']==bb[k]['result_sha']for k in bv),'prob_equal':sum(aa[k]['prob_sha']==bb[k]['prob_sha']for k in bv),'ou_equal':sum(aa[k]['value_sha']==bb[k]['value_sha'] for k in ov),'matched_ou':len(ov),'shadow_mapping_all_exact':all(r.get('shadow_matches_count')==r.get('value_count') and r.get('shadow_post_state_exact') for r in [*aa.values(),*bb.values()] if r['key'][2]=='basal_bernoulli')}
  pair['paired']=d
 for law in ('stock','corrected'):
  if law in pair:pair[law].pop('draws',None)
 out[str(seed)]=pair
print(json.dumps(out,indent=2,sort_keys=True))
