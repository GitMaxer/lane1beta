"""Small public summary from the exact audited complete P94 native logs."""
import argparse,json,statistics
from pathlib import Path
from collections import Counter
def summarize(r):
 out=dict(scope=r['scope'],gate=r.get('gate'),completed=r.get('completed'),incomplete=r.get('incomplete',[]),mode={})
 for o in r['owners']:
  mode=o['mode'];x=out['mode'][mode]=dict(pair_mid=o['mid']['summary'],pair_final=o['final']['summary'],teacher_phase1={k:v for k,v in o['teacher_phase1'].items()if k not in ('pairs','delta_ratios')},teacher_phase1_delta_ratio_median=statistics.median(o['teacher_phase1']['delta_ratios'])if o['teacher_phase1']['delta_ratios'] else None,owners=[])
  for z in o['owners']:
   q=dict(initial=z['initial'],flip=z['flip'],teacher_physical_ticks=z['teacher_physical_ticks'],teacher_native_event_writes=z['teacher_native_event_writes'],teacher_dendritic_updates=z['teacher_dendritic_updates'],trace_registrations=z['trace_registrations'],trace_status=z['trace_status'],teacher_actual_delta_norm_sum=sum(k['actual_delta_norm_sum']for k in z['teacher'].values()),teacher_position_ticks=sum(k['physical_ticks']for k in z['teacher'].values()),teacher_credit_ticks=sum(k['native_credit_ticks']for k in z['teacher'].values()),held_ticks=z['held_ticks'],mid_exact=z['mid_exact'],old_all_wrappers_exact=z['old_both_wrappers_final_exact'],old_mid_wrapper_exact=z['old_mid_wrapper_final_exact'],old_lost=z['old_lost'],new_exact=z['new_exact'],final_exact=z['final_exact'],negative={k:dict(ids=v['ids'],finish=v['finish'],first_event=v['first_event'])for k,v in z['negative'].items()})
   x['owners'].append(q)
  if any(p['stop']['phase1_relative_receipt']for p in o['final']['pairs'].values()):
   for block in ('mid','final'):
    q=[p[arm]['phase1_relative_receipt']for p in o[block]['pairs'].values()for arm in ('stop','continuation')if p[arm]['phase1_relative_receipt'] and 'previous_raw_cosine'in p[arm]['phase1_relative_receipt']]
    x[block+'_actual_phase1_cosine']=dict(n=len(q),median_raw=statistics.median(v['previous_raw_cosine']for v in q),median_bound=statistics.median(v['previous_bound_cosine']for v in q))
 out['comparisons']=[]
 for c in r.get('comparisons',[]):
  z=dict(mode=c['mode'],flip=c['flip'],teacher={k:v for k,v in c['teacher'].items()if k!='dose'})
  for b in ('mid','final','negative'):z[b]={k:v for k,v in c[b].items()if k!='cases'}
  out['comparisons'].append(z)
 out['first_teacher_mechanism']=[dict(flip=x['flip'],scope=x['scope'],comparisons=x['comparisons'])for x in r.get('first_teacher_mechanism',[])]
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(summarize(json.loads(a.audit.read_text())),sort_keys=True,indent=2,allow_nan=False)+'\n')
