"""Portable compact Y575 native aggregate; no raw output/weights."""
import json,sys,hashlib
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
SEEDS=(28461,28463,28467)
def run(root):
 owners=[]
 for s in SEEDS:
  p=root/f'{s}.json';b=p.read_bytes();d=json.loads(b);a=json.loads((root/f'{s}.audit.recheck.json').read_text());assert a['raw_sha']==hashlib.sha256(b).hexdigest() and a['seed']==s
  assert d['physical_ticks']==a['physical_ticks'] and d['speech_attempts']==a['speech_attempts'];o=dict(a)
  o['initial_A_gate']=d.get('A_gate',{}).get('qualified',False);o['old_at_B_gate']=d.get('old_at_B',{}).get('qualified',False);o['fit_gate']=d.get('fit_gate',False);o['B_rest_rollback_exact']=d.get('B_rest_rollback_exact',False)
  o['solves']=sum('solver' in r for r in d['rounds']);o['unique_actual_fit_rows']=len(d['observations']);o['actual_fit_corrective_content']=sum(v['corrective'] and not v['corrective_eos'] for v in d['observations']);o['actual_fit_corrective_eos']=sum(v['corrective_eos'] for v in d['observations']);o['actual_fit_first_earned_eos']=sum(v['earned_eos'] for v in d['observations'])
  ref=[d['before_B_refusal']] if 'before_B_refusal' in d else [];ref+=d.get('extension',{}).get('refusals',[])
  assert all(r['refused'] and r['zero_physical_ticks'] and r['owner_rollback_exact'] for r in ref);o['zero_tick_route_refusals']=len(ref)
  o['chart_preservation']=all(d.get('extension',{}).get(k,False) for k in ('old_code_exact','old_latent_exact','fixed_context_bytes_exact','same_actual_A_pole_mixed_bytes_exact'))
  if d['status']=='complete':
   assert o['unique_actual_fit_rows']==o['actual_fit_lineage_rows'] and o['fit_gate'] and o['B_rest_rollback_exact'] and o['chart_preservation'];o['qualified_held']=o['represented_sham_mask']['equal'] and not o.get('qualification_refused')
  else:o['qualified_held']=False
  owners.append(o)
 def arms():
  out={}
  for k in ('A','B','C','S'):
   arr=[o['held'][k] for o in owners if k in o['held']]
   out[k]={q:sum(v[q] for v in arr) for q in ('attempts','completed','old','new','earned_eos')}
  return out
 totals={k:sum(o[k] for o in owners) for k in ('physical_ticks','training_ticks','speech_attempts','score_rows','unreported_ticks','unreported_attempts','solves','unique_actual_fit_rows','actual_fit_corrective_content','actual_fit_corrective_eos','actual_fit_first_earned_eos','zero_tick_route_refusals')}
 totals['speculative_ticks']=0;totals['held']=arms();totals['planned_held_per_arm']=12;totals['qualified_owners']=sum(o['qualified_held'] for o in owners);totals['initial_A_completed']=sum(o['fit'].get('A_before_append',{}).get('completed',0) for o in owners);totals['B_stock_fit_completed']=sum(o['fit'].get('B_stock',{}).get('completed',0) for o in owners);totals['final_fit_completed']=sum(next((v['completed'] for k,v in reversed(list(o['fit'].items())) if k.startswith('candidate_')),0) for o in owners)
 out=dict(scope='native lexical chart two-token shared first distinct suffix and natural EOS; no physical HKB sidecar',fixed_seeds=SEEDS,owners=owners,totals=totals,additional_audit_ticks=0,production_activation=False)
 return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
