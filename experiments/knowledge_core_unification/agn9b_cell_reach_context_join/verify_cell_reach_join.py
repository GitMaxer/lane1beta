import json,sys,math
from cell_reach_join import ARMS
def verify(d,prior):
 assert d['version']=='AGN-cell-reach-join-v1' and d['rollback'] and d['admitted_updates']==0
 assert len(d['stages'])==len(prior['panels'])==3 and d['seed']==prior['seed']
 assert d['actual_ticks']==prior['actual_ticks']==sum(x['fit_replay']+x['diagnostic'] for x in d['stages'])
 for s,p in zip(d['stages'],prior['panels'],strict=True):
  assert s['stage']==p['stage'] and s['cal_metrics']==p['cal_metrics']
  assert math.isclose(s['matched_norm'],p['matched_norm'],abs_tol=1e-12)
  assert s['diagnostic']==p['diagnostic']==s['history']+28*s['rows'] and s['fit_replay']==p['fit_replay']
  assert s['max_margin_error']<2e-4
  b=s['stats']['sister'];assert all(b[k]==p['sister'][k] for k in ('missing','certified','possible'))
  assert b['context_conflict']+b['context_compatible']==b['possible']
  for arm in (*ARMS,'shared_open_vs_shared','shared_shuffled_open_vs_shared'):
   r=s['stats'][arm];assert 0<=r['targets']<=b['possible']
   if not arm.endswith('_vs_shared'):assert r['targets']==b['possible']
   assert 0<=r['conductance_changed']<=r['targets']
   assert r['margin_toward']+r['margin_away']+r['margin_equal']==r['open']<=r['targets']
   assert 0<=r['corrected']<=r['targets']
   assert r['corrected_context_compatible']+r['corrected_context_conflict']==r['corrected']
 return {**d,'receipt_verified':True,'exact_prior_cal_parity':True}
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1])),json.load(open(sys.argv[2]))),indent=2,allow_nan=False))
