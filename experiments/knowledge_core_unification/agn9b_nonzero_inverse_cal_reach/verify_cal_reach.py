"""Verify actual diagnostic tick accounting and conservative envelope counts."""
import json,sys
def verify(d):
 assert d['version']=='AGN-cal-reach-v1' and d['rollback'] and d['admitted_updates']==0
 assert len(d['panels'])==3 and d['actual_ticks']==sum(p['fit_replay']+p['diagnostic'] for p in d['panels'])
 for p in d['panels']:
  assert p['diagnostic']==p['history']+4*7*p['rows'] and p['max_margin_error']<2e-4
  v=p['sister'];assert 0<=v['possible']<=v['certified']<=v['missing']
 s=d['stats'];assert s['endpoint_calls']*7==sum(p['predictor_slots'] for p in d['panels'])
 for k,v in s['all'].items():assert v==sum(x[k] for x in s['phase'].values())
 for x in [s['all'],*s['phase'].values()]:
  assert 0<=x['possible']<=x['valid']<=x['monotonic_open']<=x['open']<=x['cells']
  assert x['unresolved']+x['monotonic_open']==x['open']
  assert x['rise']+x['fall']==x['possible']
  assert 0<=x['both']<=min(x['rise'],x['fall'])
 return dict(seed=d['seed'],device=d['device'],actual_ticks=d['actual_ticks'],panels=d['panels'],stats=s,receipt_verified=True)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
