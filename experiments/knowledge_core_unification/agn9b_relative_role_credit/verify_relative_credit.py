"""Verify actual scalar panels and disjoint qualification, not raw traces."""
import json,sys,math
from native_relative_credit import qualify
def verify(d):
 assert d['version']=='AGN-relative-v1' and d['rollback'] and not d['quick'] and d['admitted_updates']==0
 ps=d['phase_panels'];assert len(ps)==12
 assert d['actual_ticks']==sum(p['ticks'] for p in ps)
 assert d['realized_margin_slots']==sum(p['predictor_slots'] for p in ps)
 assert d['max_realized_margin_error']==max(p['max_realized_margin_error'] for p in ps)<2e-4
 for p in ps:assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
 assert d['checks']['common_noise_slots']==d['checks']['background_mask_equal']
 out=[]
 for i,s in enumerate(d['stages']):
  fit,cal,con,held=ps[4*i:4*i+4];q=qualify(cal,con,held)
  assert all(q[k]==s[k] for k in q)
  assert all(math.isclose(x,s['matched_norm'],abs_tol=1e-9) for x in s['norms_after'])
  assert math.isclose(s['matched_norm'],min(s['norms_before']),abs_tol=1e-12)
  for k,ev in s['evidence'].items():
   if k=='linear':continue
   for x in ev:
    assert (0<=x['missing_eligible']<=x['missing'] and x['missing_eligible']<=x['inverse_eligible']) if k=='endpoint' else (0<=x['role_eligible']<=x['role_witness']+x['peer_witness']+x['cross_phase'])
    assert 0<=x['rank']<=x['before']+1e-12 and 0<=x['full']<=x['before']+1e-12
    assert 0<=x['norm']<=.4*min(1.,x['readiness']/.25)+1e-8
    if x['norm']>1e-12:assert x['accepted']>0 and x['rank']<x['before']
  if s['matched_norm']<1e-12:assert not s['qualified']
  j=s['joint_feasibility'];assert j['counts']['templates']==len(j['templates'])<=j['limit']
  assert j['counts']['excluded']==sum(t['excluded'] for t in j['templates'])
  for t in j['templates']:
   if t['excluded'] and t['reason']=='dual lower bound':assert t['lower']>.5+1e-7
   if t['outer_witness']:assert not t['excluded'] and t['violation']<=1e-7


  for v in s['coverage'].values():
   for a in v.values():assert a['total']==sum(a['zone_total']) and a['nonzero']==sum(a['zone_nonzero']) and 0<=a['nonzero']<=a['total']
  out.append({k:s[k] for k in ('stage','joint_feasibility','evidence','matched_norm','coverage','picked','confirmed','qualified','cal_gates','confirm_gates')})
 return dict(seed=d['seed'],device=d['device'],actual_ticks=d['actual_ticks'],receipt_verified=True,admitted_updates=0,stages=out)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
