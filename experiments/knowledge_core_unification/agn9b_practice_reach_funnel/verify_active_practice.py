"""Verify actual scalar panels and disjoint qualification, not raw traces."""
import json,sys,math
from native_active_practice import qualify
from active_practice import choose,report
def verify(d):
 assert d['version']=='AGN-active-practice-v1' and d['rollback'] and not d['quick'] and d['admitted_updates']==0
 ps=d['phase_panels'];assert len(ps)==21
 assert d['actual_ticks']==sum(p['ticks'] for p in ps)
 assert d['realized_margin_slots']==sum(p['predictor_slots'] for p in ps)
 assert d['max_realized_margin_error']==max(p['max_realized_margin_error'] for p in ps)<2e-4
 for p in ps:assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
 assert d['checks']['common_noise_slots']==d['checks']['background_mask_equal']
 out=[]
 for i,s in enumerate(d['stages']):
  fit,a,f,r,cal,con,held=ps[7*i:7*i+7];q=qualify(cal,con,held)
  assert a['ticks']==f['ticks']==r['ticks'] and len(set(s['practice_budget'].values()))==1
  ev={int(k):{tuple(t[:3]):t[3] for t in x} for k,x in s['scout_witness'].items()}
  assert report(ev)==s['scout'] and {k:list(v) for k,v in choose(ev,3,d['seed']+100*i).items()}==s['choices']
  assert all(sorted(set(x))==x and x[-1]==max(int(y) for y in s['scout']) for x in s['choices'].values())
  assert all(q[k]==s[k] for k in q)
  assert all(math.isclose(x,s['matched_norm'],abs_tol=1e-9) for x in s['norms_after'])
  for v in s['coverage'].values():
   for a in v.values():assert a['total']==sum(a['zone_total']) and a['nonzero']==sum(a['zone_nonzero']) and 0<=a['nonzero']<=a['total']
  out.append({k:s[k] for k in ('stage','scout','choices','practice_budget','practice_receipts','matched_norm','coverage','picked','confirmed','qualified','cal_gates','confirm_gates')})
 return dict(seed=d['seed'],device=d['device'],actual_ticks=d['actual_ticks'],receipt_verified=True,admitted_updates=0,stages=out)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
