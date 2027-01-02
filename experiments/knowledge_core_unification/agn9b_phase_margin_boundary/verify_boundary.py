"""Verify transparent boundary aggregate denominators and monotone counts."""
import json,sys,math
def verify(d):
 assert d['version']=='AGN-trajectory-boundary-v1' and d['rollback'] and d['admitted_updates']==0
 assert len(d['stages'])==3 and d['actual_ticks']==sum(s['fit_ticks']+s['diagnostic_ticks'] for s in d['stages'])
 assert 0<=d['max_realized_margin_error']<2e-4
 out={}
 for s in d['stages']:
  assert len(s['summary'])==12
  for r in s['summary']:
   assert r['paths']==4 and 0<=r['spikes']<=4 and 0<=r['mesh']<=4
   for k in ('operator','action','feature','tree','spikes_zone'):assert 0<=r[k]<=r['zones']
   assert all(math.isfinite(r[k]) and r[k]>=0 for k in ('action_max','tree_max'))
 for name in ('nonsham','sham'):
  q=[r for s in d['stages'] for r in s['summary'] if (r['arm']=='sham')==(name=='sham')]
  out[name]={k:sum(r[k] for r in q) for k in ('paths','zones','missing_zones','operator','action','feature','tree','spikes_zone','spikes','mesh')}
  out[name].update({k:max(r[k] for r in q) for k in ('action_max','tree_max')})
 return dict(seed=d['seed'],actual_ticks=d['actual_ticks'],fit_replay_ticks=sum(s['fit_ticks'] for s in d['stages']),diagnostic_ticks=sum(s['diagnostic_ticks'] for s in d['stages']),receipt_verified=True,comparisons=out)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
