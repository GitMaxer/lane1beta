"""Verify transparent single-middle-fork scalar denominator."""
import json,sys,math
def verify(d):
 assert d['version']=='AGN-middle-fork-v1' and d['rollback'] and d['admitted_updates']==0
 assert d['actual_ticks']==d['fit_replay_ticks']+d['diagnostic_ticks'] and d['max_realized_margin_error']<2e-4
 assert d['checks']['common_noise_slots']==d['checks']['background_mask_equal']==d['checks']['matched_angle_slots']
 assert len(d['summary'])==5
 for r in d['summary']:
  assert r['paths']==4 and 0<=r['spikes']<=4 and 0<=r['mesh']<=4
  assert 0<=r['open_both']<=r['cells'] and 0<=r['open_sign_changed']<=r['margin_sign_changed']<=r['cells'] and 0<=r['emitted_changed']<=r['cells']
  assert 0<=r['gate_changed']<=r['cells'] and r['max_margin_delta_mv']>=0.
  for k in ('operator','action','tree','feature','spikes_zone'):assert 0<=r[k]<=r['zones']
  if r['open_both']:assert r['min_open_abs_margin_mv'] is not None and r['min_open_abs_margin_mv']>=0.
 return dict(seed=d['seed'],actual_ticks=d['actual_ticks'],fit_replay_ticks=d['fit_replay_ticks'],diagnostic_ticks=d['diagnostic_ticks'],receipt_verified=True,summary=d['summary'])
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
