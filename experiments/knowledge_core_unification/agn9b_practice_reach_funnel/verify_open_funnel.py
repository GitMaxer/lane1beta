import json,sys
def verify(d):
 assert d['version']=='AGN-open-funnel-v1' and d['rollback'] and d['admitted_updates']==0 and len(d['stages'])==3
 assert d['actual_ticks']==sum(x['fit_replay']+x['diagnostic'] for x in d['stages'])
 for x in d['stages']:
  assert x['diagnostic']==x['cal_history']+x['cal_rows']*4*7 and x['max_margin_error']<2e-4
  a,b=(x['stats'][k] for k in ('shared_open','shared_shuffled_open'))
  assert a['presentations']==b['presentations']==4*x['cal_rows'] and a['zone_deliveries']==b['zone_deliveries']
  for s in (a,b):
   assert 0<=s['support_used']<=s['nonzero_projected_residual']<=s['nonzero_map']<=s['zone_deliveries']
   assert 0<=s['actual_conductance_changed']<=s['zone_deliveries'] and 0<=s['direction_changed']<=s['angle_admitted']<=s['zone_deliveries']
   assert 0<=s['open_sign_zone']<=s['zone_deliveries'] and 0<=s['spike_zone']<=s['zone_deliveries']
   assert 0<=s['mesh_final_changed']<=s['presentations'] and 0<=s['mesh_activity_changed']<=s['presentations']
 return dict(**d,receipt_verified=True)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
