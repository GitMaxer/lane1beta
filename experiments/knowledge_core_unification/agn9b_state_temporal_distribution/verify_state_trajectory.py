"""Independent scalar checks of state/trajectory native receipts; no raw journal required."""
import argparse,json,math
from pathlib import Path
from native_campaign import aggregate
from homeostatic_gate import arm_gate

def verify(x,allow_quick=False):
 assert x['version'] in ('AGN-state-v1','AGN-trajectory-v1') and x['rollback'] and x['native_weights_unchanged'] and x['admitted_updates']==0
 assert not x['quick'] or allow_quick
 ps=x['phase_panels'];assert len(ps)==9 and sum(p['ticks'] for p in ps)==x['actual_ticks']
 assert sum(p['realized_margin_slots'] if 'realized_margin_slots' in p else p['predictor_slots'] for p in ps)==x['realized_margin_slots']
 assert max(p['max_realized_margin_error'] for p in ps)==x['max_realized_margin_error']<2e-4
 traj=x['version']=='AGN-trajectory-v1';out=[]
 for p in ps:
  assert all(0<=r['context_retention'][a][0]<=r['context_retention'][a][1] for r in p['rows'] for a in r['metrics'])
  if traj:
   assert p['path_length']==3 and p['ticks']==p['history']+sum(4*p['path_length']*len(r['metrics']) for r in p['rows'])
   for r in p['rows']:
    assert len(r['first_checks'])==4 and all(c['common_noise_slots']==c['background_mask_equal'] for c in r['first_checks'])
    assert 0<=r['later_mask']<=r['later_noise'] and 0<=r['later_routes']<=r['later_total']
    for a,m in r['metrics'].items():
     assert len(r['trajectory'][a])==3
     # Last physical output is role score; full energy/latency is recorded.
     assert m['mean_score']==r['trajectory'][a][-1]['mean_score']
     assert math.isclose(m['load'],sum(z['load'] for z in r['trajectory'][a])/3,abs_tol=1e-12)
     assert math.isclose(m['atp_drop'],sum(z['atp_drop'] for z in r['trajectory'][a]),abs_tol=1e-12)
  else:
   assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
 for i,t in enumerate(x['results']):
  fit,cal,held=ps[3*i:3*i+3];assert t['cal']==aggregate(cal) and t['held']==aggregate(held)
  gates={k:arm_gate(cal,k) for k in cal['rows'][0]['metrics'] if k!='base'};assert gates==t['gates']
  h=t['held']
  if traj:
   g=gates['ordered'];picked=bool(g['calibrated'] and g['gain']>max(gates[k]['gain'] for k in ('last','reverse','uniform','sham'))+1e-12)
   qual=bool(picked and h['ordered']['score']>max(h[k]['score'] for k in ('base','last','reverse','uniform','sham'))+1e-12)
  else:
   elig=[k for k,g in gates.items() if g['calibrated'] and k.endswith('_conditioned') and g['gain']>max(gates[k.replace('_conditioned','_static')]['gain'],gates[k.replace('_conditioned','_shuffled')]['gain'])+1e-12]
   picked=max(elig,key=lambda k:(gates[k]['gain'],k)) if elig else None
   qual=bool(picked and h[picked]['score']>max(h['base']['score'],h[picked.replace('_conditioned','_static')]['score'],h[picked.replace('_conditioned','_shuffled')]['score'])+1e-12)
  assert picked==t['picked'] and qual==t['qualified']
  out.append(dict(stage=t['stage'],picked=picked,qualified=qual,cal_gains={k:dict(gain=g['gain'],positive_phases=g['positive_phases'],context=[g['context_sign_retained'],g['context_sign_available']],metabolic_ok=g['metabolic_ok']) for k,g in gates.items()},held={k:{'score':v['score'],'distinct':v['distinct'],'equal_count_distinct':v['equal_count_distinct'],'role_pairs':v['role_pairs'],'unconditional_mesh_cosine':v['unconditional_mesh_cosine']} for k,v in h.items()}))
 return dict(version=x['version'],seed=x['seed'],device=x['device'],actual_device=x['actual_device'],quick=x['quick'],actual_ticks=x['actual_ticks'],max_realized_margin_error=x['max_realized_margin_error'],stages=out,receipt_verified=True,admitted_updates=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--allow-quick',action='store_true');a=p.parse_args();print(json.dumps(verify(json.loads(a.receipt.read_text()),a.allow_quick),indent=2,allow_nan=False))
