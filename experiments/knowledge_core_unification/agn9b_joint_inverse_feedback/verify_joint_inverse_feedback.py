import json,sys
from joint_feedback import select
from homeostatic_gate import arm_gate
from native_campaign import aggregate
def verify(d):
 assert d['version']=='AGN-joint-inverse-feedback-v1' and d['rollback'] and not d['quick'] and d['admitted_updates']==0
 ps=d['phase_panels'];by={p['stage']:p for p in ps}
 assert len(by)==len(ps) and d['actual_ticks']==sum(p['ticks'] for p in ps)
 assert max(p['max_realized_margin_error'] for p in ps)==d['max_realized_margin_error']<2e-4
 assert d['realized_margin_slots']==sum(p['predictor_slots'] for p in ps)
 for p in ps:assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
 assert d['checks']['common_noise_slots']==d['checks']['background_mask_equal']
 out=[]
 for x in d['stages']:
  name=x['stage'];assert 'joint-inverse-fit'+name in by
  if x['matched_norm']<1e-12:assert x['picked'] is None and x['skipped']=='zero norm' and not x['qualified'];out.append(x);continue
  p=by['joint-inverse-feedback'+name];candidates={v['arm']:(v['kind'],v['scale'],v['linear'],v['sham']) for v in x['decisions']}
  pick,dec=select(p,candidates);assert dec==x['decisions'] and pick==x['picked']
  if pick is None:assert 'joint-inverse-cal'+name not in by and not x['qualified'];out.append(x);continue
  cal=by['joint-inverse-cal'+name];con=by['joint-inverse-confirm'+name];held=by['joint-inverse-held'+name]
  g={k:arm_gate(cal,k) for k in ('candidate','linear','sham')};c={k:arm_gate(con,k) for k in g};h=aggregate(held)
  assert (g,c,h)==(x['cal'],x['confirm'],x['held'])
  co=g['candidate']['calibrated'] and g['candidate']['gain']>max(0.,g['linear']['gain'],g['sham']['gain'])+1e-12
  cf=co and c['candidate']['calibrated'] and c['candidate']['gain']>max(0.,c['linear']['gain'],c['sham']['gain'])+1e-12
  qual=bool(cf and h['candidate']['score']>max(h[k]['score'] for k in ('base','linear','sham'))+1e-12 and h['candidate']['distinct']>0)
  assert (co,cf,qual)==(x['cal_ok'],x['confirm_ok'],x['qualified']);out.append(x)
 return dict(seed=d['seed'],device=d['device'],actual_ticks=d['actual_ticks'],stages=out,receipt_verified=True,admitted_updates=0)
if __name__=='__main__':print(json.dumps(verify(json.load(open(sys.argv[1]))),indent=2,allow_nan=False))
