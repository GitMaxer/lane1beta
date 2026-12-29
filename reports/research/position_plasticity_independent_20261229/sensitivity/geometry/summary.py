"""Audit scalar offline full-vocabulary fit receipts without executing native organism."""
import argparse,json,math,hashlib
from pathlib import Path
TRACK=(11376,5897,3108,50256)
def verify(d):
 assert d['exact_prefix'] and not d['native_write_after_checkpoint'] and len(d['rows'])==21
 for r in d['rows']:
  assert r['target'] in TRACK and r['outside_id'] not in TRACK and r['correct_prefix']
  assert math.isfinite(r['outside_max']) and len(r['scores'])==4 and all(math.isfinite(x) for x in r['scores'])
 out={}
 for name,v in d['fits'].items():
  assert v['status']=='solved' and v['minimum_slack']>=-1e-7 and v['KKT_stationarity']<1e-5 and v['KKT_complementarity']<1e-5
  assert math.isfinite(v['delta_norm']) and v['delta_norm']>=0
  z=v['evaluation'];assert len(z)==len(d['rows'])
  fit=[];alt=[]
  for a,b in zip(d['rows'],z):
   assert (a['i'],a['history'],a['pos'],a['target'],a['fresh'])==(b['i'],b['history'],b['pos'],b['target'],b['fresh'])
   assert a['margin']==b['old_margin'] and a['rank']==b['old_rank']
   assert (b['new_margin']>=0)==(b['new_rank']==1)
   if a['history']==0 and (name=='all' or a['target']==TRACK[0]):fit.append(b)
   if a['history']!=0:alt.append(b)
  phys=[r for r in fit if r['fresh']];assert v['training_rows']==len(fit) and v['physical_training_rows']==len(phys) and v['missing']==len(fit)-len(phys)
  assert len(phys)*4==v['constraints'] and all(z['new_margin']>=.1-1e-5 for z in phys)
  assert abs(v['min_fitted_float32_margin']-min(z['new_margin'] for z in phys))<1e-8
  out[name]=dict(norm=v['delta_norm'],fit_rows=len(fit),eventful=len(phys),fitted_correct=sum(z['new_margin']>0 for z in phys),alt_eventful=sum(z['fresh'] for z in alt),alt_original_correct=sum(z['fresh'] and z['old_margin']>0 for z in alt),alt_correct=sum(z['fresh'] and z['new_margin']>0 for z in alt),alt_mixed_correct=sum(z['fresh'] and z['new_margin']>0 and z['target']==TRACK[0] for z in alt),alt_mixed_eventful=sum(z['fresh'] and z['target']==TRACK[0] for z in alt),min_fitted_margin=v['min_fitted_float32_margin'],rank=v['rank'],KKT=v['KKT_stationarity'])
 return dict(seed=d['seed'],boundary=d['boundary'],physical_ticks=d['physical_ticks'],SLL=d['SLL'],extra_probe_ticks=d['extra_probe_ticks'],fits=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
 result=[]
 for seed in (302,304):
  for b in (2,8):
   f=a.dir/f'{seed}_{b}.json';v=verify(json.loads(f.read_text()));v['receipt_sha256']=hashlib.sha256(f.read_bytes()).hexdigest();result.append(v)
 (a.dir/'summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False,indent=2))
