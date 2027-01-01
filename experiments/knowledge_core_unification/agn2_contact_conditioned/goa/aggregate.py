import json,glob,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent

def run():
 out={}
 for name,pattern in [('ordinary','18*.json'),('stress','stress*.json')]:
  rows=[json.loads(p.read_text()) for p in sorted(ROOT.glob(pattern))];metrics={};modes=list(rows[0]['metrics']['A'])
  for m in modes:
   v={}
   for st in ('A','B'):
    v[st]={}
    for f in ('raw','branch_v','g','spikes','mesh'):
     a=[r['metrics'][st][m]['HELD'][f] for r in rows];v[st][f]={k:sum(z[k] for z in a) for k in ('role_correct','role_total','combo_exact','pairs','distinct_pairs','eventful','raw_nonzero')};v[st][f]['mean_median_pair_l2']=float(np.mean([z['median_pair_l2'] for z in a]));v[st][f]['mean_raw_pair_l2_median']=float(np.mean([z['raw_pair_l2_median'] for z in a]))
   v['old_retention']={f:{k:sum(r['retention'][m][f][k] for r in rows) for k in ('old_correct','retained','new_correct','old_exact','retained_exact')} for f in ('raw','branch_v','g','spikes','mesh')};metrics[m]=v
  out[name]=dict(seeds=[r['seed'] for r in rows],sample_ticks=sum(r['component_sample_ticks'] for r in rows),step_calls=sum(r['component_step_calls'] for r in rows),max_measured_dose_error=max(d['max_error'] for r in rows for d in r['matched_eval_doses'].values()),metrics=metrics,local_event_total=int(sum(sum(t['confirmed_local']) for r in rows for t in r['train'])),soma_contrast_pairs=int(sum(t['soma_contrast_pairs'] for r in rows for t in r['train'])))
 out['fused']=json.loads((ROOT/'FUSED.json').read_text());out['scope']='actual archived-source-pinned native component calls, synthetic AGN sources; no Flat receiver, no native defaults altered';return out
if __name__=='__main__':(ROOT/'AGGREGATE.json').write_text(json.dumps(run(),indent=2,allow_nan=False))
