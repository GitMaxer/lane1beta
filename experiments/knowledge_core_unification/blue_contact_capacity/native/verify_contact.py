from pathlib import Path
from collections import Counter,defaultdict
import json,argparse

def verify(rows):
 m=Counter();arms=defaultdict(lambda:defaultdict(Counter));limits=defaultdict(float);per_seed=[]
 for r in rows:
  m['owners']+=1;m['component_sample_ticks']+=r['component_sample_ticks'];m['component_step_calls']+=r['component_step_calls'];m['train_ticks']+=r['training']['ticks'];m['frozen_train_ticks']+=r['frozen_training']['ticks'];m['accepted']+=r['training']['updates'].get('accepted',0);m['frozen_closed']+=r['frozen_training']['updates'].get('chemistry_closed',0);m['changed_params']+=r['training']['changed_params'];assert r['frozen_training']['changed_params']==0
  e=r['eval'];m['dose_trials']+=e['dose_pairs'];m['dose_matched']+=e['dose_matched'];m['stock_exact_contact_collisions']+=e['held_duplicate_stock_contacts'];limits['max_measured_dose_error']=max(limits['max_measured_dose_error'],e['max_measured_dose_error']);limits['dose_relative_max']=max(limits['dose_relative_max'],e['dose_relative_max']);assert e['dose_pairs']==e['dose_matched']
  c=r['collision'];m['actual_distinct_contact_projection_collisions']+=c['found'];assert c['found'];assert all(v==c['physical_ticks'] for v in c['exact_equal_ticks'].values());m['collision_samples']+=c['sample_ticks'];m['collision_ticks']+=c['physical_ticks']
  for arm,stage in e['arms'].items():
   for name,v in stage.items():
    z=arms[arm][name]
    for k,p in v.items():
     if isinstance(p,int):z[k]+=p
  per_seed.append(dict(seed=r['seed'],train=r['training'],frozen=r['frozen_training'],collision=c,dose_min=e['dose_min'],dose_max=e['dose_max'],pair_l2_medians={a:{k:v['pair_l2_median'] for k,v in x.items()} for a,x in e['arms'].items()}))
 return dict(metrics=dict(m),limits=dict(limits),arms={a:{k:dict(z) for k,z in y.items()} for a,y in arms.items()},per_seed=per_seed)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify([json.loads(x.read_text()) for x in a.paths]),indent=2,allow_nan=False))
