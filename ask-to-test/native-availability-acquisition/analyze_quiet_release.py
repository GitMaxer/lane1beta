"""Actual paired 2×2 post-B quiet0/2 vs native release on/off, no rank assigned to silence."""
import argparse,gzip,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args()
def read(path):
 with (gzip.open(path,'rt')if str(path).endswith('.gz')else open(path))as f:return [json.loads(x)for x in f]
by={}
for p in a.inputs:
 rs=read(p)
 if not rs:continue
 seed=rs[0]['seed'];z=by.setdefault(seed,{})
 for r in rs:
  if r['stage']!='free':continue
  label=r['label']
  if label=='B-quiet0-all':key='0/on'
  elif label=='B-selected-release-off':key='0/off'
  elif label=='B-selected-release-on':key='0/repeat_on'
  elif label=='B-quiet2-all':key='2/on'
  elif label=='B-quiet2-release-off':key='2/off'
  else:continue
  assert key not in z;z[key]=r
out={}
for seed,z in by.items():
 if '0/repeat_on'in z:assert z['0/repeat_on']['rows']==z['0/on']['rows']and z['0/repeat_on']['owner']==z['0/on']['owner']
 for q in (0,2):
  assert z[f'{q}/on']['owner']==z[f'{q}/off']['owner']
 assert z['0/on']['owner']['durable']==z['2/on']['owner']['durable']
 assert z['2/on']['owner']['clock']-z['0/on']['owner']['clock']==2
 variants={};pairs={}
 for key,r in z.items():
  if key=='0/repeat_on':continue
  rr=r['rows'];on=[x for x in rr if x['full_rank']and x['full_rank'][0]['eventful']]
  variants[key]={'first_eventful':len(on),'first_eventless':len(rr)-len(on),'A_exact':sum(x['exact_eos']for x in rr if x['family']=='A'),'A_heldout_exact':sum(x['exact_eos']for x in rr if x['family']=='A'and x['split']=='heldout'),'B_exact':sum(x['exact_eos']for x in rr if x['family']=='B'),'B_first_eventful':sum(x['family']=='B'for x in on),'physical_ticks':sum(x['physical_ticks']for x in rr),'mean_eventful_target_rank':statistics.mean(x['full_rank'][0]['rank']for x in on)if on else None,
   'first_cortical_observed':sum(any(f['cortical_spikes']>0 for w in x['actual_physical_windows']for f in w['frames'])for x in rr),
   'first_zonal_observed':sum(any(f['zonal_events']is not None and f['zonal_events']>0 for w in x['actual_physical_windows']for f in w['frames'])for x in rr)}
 for q in (0,2):
  on,off=z[f'{q}/on'],z[f'{q}/off'];pairs[str(q)]={'same_actual_owner':True,'same_decisions':sum(x['decision_ids']==y['decision_ids']for x,y in zip(on['rows'],off['rows']))}
 out[str(seed)]={'actual_factorial':variants,'paired_release':pairs,
 'availability_interaction_counts':(variants['2/on']['first_eventful']-variants['2/off']['first_eventful'])-(variants['0/on']['first_eventful']-variants['0/off']['first_eventful']),
 'mean_local_ado_q0':statistics.mean(z['0/on']['owner']['zone_ado']),'mean_local_ado_q2':statistics.mean(z['2/on']['owner']['zone_ado'])}
print(json.dumps(out,indent=2))
