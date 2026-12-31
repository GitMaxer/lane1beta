"""Audit unchanged Stage131 replay and actual physical provenance, no efficacy claim."""
import json,gzip,sys
from pathlib import Path
from statistics import median
from collections import defaultdict
path=Path(sys.argv[1]); prior=Path(sys.argv[2])
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(map(json.loads,f))
actual=load(path);old=load(prior)
assert actual[-1]['stage']=='summary' and actual[-1]['status']=='complete'
assert actual[0]==old[0], 'source/initial owner mismatch'
def key(z):
 return (z['stage'],z.get('label'),z.get('case'),z.get('wave'),z.get('mode'))
ref={key(z):z for z in old if z['stage'] in ('free','stop','train','restore','summary')}
groups=defaultdict(list); parity=defaultdict(int); rows=[];cross_run_digest_differences=[]
def without(z):
 return dict(z,physical=[{k:v for k,v in p.items() if k!='physiology'}for p in z['physical']]) if 'physical'in z else z
for z in actual:
 t=z['stage']
 if t not in ('free','stop','train','restore','summary'):continue
 r=ref[key(z)]
 if t in ('train','summary'):
  def stripped(x):
   return dict(x,**{k:{j:v for j,v in x[k].items()if j!='digest'} for k in ('before','after','owner')if k in x})
  assert stripped(z)==stripped(r),(key(z),'durable train/terminal receipt mismatch')
  for k in ('before','after','owner'):
   if k in z and z[k]['digest']!=r[k]['digest']:cross_run_digest_differences.append({'key':key(z),'field':k,'actual':z[k]['digest'],'historical':r[k]['digest']})
 else:assert without(z)==r,(key(z),'noninstrumented receipt mismatch')
 parity[t]+=1
 if t not in ('free','stop') or z.get('label')=='initial':continue
 k=z['case'];family='clause' if k.startswith('clause') else 'joint'
 for pos in z['physical']:
  typ=t if t=='free' else 'teacher'
  eid=(typ,family,int(pos['pos']))
  p=[x for x in pos['physiology']if x['kind']=='pool']
  f=[x for x in pos['physiology']if x['kind']=='frame']
  assert f and p
  assert [x['clock'] for x in f]==sorted(x['clock']for x in f)
  for frame in f:
   assert frame['final_zonal']<=frame['proposal']
  outcome={'case':k,'type':typ,'family':family,'pos':pos['pos'],'eventful':pos['eventful'],'ticks':len(f),'pool_steps':len(p),'pyr_spikes':sum(x['spikes'] for x in p),'raw_spikes':sum(sum(x['raw_zone_spikes']) for x in f),'proposal':sum(x['proposal'] for x in f),'final_zonal':sum(x['final_zonal'] for x in f),'final_recurrent':sum(x['final_recurrent'] for x in f),'mean_ado':sum(x['ado'] for x in p)/len(p),'mean_atp':sum(x['atp'] for x in p)/len(p),'mean_ca':sum(x['before']['ca_mean'] for x in p)/len(p),'max_ca':max(x['before']['ca_max']for x in p),'max_margin':max(x['margin_max'] for x in p),'mean_margin':sum(x['margin_mean']for x in p)/len(p),'mean_refractory':sum(x['before']['refractory']for x in p)/len(p),'supra':sum(x['supra']for x in p),'active_zones':sorted({y for x in f for y in x['active']}),'route_per_tick':[sorted(x['active'])for x in f]}
  assert bool(outcome['final_zonal'])==pos['eventful']
  rows.append(outcome);groups[eid].append(outcome)
assert dict(parity)=={'free':40,'restore':2,'train':3,'stop':20,'summary':1},parity
def agg(v):
 return {'n':len(v),'eventful':sum(x['eventful']for x in v),'no_pyr':sum(x['pyr_spikes']==0 for x in v),'no_raw_zone':sum(x['raw_spikes']==0 for x in v),'no_proposal':sum(x['proposal']==0 for x in v),'no_final_zonal':sum(x['final_zonal']==0 for x in v),'recurrent_only_witness':sum(x['final_recurrent']>0 and x['final_zonal']==0 for x in v),'max_margin_range':[min(x['max_margin']for x in v),max(x['max_margin']for x in v)],'route_pattern_counts':{str(k):sum(tuple(tuple(y)for y in x['route_per_tick'])==k for x in v)for k in sorted({tuple(tuple(y)for y in x['route_per_tick'])for x in v})},'medians':{k:median(x[k] for x in v)for k in ('ticks','pyr_spikes','raw_spikes','proposal','final_zonal','final_recurrent','mean_ado','mean_atp','mean_ca','max_ca','max_margin','mean_margin','mean_refractory','supra')}}
result={'parity':parity,'cross_run_digest_differences':cross_run_digest_differences,'groups':{'/'.join(map(str,k)):agg(v)for k,v in groups.items()},'rows':rows,'train_ticks':sum(z['ticks']for z in actual if z['stage']=='train'),'eval_ticks':sum(z['row']['physical_ticks']for z in actual if z['stage']=='free')+sum(z['physical_ticks']for z in actual if z['stage']=='stop'),'updates':sum(z['updates']for z in actual if z['stage']=='train')}
print(json.dumps(result,indent=2,allow_nan=False))
