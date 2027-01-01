"""Compact independent frame/chemistry and opportunity summary; no raw source bytes."""
import json,sys,collections
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y485.online import unpack
from experiments.knowledge_core_unification.yellow.y566.audit import audit

def frame_counts(frames,start):
 mask=[];active=collections.Counter();spikes=np.zeros(4,dtype=int);mesh=np.zeros(4,dtype=int);chem_min=np.full(4,np.inf);chem_max=np.full(4,-np.inf);phases=collections.Counter()
 for i,f in enumerate(frames):
  assert f['tick']==start+i;ev=events(f,start+i,4,2);mask.append(sum((1<<z) for z,v in enumerate(ev) if v));sp=unpack(f['spikes']);src=unpack(f['source']);ma=unpack(f['mesh']);ch=unpack(f['zone_state']);assert ma.shape==(1,128) and np.isfinite(ma).all() and ch.shape==(4,3) and np.isfinite(ch).all() and all(np.isfinite(v) for v in f['chem']['global_state'].values());phases[f['chem']['phase']]+=1
  for z in f['active']:active[z]+=1
  for z in range(4):spikes[z]+=int(sp[z].sum());mesh[z]+=int((src==z).sum());chem_min[z]=min(chem_min[z],float(ch[z,0]));chem_max[z]=max(chem_max[z],float(ch[z,0]))
 c=collections.Counter(mask);return dict(frames=len(frames),mask_counts={str(k):v for k,v in sorted(c.items())},own_opportunity=[sum(bool(v&(1<<z)) for v in mask) for z in range(4)],active_counts=[active[z] for z in range(4)],spikes=spikes.tolist(),mesh_winner_counts=mesh.tolist(),zone_column0_min=chem_min.tolist(),zone_column0_max=chem_max.tolist(),phases=dict(phases),mask_sha=sha256(bytes(mask)).hexdigest())

def summary(directory):
 out=dict(owners=[],physical_ticks=0,source_attempts=0,mapped=0,robust_changed=0,comparison={k:dict(faster=0,tie=0,slower=0,incomplete=0,remaining_prefix_better=0,remaining_prefix_equal=0,remaining_prefix_worse=0) for k in ('fast','slow','mix','robust')});
 for seed in (28371,28373,28377):
  p=directory/f'{seed}.json';a=audit(p);doc=json.loads(p.read_bytes());out['physical_ticks']+=a['physical_ticks'];o=dict(seed=seed,physical_ticks=a['physical_ticks'],training_ticks=a['training_ticks'],warmup_ticks=a['warmup_ticks'],held_ticks=a['held_ticks'],seal=a['seal'],raw_sha=a['raw_sha'],warmup=frame_counts(doc['warmup'],doc['training_ticks']+1),held=frame_counts(doc['held']['frames'],doc['clock'][0]+1),sources=[])
  for s,q in zip(a['sources'],doc['plans'],strict=True):
   z=dict(source=s['source'],status=s['status']);out['source_attempts']+=1;o['sources'].append(z)
   if s['status']!='mapped':z['reason']=q['reason'];continue
   out['mapped']+=1;out['robust_changed']+=bool(s['robust_changed']);z.update(robust_changed=s['robust_changed'],warmup_windows=q['robust'].get('windows'),legal=q['robust'].get('legal'),admitted=q['robust'].get('admitted'),wait=q['robust'].get('wait'),baseline_wait=q['robust'].get('baseline_wait'),variants={});base=s['variants']['baseline'];b=base[-1]['complete_tick']
   for k,v in s['variants'].items():
    if not isinstance(v,list):z['variants'][k]=v;continue
    z['variants'][k]=dict(demand=v[0]['demand'],required=v[0]['required'],remaining_sums=[sum(t['remaining']) for t in v],completion=v[-1]['complete_tick'])
    if k=='baseline':continue
    cnt=out['comparison'][k];c=v[-1]['complete_tick'];key='incomplete' if c is None else 'faster' if b is None or c<b else 'slower' if c>b else 'tie';cnt[key]+=1
    for u,t in zip(v,base,strict=True):
     d=sum(u['remaining'])-sum(t['remaining']);cnt['remaining_prefix_better' if d<0 else 'remaining_prefix_worse' if d>0 else 'remaining_prefix_equal']+=1
  out['owners'].append(o)
 return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
