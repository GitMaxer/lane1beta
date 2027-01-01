"""Read only published NKB3 aggregate, no private tensors/owner/checkpoint.
Group actual reported changes; count/L2 shares are not causal attribution.
"""
from pathlib import Path
import argparse,json,math,hashlib

def audit(a):
 if a.get('base')!='aa05ed1a466d3bafdaa805b7366ef921a59d864a' or set(a['causal'])!={'28461','28463'}:raise ValueError('unexpected public aggregate')
 panels=[(s,'fresh',x) for s,x in a['causal'].items()]+[('28463','cold',a['cold_plasticity'])];out=[]
 for seed,kind,p in panels:
  for arm,x in p['arms'].items():
   t=x['synaptic_changes'];groups={}
   for k,v in t.items():
    g='sll' if k.startswith('sll') else 'dendrite' if 'dendrite' in k else 'ff' if 'w_ff' in k else 'fb' if 'w_fb' in k else 'rec'
    row=groups.setdefault(g,{'changed':0,'sq':0.,'tensors':0});row['changed']+=v['changed'];row['sq']+=v['l2']**2;row['tensors']+=int(v['changed']>0)
   count=sum(v['changed'] for v in groups.values());sq=sum(v['sq'] for v in groups.values());assert count>0 and sq>0
   out.append(dict(seed=seed,kind=kind,arm=arm,groups={k:dict(changed=v['changed'],l2=math.sqrt(v['sq']),changed_fraction=v['changed']/count,squared_l2_fraction=v['sq']/sq,changed_tensors=v['tensors']) for k,v in groups.items()},untouched=[k for k,v in t.items() if v['changed']==0],free=x['free_typed'],retention=x.get('old_retention',x.get('chart_retention'))))
 return dict(scope='published NKB3 aggregate arithmetic only; no new native ticks or private evidence; changed counts not comparable as trainable fractions; squared L2 shares not causal per-layer credit',rows=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('aggregate',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();raw=a.aggregate.read_bytes();r=audit(json.loads(raw));r['source_sha256']=hashlib.sha256(raw).hexdigest();a.output.write_text(json.dumps(r,indent=2,allow_nan=False))
