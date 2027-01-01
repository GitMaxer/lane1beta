"""Actual committed physiology comparison, never simulated energy/Joules.
Owner-matched source and route pairs; unequal window/dose reported explicitly.
"""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack,event_pair
def frames(arm):
 r=[x['receipt']['frame'] for x in arm['records']]+arm.get('tail',[])
 assert len(r)==arm['physical_ticks'] and all(y['tick']==x['tick']+1 for x,y in zip(r,r[1:]))
 return r
def stats(rows):
 if not rows:return None
 zone=np.stack([unpack(f['zone_state']).astype('f8') for f in rows]);assert zone.shape==(len(rows),2,3) and np.isfinite(zone).all() and np.all(zone>=0)
 # Native _pack_mesh_chemical_snapshot: [ATP, ADO, load]. Load is
 # observed chemistry-owner state, not measured electricity/ATP burn.
 spike=sum(int((unpack(f['spikes'])>0).sum()) for f in rows)
 events=sum(sum(event_pair(f,f['tick'])) for f in rows)
 return dict(ticks=len(rows),spikes=spike,own_mesh_events=events,awake=sum(f['chem']['phase']=='awake' for f in rows),atp_start=zone[0,:,0].tolist(),atp_end=zone[-1,:,0].tolist(),atp_min=zone[:,:,0].min(axis=0).tolist(),ado_start=zone[0,:,1].tolist(),ado_end=zone[-1,:,1].tolist(),ado_max=zone[:,:,1].max(axis=0).tolist(),load_sum=zone[:,:,2].sum(axis=0).tolist(),mean_atp=float(zone[:,:,0].mean()),mean_ado=float(zone[:,:,1].mean()))
def audit(path):
 r=path.read_bytes();d=json.loads(r);assert d['status']=='complete';o=dict(seed=d['seed'],sha=hashlib.sha256(r).hexdigest(),pairs=[])
 for a in d['attempts']:
  reps=a.get('representations') or {'fixed':a}
  for name,rep in reps.items():
   xs=rep['arms'];stock=xs.get('preview_stock',xs.get('branch_stock'));act=xs.get('preview_active',xs.get('active'))
   if stock is None or act is None:continue
   f,g=frames(stock),frames(act);n=min(len(f),len(g));u,v=stats(f),stats(g)
   same_start=bool(f and g and f[0]['zone_state']==g[0]['zone_state'])
   out=dict(source=a['source'],representation=name,stock_field=stock['field']['status'],active_field=act['field']['status'],stock_route=stock['route_ticks'],active_route=act['route_ticks'],stock_spec=stock.get('preview_ticks',0),active_spec=act.get('preview_ticks',0),stock_mass=stock['spent'],active_mass=act['spent'],same_mass=F(*stock['spent'])==F(*act['spent']),same_window=len(f)==len(g),same_start_chemistry=same_start,stock_tonic=stock['tonic_spent_units'],active_tonic=act['tonic_spent_units'],stock=u,active=v,prefix_stock=stats(f[:n]),prefix_active=stats(g[:n]))
   o['pairs'].append(out)
 return o
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))
