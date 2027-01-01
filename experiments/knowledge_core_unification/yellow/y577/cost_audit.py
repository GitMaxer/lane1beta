"""Model-native observed load/chemistry cost ledger, not Joules or ATP
consumption. Authentic trajectory cost and common-prefix comparison only;
no padding, extrapolation or treating current snapshots as final post state."""
import sys,json,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y572.audit import audit

def frame_panel(rr):
 fs=[r['receipt']['frame'] for r in rr];z=np.stack([unpack(f['zone_state']).astype('f8') for f in fs]);spikes=[int(unpack(f['spikes']).sum()) for f in fs]
 assert z.shape==(len(fs),4,3) and np.isfinite(z).all() and np.all(z[:,:,2]>=0)
 own=[sum(events(f,f['tick'],4,2)) for f in fs];active_load=sum(float(sum(v[i,2] for i in f['active'])) for v,f in zip(z,fs,strict=True))
 return dict(ticks=len(fs),all_zone_load_sum=float(z[:,:,2].sum()),active_zone_load_sum=active_load,load_per_tick=float(z[:,:,2].sum()/len(fs)),spike_count=sum(spikes),own_mesh_events=sum(own),recorded_atp_min=float(z[:,:,0].min()),last_recorded_atp_mean=float(z[-1,:,0].mean()),recorded_ado_max=float(z[:,:,1].max()),last_recorded_ado_mean=float(z[-1,:,1].mean()))

def run(path):
 ar=audit(path);doc=json.loads(path.read_bytes());out=dict(seed=doc['seed'],prior_sha=ar['raw_sha'],added_native_ticks=0,source_results=[])
 for s in doc['sources']:
  if s['status']!='mapped':continue
  rows={}
  for k,v in s['arms'].items():
   assert v['records'];rows[k]=dict(field=v['field']['status'],branch_mass=v['spent'],tonic_units=v.get('tonic_spent_units',0),**frame_panel(v['records']))
  a,b=s['arms']['stock'],s['arms']['joint'];n=min(a['route_ticks'],b['route_ticks'])
  aa,bb=rows['stock'],rows['joint'];first_a=a['records'][0]['pre_chemistry'];first_b=b['records'][0]['pre_chemistry'];assert first_a==first_b and a['baseline']==b['baseline']
  out['source_results'].append(dict(source=s['source'],same_start=True,same_actual_branch_mass=F(*a['spent'])==F(*b['spent']),same_window=a['route_ticks']==b['route_ticks'],arms=rows,common_observed_prefix_ticks=n,common_prefix=dict(stock=frame_panel(a['records'][:n]),joint=frame_panel(b['records'][:n])),stock_minus_joint_load=aa['all_zone_load_sum']-bb['all_zone_load_sum'],stock_minus_joint_spikes=aa['spike_count']-bb['spike_count']))
 return out
if __name__=='__main__':print(json.dumps([run(Path(p)) for p in sys.argv[1:]],indent=2))
