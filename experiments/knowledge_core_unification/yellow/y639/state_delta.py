"""Read-only actual A*/B-rest acute and learned Mesh state difference metrics."""
import argparse,json
from pathlib import Path
import torch
from experiments.knowledge_core_unification.yellow.y443.state import PYR,DEN,CHEM,CONC

def metric(a,b):
 if isinstance(a,torch.Tensor):
  assert a.shape==b.shape and a.dtype==b.dtype;return dict(shape=list(a.shape),delta=float((a.double()-b.double()).norm()),A_norm=float(a.double().norm()),B_norm=float(b.double().norm()),exact=torch.equal(a,b))
 if type(a) is float and type(b) is float:return dict(shape=[],delta=abs(a-b),A_norm=abs(a),B_norm=abs(b),exact=a==b)
 raise ValueError('unsupported actual state leaf')
def run(Apath,Bpath):
 a=torch.load(Apath,weights_only=False,map_location='cpu');b=torch.load(Bpath,weights_only=False,map_location='cpu');am=a['moe_cortex']['state']['attributes'];bm=b['moe_cortex']['state']['attributes'];ma=am['synaptic_mesh']['attributes'];mb=bm['synaptic_mesh']['attributes'];out=dict(scope='read-only actual same-run named acute and learned state deltas, no source rows/model bytes',mesh={k:metric(ma[k],mb[k]) for k in ('population_state','zone_connection_weights','recurrent_connection_weights','zone_targets','recurrent_targets','eligibility','recurrent_eligibility')},zones=[],chemistry={})
 for i in range(len(am['columns'])):
  r=dict(zone=i);out['zones'].append(r)
  for typ,ks in [('pyr',PYR),('dendrite',DEN)]:
   x=am['columns'][i]['attributes'][typ]['attributes'];y=bm['columns'][i]['attributes'][typ]['attributes'];r[typ]={k:metric(x[k],y[k]) for k in ks}
 x=a['core']['chemistry']['attributes'];y=b['core']['chemistry']['attributes'];out['chemistry']={k:metric(x[k],y[k]) for k in CHEM};x=x['s']['attributes'];y=y['s']['attributes'];out['concentrations']={k:metric(x[k],y[k]) for k in CONC if k in x and k in y};return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--A',type=Path,required=True);p.add_argument('--B',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.A,a.B),indent=2,allow_nan=False))
