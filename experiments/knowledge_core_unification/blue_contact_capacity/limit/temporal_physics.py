"""Actual DendriticTree→USNeuronPool→MESH component path, no Flat.
Fixed first chart exact null pair; 7 physical contacts/tick, signed unit
energy per branch. No teacher, no threshold changes, identical initial state.
"""
from pathlib import Path
import argparse,json,torch,numpy as np
from limit import make,collision_pair,normalize,B,D
try:
    from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector
except ModuleNotFoundError:  # standalone exact-source development checkout
    from blue_contact_upstream.contact_transport import ContactProjector
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
T=8
@torch.no_grad()
def one(seed,branch,mode,scale):
 tree,mask=make(seed);ps=[ContactProjector(mask,seed=seed*100+t) for t in range(T)];p=ps[0];rng=np.random.default_rng(seed+branch+99);x=np.zeros((2,B,D),np.float32)
 for i in range(B):x[:,i,rng.integers(D)]=rng.choice([-1.,1.])
 x[0,branch],x[1,branch],_,_=collision_pair(p,branch)
 order={'repeat':[0]*T,'rotating':list(range(T)),'reversed':[0]+list(range(T-1,0,-1))}[mode]
 pool=USNeuronPool(tree.n,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(2);mesh=CorticalSynapticMesh(1,tree.n,seed=seed+7);z=torch.zeros(2,tree.n);s=z;rows=[]
 for t,j in enumerate(order):
  chart=ps[j];frames=[normalize(chart.project(a),chart)*scale for a in x];a=torch.from_numpy(np.stack(frames));count=torch.count_nonzero(a,dim=1);dose=a.double().square().sum(1)
  if not torch.equal(count,torch.full_like(count,7)) or abs(float(dose[0]-dose[1]))>1e-8:raise RuntimeError('dose or support mismatch')
  raw=a@tree.w_syn.T;g=tree.step(a,s,apical_potential=pool.v_a);out=pool.step(g,z,z);s=out.s;fr=mesh.integrate(s[None],torch.ones(1),None,t)
  def l2(v):return float((v[0]-v[1]).double().norm())
  rows.append(dict(tick=t,chart=j,contacts=count.tolist(),energy=dose.tolist(),contact_diff=l2(a),weighted_diff=l2(raw),branch_diff=l2(tree.branch_v),drive_diff=l2(g),margin_diff=l2(out.v_s_pre_reset-out.theta_eff),spike_identity=int((s[0]!=s[1]).sum()),emitted=s.sum(dim=1).tolist(),mesh_diff=l2(fr.activity),plateaus=int(tree._last_on.sum())))
 if rows[0]['contact_diff']!=0 or rows[0]['weighted_diff']!=0 or rows[0]['spike_identity']!=0:raise RuntimeError('first prefix mismatch')
 return dict(seed=seed,branch=branch,mode=mode,scale=scale,rows=rows,component_sample_ticks=2*T)
def run(seeds):return dict(records=[one(seed,b,m,s) for seed in seeds for b in range(7) for m in ('repeat','rotating','reversed') for s in (.1,1.)],scope='actual components, synthetic logical one-hot pair, no Flat or semantic labels; scale is a diagnostic challenge shared within all paired arms')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[15941,15943,15947,15953]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.seeds),indent=2,allow_nan=False))
