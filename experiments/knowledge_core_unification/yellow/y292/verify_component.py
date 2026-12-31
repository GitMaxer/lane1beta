"""Standalone actual Mesh.integrate versus independent minimum envelope; synthetic stimuli only."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from .envelope import decompose,replay

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for seed in (22001,22003,22007):
        r=np.random.default_rng(seed);m=CorticalSynapticMesh(2,128,seed=seed)
        targets=m.recurrent_targets.numpy().copy();weights=m.recurrent_connection_weights.numpy().copy();initial=m.population_state.numpy().reshape(128).copy();prev=initial.copy()
        env=[];chem=[];states=[];counts=dict(zonal=0,suppressed_unknown=0,saturated=0,ties_wthin_tolerance=0,one_step_max=0.,zero_zonal=0,recurrent_only_nonzero=0)
        for t in range(64):
            ach=float(r.uniform(0,2));chem.append(ach)
            ch=MeshChemicalSnapshot(t,'awake',dict(ach=ach,p_release=float(r.uniform(.2,2.)),ne=.3,da_phasic=.3,nmda_gain=1.),torch.tensor([[1.,0.,0.],[.9,.05,0.]],dtype=torch.float32))
            spikes=(r.random((2,1,128))<.25).astype('f4') if t%4==0 else np.zeros((2,1,128),dtype='f4')
            if t%8==0:spikes*=4.
            v=m.integrate(torch.from_numpy(spikes),torch.tensor([1.,1.],dtype=torch.float32),ch,t)
            s=v.activity.numpy().reshape(128).copy();src=v.final_source.numpy().reshape(128).copy();z,receipt=decompose(s,src,prev,targets,weights,m.base_retention,ach)
            for k in ('zonal','suppressed_unknown','saturated','ties_wthin_tolerance'):counts[k]+=receipt[k]
            counts['one_step_max']=max(counts['one_step_max'],receipt['error']);counts['zero_zonal']+=int(not np.any(src>=0));counts['recurrent_only_nonzero']+=int(not np.any(src>=0) and np.any(s))
            env.append(z);states.append(s);prev=s
        full=replay(initial,env,targets,weights,m.base_retention,chem);states=np.stack(states);delta=float(np.max(abs(full-states)))
        np.testing.assert_allclose(full,states,rtol=0.,atol=2e-6)
        out.append(dict(seed=seed,standalone_mesh_ticks=64,organism_ticks=0,coordinates=full.size,bitwise=int(np.count_nonzero(full.view('<u4')==states.view('<u4'))),full_rollout_max=delta,**counts))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
