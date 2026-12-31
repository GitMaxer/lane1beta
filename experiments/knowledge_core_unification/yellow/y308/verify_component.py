"""Generated stimuli for standalone native Mesh same-tick reconstruction, no organism tick."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from .local import forward

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=CorticalSynapticMesh(2,128,seed=22001);r=np.random.default_rng(42);n=bitwise=source=0;mx=0.
    for i in range(32):
        s=(r.random((2,128))<.2).astype('f4')*(4 if i%4==0 else 1);z=r.uniform(.2,1.3,2).astype('f4');cs=np.array([[.9,.05,0.],[.6,.15,0.]],'<f4');ach=float(r.uniform(0,2));release=float(r.uniform(.2,2))
        ch=MeshChemicalSnapshot(i,'awake',dict(ach=ach,p_release=release,da_phasic=.3,ne=.3),torch.from_numpy(cs))
        prior=m.population_state.numpy().reshape(128).copy();v=m.integrate(torch.from_numpy(s[:,None,:]),torch.from_numpy(z),ch,i)
        q=forward(prior,s,z,cs,ach,release,v.ne_surprise_gain_by_zone.numpy(),m.zone_targets.numpy(),m.recurrent_targets.numpy(),m.zone_connection_weights.numpy(),m.recurrent_connection_weights.numpy(),m.base_retention)
        actual=v.activity.numpy().reshape(128);np.testing.assert_allclose(q[0],actual,atol=2e-6,rtol=0.);np.testing.assert_array_equal(q[1],v.final_source.numpy().reshape(128))
        n+=actual.size;bitwise+=int((actual.view('<u4')==q[0].view('<u4')).sum());source+=int((q[1]==v.final_source.numpy().reshape(128)).sum());mx=max(mx,float(np.max(abs(actual-q[0]))))
    out=dict(standalone_mesh_ticks=32,organism_ticks=0,coordinates=n,bitwise=bitwise,source_ids=source,max_delta=mx)
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
