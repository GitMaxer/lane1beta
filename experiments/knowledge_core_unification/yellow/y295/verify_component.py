"""Standalone synthetic Mesh.learn versus independent NumPy audit; no organism ticks."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshPlasticitySample
from .credit_audit import proposed

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for seed in (22101,22103,22107):
        r=np.random.default_rng(seed);m=CorticalSynapticMesh(2,128,seed=seed);delta=0.;n=0;bitwise=0
        # Include existing free slots; do not allow ordinary task credit to create them.
        for w in (m.zone_connection_weights,m.recurrent_connection_weights):
            w[...,0]=0.;w[...,1:]=1/3
        for t in range(32):
            z=torch.as_tensor(r.uniform(0,8,m.zone_connection_weights.shape).astype('f4'));v=torch.as_tensor(r.uniform(0,8,m.recurrent_connection_weights.shape).astype('f4'))
            c=r.normal(size=128);c=(c/max(np.linalg.norm(c),1e-12)).astype('f4');mod=float(r.uniform(.02,1.));da=float(r.uniform(-.3,1.));nmda=float(r.uniform(.1,2.))
            b=m.zone_connection_weights.numpy().copy();q=m.recurrent_connection_weights.numpy().copy()
            e=proposed(b,z.numpy(),m.zone_targets.numpy(),c,m.learning_rate,mod,da);f=proposed(q,v.numpy(),m.recurrent_targets.numpy(),c,m.learning_rate,mod,da,nmda)
            m.learn(torch.from_numpy(c)[None],eligibility_by_tick=(z,),recurrent_eligibility_by_tick=(v,),plasticity_by_tick=(MeshPlasticitySample(t,da,nmda),),temporal_credit_denominator=1,task_modulation=mod)
            for before,expected,actual in ((b,e,m.zone_connection_weights.numpy()),(q,f,m.recurrent_connection_weights.numpy())):
                np.testing.assert_allclose(expected,actual,atol=2e-7,rtol=1e-6);assert np.array_equal(before>0,actual>0)
                n+=actual.size;bitwise+=int(np.sum(expected.view('<u4')==actual.view('<u4')));delta=max(delta,float(np.max(abs(expected-actual))))
        out.append(dict(seed=seed,synthetic_updates=32,coordinates=n,bitwise=bitwise,max_difference=delta,organism_ticks=0))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
