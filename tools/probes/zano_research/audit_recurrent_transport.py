"""Reproducible Wave 31 controls; no checkpoint/training or native writes."""
import argparse
import json
import math
from pathlib import Path
import sys

from .recurrent_transport import capacity_transport, native_control, chemical_mobility

ROOT = Path(__file__).resolve().parents[3]


def reference_audit():
    n=16
    targets=tuple((min(i+1,n-1),) for i in range(n))
    weights=((1.,),)*n
    result={}
    for arm,a in (("localized",chemical_mobility(0.,0.,enabled=True)),
                  ("native_mobility",.15),
                  ("mobilized",chemical_mobility(2.,3.,enabled=True))):
        x=(1.,)+(0.,)*(n-1)
        for _ in range(10):
            x=capacity_transport(x,targets,weights,.7,a).activity
        mass=math.fsum(x)
        result[arm]={"mobility":a,"mass":mass,"source_fraction":x[0]/mass,
                     "fraction_at_distance_4_or_more":math.fsum(x[4:])/mass,
                     "absolute_at_distance_4_or_more":math.fsum(x[4:])}
    x=(2.,)*32; targets=((0,),)*32; weights=((1.,),)*32
    base=native_control(x,targets,weights,.92)
    cand=capacity_transport(x,targets,weights,.92)
    return {"chain_fixed_retention_10_ticks":result,
            "hub_stress":{"pre_mass":sum(x),"expected_post_decay_mass":cand.expected_mass,
                          "native_clamp_mass":math.fsum(base),"candidate_mass":math.fsum(cand.activity),
                          "offered":cand.offered,"returned":cand.returned,"delivered":cand.delivered,
                          "native_target":base[0],"candidate_target":cand.activity[0]}}


def native_audit():
    # The actual native class from this checkout, not a copied implementation.
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
    torch.set_num_threads(1)
    groups=[]
    for seed in (31,59,101,131):
        for n,b in ((8,1),(32,3),(512,1)):
            mesh=CorticalSynapticMesh(n_zones=2,n_population=n,seed=seed,
                                    connections_per_source=4)
            generator=torch.Generator().manual_seed(seed+1)
            mesh.population_state=torch.rand(b,n,generator=generator)*2
            weights=mesh.recurrent_connection_weights.clone()
            targets=mesh.recurrent_targets.clone()
            t,w=targets.tolist(),weights.tolist()
            max_error=0.; lost=0.; returned=0.; mass_error=0.; winners=0
            for tick in range(12):
                old=mesh.population_state.tolist()
                receipt=[capacity_transport(row,t,w,.70) for row in old]
                ref=[native_control(row,t,w,.70) for row in old]
                out=mesh.integrate(torch.zeros(2,b,n),torch.ones(2),None,tick)
                max_error=max(max_error,float((out.activity.double()-torch.tensor(ref,dtype=torch.float64)).abs().max()))
                for row,y,r in zip(old,ref,receipt):
                    lost+=r.expected_mass-math.fsum(y)
                    returned+=r.returned
                    mass_error=max(mass_error,abs(r.mass_error))
                winners+=int((out.final_source==-2).sum())
            assert torch.equal(weights,mesh.recurrent_connection_weights)
            assert torch.equal(targets,mesh.recurrent_targets)
            assert mesh.last_tick_id==11 and mesh.total_steps==12
            assert mesh.total_updates==0
            assert max_error<3e-6
            groups.append(dict(seed=seed,n=n,batch=b,ticks=12,max_native_fp64_delta=max_error,
                               native_clamp_loss=lost,shadow_returned=returned,
                               shadow_max_mass_error=mass_error,recurrent_winner_cells=winners))
    # Force topology convergence on a disposable native owner, not a checkpoint.
    n=32
    mesh=CorticalSynapticMesh(1,n,seed=31,connections_per_source=1,base_retention=.92)
    mesh.recurrent_targets.zero_()
    mesh.population_state.fill_(2.)
    weights=mesh.recurrent_connection_weights.clone()
    t,w=mesh.recurrent_targets.tolist(),weights.tolist()
    old=mesh.population_state[0].tolist()
    chemistry=MeshChemicalSnapshot(0,"awake",{"ach":.5},torch.tensor([[1.,0.,0.]]))
    out=mesh.integrate(torch.zeros(1,1,n),torch.ones(1),chemistry,0)
    ref=native_control(old,t,w,.92)
    candidate=capacity_transport(old,t,w,.92)
    torch.testing.assert_close(out.activity[0].double(),torch.tensor(ref,dtype=torch.float64),atol=2e-6,rtol=0.)
    assert torch.equal(mesh.recurrent_connection_weights,weights)
    assert mesh.total_steps==1 and mesh.total_updates==0
    return {"random_native_shadow":groups,
            "forced_native_hub":{"native_mass":float(out.activity.double().sum()),
                                 "candidate_shadow_mass":math.fsum(candidate.activity),
                                 "expected_post_decay_mass":candidate.expected_mass,
                                 "returned":candidate.returned,
                                 "native_recurrent_winners":int((out.final_source==-2).sum())}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reference-only",action="store_true")
    args=p.parse_args()
    out={"reference":reference_audit()}
    if not args.reference_only:
        out["native"]=native_audit()
    print(json.dumps(out,indent=2,allow_nan=False))
