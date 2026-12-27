"""Wave40 slot-by-slot transport and native source-competition shadow.

Real disposable native CPU Mesh owners, synthetic inputs only. No private
checkpoint loader, live state writes, actual ATP or learning claims.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

from .recurrent_transport import capacity_transport,native_control
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot


def signature(owner):
    h=hashlib.sha256()
    for name,value in sorted(vars(owner).items()):
        h.update(name.encode())
        if torch.is_tensor(value):
            h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode())
            h.update(value.contiguous().numpy().tobytes())
        else:h.update(json.dumps(value,sort_keys=True,allow_nan=False).encode())
    return h.hexdigest()


def inspect_owner(owner,label):
    original=signature(owner)
    targets=owner.recurrent_targets
    weights=owner.recurrent_connection_weights
    t,w=targets.tolist(),weights.tolist()
    n=owner.n_population
    incidence=torch.zeros(n,dtype=torch.float64)
    incidence.scatter_add_(0,targets.reshape(-1),weights.double().reshape(-1))
    row_sum=weights.double().sum(dim=-1)
    result=dict(label=label,population=n,zones=owner.n_zones,fanout=owner.connections_per_source,
                active_contacts=int((weights>0).sum()),dead_rows=int((row_sum==0).sum()),
                max_weighted_in_degree=float(incidence.max()),
                max_nonzero_row_mass_error=float((row_sum[row_sum>0]-1).abs().max()),
                duplicate_positive_slots=sum(len([j for j,a in zip(tr,wr) if a>0])
                    -len(set(j for j,a in zip(tr,wr) if a>0)) for tr,wr in zip(t,w)),
                rows=[])
    for seed in (17,29,53):
        rng=torch.Generator().manual_seed(seed)
        for profile in ("anchor_silent","uniform_saturation","random_saturation","competing_zone"):
            o=deepcopy(owner)
            if profile=="uniform_saturation":o.population_state.fill_(2.)
            elif profile in ("random_saturation","competing_zone"):
                o.population_state.copy_(torch.rand(o.population_state.shape,generator=rng)*2)
            x=o.population_state[0].tolist()
            z=torch.zeros(o.n_zones,1,n)
            if profile=="competing_zone":
                z=torch.rand(z.shape,generator=rng)*(torch.rand(z.shape,generator=rng)<.3)
            gates=torch.full((o.n_zones,),1./o.n_zones) if profile=="competing_zone" else torch.ones(o.n_zones)
            tick=o.last_tick_id+1
            chem=MeshChemicalSnapshot(tick,"awake",{"ach":2.,"p_release":2.},
                                      torch.tensor([[1.,0.,0.]]*o.n_zones))
            # The exact native zero-recurrence shadow yields the same native
            # zonal candidate. Use full-activity native result independently.
            zonal=deepcopy(o);zonal.population_state.zero_()
            zone_out=zonal.integrate(z,gates,chem,tick)
            out=o.integrate(z,gates,chem,tick)
            retention=out.recurrent_retention
            old=native_control(x,t,w,retention)
            r=capacity_transport(x,t,w,retention,capture_contacts=True)
            sent=[[] for _ in range(n)];received=[[] for _ in range(n)]
            unique=set()
            for q in r.contacts:
                assert (q.source,q.slot) not in unique
                unique.add((q.source,q.slot))
                assert q.target==t[q.source][q.slot]
                assert abs(q.offered-q.delivered-q.returned)<1e-14
                sent[q.source].append(q.delivered);received[q.target].append(q.delivered)
            assert abs(sum(q.delivered for q in r.contacts)-r.delivered)<1e-9
            assert abs(sum(q.returned for q in r.contacts)-r.returned)<1e-9
            error=max(abs(retention*v-math.fsum(sent[i])+math.fsum(received[i])-r.activity[i])
                      for i,v in enumerate(x))
            assert error<1e-12
            zonal_activity=zone_out.activity[0].double()
            native_expected=torch.maximum(torch.tensor(old,dtype=torch.float64),zonal_activity)
            native_error=float((out.activity[0].double()-native_expected).abs().max())
            assert native_error<4e-6
            recurrence=torch.tensor(r.activity,dtype=torch.float64)
            # Candidate competition is shadow only: actual physiology retains
            # native winner. Do not equate transport flux with learning credit.
            selected=recurrence>zonal_activity
            source=torch.where(selected,torch.full_like(zone_out.final_source[0],-2),
                               zone_out.final_source[0])
            selected_flux=math.fsum(q.delivered for q in r.contacts if selected[q.target])
            overridden_flux=math.fsum(q.delivered for q in r.contacts if not selected[q.target])
            assert abs(selected_flux+overridden_flux-r.delivered)<1e-9
            result["rows"].append(dict(seed=seed,profile=profile,retention=retention,
                native_recurrent_mass=math.fsum(old),candidate_recurrent_mass=math.fsum(r.activity),
                expected_post_decay_mass=r.expected_mass,returned=r.returned,delivered=r.delivered,
                precompetition_selected_flux=selected_flux,precompetition_overridden_flux=overridden_flux,
                source_changes=int((source!=out.final_source[0]).sum()),
                max_contact_balance_error=error,native_control_max_error=native_error,
                actual_native_calls=2,physical_organism_ticks=0))
    assert signature(owner)==original
    return result


def clamp_free_counterexample():
    """Equal mass and unclipped native recurrence do not imply source parity."""
    from ziwago.cortex.moe_cortex import _zonal_winner_eligibility
    owner=CorticalSynapticMesh(1,3,seed=31,connections_per_source=1,
                               base_retention=.92)
    owner.recurrent_targets.copy_(torch.tensor([[1],[2],[0]]))
    owner.zone_targets.copy_(torch.tensor([[[0],[1],[2]]]))
    owner.recurrent_connection_weights.fill_(1.)
    owner.zone_connection_weights.fill_(1.)
    owner.population_state.copy_(torch.tensor([[2.,1.8,1.9]]))
    t=((1,),(2,),(0,))
    w=((1.,),)*3
    x=(2.,1.8,1.9)
    old=native_control(x,t,w,.92)
    cand=capacity_transport(x,t,w,.92,capture_contacts=True)
    assert max(old)<2. and abs(math.fsum(old)-cand.expected_mass)<1e-12
    assert cand.returned>0. and abs(math.fsum(cand.activity)-math.fsum(old))<1e-12
    spikes=torch.tensor([[[1.7751,0.,0.]]])
    chem=MeshChemicalSnapshot(0,"awake",{"ach":.5,"p_release":1.},
                              torch.tensor([[1.,0.,0.]]))
    pattern=owner.integrate(spikes,torch.ones(1),chem,0)
    actual_source=int(pattern.final_source[0,0])
    assert actual_source==-2 and float(owner.eligibility[0,0,0])==0.
    assert cand.activity[0]<float(spikes[0,0,0])<old[0]
    # Hypothetical source and eligibility, never applied to the owner.
    proposed_source=pattern.final_source.clone()
    proposed_source[0,0]=0
    proposed_drive=_zonal_winner_eligibility(spikes,proposed_source,
                                              owner.zone_targets,owner.zone_connection_weights)
    assert float(proposed_drive[0,0,0])==1.
    assert owner.total_steps==1 and owner.total_updates==0
    return dict(native_recurrent=old,candidate_recurrent=cand.activity,
                candidate_returned=cand.returned,native_clamp_loss=0.,
                native_source=actual_source,candidate_shadow_source=0,
                actual_native_eligibility=float(owner.eligibility[0,0,0]),
                candidate_hypothetical_drive=float(proposed_drive[0,0,0]),
                owner_learning_updates=owner.total_updates)

def main():
    torch.set_num_threads(1)
    report={"scope":"offline activity mass and ownership shadow; no active ATP or learning changes",
            "synthetic":[]}
    for seed in (17,29,53):
        report["synthetic"].append(inspect_owner(CorticalSynapticMesh(2,32,seed=seed,
                                          connections_per_source=4),f"mesh-{seed}"))
    report["clamp_free_counterexample"]=clamp_free_counterexample()
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":main()
