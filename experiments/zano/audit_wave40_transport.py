"""Wave40 slot-by-slot transport and native source-competition shadow.

Default CI uses real native CPU Mesh owners with synthetic inputs. Optional
private anchor mode reads only the known Mesh attributes of a previously
receipt-verified G3 runtime. It does NOT restore/advance the full organism,
write the checkpoint, use raw private tensors in output, or claim ATP debit.
Run anchor mode against the exact runtime-source checkout.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from recurrent_transport import capacity_transport,native_control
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


def file_hash(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def private_anchor(path,receipt_path):
    receipt=json.loads(receipt_path.read_text())
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    assert runtime_source_sha256()==receipt["anchor"]["runtime_source_sha256"],"private anchor runtime source mismatch"
    # This is a local read-only analysis of a trusted artifact. A receipt
    # does not authenticate itself; obtain it separately from the native
    # save/preflight report. Do not print or publish private state bytes.
    assert path.is_file() and not path.is_symlink() and (path.stat().st_mode&0o077)==0
    assert path.stat().st_size==receipt["file_bytes"]
    assert file_hash(path)==receipt["file_sha256"]
    obj=torch.load(path,weights_only=True,mmap=True)
    assert obj["format"]==receipt["format"] and obj["anchor"]==receipt["anchor"]
    attrs=obj["state"]["moe_cortex"]["state"]["attributes"]["synaptic_mesh"]["attributes"]
    owner=CorticalSynapticMesh(attrs["n_zones"],attrs["n_population"],
                              connections_per_source=attrs["connections_per_source"])
    # All fields required by native integrate, not arbitrary restore or
    # reconstitution of the full checkpoint owner.
    for name in vars(owner):
        v=attrs[name]
        setattr(owner,name,v.clone() if torch.is_tensor(v) else deepcopy(v))
    result=inspect_owner(owner,"private_G3_mesh_attributes_on_exact_source")
    assert file_hash(path)==receipt["file_sha256"]
    result["file_hash_verified_before_after"]=True
    result["native_source_sha_verified"]=True
    result["physical_tick_at_anchor"]=receipt["anchor"]["physical_tick"]
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--anchor-file",type=Path);p.add_argument("--receipt-json",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    report={"scope":"offline activity mass and ownership shadow; no active ATP or learning changes",
            "synthetic":[]}
    for seed in (17,29,53):
        report["synthetic"].append(inspect_owner(CorticalSynapticMesh(2,32,seed=seed,
                                          connections_per_source=4),f"mesh-{seed}"))
    if args.anchor_file or args.receipt_json:
        if not (args.anchor_file and args.receipt_json):p.error("both private inputs required")
        report["private_anchor_aggregate"]=private_anchor(args.anchor_file,args.receipt_json)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":main()
