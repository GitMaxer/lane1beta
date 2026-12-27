"""Wave42: single-thread CPU native oracle vs two held-field ablations.

All modes seal once. Timed runs are endpoint-only, including source
verification, field preparation, native verification and trace tails.
First repetition is independently captured for exact frame/owner parity.
No trainer, GPU, actual physical energy, or speech claim.
"""
from dataclasses import fields
import argparse
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[3]


def native():
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from .held_mesh_replay import Epoch
    from .held_mesh_replay import HeldInput,replay
    from .native_factorized_dynamics import factorized_replay,NATIVE_SOURCE_SHA256

    torch.set_num_threads(1)
    modes=("full","always","field_full","factorized_full","field_witness","factorized_witness")

    def fixture(n,z,k,seed,variant,epochs,ticks):
        rng=np.random.default_rng(seed)
        o=CorticalSynapticMesh(z,n,seed=seed,connections_per_source=k)
        o.population_state=torch.tensor(rng.uniform(0,2,(1,n)),dtype=torch.float32)
        o.eligibility.copy_(torch.tensor(rng.uniform(0,8,o.eligibility.shape),dtype=torch.float32))
        o.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0,8,o.recurrent_eligibility.shape),dtype=torch.float32))
        if variant:
            # Distinct bounded nonuniform synaptic weights, normalized per
            # source, not a loaded trained checkpoint.
            for w in (o.zone_connection_weights,o.recurrent_connection_weights):
                values=rng.uniform(.01,1,w.shape)
                w.copy_(torch.tensor(values/values.sum(axis=-1,keepdims=True),dtype=torch.float32))
        labels=["dense","quiet","mixed","asymmetric","release_zero","dense"]*(epochs//6)
        if variant:rng.shuffle(labels)
        schedule=[]
        for i,label in enumerate(labels):
            weights=rng.uniform(.2,1.0,z)
            weights=weights/weights.sum()
            chemistry=np.zeros((z,3))
            chemistry[:,0]=rng.uniform(.65,1,z)
            chemistry[:,1]=rng.uniform(0,.15,z)
            chemistry[:,2]=rng.uniform(0,2,z)
            if label=="dense":
                spikes=rng.uniform(.8,1.5,(z,1,n))
                ach,release=.5,2.
            elif label=="quiet":
                spikes=np.zeros((z,1,n))
                ach,release=2.,1.
            elif label=="mixed":
                spikes=np.zeros(z*n)
                idx=rng.choice(z*n,max(1,int(.15*z*n)),replace=False)
                spikes[idx]=rng.uniform(.1,1,idx.size)
                spikes=spikes.reshape(z,1,n)
                chemistry[:,0]*=.5
                ach,release=2.,.8
            elif label=="asymmetric":
                spikes=np.zeros((z,1,n))
                spikes[(i+seed)%z]=rng.uniform(.4,.8,(1,n))
                chemistry[(i+seed)%z,0]=1.
                chemistry[(i+seed)%z,1]=0.
                ach,release=1.5,1.
            else:
                spikes=rng.uniform(.2,1.,(z,1,n))
                ach,release=.7,0.
            schedule.append(HeldInput(Epoch(i*ticks,(i+1)*ticks),
                                      torch.tensor(spikes,dtype=torch.float32),
                                      torch.tensor(weights,dtype=torch.float32),
                                      torch.tensor(chemistry,dtype=torch.float32),ach,release))
        return o,schedule

    def equal(x,y):
        return torch.equal(x.view(torch.int32),y.view(torch.int32)) if x.dtype==torch.float32 else torch.equal(x,y)

    def owner_parity(a,b):
        assert set(vars(a))==set(vars(b))
        for k,x in vars(a).items():
            y=getattr(b,k)
            if torch.is_tensor(x):assert equal(x,y),k
            else:assert x==y,k

    def frame_parity(a,b):
        assert len(a.frames)==len(b.frames)
        for x,y in zip(a.frames,b.frames):
            for f in fields(x):
                v,w=getattr(x,f.name),getattr(y,f.name)
                if torch.is_tensor(v):assert equal(v,w),(x.tick_id,f.name)
                else:assert v==w,(x.tick_id,f.name)
        owner_parity(a.owner,b.owner)

    def execute(o,s,m,capture=False):
        if m in ("full","always"):
            return replay(o,s,enabled=m=="always",capture=capture)
        return factorized_replay(o,s,fixed_witness=m.endswith("witness"),
                                 edge_cache=m.startswith("factorized"),capture=capture)

    def counters(m,x):
        if m in ("full","always"):
            return dict(native_calls=x.native_calls,factorized_calls=0,
                        trace_only_ticks=x.trace_only_ticks,zonal_projections=x.native_calls,
                        prepared_fields=0,prepared_edge_tables=0,witness_checks=x.witness_checks,
                        verification_ticks=0,cache_peak_bytes=0,prepare_ns=0)
        return dict(native_calls=x.native_calls,factorized_calls=x.factorized_calls,
                    trace_only_ticks=x.trace_only_ticks,zonal_projections=x.zonal_projections,
                    prepared_fields=x.prepared_fields,prepared_edge_tables=x.prepared_edge_tables,
                    witness_checks=x.witness_checks,verification_ticks=x.verification_ticks,
                    cache_peak_bytes=x.cache_peak_bytes,prepare_ns=x.prepare_ns)

    workloads=[]
    definitions=((32,2,3,641,0,6,24),(32,2,3,643,1,6,24),
                 (128,4,4,647,0,6,24),(128,4,4,653,1,6,24),
                 (1024,4,4,659,0,6,16),(1024,4,4,661,1,6,16))
    for wi,(n,z,k,seed,variant,epochs,ticks) in enumerate(definitions):
        o,s=fixture(n,z,k,seed,variant,epochs,ticks)
        untouched,_=fixture(n,z,k,seed,variant,epochs,ticks)
        timings={m:[] for m in modes}
        reps=[]
        for rep in range(3):
            offset=(2*rep+wi)%len(modes)
            order=modes[offset:]+modes[:offset]
            results={}
            for m in order:
                start=perf_counter_ns()
                results[m]=execute(o,s,m)
                timings[m].append((perf_counter_ns()-start)/1e9)
            counts={m:counters(m,x) for m,x in results.items()}
            for m,x in results.items():
                owner_parity(results["full"].owner,x.owner)
                c=counts[m]
                assert c["native_calls"]+c["factorized_calls"]+c["trace_only_ticks"]==epochs*ticks
                if m not in ("full","always"):
                    assert c["prepared_fields"]<=epochs
                    assert c["native_calls"]>=epochs
                    assert all(r["native_calls"]>=1 for r in x.epoch_receipts)
                    assert all(not r["edge_cache_fallback"] for r in x.epoch_receipts)
                    assert c["prepared_edge_tables"]==(2*c["prepared_fields"] if m.startswith("factorized") else 0)
                    assert c["zonal_projections"]==c["native_calls"]+c["prepared_fields"]
                    if m.endswith("full"):
                        assert c["native_calls"]==epochs and c["trace_only_ticks"]==0
            owner_parity(o,untouched)
            captured=0
            if rep==0:
                reference=execute(o,s,"full",capture=True)
                for m in modes[1:]:
                    actual=execute(o,s,m,capture=True)
                    frame_parity(reference,actual)
                    owner_parity(actual.owner,results[m].owner)
                    del actual
                captured=len(reference.frames)
                del reference
            reps.append(dict(rep=rep,frame_parity_ticks=captured,counters=counts,
                             factorized_witness_receipts=results["factorized_witness"].epoch_receipts))
        med={m:statistics.median(timings[m]) for m in modes}
        workloads.append(dict(width=n,zones=z,fanout=k,seed=seed,variant=variant,epochs=epochs,
                              ticks=ticks,raw_seconds=timings,median_seconds=med,reps=reps,
                              frame_parity_ticks=sum(r["frame_parity_ticks"] for r in reps),
                              endpoint_parity_runs=3))

    # Constructed actual native identity-contact control: long convergence,
    # candidate equality cannot admit trace replay until the next real
    # native tick agrees. Also verify fully stable boundary allocates no field.
    controls={}
    for label,quiet in (("delayed_native_verification",False),("fixed_boundary",True)):
        n=16
        o=CorticalSynapticMesh(2,n,seed=667,connections_per_source=1)
        o.zone_targets=torch.arange(n,dtype=torch.long).view(1,n,1).expand(2,n,1).clone()
        o.recurrent_targets=torch.arange(n,dtype=torch.long).view(n,1).clone()
        o.population_state.fill_(0. if quiet else 1.5)
        o.eligibility.fill_(2.)
        o.recurrent_eligibility.fill_(3.)
        spikes=torch.zeros(2,1,n)
        if not quiet:spikes[0].fill_(1.)
        s=[HeldInput(Epoch(0,64),spikes,torch.tensor([1.,0.]),torch.tensor([[1.,0.,0.],[1.,0.,0.]]),2.,.1)]
        reference=replay(o,s,capture=True)
        a=replay(o,s,enabled=True,capture=True)
        b=factorized_replay(o,s,fixed_witness=True,capture=True)
        frame_parity(reference,a)
        frame_parity(reference,b)
        assert not o.total_steps
        if quiet:
            assert b.native_calls==1 and b.prepared_fields==0 and b.trace_only_ticks==63
        else:
            assert b.native_calls==2 and b.verification_ticks==1 and b.prepared_fields==1
            assert b.epoch_receipts[0]["admitted_at"]==a.epoch_receipts[0]["admitted_at"]+1
        controls[label]=dict(reference_receipts=a.epoch_receipts,factorized_receipts=b.epoch_receipts,
                             frame_parity_ticks=len(reference.frames),terminal_parity=True)
    total={m:sum(w["median_seconds"][m] for w in workloads) for m in modes}
    totals={m:{k:sum(r["counters"][m][k] for w in workloads for r in w["reps"])
               for k in workloads[0]["reps"][0]["counters"][m]} for m in modes}
    # Cache peak is a max, never the summed per-run cache.
    for m in modes:
        totals[m]["cache_peak_bytes"]=max(r["counters"][m]["cache_peak_bytes"]
                                          for w in workloads for r in w["reps"])
    return dict(scope="single-thread CPU sealed B1 held replay; no trainer or energy claim",
                qualification_sha256=NATIVE_SOURCE_SHA256,workloads=workloads,aggregate_seconds=total,
                aggregate_counters=totals,frame_parity_ticks=sum(w["frame_parity_ticks"] for w in workloads),
                endpoint_parity_runs=sum(w["endpoint_parity_runs"] for w in workloads),controls=controls)


def main():
    parser=argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(native(),indent=2,allow_nan=False))

if __name__=="__main__":main()
