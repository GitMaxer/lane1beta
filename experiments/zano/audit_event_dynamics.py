"""Wave43 real CPU audit: evolving inputs, cost arbitration, exact native oracle.

All methods seal once. Rotating endpoint timings include cache invalidation,
preparation, causal timing policy, actual shadow ticks and source checks.
Separate capture runs validate every public field and both traces per tick.
"""
from dataclasses import fields
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2]


def native():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from dual_time import Epoch
    from native_dual_time import HeldInput,replay
    from native_factorized_dynamics import factorized_replay,NATIVE_SOURCE_SHA256
    from native_event_dynamics import event_replay

    torch.set_num_threads(1)
    modes=("full","always","wave42_full","wave42_witness","event_field",
           "event_edges","event_recurrent","event_adaptive")

    def fixture(n,z,k,seed,regime,epochs):
        g=torch.Generator().manual_seed(seed)
        rand=lambda shape:torch.rand(shape,generator=g)
        o=CorticalSynapticMesh(z,n,seed=seed,connections_per_source=k)
        o.population_state.copy_(rand((1,n))*2)
        o.eligibility.copy_(rand(o.eligibility.shape)*8)
        o.recurrent_eligibility.copy_(rand(o.recurrent_eligibility.shape)*8)
        for w in (o.zone_connection_weights,o.recurrent_connection_weights):
            x=.01+rand(w.shape)
            w.copy_(x/x.sum(dim=-1,keepdim=True))
        sp=.1+rand((z,1,n))
        w=.1+rand((z,))
        chem=torch.stack((.4+.6*rand((z,)),.2*rand((z,)),2*rand((z,))),dim=1)
        if regime=="sparse_recurrent":
            dest=torch.arange(n,dtype=torch.long).view(n,1).expand(n,k)
            o.zone_targets=dest.unsqueeze(0).expand(z,n,k).clone()
            o.recurrent_targets=dest.clone()
            o.zone_connection_weights.fill_(1/k)
            o.recurrent_connection_weights.fill_(1/k)
            sp.fill_(.1)
            sp[0].fill_(.8)
            w.fill_(1.)
            chem[:,0].fill_(1.)
            chem[:,1].zero_()
            o.population_state.zero_()
        start=0
        ach,release=1.,1.
        s=[]
        for i in range(epochs):
            sp,w,chem=sp.clone(),w.clone(),chem.clone()
            row=(i*3+seed)%z
            if regime=="dense":
                sp=.1+rand((z,1,n))*1.5
                w=.1+rand((z,))
                chem=torch.stack((rand((z,)),.3*rand((z,)),2*rand((z,))),dim=1)
                ach=.2+float(rand(()))*1.8
                release=.2+float(rand(()))*1.8
                ticks=(1,1,2,4)[i%4]
            elif regime=="sparse_recurrent":
                # Changes one source and one physical destination. The other
                # populations stay at the same winning zonal drive.
                sp[0,0,(i//8)%n]=.1 if i%2 else .95
                ticks=1
            else:
                mode=i%8
                if mode in (0,1,7):sp[row]=rand((1,n))*1.5
                elif mode==2:chem[row,0]=float(rand(()))
                elif mode==3:w[row]=float(rand(()))
                elif mode==4:ach=.2+float(rand(()))*1.8
                elif mode==5:chem[:,2]=rand((z,))*2 # observable load only
                elif mode==6:release=.1+float(rand(()))*1.9
                ticks=(1,2,1,4,1,8,2,4)[mode]
            s.append(HeldInput(Epoch(start,start+ticks),sp,w,chem,ach,release))
            start+=ticks
        return o,s

    def execute(o,s,m,capture=False):
        if m in ("full","always"):
            return replay(o,s,enabled=m=="always",capture=capture)
        if m.startswith("wave42"):
            return factorized_replay(o,s,fixed_witness=m.endswith("witness"),capture=capture)
        return event_replay(o,s,adaptive=m=="event_adaptive",edge_tables=m!="event_field",
                            recurrent_cache=m in ("event_recurrent","event_adaptive"),capture=capture)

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

    def counters(m,x,z,n,k):
        if m.startswith("event"):
            return {**x.counters,"cache_peak_bytes":x.cache_peak_bytes,"trace_only_ticks":0}
        event=x.factorized_calls if m.startswith("wave42") else 0
        projected=x.zonal_projections if m.startswith("wave42") else x.native_calls
        return dict(native_ticks=x.native_calls,event_ticks=event,native_shadow_ticks=0,
                    projected_rows=projected*z,projection_calls=projected,
                    chemical_rows=projected*z,qualified_rows=projected*z,
                    winner_reductions=projected,edge_table_rows=x.prepared_edge_tables*z if m.startswith("wave42") else 0,
                    recurrent_contacts=(x.native_calls+event)*n*k,
                    recurrent_full_ticks=x.native_calls+event,recurrent_partial_ticks=0,
                    recurrent_reused_ticks=0,trace_only_ticks=x.trace_only_ticks,
                    cache_peak_bytes=x.cache_peak_bytes if m.startswith("wave42") else 0)

    workloads=[]
    definitions=((64,4,4,843,"local",64),(512,8,6,857,"local",64),(1024,12,8,859,"local",64),
                 (64,4,4,863,"dense",64),(512,8,6,877,"dense",64),(1024,12,8,881,"dense",64),
                 (1024,8,4,883,"sparse_recurrent",96))
    for wi,(n,z,k,seed,regime,epochs) in enumerate(definitions):
        o,s=fixture(n,z,k,seed,regime,epochs)
        # Exact owner immutability without regenerating the large graph.
        from copy import deepcopy
        untouched=deepcopy(o)
        ticks=s[-1].epoch.end
        timings={m:[] for m in modes}
        reps=[]
        for rep in range(3):
            offset=(2*rep+wi)%len(modes)
            order=modes[offset:]+modes[:offset]
            results={}
            for m in order:
                begin=perf_counter_ns()
                results[m]=execute(o,s,m)
                timings[m].append((perf_counter_ns()-begin)/1e9)
            counts={m:counters(m,results[m],z,n,k) for m in modes}
            for m,x in results.items():
                owner_parity(results["full"].owner,x.owner)
                c=counts[m]
                assert c["native_ticks"]+c["event_ticks"]+c["trace_only_ticks"]==ticks
                assert c["recurrent_full_ticks"]+c["recurrent_partial_ticks"]+c["recurrent_reused_ticks"]==c["native_ticks"]+c["event_ticks"]+c["native_shadow_ticks"]
                if m.startswith("event"):
                    assert c["native_shadow_ticks"]==(c["event_ticks"]+31)//32
                    assert c["projected_rows"]>=z*(c["native_ticks"]+c["native_shadow_ticks"])
                    assert c["recurrent_contacts"]<=(ticks+c["native_shadow_ticks"])*n*k
                    assert c["cache_peak_bytes"]<=64*1024*1024
            if regime=="sparse_recurrent":
                assert counts["event_recurrent"]["recurrent_partial_ticks"]>0
                assert counts["event_recurrent"]["recurrent_contacts"]<counts["event_edges"]["recurrent_contacts"]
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
            reps.append(dict(rep=rep,counters=counts,frame_parity_ticks=captured,
                             adaptive_receipts=results["event_adaptive"].epoch_receipts,
                             event_recurrent_receipts=results["event_recurrent"].epoch_receipts))
            del results
        workloads.append(dict(width=n,zones=z,fanout=k,seed=seed,regime=regime,epochs=epochs,ticks=ticks,
                              raw_seconds=timings,median_seconds={m:statistics.median(timings[m]) for m in modes},
                              frame_parity_ticks=sum(r["frame_parity_ticks"] for r in reps),endpoint_parity_runs=3,reps=reps))
    total={m:sum(w["median_seconds"][m] for w in workloads) for m in modes}
    totals={m:{k:sum(r["counters"][m][k] for w in workloads for r in w["reps"])
               for k in workloads[0]["reps"][0]["counters"][m]} for m in modes}
    for m in modes:
        totals[m]["cache_peak_bytes"]=max(r["counters"][m]["cache_peak_bytes"] for w in workloads for r in w["reps"])
    return dict(scope="single-thread CPU B1 sealed recorded inputs, no live trainer/energy/GPU claim",
                qualification_sha256=NATIVE_SOURCE_SHA256,workloads=workloads,aggregate_seconds=total,
                aggregate_counters=totals,frame_parity_ticks=sum(w["frame_parity_ticks"] for w in workloads),
                endpoint_parity_runs=sum(w["endpoint_parity_runs"] for w in workloads))


if __name__=="__main__":
    print(json.dumps(native(),indent=2,allow_nan=False))
