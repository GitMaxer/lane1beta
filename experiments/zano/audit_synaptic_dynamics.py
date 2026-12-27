"""Wave44 native CPU benchmark: ordered reverse incidence, C fusion, local rewiring.

Compilation is a process-once separately reported cost. All measured runs
include sealing, sign gate, cache/index build, index patches, actual native
shadow ticks and per-tick work. Full independent captured native parity.
"""
from dataclasses import fields
from copy import deepcopy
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
    from native_event_dynamics import event_replay
    from native_synaptic_dynamics import synaptic_replay,ContactMove,WiringEvent,NATIVE_SOURCE_SHA256
    from synaptic_kernel import kernel,SOURCE_SHA256
    from test_native_synaptic_dynamics import wired_native

    torch.set_num_threads(1)
    _,compile_ns=kernel()
    main_modes=("full","wave43_edges","wave43_recurrent","indexed_projection","fused_dense","fused_indexed")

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
        if regime in ("sparse_recurrent","rewiring"):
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
        s,events=[],[]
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
            elif regime in ("sparse_recurrent","rewiring"):
                sp[0,0,(i//8)%n]=.1 if i%2 else .95
                ticks=1
                if regime=="rewiring" and i%4==0:
                    src=(i//4)%n
                    events.append(WiringEvent(start,tuple(ContactMove(src,j,(src+3+j+i)%n)
                                                          for j in range(min(k,3)))))
            else:
                mode=i%8
                if mode in (0,1,7):sp[row]=rand((1,n))*1.5
                elif mode==2:chem[row,0]=float(rand(()))
                elif mode==3:w[row]=float(rand(()))
                elif mode==4:ach=.2+float(rand(()))*1.8
                elif mode==5:chem[:,2]=rand((z,))*2
                elif mode==6:release=.1+float(rand(()))*1.9
                ticks=(1,2,1,4,1,8,2,4)[mode]
            s.append(HeldInput(Epoch(start,start+ticks),sp,w,chem,ach,release))
            start+=ticks
        return o,s,tuple(events)

    def execute(o,s,events,m,capture=False):
        if m=="full":
            return wired_native(o,s,events,capture) if events else replay(o,s,capture=capture)
        if m.startswith("wave43"):
            return event_replay(o,s,recurrent_cache=m.endswith("recurrent"),capture=capture)
        return synaptic_replay(o,s,indexed=m!="fused_dense",fused=m!="indexed_projection",
                               wiring_events=events,require_compiled=True,capture=capture)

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

    def counters(m,x,z,n,k,ticks,events):
        if m=="full":
            return dict(native_ticks=ticks,event_ticks=0,native_shadow_ticks=0,
                        projected_rows=z*ticks,recurrent_contacts=n*k*ticks,
                        recurrent_full_ticks=ticks,recurrent_partial_ticks=0,recurrent_reused_ticks=0,
                        routing_contact_visits=0,fused_ticks=0,wiring_moves=sum(len(e.moves) for e in events),
                        index_moves=0,index_build_ns=0,cache_peak_bytes=0)
        c=x.counters
        names=("native_ticks","event_ticks","native_shadow_ticks","projected_rows","recurrent_contacts",
               "recurrent_full_ticks","recurrent_partial_ticks","recurrent_reused_ticks",
               "routing_contact_visits","fused_ticks","wiring_moves","index_moves")
        return dict({name:c.get(name,0) for name in names},index_build_ns=getattr(x,"index_build_ns",0),
                    cache_peak_bytes=x.cache_peak_bytes)

    workloads=[]
    definitions=((64,4,4,843,"local",64),(512,8,6,857,"local",64),(1024,12,8,859,"local",64),
                 (64,4,4,863,"dense",64),(512,8,6,877,"dense",64),(1024,12,8,881,"dense",64),
                 (1024,8,4,883,"sparse_recurrent",96),(1024,8,8,887,"rewiring",96))
    for wi,(n,z,k,seed,regime,epochs) in enumerate(definitions):
        o,s,events=fixture(n,z,k,seed,regime,epochs)
        untouched=deepcopy(o)
        ticks=s[-1].epoch.end
        modes=main_modes if not events else ("full","indexed_projection","fused_dense","fused_indexed")
        timings={m:[] for m in modes}
        reps=[]
        for rep in range(3):
            offset=(2*rep+wi)%len(modes)
            order=modes[offset:]+modes[:offset]
            results={}
            for m in order:
                begin=perf_counter_ns()
                results[m]=execute(o,s,events,m)
                timings[m].append((perf_counter_ns()-begin)/1e9)
            counts={m:counters(m,results[m],z,n,k,ticks,events) for m in modes}
            for m,x in results.items():
                owner_parity(results["full"].owner,x.owner)
                c=counts[m]
                assert c["native_ticks"]+c["event_ticks"]==ticks
                assert c["recurrent_full_ticks"]+c["recurrent_partial_ticks"]+c["recurrent_reused_ticks"]==ticks+c["native_shadow_ticks"]
                assert c["recurrent_contacts"]<=(ticks+c["native_shadow_ticks"])*n*k
                if m in ("indexed_projection","fused_dense","fused_indexed"):
                    assert x.fallback_reason is None
                    assert c["native_shadow_ticks"]==(ticks+31)//32
                    assert c["fused_ticks"]==(ticks if m.startswith("fused") else 0)
                    assert c["cache_peak_bytes"]<=64*1024*1024
                    if events:
                        assert c["wiring_moves"]==sum(len(e.moves) for e in events)
                        assert c["index_moves"]==(c["wiring_moves"] if m!="fused_dense" else 0)
            if regime=="sparse_recurrent":
                assert counts["fused_indexed"]["recurrent_partial_ticks"]>0
                assert counts["fused_indexed"]["recurrent_contacts"]<counts["fused_dense"]["recurrent_contacts"]
            owner_parity(o,untouched)
            captured=0
            if rep==0:
                reference=execute(o,s,events,"full",capture=True)
                for m in modes[1:]:
                    actual=execute(o,s,events,m,capture=True)
                    frame_parity(reference,actual)
                    owner_parity(actual.owner,results[m].owner)
                    del actual
                captured=len(reference.frames)
                del reference
            reps.append(dict(rep=rep,counters=counts,frame_parity_ticks=captured,
                             indexed_receipts=results["fused_indexed"].epoch_receipts))
            del results
        workloads.append(dict(width=n,zones=z,fanout=k,seed=seed,regime=regime,epochs=epochs,ticks=ticks,
                              modes=modes,raw_seconds=timings,
                              median_seconds={m:statistics.median(timings[m]) for m in modes},
                              frame_parity_ticks=sum(r["frame_parity_ticks"] for r in reps),
                              endpoint_parity_runs=3,reps=reps))
    comparison=[w for w in workloads if w["regime"]!="rewiring"]
    total={m:sum(w["median_seconds"][m] for w in comparison) for m in main_modes}
    totals={m:{k:sum(r["counters"][m][k] for w in comparison for r in w["reps"])
               for k in comparison[0]["reps"][0]["counters"][m]} for m in main_modes}
    for m in main_modes:
        totals[m]["cache_peak_bytes"]=max(r["counters"][m]["cache_peak_bytes"] for w in comparison for r in w["reps"])
    return dict(scope="Linux x86-64 CPU B1 sealed recorded inputs, no live trainer/energy/GPU claim",
                native_source_sha256=NATIVE_SOURCE_SHA256,kernel_source_sha256=SOURCE_SHA256,
                one_time_compile_ns=compile_ns,workloads=workloads,aggregate_seconds=total,
                aggregate_counters=totals,frame_parity_ticks=sum(w["frame_parity_ticks"] for w in workloads),
                endpoint_parity_runs=sum(w["endpoint_parity_runs"] for w in workloads),
                frame_mode_comparisons=sum(w["frame_parity_ticks"]*(len(w["modes"])-1) for w in workloads))


if __name__=="__main__":
    print(json.dumps(native(),indent=2,allow_nan=False))
