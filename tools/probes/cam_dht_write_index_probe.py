"""Actual native acquired addresses plus separately labeled synthetic scale writes."""
import argparse,copy,gzip,json,random
from pathlib import Path
from statistics import median
from ziwago.research.cam_dht_write_index import Write,owner_sha,closed_write_batch
from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus


def workload(h,ops,source,repeats):
    start=owner_sha(h);rows=[];queries=None
    base=dict(next_id=h.next_ep_id,capacity=h.shard_capacity,resident=list(h.episodes_vsa),
        forward={str(i):list(v) for i,v in h.episode_to_concepts.items()},
        reverse={k:list(v) for k,v in h.concept_to_episodes.items()})
    for rep in range(repeats):
        order=("native","indexed") if rep%2==0 else ("indexed","native")
        owners={};rec={}
        for mode in order:
            owners[mode],rec[mode]=closed_write_batch(h,ops,mode=mode,owner_sha256=start,
                source_sha256=source,disposable=True)
        a,b=owners["native"],owners["indexed"]
        assert a.__dict__==b.__dict__ and rec["native"]["final_sha256"]==rec["indexed"]["final_sha256"]
        assert owner_sha(h)==start
        if queries is None:
            queries=[]
            # Query actual surviving and newly written addresses, and evicted
            # old addresses. The actual native DHT direct+PPR API is authoritative.
            selected=list(ops[::max(1,len(ops)//8)])
            old=list(h.episode_slot_codes.values())
            selected.extend(Write(tuple(c),.5,.2) for c in old[::max(1,len(old)//8)])
            for j,op in enumerate(selected):
                options=dict(ca1_mismatch=(.05,.25,.5,.75)[j%4],top_k=3)
                x=a.retrieve_multiprobe(op.slots,**options);y=b.retrieve_multiprobe(op.slots,**options)
                p=a.ppr_associative_recall(query_slot_codes=op.slots,max_iters=3,top_k=3)
                q=b.ppr_associative_recall(query_slot_codes=op.slots,max_iters=3,top_k=3)
                assert x==y and p==q
                queries.append(dict(direct=x,graph=p,paired_receipt_sha256=data_sha256([x,p]),exact=True))
        rows.append(dict(order=list(order),receipts=rec))
    return dict(base=base,operations=[dict(slots=x.slots,salience=x.salience,mismatch=x.mismatch,concepts=x.concepts) for x in ops],
        repeats=rows,queries=queries,initial_restored=True)


def native(seed,load,*,workload_fn=workload):
    from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
    from ziwago.research.cam_stepwise import _identity
    c,old,*_=_build_forks(seed);wave,*_=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,idx=curriculum(c,old,1,"cam_dht_write_old")
        pilot,plan=_wave(c,make,idx,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        actual,_=_wave(c,make,idx,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
        _same_exposure(pilot,actual);ticks=actual["physical_ticks"]
        if load==32:
            state=c.export_runtime_state();anchor=data_sha256(state);make,idx=curriculum(c,wave,1,"cam_dht_write_second")
            pilot,plan=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
            restore(state,anchor);actual,_=_wave(c,make,idx,2,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,actual);ticks+=actual["physical_ticks"]
        owner=c.life.hippo.episodic.vsa_dht;assert len(owner.episodes_vsa)==load
        anchor=_identity(c);h=copy.deepcopy(owner);h.shard_capacity=load
        # The input values are the actual acquired addresses and metadata.
        # Subsequent detached native DHT writes are not extra physical ticks.
        ops=tuple(Write(tuple(h.episode_slot_codes[i]),float(h.episodes_vsa[i][1]),.25,
                  tuple(h.episode_to_concepts.get(i,()))) for i in sorted(h.episodes_vsa))
        result=workload_fn(h,ops,source,2);assert _identity(c)==anchor
        return dict(kind="native_acquired_address_replay",seed=seed,load=load,actual_acquisition_ticks=ticks,
            source_sha256=source,core_owner_preserved=True,**result)
    finally:restore(origin,init)


def stress(seed,load,*,workload_fn=workload):
    source=runtime_source_sha256();h=SBCVSAShardedHippocampus(shard_capacity=load,seed=seed)
    rng=random.Random(seed)
    def op(i):
        slots=tuple(tuple(rng.randrange(64) for _ in range(16)) for _ in range(4))
        concepts=(f"unique-{i}",f"group-{i%64}",f"group-{i%64}") if i%7==0 else (f"unique-{i}",f"group-{i%64}")
        return Write(slots,.5+(i%5)*.1,.25,concepts)
    # Synthetic input scale fixture via genuine native DHT API, no claim of
    # native organism acquisition or semantic learning at this capacity.
    for i in range(load):
        x=op(i);h.store_composite_episode(x.slots,x.salience,x.mismatch,x.concepts)
    ops=tuple(op(i) for i in range(load,load+128))
    return dict(kind="synthetic_input_native_storage_scale",seed=seed,load=load,actual_acquisition_ticks=0,
        source_sha256=source,**workload_fn(h,ops,source,2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=("native","stress"),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    row=native(a.seed,a.load) if a.kind=="native" else stress(a.seed,a.load)
    with gzip.open(a.out,"xt") as f:json.dump(dict(status="ACTUAL_NATIVE_CLOSED_DHT_WRITE_INDEX",fixtures=[row],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    print(a.kind,a.seed,a.load,[(r["receipts"]["native"]["kernel_ms"],r["receipts"]["indexed"]["kernel_ms"],r["receipts"]["native"]["total_ms"],r["receipts"]["indexed"]["total_ms"]) for r in row["repeats"]],flush=True)
if __name__=="__main__":main()
