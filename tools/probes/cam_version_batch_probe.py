"""Actual native same-context read-only query batch guard benchmark."""
import argparse,json,time,statistics
from pathlib import Path
from tools.probes.cam_native_phase48 import make,_build_forks,MODULES,MODE
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions,dht_version_trial
from ziwago.research.cam_version_batch import closed_version_batch
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def run(seed,load):
    c,*_=_build_forks(seed);keys=tuple(FactKey(f"entity-{k}","response",f"scenario-{k}") for k in range(load//8));pairs,dec,line=make(c,keys)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(
            c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["closed-batch",seed,manifest]),disposable=True)
        dht=index.owner.vsa_dht;allids=sorted(dht.episodes_vsa);assert len(allids)==load
        queries=tuple((dht.episode_slot_codes[e],m,3,5) for e in allids[:16] for m in (.25,.55))
        out=[]
        for key in keys[:2]:
            for n in sorted(set((1,4,16,min(32,len(queries))))):
                if n>len(queries):continue
                q=queries[:n];known=chrono[-1]["terminal_tick"];v=46
                timing={"per_query":[],"deferred":[]};values={};orders=[]
                for rep in range(4):
                    order=("per_query","deferred") if (seed+rep)%2 else ("deferred","per_query");orders.append(order)
                    for mode in order:
                        t=time.perf_counter();r=closed_version_batch(c,index,key,valid_at=v,known_at=known,queries=q,mode=mode,anchor_sha256=anchor,source_sha256=source,disposable=True)
                        timing[mode].append(time.perf_counter()-t)
                        if mode in values:assert values[mode]==r
                        else:values[mode]=r
                a,b=values["per_query"],values["deferred"]
                assert all(a[k]==b[k] for k in ("decision","rows","receipts"))
                # Explicit original independent scope per query as additional
                # semantics oracle; outside the timed batch measurements.
                for (cue,mis,top,ppr),x in zip(q,a["rows"],strict=True):
                    with dht_version_trial(index,key,valid_at=v,known_at=known,disposable=True) as (d,rs):
                        direct=dht.retrieve_multiprobe(cue,ca1_mismatch=mis,top_k=top);graph=dht.ppr_associative_recall(query_slot_codes=cue,top_k=ppr,_query_retrieval=direct)
                    assert d==a["decision"] and x==dict(direct=direct,ppr=graph)
                out.append(dict(key=key.__dict__,n=n,valid=v,known=known,orders=orders,timing=timing,values=values))
        assert _identity(c)==anchor
        print(seed,load,[(x["n"],statistics.median(x["timing"]["per_query"]),statistics.median(x["timing"]["deferred"])) for x in out],flush=True)
        return dict(seed=seed,load=load,source_sha256=source,stored=len(chrono),actual_training_ticks=int(c.chemistry.tick),batches=out,initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[787,797,809]);p.add_argument("--loads",type=int,nargs="+",default=[8,32,64]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or any(x not in (8,32,64) for x in a.loads):p.error("Bounded conditions")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_CLOSED_VERSION_BATCH",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
