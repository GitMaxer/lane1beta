"""Actual native 32/64-record DHT empty-scope pruning scalability."""
import argparse,json,time,statistics
from pathlib import Path
from tools.probes.cam_native_phase48 import make,_build_forks,MODULES,MODE
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def run(seed,load):
    c,*_=_build_forks(seed);keys=tuple(FactKey(f"entity-{k}","response",f"scenario-{k}") for k in range(load//8));pairs,dec,line=make(c,keys)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        idx=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["closed-batch",seed,manifest]),disposable=True)
        dht=idx.owner.vsa_dht;allids=sorted(dht.episodes_vsa);assert len(allids)==load
        queries=tuple((dht.episode_slot_codes[e],m) for e in allids[:8] for m in (.25,.55))
        unknown=FactKey("absent-entity","response","absent-context")
        records=[]
        for label,key,valid,known in (("known",keys[0],46,end),("conflict",keys[0],16,end),("future",keys[0],46,0),("unknown",unknown,46,end)):
            for mode in ("native","expand"):
                result={};timing={False:[],True:[]}
                for rep in range(3):
                    for prune in ((False,True) if (seed+rep)%2 else (True,False)):
                        t=time.perf_counter();out=[]
                        with eligible_bucket_trial(idx,key,valid_at=valid,known_at=known,disposable=True,mode=mode,prune_empty=prune) as (decision,receipts,exp):
                            for q,m in queries:
                                direct=dht.retrieve_multiprobe(q,ca1_mismatch=m,top_k=3)
                                graph=dht.ppr_associative_recall(query_slot_codes=q,top_k=5,_query_retrieval=direct)
                                out.append(dict(direct=direct,ppr=graph))
                        timing[prune].append(time.perf_counter()-t);r=dict(decision=decision,rows=out,receipts=receipts,expansions=exp)
                        if prune in result:assert result[prune]==r
                        else:result[prune]=r
                a,b=result[False],result[True];assert a["decision"]==b["decision"] and a["expansions"]==b["expansions"]
                allowed=a["decision"]["allowed_ids"]
                assert bool(allowed)==(label=="known")
                if allowed:assert a==b
                else:
                    for x,y in zip(a["rows"],b["rows"],strict=True):
                        assert x["ppr"]==y["ppr"] and not x["ppr"]["ranked_episode_ids"]
                        assert not x["direct"]["top_episode_ids"] and y["direct"]==dict(x["direct"],inspected_records=0,speedup_vs_flat_scan=None)
                    for x,y in zip(a["receipts"],b["receipts"],strict=True):
                        if "actual_ids" in x:assert not x["actual_ids"] and y==dict(x,actual_inspected_records=0)
                        else:assert x==y
                records.append(dict(label=label,mode=mode,n=len(queries),timings=dict(reference=timing[False],pruned=timing[True]),reference=a,pruned=b))
        assert _identity(c)==anchor
        print(seed,load,[(r["label"],r["mode"],sum(x["actual_inspected_records"] for x in r["reference"]["receipts"] if "actual_ids" in x),sum(x["actual_inspected_records"] for x in r["pruned"]["receipts"] if "actual_ids" in x),statistics.median(r["timings"]["reference"]),statistics.median(r["timings"]["pruned"])) for r in records],flush=True)
        return dict(seed=seed,load=load,source_sha256=source,training_ticks=end,record_count=len(chrono),records=records,initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--load",type=int,choices=[32,64],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error("Require new output")
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SCOPE_PRUNING_SCALE",fixtures=[run(a.seed,a.load)],G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
