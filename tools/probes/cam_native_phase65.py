"""Actual native PPR repeated-query adjacency compile, all and valid metadata contexts."""
import argparse,json,time,statistics
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
from tools.probes.cam_native_phase48 import make,_build_forks,MODULES,MODE
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions,resolve_native_eligibility,_native_version_scope
from ziwago.research.cam_compiled_ppr import compile_native_adjacency,compiled_ppr_trial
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
        anchor=_identity(c);idx=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["ppr-compile",seed,manifest]),disposable=True)
        dht=idx.owner.vsa_dht;allids=sorted(dht.episodes_vsa);assert len(allids)==load
        decisions=[resolve_native_eligibility(idx,k,valid_at=46,known_at=chrono[-1]["terminal_tick"]) for k in keys]
        eligible=tuple(sorted({i for d in decisions for i in d["allowed_ids"]}))
        result={}
        for name,allowed in (("all",None),("valid_context",eligible)):
            ids=allids if allowed is None else list(allowed)
            start=time.perf_counter();compiled=compile_native_adjacency(dht,allowed=allowed,disposable=True);build=time.perf_counter()-start
            queries=[dict(seed_episode_ids=[e],top_k=min(5,len(ids)),max_iters=h) for e in ids[:16] for h in (1,15)]
            outputs={};timing={m:[] for m in ("plain","observe","compiled")};orders=[]
            modes=("plain","observe","compiled")
            for rep in range(3):
                shift=(rep+seed)%3;order=modes[shift:]+modes[:shift];orders.append(order)
                for mode in order:
                    scope=nullcontext((None,[])) if allowed is None else _native_version_scope(idx,dict(status="valid_context",allowed_ids=allowed),disposable=True)
                    compiled_scope=nullcontext([]) if mode=="plain" else compiled_ppr_trial(compiled,mode=mode,disposable=True)
                    start=time.perf_counter()
                    with scope as (_,vr),compiled_scope as receipts:
                        setup=time.perf_counter()-start
                        with patch.object(dht,"_ppr_normalized_neighbors",wraps=dht._ppr_normalized_neighbors) as counter:
                            before=time.perf_counter();out=[dht.ppr_associative_recall(**q) for q in queries];elapsed=time.perf_counter()-before
                            calls=counter.call_count
                    timing[mode].append(dict(setup_seconds=setup,query_seconds=elapsed,normalization_calls=calls))
                    if mode not in outputs:outputs[mode]=dict(out=out,receipts=receipts,version_receipts=vr)
                    else:assert outputs[mode]["out"]==out
            assert all(outputs["plain"][k]==outputs[m][k] for m in ("observe","compiled") for k in ("out","version_receipts"))
            result[name]=dict(allowed=allowed,queries=queries,build_seconds=build,accounted_bytes=compiled.accounted_bytes,timing=timing,benchmark_orders=orders,
                results=outputs["plain"]["out"],actual_receipts={k:v["receipts"] for k,v in outputs.items()})
        assert _identity(c)==anchor
        adjacency={int(i):{int(j):float(w) for j,w in v.items()} for i,v in dht.ppr_adj.items()}
        concept_adj={str(i):{str(j):float(w) for j,w in v.items()} for i,v in dht.concept_adj.items()}
        episode_concepts={int(i):list(v) for i,v in dht.episode_to_concepts.items()}
        stale=compile_native_adjacency(dht,disposable=True);dht._evict_episode(allids[0])
        try:
            with compiled_ppr_trial(stale,mode="compiled",disposable=True):pass
        except ValueError:rejected=True
        else:raise RuntimeError("Stale native adjacency admitted")
        print(seed,load,{k:(statistics.median(x["query_seconds"] for x in v["timing"]["observe"]),statistics.median(x["query_seconds"] for x in v["timing"]["compiled"])) for k,v in result.items()},flush=True)
        return dict(seed=seed,load=load,source_sha256=source,actual_training_ticks=int(c.chemistry.tick),adjacency=adjacency,concept_adjacency=concept_adj,episode_concepts=episode_concepts,resident_ids=allids,contexts=result,stale_rejected=rejected,initial_restored=True)
    finally:c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[433,439,443]);p.add_argument("--loads",type=int,nargs="+",default=[8,32,64]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or any(x not in (8,32,64) for x in a.loads):p.error("Bounded conditions")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_COMPILED_PPR_ADJACENCY",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
