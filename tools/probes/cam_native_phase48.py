"""Actual native bitemporal metadata interval index and DHT/PPR exact parity."""
import argparse,json,sys,time
from pathlib import Path
from dataclasses import asdict
import torch

from tools.probes.cam_native_phase21 import MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions,compile_native_version_index,dht_version_trial,dht_version_graph_trial,resolve_native_eligibility
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

VERSIONS=(
    ("integrate",0,None,()),("signals",10,30,(0,)),("dendrites",15,25,()),
    ("predictions",18,22,(1,2)),(None,20,40,(3,)),("neurons",30,45,(4,)),
    ("neurons",32,None,()),("apical",45,None,(5,6)),
)
def make(core,keys):
    pairs=[];dec=[];line=[]
    for ver,(value,start,end,prior) in enumerate(VERSIONS):
        for k,key in enumerate(keys):
            # observed native training prompt includes explicit source ID and version,
            # metadata fact key/validity is caller-declared and not injected at query time
            prompt=f"cuefam{k} cuefam{ver} neurons";answer=value if value is not None else "quux"
            pairs.append(TokenizedDialogPair("cam_compiled_synthetic_versions",core.encode_text(prompt),core.encode_text(answer),2.5,split="train"))
            dec.append(VersionDeclaration(f"k{k}v{ver}",key,value,start,end,"caller-fixture",tuple(f"k{k}v{j}" for j in prior)))
            line.append((f"fact-{k}",ver))
    return pairs,tuple(dec),tuple(line)

def run(seed,load):
    c,*_=_build_forks(seed);keys=tuple(FactKey(f"entity-{k}","response",f"scenario-{k}") for k in range(load//8))
    pairs,dec,line=make(c,keys)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c)
        idx=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=post,source_sha256=source,
               namespace=data_sha256(["compiled-native-fixture",manifest,seed]),disposable=True)
        t=time.perf_counter();compiled=compile_native_version_index(idx,disposable=True);build_seconds=time.perf_counter()-t
        dht=idx.owner.vsa_dht;plans=compiled.compiled.plans
        assert len(idx.bindings)==load and len(plans)==len(keys)
        memory_bytes=sys.getsizeof(plans)+sys.getsizeof(dict(plans))+sum(sys.getsizeof(p)+sys.getsizeof(p.records)+sys.getsizeof(p.acquired)+
               sys.getsizeof(p.boundaries)+sys.getsizeof(p.masks)+sys.getsizeof(p.ancestors)+
               sum(sys.getsizeof(v) for v in p.masks+p.ancestors) for p in plans.values())
        times=tuple(sorted({0,*[int(v["terminal_tick"]) for v in chrono],*[int(v["terminal_tick"])-1 for v in chrono]}))
        valid=(-1,0,9,10,14,15,18,20,22,25,30,32,40,45,46)
        queries=[(k,v,t) for k in keys for v in valid for t in times]
        rows=[]
        for k,v,t in queries:
            truth=idx.ledger.query(k,valid_at=v,known_at=t);got=compiled.compiled.query(k,valid_at=v,known_at=t)
            if got!=truth:raise RuntimeError("Compiled valid-time/known-time result differs")
            rows.append(dict(key=keys.index(k),valid_at=v,known_at=t,result=asdict(truth)))
        timing={"native":[],"compiled":[]}
        for rep in range(3):
            for name in (("native","compiled") if rep%2==0 else ("compiled","native")):
                ledger=idx.ledger if name=="native" else compiled.compiled
                a=time.perf_counter();results=[ledger.query(k,valid_at=v,known_at=t) for k,v,t in queries]
                timing[name].append(time.perf_counter()-a)
                assert [asdict(x) for x in results]==[row["result"] for row in rows]
        representative_times=(0,times[len(times)//2],times[-1])
        native=[]
        for k,key in enumerate(keys):
            first=next(b for b in idx.bindings if b.record.key==key)
            cue=tuple(dht.episode_slot_codes[first.episode_id])
            for world in (0,15,22,32,46):
                for known in representative_times:
                    for mode in ("single","graph"):
                        outputs=[]
                        for index in (idx,compiled):
                            scope=dht_version_trial(index,key,valid_at=world,known_at=known,disposable=True) if mode=="single" else dht_version_graph_trial(index,keys,valid_at=world,known_at=known,disposable=True)
                            with scope as (decision,receipts):
                                direct=dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=3)
                                graph=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5,_query_retrieval=direct)
                            outputs.append(dict(decision=decision,direct=direct,ppr=graph,receipts=receipts))
                        if outputs[0]!=outputs[1]:raise RuntimeError("Actual native retrieval and graph parity violated")
                        native.append(dict(key=k,valid_at=world,known_at=known,mode=mode,**outputs[0]))
        if _identity(c)!=post:raise RuntimeError("Read-only compile/query changed native owner")
        resident_edges={int(i):{int(j):float(w) for j,w in nbrs.items()} for i,nbrs in dht.ppr_adj.items()}
        b=idx.bindings[0];oldtime=b.record.acquired_at
        before=resolve_native_eligibility(compiled,keys[0],valid_at=0,known_at=oldtime)
        dht._evict_episode(b.episode_id)
        after=resolve_native_eligibility(compiled,keys[0],valid_at=0,known_at=oldtime)
        assert before["status"]=="known" and after["status"]=="known_not_resident"
        assert after==resolve_native_eligibility(idx,keys[0],valid_at=0,known_at=oldtime)
        print(seed,load,len(rows),len(native),timing,flush=True)
        return dict(seed=seed,load=load,source_sha256=source,training_ticks=int(c.chemistry.tick),chronology=chrono,
            bindings=[{**{k:v for k,v in asdict(b).items() if k!="chronology_items"},"chronology":b.chronology} for b in idx.bindings],
            keys=[asdict(k) for k in keys],metadata_queries=rows,native=native,build_seconds=build_seconds,
            derived_index_accounted_bytes=memory_bytes,timing=timing,resident_edges=resident_edges,eviction=dict(before=before,after=after))
    finally:
        c.load_runtime_state(initial,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Native owner restoration differs")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,required=True);p.add_argument("--loads",type=int,nargs="+",default=[8,32,64]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or any(n not in (8,16,32,64) for n in a.loads):p.error("Unsupported fixture")
    rows=[run(a.seed,n) for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_BITEMPORAL_BITMAP_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
