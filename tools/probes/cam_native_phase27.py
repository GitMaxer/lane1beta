"""Actual native DHT temporal edge admission on attested presentations.

Association (similarity/co-concepts/native reverse link) remains distinct
from declared observed temporal predecessor. No retroattestation.
"""
from __future__ import annotations
import argparse,copy,json
from contextlib import nullcontext
from pathlib import Path
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_chronology import dht_chronology_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

ARMS=("default","legacy_observe","provenance_only","no_temporal")

def run(seed,order,capacity=None):
    c,*_=_build_forks(seed)
    if capacity is not None:c.life.hippo.episodic.vsa_dht.shard_capacity=capacity
    positions=list(range(8)) if order=="interleaved" else [0,2,4,6,1,3,5,7]
    pairs=[TokenizedDialogPair("cam_xxvii_explicit_synthetic_presentation",c.encode_text(SPECS[i][0]),c.encode_text(SPECS[i][1]),2.5,split="train") for i in positions]
    declarations=tuple((f"trajectory-{i%2}",i//2) for i in positions)
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    def restore():
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Exact graph fixture restore failed")
    results={}
    try:
        for arm in ARMS if capacity is None else ("provenance_only",):
            restore()
            context=nullcontext([]) if arm=="default" else None
            with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as q, episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
                if context is None:context=dht_chronology_trial(c,mode=arm,anchor_sha256=sha,source_sha256=source,disposable=True)
                with context as receipts:
                    trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
            h=c.life.hippo.episodic;dht=h.vsa_dht
            resident={int(i):{int(j):float(w) for j,w in nbrs.items()} for i,nbrs in sorted(dht.ppr_adj.items())}
            if len(chrono)!=len(positions) or any(not x["stored"] for x in chrono):
                raise RuntimeError("Expected actual terminal stores")
            if arm!="default" and len(receipts)!=len(chrono):raise RuntimeError("Temporal DHT receipts missing")
            scores=[]
            for i,rec in enumerate(chrono):
                if i not in dht.episodes_vsa:continue
                # Actual DHT PPR starting at observed resident episode. No
                # claim it predicts semantic truth or directed causal graph.
                out=dht.ppr_associative_recall(seed_episode_ids=[i],top_k=3)
                scores.append(dict(seed_episode_id=i,result=out))
            results[arm]=dict(ticks=int(c.chemistry.tick),cortex_tick=int(c.moe_cortex.global_clock_tick),
                 training_updates=trained["spiking_token_updates"],chronology=chrono,query_receipts=q,
                 dht_receipts=receipts,resident_ids=sorted(dht.episodes_vsa),resident_graph=resident,
                 native_ppr=scores,episode_bank_sha256=data_sha256(h.episodes),
                 dht_bank_sha256=data_sha256(dht.episodes_vsa),slot_sha256=data_sha256(dht.episode_slot_codes),
                 concepts_sha256=data_sha256([dht.concept_adj,dht.concept_to_episodes,dht.episode_to_concepts]))
        if capacity is None:
            a,b=results["default"],results["legacy_observe"]
            # Compare actual every field other than newly added diagnostic
            # receipts. Whole owner snapshots may contain process pointers.
            if {k:v for k,v in a.items() if k!="dht_receipts"}!={k:v for k,v in b.items() if k!="dht_receipts"}:
                raise RuntimeError("Legacy observation changed native default")
        return dict(seed=seed,order=order,capacity=capacity,source_sha256=source,manifest=manifest,positions=positions,arms=results,G3_tested=False,release_permitted=False)
    finally:restore()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53]);p.add_argument("--orders",nargs="+",choices=["interleaved","contiguous"],default=["interleaved","contiguous"]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and bounded seeds")
    rows=[]
    for seed in a.seeds:
        for order in a.orders:
            r=run(seed,order);rows.append(r)
            print(seed,order,[(k,sum(x["selected_temporal_predecessor"] is not None for x in v["dht_receipts"]),sum(x["selected_proven"] for x in v["dht_receipts"])) for k,v in r["arms"].items()],flush=True)
    eviction=run(a.seeds[0],"interleaved",capacity=1)
    with a.out.open("x") as f:json.dump(dict(status="NATIVE_DHT_TEMPORAL_CONTRIBUTION_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,eviction=eviction,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
