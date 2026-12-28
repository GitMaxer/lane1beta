"""Actual native DHT temporal candidate admission versus postfilter.
Explicit synthetic caller facts, no semantic extraction and no target injection.
"""
from __future__ import annotations
import argparse,copy,json
from dataclasses import asdict
from pathlib import Path
import torch

from tools.probes.cam_native_phase21 import MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions,dht_version_trial,resolve_native_eligibility
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

KEYS=(FactKey("neurons","response","scenario-A"),FactKey("basal","response","scenario-B"))
# Interleave explicitly declared version trajectories; acquisition is actual
# terminal physical tick; valid time is a separate caller-declared world clock.
SPECS=(
 ("neurons sensory","integrate",0,"a0",0,None,()),
 ("basal apical","dendrites",1,"b0",0,None,()),
 ("neurons sensory","signals",0,"a1",10,None,("a0",)),
 ("basal apical","apical",1,"b1",10,None,("b0",)),
 ("neurons sensory","dendrites",0,"a2",12,None,()),
 ("basal apical","predictions",1,"b2",12,None,()),
 ("neurons sensory","predictions",0,"a3",14,None,("a1","a2")),
 ("basal apical","quux",1,"b3",14,None,("b1","b2")),
)


def run(seed):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair("cam_xxv_synthetic_explicit_versions",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a,*_ in SPECS]
    dec=tuple(VersionDeclaration(rid,KEYS[k],None if rid=="b3" else a,start,end,"caller-fixture",supersedes)
              for q,a,k,rid,start,end,supersedes in SPECS)
    lineage=tuple((f"fact-{k}",i//2) for i,(_,_,k,*_) in enumerate(SPECS))
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=post,source_sha256=source,namespace=data_sha256(["cam-xxv-fixture",manifest,seed]),disposable=True)
        h=index.owner;dht=h.vsa_dht
        if len(index.bindings)!=8 or len({b.stable_fact_id for b in index.bindings})!=2:
            raise RuntimeError("Stable fact identity versus actual episode version mismatch")
        # A query cue is chosen by source occurrence only (earliest/last), not
        # by which version is correct at a target instant. Native stored query
        # address is observed material, not proof of unseen input retrieval.
        cues={k:{"first":tuple(dht.episode_slot_codes[index.bindings[k].episode_id]),
                 "last":tuple(dht.episode_slot_codes[index.bindings[6+k].episode_id])} for k in range(2)}
        known_times=[0]+[int(x["terminal_tick"]) for x in chrono]
        rows=[]
        for k,key in enumerate(KEYS):
            for source_cue,cue in cues[k].items():
                for world_time in (0,10,12,14,20):
                    for acquired in known_times:
                        for top_k in (1,3):
                            eligibility=resolve_native_eligibility(index,key,valid_at=world_time,known_at=acquired)
                            truth=index.ledger.query(key,valid_at=world_time,known_at=acquired)
                            native=dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=top_k)
                            native_all=dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=8)
                            postfiltered=[x for x in native["top_episode_ids"] if x in eligibility["allowed_ids"]]
                            with dht_version_trial(index,key,valid_at=world_time,known_at=acquired,disposable=True) as (actual,receipts):
                                pre=dht.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=top_k)
                            if (actual!=eligibility or len(receipts)!=1 or receipts[0]["actual_ids"]!=pre["top_episode_ids"]
                                or pre["inspected_records"]!=native["inspected_records"] or pre["n_probes_used"]!=native["n_probes_used"]):
                                raise RuntimeError("Actual native version gate and probe budget mismatch")
                            exact=[(eid,score,hits) for eid,score,hits in zip(native_all["top_episode_ids"],native_all["top_scores"],native_all["top_shard_hits"],strict=True) if eid in eligibility["allowed_ids"]][:top_k]
                            if exact!=list(zip(pre["top_episode_ids"],pre["top_scores"],pre["top_shard_hits"],strict=True)):
                                raise RuntimeError("Pre-top-k changed native similarity or inserted a noncandidate")
                            rows.append(dict(key=k,source_cue=source_cue,valid_at=world_time,known_at=acquired,top_k=top_k,
                                 eligibility=eligibility,truth=asdict(truth),native=native,native_all=native_all,postfiltered=postfiltered,prefiltered=pre))
        if _identity(c)!=post:raise RuntimeError("Read-only native version retrieval mutated owner")
        # Actual DHT owner eviction on an isolated disposable continuation.
        # The immutable historical version ledger must not fabricate a live
        # address or retrieve a different version as the historical answer.
        oldest=index.bindings[0]
        before=resolve_native_eligibility(index,KEYS[0],valid_at=0,known_at=known_times[1])
        dht._evict_episode(oldest.episode_id)
        after=resolve_native_eligibility(index,KEYS[0],valid_at=0,known_at=known_times[1])
        with dht_version_trial(index,KEYS[0],valid_at=0,known_at=known_times[1],disposable=True) as (_,receipt):
            evicted_result=dht.retrieve_multiprobe(cues[0]["first"],ca1_mismatch=.25,top_k=3)
        if before["status"]!="known" or after["status"]!="known_not_resident" or evicted_result["top_episode_ids"]:
            raise RuntimeError("Historical fact admission incorrectly used evicted address")
        return dict(seed=seed,source_sha256=source,training_manifest=manifest,training_ticks=int(c.chemistry.tick),
                    updates=trained["spiking_token_updates"],chronology=chrono,bindings=[{**{k:v for k,v in asdict(b).items() if k!="chronology_items"},"chronology":b.chronology} for b in index.bindings],
                    rows=rows,eviction=dict(before=before,after=after,result=evicted_result),G3_tested=False,release_permitted=False)
    finally:
        c.load_runtime_state(initial,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Exact native version experiment owner not restored")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and unique bounded seeds")
    rows=[]
    for seed in a.seeds:
        r=run(seed);rows.append(r)
        score=[x for x in r["rows"] if x["truth"]["status"]=="known"]
        print(seed,len(r["rows"]),len(score),sum(bool(x["postfiltered"]) for x in score),sum(bool(x["prefiltered"]["top_episode_ids"]) for x in score),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="NATIVE_DHT_BITEMPORAL_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
