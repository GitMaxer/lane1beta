"""Temporal eligibility propagated through native PPR and actual language recall.
No generated answer or value injection; native episode candidates only.
"""
from __future__ import annotations
import argparse,json,math
from collections import Counter
from pathlib import Path
import torch

from tools.probes.cam_native_phase25 import SPECS,KEYS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration,bind_native_versions,dht_version_trial,dht_version_graph_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe


def independent_ppr(adj,seeds,allowed,alpha=.85,n_iters=15):
    p0={int(i):max(.1,float(s)) for i,s in seeds if i in allowed}
    total=sum(p0.values())
    if not total:return []
    p0={i:s/total for i,s in sorted(p0.items())};curr=dict(p0)
    for _ in range(n_iters):
        nxt={i:(1-alpha)*s for i,s in p0.items()}
        for i,s in sorted(curr.items()):
            if s<1e-6:continue
            neighbors=[(j,w) for j,w in sorted(adj.get(i,{}).items()) if j in allowed]
            total=sum(w for _,w in neighbors)
            if not neighbors:nxt[i]=nxt.get(i,0)+alpha*s;continue
            for j,w in neighbors:nxt[j]=nxt.get(j,0)+alpha*s*w/max(1e-6,total)
        curr=nxt
    return [(i,round(w,5)) for i,w in sorted(curr.items(),key=lambda z:(-z[1],z[0]))[:5]]


def run(seed):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair("cam_xxvi_synthetic_explicit_versions",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a,*_ in SPECS]
    dec=tuple(VersionDeclaration(rid,KEYS[k],None if rid=="b3" else a,start,end,"caller-fixture",supersedes)
              for q,a,k,rid,start,end,supersedes in SPECS)
    lineage=tuple((f"fact-{k}",i//2) for i,(_,_,k,*_) in enumerate(SPECS))
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=lineage,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c)
        idx=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=post,source_sha256=source,
                                namespace=data_sha256(["camxxvi",manifest,seed]),disposable=True)
        h=idx.owner;dht=h.vsa_dht;dual=c.life.hippo
        queries={k:{"first":tuple(dht.episode_slot_codes[idx.bindings[k].episode_id]),
                 "last":tuple(dht.episode_slot_codes[idx.bindings[6+k].episode_id])} for k in range(2)}
        known=[0]+[int(x["terminal_tick"]) for x in chrono]
        graph=[]
        for k,key in enumerate(KEYS):
            for source_cue,cue in queries[k].items():
                native=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5)
                for valid_at in (0,10,12,14,20):
                    for acquired in known:
                        for mode in ("single","context"):
                            scope=dht_version_trial(idx,key,valid_at=valid_at,known_at=acquired,disposable=True) if mode=="single" else dht_version_graph_trial(idx,KEYS,valid_at=valid_at,known_at=acquired,disposable=True)
                            with scope as (decision,receipts):
                                direct=dht.retrieve_multiprobe(cue,ca1_mismatch=.35,top_k=3)
                                actual=dht.ppr_associative_recall(query_slot_codes=cue,top_k=5,_query_retrieval=direct)
                            allowed=set(decision["allowed_ids"])
                            expected=independent_ppr(dht.ppr_adj,zip(direct["top_episode_ids"],direct["top_scores"]),allowed)
                            if expected!=list(zip(actual["ranked_episode_ids"],actual["ranked_scores"],strict=True)):
                                raise RuntimeError("Induced native PPR differs from independent graph iteration")
                            chain=actual["multi_hop_chain_ids"]
                            if any(i not in allowed for i in actual["ranked_episode_ids"]+chain) or any(b not in dht.ppr_adj.get(a,{}) for a,b in zip(chain,chain[1:])):
                                raise RuntimeError("Unwitnessed PPR path")
                            if actual["concept_chain"] or len(receipts)!=2 or receipts[1]["kind"]!="ppr":
                                raise RuntimeError("Unversioned concept path not suppressed")
                            graph.append(dict(key=k,source_cue=source_cue,valid_at=valid_at,known_at=acquired,mode=mode,
                                 decision=decision,native=native,direct=direct,ppr=actual,receipts=receipts))
        if _identity(c)!=post:raise RuntimeError("Pure graph retrieval mutated native owner")
        # Actual physical Life ticks supply native direct/retained recall.
        # Evaluate identical observed out plus query in a pure matched
        # consumer call; no simulated DualHippoOut or hand-written recall IDs.
        language=[]
        for k,key in enumerate(KEYS):
            query=h.episodes[k][5]["query"].clone()
            with c.evaluation_context(strict_content=True):
                for _ in range(24):
                    b=int(c.chemistry.tick)
                    c.life.tick(c,query.clone(),token_event=True)
                    out=c.life._last_hippo
                    if out is None or int(c.chemistry.tick)!=b+1:raise RuntimeError("Missing real physical recall tick")
                    raw,rawstatus,rd=dual.language_evidence(out,query,[],return_diagnostics=True)
                    for valid,acq in (((0,known[-1]),(12,known[-2]),(14,known[-1]),(0,0))):
                        with dht_version_trial(idx,key,valid_at=valid,known_at=acq,disposable=True) as (decision,receipts):
                            actual,status,d=dual.language_evidence(out,query,[],return_diagnostics=True)
                        if any(v>raw.get(t,0)+1e-12 for t,v in actual.items()):
                            raise RuntimeError("Temporal filter increased or injected a Pool C vote")
                        if receipts and (receipts[0]["kind"]!="language" or
                                        any(i not in decision["allowed_ids"] for i in receipts[0]["after"])):
                            raise RuntimeError("Retained/native language recall bypassed version eligibility")
                        language.append(dict(key=k,physical_tick=b+1,valid_at=valid,known_at=acq,decision=decision,
                            actual_native_recall_ids=list(out.recalled_episode_ids),raw_status=rawstatus,
                            raw_diagnostics=rd,raw_votes=raw,scoped_status=status,scoped_diagnostics=d,scoped_votes=actual,receipts=receipts))
            if _identity(c)!=post:raise RuntimeError("Native physical language evaluation failed exact restoration")
            # Verify same exact owner survives the real evaluation transaction.
            if c.life.hippo is not dual or c.life.hippo.episodic is not h:raise RuntimeError("Owner changed at rollback")
        generation=[]
        for k,valid,at,value in ((0,0,known[-1],"integrate"),(0,14,known[-1],"predictions"),
                                 (1,0,known[-1],"dendrites"),(1,10,known[4],"apical")):
            case=GenerationCase(f"fact-{k}-{valid}-{at}",f"fact-{k}",SPECS[k][0],(value,))
            before=run_native_generation_probe(c,[case],max_tokens=4,max_physical_ticks=256,max_seconds=60.,
                         detailed_delivery=True,query_preparation_mode=MODE,recovery_windows=1)
            with dht_version_trial(idx,KEYS[k],valid_at=valid,known_at=at,disposable=True) as (decision,receipts):
                after=run_native_generation_probe(c,[case],max_tokens=4,max_physical_ticks=256,max_seconds=60.,
                             detailed_delivery=True,query_preparation_mode=MODE,recovery_windows=1)
            if _identity(c)!=post:raise RuntimeError("End-to-end native generation failed rollback")
            if decision["status"]!="known":raise RuntimeError("Generation fixture requires known value")
            generation.append(dict(key=k,valid_at=valid,known_at=at,decision=decision,baseline=before,scoped=after,receipts=receipts))
        return dict(seed=seed,source_sha256=source,training_manifest=manifest,graph=graph,language=language,generation=generation,
                    resident_edges={int(i):{int(j):float(w) for j,w in nbrs.items()} for i,nbrs in dht.ppr_adj.items()},
                    episode_count=len(h.episodes),G3_tested=False,release_permitted=False)
    finally:
        c.load_runtime_state(initial,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Exact native graph origin not restored")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output and unique bounded seeds")
    rows=[]
    for seed in a.seeds:
        r=run(seed);rows.append(r)
        print(seed,len(r["graph"]),len(r["language"]),sum(bool(x["receipts"]) for x in r["language"]),
              sum(bool(x["raw_votes"]) for x in r["language"]),sum(bool(x["scoped_votes"]) for x in r["language"]),flush=True)
    with a.out.open("x") as f:json.dump(dict(status="NATIVE_DHT_TEMPORAL_GRAPH_CONSUMER_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
