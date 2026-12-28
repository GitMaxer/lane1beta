#!/usr/bin/env python3
"""Fresh physiological retrieval + experimental globally current-only source cue."""
from __future__ import annotations
import argparse,copy,json,sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.probes.native_source_causal_v598 import run
from tools.probes.native_theta_dwell_v601 import theta_receipt
from tools.probes.native_language_source_v591 import NEW_VALID
from tools.probes.native_full_vocab_retention import first_prefill,observe_windows,verify_window_receipt,rank_metrics,digest
from tools.probes.deep_research.native_global_freshness import capture_global_fence,qualify_global_freshness,fresh_current_votes
from dataclasses import asdict

@contextmanager
def source_filter(core,qualified,observations):
    name="_episodic_language_votes";stock=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    def wrapped(q,prefix):
        scaled,status=stock(q,prefix)
        hip=core.life.hippo;last=core.life._last_hippo
        before=data_sha256(export_runtime_tree(hip));rng=torch.get_rng_state().clone()
        raw,rawstatus,diag=hip.language_evidence(last,q,prefix,return_diagnostics=True,capture_vote_ancestry=True)
        if data_sha256(export_runtime_tree(hip))!=before or not torch.equal(rng,torch.get_rng_state()):raise RuntimeError("repeated stock ancestry observation changed memory")
        meta=copy.deepcopy(core._last_pool_c_meta)
        if status!=rawstatus or scaled!={int(t):float(s)*meta["novelty_da_multiplier"] for t,s in raw.items()}:
            raise RuntimeError("stock observed scores differ")
        preview=fresh_current_votes(raw,diag,last.recalled_episode_ids,last.recall_scores,qualified["eligible_ids"])
        kept={t:scaled[t] for t,_ in preview.retained_votes}
        witnesses=sorted({e for _,es in preview.witnesses for e in es})
        observations.append(dict(raw=asdict(preview),raw_diagnostics=diag,original_status=status,filtered_source_episode_ids=witnesses))
        meta.update(status="research_global_freshness_"+preview.status,raw_candidates=len(kept),mesh_source_episode_ids=witnesses)
        # Keep raw native retrieval diagnostics labeled explicitly; do not
        # relabel the original unfiltered retrieval evidence as a fresh cue.
        meta["retrieval_diagnostics"]={**meta["retrieval_diagnostics"],"research_filtered":True,"freshness_status":preview.status}
        core._last_pool_c_meta=meta
        return kept,meta["status"]
    setattr(core,name,wrapped)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)

@torch.no_grad()
def probe(core,prompt,answer,ids,cache,*,fence):
    start=int(core.chemistry.tick);before=digest(core);rows=[];filter_receipts=[]
    target=core.encode_text(" "+answer)[0]
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,
                    mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="consistent")
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
            raise RuntimeError("actual prefill absent")
        q,snap,pin,read,event=prefill[0]
        if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("snapshot drift")
        core.load_runtime_state(snap,remove_missing_attributes=True)
        if not torch.equal(torch.get_rng_state(),snap["rng"]["torch"]):raise RuntimeError("prefill RNG mismatch")
        t=int(core.chemistry.tick);trace=[theta_receipt(core)]
        concepts=core._language_concept_labels(core.encode_text(prompt))
        # Gate-only stopping policy, never select on target, score or rank.
        for _ in range(8):
            if trace[-1]["theta"]["retrieval_ready"]:break
            core._single_tick_cortical_step(q,concepts=concepts,hippocampal_learning_override=False)
            trace.append(theta_receipt(core))
        dwell=int(core.chemistry.tick)-t
        if dwell!=len(trace)-1 or dwell>8 or core.moe_cortex.global_clock_tick!=core.chemistry.tick:
            raise RuntimeError("phase dwell clocks mismatch")
        last=core.life._last_hippo;h=core.life.hippo.episodic
        codes=h.modality_codes(last.hippo.ec,dg=last.hippo.dg,ca3=last.hippo.ca3)
        memory_before=data_sha256(export_runtime_tree(h));rng=torch.get_rng_state().clone()
        qualified=qualify_global_freshness(h,fence,codes)
        if data_sha256(export_runtime_tree(h))!=memory_before or not torch.equal(rng,torch.get_rng_state()):
            raise RuntimeError("global freshness read mutated native state")
        waited=core.export_runtime_state(reuse_tensors=True,versions={});waitpin=data_sha256(waited)
        for arm in ("stock","without_pool_c","current_winner_only"):
            core.load_runtime_state(waited,remove_missing_attributes=True)
            if not torch.equal(torch.get_rng_state(),waited["rng"]["torch"]):raise RuntimeError("postphase RNG mismatch")
            tick=int(core.chemistry.tick)
            def decision():
                return core._language_token_distribution(q,[],0,use_tdr=True,
                        ablation={"hippo_pool":True} if arm=="without_pool_c" else {},
                        capture_channel_norms=True,mesh_recovery_extra_windows=1)
            with observe_windows(core) as windows:
                if arm=="current_winner_only":
                    with source_filter(core,qualified,filter_receipts):tokens,logits,out,_=decision()
                else:tokens,logits,out,_=decision()
            end=int(core.chemistry.tick);frames,physical=verify_window_receipt(core,out,windows,tick,end,1)
            if tokens!=list(ids):raise RuntimeError("full native candidate inventory changed")
            loop=core.spiking_language_loop
            x=loop.decoder_input(loop.last_features).detach().cpu().clone()
            presented=getattr(out,"presented_input",None)
            if not isinstance(presented,torch.Tensor):raise RuntimeError("presented input missing")
            led=copy.deepcopy(core.last_token_evidence_trace[-1])
            rows.append(dict(arm=arm,metrics=rank_metrics(logits,tokens,target,eventful=loop.last_spike_nonzero,eos=core.eos_token_id),
                  context=led["context"],native_recall=led["recall"],actual_ticks=end-tick,frames=frames,physics=physical,
                  input_sha256=data_sha256(presented),feature_sha256=data_sha256(x),logits_sha256=data_sha256(logits)))
            if data_sha256(waited)!=waitpin:raise RuntimeError("post-phase snapshot drift")
    if len(filter_receipts)!=1 or int(core.chemistry.tick)!=start or digest(core)!=before:
        raise RuntimeError("filter call/owner rollback mismatch")
    return dict(prompt=prompt,target_first_BPE=target,arms=rows,phase_trace=trace,dwell_ticks=dwell,
                fresh_gate_observed=trace[-1]["theta"]["retrieval_ready"],eligibility=qualified,filter=filter_receipts[0],
                physical_ticks=scout_ticks+dwell+sum(r["actual_ticks"] for r in rows),release_permitted=False)

def make_probe(j):
    return partial(probe,fence=capture_global_fence(j,valid_at=NEW_VALID))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6051])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path,training_query_mode="consistent",probe_factory=make_probe)
        d=json.loads(path.read_text());print(seed,d["status"],len(d["queries"]),d["query_ticks"],flush=True)
if __name__=="__main__":main()
