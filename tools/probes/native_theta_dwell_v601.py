#!/usr/bin/env python3
"""Actual causal fixed sensory dwell, no gate manipulation or output routing."""
from __future__ import annotations
import argparse,copy,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_source_causal_v598 import run
from tools.probes.native_full_vocab_retention import first_prefill,generation,observe_windows,verify_window_receipt,rank_metrics,digest

DWELL=(0,2,4,8)
ARMS=(("stock",{}),("without_pool_c",{"hippo_pool":True}))

def theta_receipt(core):
    last=core.life._last_hippo;h=core.life.hippo
    if last is None:raise RuntimeError("native hippocampal tick absent")
    return dict(physical_tick=int(core.chemistry.tick),theta_index=h.theta._token_index,
        theta=copy.deepcopy(last.theta),native_recalled_episode_ids=list(last.recalled_episode_ids),
        native_recall_scores=list(last.recall_scores),retained_recall=copy.deepcopy(h._language_recall))

@torch.no_grad()
def probe(core,prompt,answer,ids,cache,*,query_mode="native",dwell_options=DWELL):
    start=int(core.chemistry.tick);before=digest(core);rows=[]
    target=core.encode_text(" "+answer)[0]
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            if query_mode=="native":result=generation(core,prompt,recovery=1,release=True,max_tokens=1)
            elif query_mode=="consistent":result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode=query_mode)
            else:raise ValueError("unapproved query mode")
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
            raise RuntimeError("actual prefill absent")
        q,snap,pin,read,event=prefill[0]
        if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("snapshot drift")
        concepts=core._language_concept_labels(core.encode_text(prompt))
        for dwell in dwell_options:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            if not torch.equal(torch.get_rng_state(),snap["rng"]["torch"]):raise RuntimeError("prefill RNG mismatch")
            t=int(core.chemistry.tick);trace=[theta_receipt(core)]
            for j in range(dwell):
                core._single_tick_cortical_step(q,concepts=concepts,hippocampal_learning_override=False)
                trace.append(theta_receipt(core))
            if int(core.chemistry.tick)-t!=dwell or core.moe_cortex.global_clock_tick!=core.chemistry.tick:
                raise RuntimeError("fixed physical dwell mismatch")
            waited=core.export_runtime_state(reuse_tensors=True,versions={});waitpin=data_sha256(waited)
            ablations=[];raw=[]
            for arm,ablation in ARMS:
                core.load_runtime_state(waited,remove_missing_attributes=True)
                if not torch.equal(torch.get_rng_state(),waited["rng"]["torch"]):raise RuntimeError("dwell RNG mismatch")
                tick=int(core.chemistry.tick)
                with observe_windows(core) as windows:
                    tokens,logits,out,_=core._language_token_distribution(q,[],0,use_tdr=True,ablation=ablation,
                                              capture_channel_norms=True,mesh_recovery_extra_windows=1)
                end=int(core.chemistry.tick);frames,physical=verify_window_receipt(core,out,windows,tick,end,1)
                if tokens!=list(ids):raise RuntimeError("native candidate inventory changed")
                loop=core.spiking_language_loop
                x=loop.decoder_input(loop.last_features).detach().cpu().clone()
                if dwell==0 and arm=="stock" and (not torch.equal(x,read) or loop.last_spike_nonzero!=event):
                    raise RuntimeError("zero-dwell control differs from public scout")
                presented=getattr(out,"presented_input",None)
                if not isinstance(presented,torch.Tensor):raise RuntimeError("missing presented input")
                led=copy.deepcopy(core.last_token_evidence_trace[-1])
                ablations.append(dict(arm=arm,metrics=rank_metrics(logits,tokens,target,eventful=loop.last_spike_nonzero,eos=core.eos_token_id),
                    actual_ticks=end-tick,frames=frames,physics=physical,context=led["context"],
                    native_recall=led["recall"],input_sha256=data_sha256(presented),feature_sha256=data_sha256(x),logits_sha256=data_sha256(logits)))
                raw.append((presented.detach().cpu().clone(),x,logits.detach().cpu().clone()))
                if data_sha256(waited)!=waitpin:raise RuntimeError("post-dwell snapshot drift")
            delta=dict(input_l2=float((raw[0][0].double()-raw[1][0].double()).norm()),
                       feature_l2=float((raw[0][1].double()-raw[1][1].double()).norm()),
                       logit_max_abs=float((raw[0][2].double()-raw[1][2].double()).abs().max()))
            rows.append(dict(dwell=dwell,trace=trace,arms=ablations,delta=delta,
                         physical_ticks=dwell+sum(a["actual_ticks"] for a in ablations)))
    if int(core.chemistry.tick)!=start or digest(core)!=before:raise RuntimeError("same owner rollback failed")
    return dict(prompt=prompt,target_first_BPE=target,query_mode=query_mode,arms=rows,scout_ticks=scout_ticks,
                physical_ticks=scout_ticks+sum(r["physical_ticks"] for r in rows),
                exact_runtime_rollback=True,execution_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6011])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path,probe_fn=probe)
        d=json.loads(path.read_text());print(seed,d["status"],len(d["queries"]),d["query_ticks"],flush=True)
if __name__=="__main__":main()
