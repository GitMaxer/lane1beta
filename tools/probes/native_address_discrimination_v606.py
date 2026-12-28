#!/usr/bin/env python3
"""Actual fresh native DHT query, per-slot and stored sensory key diagnosis."""
import argparse,copy,json,sys
from functools import partial
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from tools.probes.native_source_causal_v598 import run
from tools.probes.native_theta_dwell_v601 import theta_receipt
from tools.probes.native_language_source_v591 import NEW_VALID
from tools.probes.native_full_vocab_retention import first_prefill,digest
from tools.probes.deep_research.native_global_freshness import capture_global_fence,qualify_global_freshness
from tools.probes.deep_research.native_address_discrimination import centered_query_scores,rank_diagnostic

@torch.no_grad()
def probe(core,prompt,answer,ids,cache,*,fence):
    # The answer argument is intentionally ignored in the entire observation.
    start=int(core.chemistry.tick);before=digest(core)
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
        for _ in range(8):
            if trace[-1]["theta"]["retrieval_ready"]:break
            core._single_tick_cortical_step(q,concepts=concepts,hippocampal_learning_override=False)
            trace.append(theta_receipt(core))
        dwell=int(core.chemistry.tick)-t
        if dwell!=len(trace)-1 or dwell>8 or core.moe_cortex.global_clock_tick!=core.chemistry.tick:
            raise RuntimeError("phase dwell clock mismatch")
        last=core.life._last_hippo;h=core.life.hippo.episodic;d=h.vsa_dht
        mem=data_sha256(export_runtime_tree(h));rng=torch.get_rng_state().clone()
        codes=h.modality_codes(last.hippo.ec,dg=last.hippo.dg,ca3=last.hippo.ca3)
        qual=qualify_global_freshness(h,fence,codes)
        current=qual["eligible_ids"]
        bank={e[5]["dht_episode_id"]:e[5]["query"] for e in h.episodes if len(e)>5 and isinstance(e[5],dict)
               and e[5].get("dht_episode_id") in current}
        if set(bank)!=set(current):raise RuntimeError("qualified query payload inventory mismatch")
        dense=centered_query_scores(q,bank)
        exact={r[0]:r[1] for r in qual["exact_resident_receipt"]["hits"] if r[0] in current}
        stock={e:s for e,s in zip(last.recalled_episode_ids,last.recall_scores,strict=True) if e in current}
        slots={}
        for i,name in enumerate(("ec","dg","ca3","context")):
            slots[name]={e:d.block_similarity(codes[i],d.episode_slot_codes[e][i],sparse_activity=(i==1)) for e in current}
        # Verify no profile score added a native memory candidate. This is a
        # detached ranking audit and never feeds the generator.
        if data_sha256(export_runtime_tree(h))!=mem or not torch.equal(rng,torch.get_rng_state()):
            raise RuntimeError("address diagnostic mutated state")
    if int(core.chemistry.tick)!=start or digest(core)!=before:raise RuntimeError("same owner rollback failed")
    return dict(prompt=prompt,dwell_ticks=dwell,phase_trace=trace,query_sha256=data_sha256(q),
                current_ids=current,stock_scores=stock,exact_scores=exact,slots=slots,dense=dense,
                native_slot_sha256=[data_sha256(c) for c in codes],physical_ticks=scout_ticks+dwell,release_permitted=False)

def make_probe(j):return partial(probe,fence=capture_global_fence(j,valid_at=NEW_VALID))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6061])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path,training_query_mode="consistent",probe_factory=make_probe)
        d=json.loads(path.read_text());heads={r["key"][0]:r["eid"] for r in d["observations"]}
        for q in d["queries"]:
            target=heads[str(q["key"])]
            methods={"stock":q["stock_scores"],"exact":q["exact_scores"],**q["slots"],
                     "dense":q["dense"]["raw"],"dense_centered":q["dense"]["centered"]}
            q["offline_scores"]={k:rank_diagnostic({int(e):v for e,v in s.items()},target) if s else None for k,s in methods.items()}
        d["summary"]={}
        for kind in ("seen","heldout"):
            qs=[q for q in d["queries"] if q["kind"]==kind]
            d["summary"][kind]={k:dict(unique_top1=sum(bool(q["offline_scores"][k] and q["offline_scores"][k]["unique_top1"]) for q in qs),
                 covered=sum(bool(q["offline_scores"][k] and q["offline_scores"][k]["retrieved"]) for q in qs)) for k in qs[0]["offline_scores"]}
        path.write_text(json.dumps(d,indent=2)+"\n");print(seed,d["summary"],flush=True)
if __name__=="__main__":main()
