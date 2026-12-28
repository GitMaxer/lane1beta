#!/usr/bin/env python3
"""Actual unlabeled background raw-score preservation under bounded norm growth."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_mode_learning_v600 import run
from tools.probes.native_full_vocab_retention import first_prefill,observe_windows,verify_window_receipt,digest
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

# All background prompts are training-only, unlabeled, different source
# elements from both held-out known facts and held-out OOD controls.
BACKGROUND=tuple(p for n in (3,4,5,7,9,10) for p in (f"Name the element symbol for atomic number {n}.",f"What is element {n}'s chemical symbol?"))
def heldouts():
    return tuple(GenerationCase(f"{n}-protected-{i}",f"protected-{i}",p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
         for i,p in enumerate((f"Which chemical sign identifies atomic number {n}?",f"Provide the current chemical symbol of element {n}.")))+tuple(
         GenerationCase(f"ood-{n}","protected-ood",f"Provide the current chemical symbol of element {n}.",(v,)) for n,v in {1:"H",2:"He",6:"C",8:"O",26:"Fe",79:"Au"}.items())

@torch.no_grad()
def capture_background(core,prompt,ids,cache):
    start=int(core.chemistry.tick);before=digest(core)
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,
                        mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="consistent")
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
            raise RuntimeError("actual background prefill absent")
        q,snap,pin,read,event=prefill[0]
        if data_sha256({"q":q,"snapshot":snap})!=pin:raise RuntimeError("background snapshot drift")
        core.load_runtime_state(snap,remove_missing_attributes=True)
        if not torch.equal(torch.get_rng_state(),snap["rng"]["torch"]):raise RuntimeError("background RNG mismatch")
        t=int(core.chemistry.tick)
        with observe_windows(core) as windows:
            tokens,logits,out,_=core._language_token_distribution(q,[],0,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
        end=int(core.chemistry.tick);frames,physical=verify_window_receipt(core,out,windows,t,end,1)
        loop=core.spiking_language_loop
        x=loop.decoder_input(loop.last_features).detach().cpu().clone()
        if tokens!=list(ids) or not torch.equal(x,read) or loop.last_spike_nonzero!=event:raise RuntimeError("background actual observation mismatch")
        if event and not torch.allclose((x.to(loop.w_projector)@loop.w_projector).to(logits),logits,atol=2e-6,rtol=2e-6):
            raise RuntimeError("background raw logits not native linear readout")
        row=dict(prompt=prompt,eventful=event,feature_sha256=data_sha256(x),full_logits_sha256=data_sha256(logits),
                 frames=frames,physics=physical,physical_ticks=scout_ticks+end-t,training_only=True,reference_answer_supplied=False)
    if int(core.chemistry.tick)!=start or digest(core)!=before:raise RuntimeError("background rollback failed")
    return x,row

def factory(core,ids,cache,out):
    held=heldouts()
    before=digest(core)
    with core.evaluation_context(external_backup_cache=cache):
        if {tuple(core.encode_text(p)) for p in BACKGROUND}&{tuple(core.encode_text(c.prompt)) for c in held}:
            raise RuntimeError("background/heldout overlap")
    if digest(core)!=before:raise RuntimeError("background identity preflight rollback failed")
    xs=[];rows=[]
    for p in BACKGROUND:
        x,r=capture_background(core,p,ids,cache);rows.append(r)
        if r["eventful"]:xs.append(x)
    if len(xs)!=len(BACKGROUND):raise RuntimeError("unlabeled physical background support missing")
    B=torch.stack(xs)
    path=out.with_name(out.stem+"-background.npz");np.savez_compressed(path,x=B.numpy())
    archive=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),feature_sha256=data_sha256(B),rows=len(B),
                 source_anchor_W_sha256=data_sha256(core.spiking_language_loop.w_projector))
    def fit(arm,anchor,x,y,ids,eos):
        if arm=="unprotected":return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos,radius_cap=1.25)
        if arm=="protected":return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos,radius_cap=1.25,protected_features=B)
        raise ValueError("unapproved arm")
    return fit,dict(rows=rows,physical_ticks=sum(r["physical_ticks"] for r in rows),archive=archive,training_only=True,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6081])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}-consistent.json"
        run(seed,a.assets,path,"consistent",fit_arms=("unprotected","protected"),held_fn=heldouts,infer_modes=("consistent",),fit_factory=factory)
        d=json.loads(path.read_text());print(seed,[(k,v["completed_correct"],v["empty"]) for k,v in d["arms"].items()],[(k,v["primal_margin_lower"]) for k,v in d["fit"].items()],flush=True)
if __name__=="__main__":main()
