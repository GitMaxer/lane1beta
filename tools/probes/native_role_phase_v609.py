#!/usr/bin/env python3
"""Actual native phase control with input-only exact unique trained filler relocation."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.cognition.language import query_preparation as qp
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_mode_learning_v600 import run
from tools.probes.native_phase_calibration_v607 import calibrate
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit
from tools.probes.deep_research.native_role_phase_resolver import fit_role_vectors,resolve_role_phase
from tools.probes.deep_research.native_mode_generation import evaluate_mode

def heldouts():
    return tuple(GenerationCase(f"{n}-relocated-{i}",f"relocated-{i}",p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
                 for i,p in enumerate((f"Chemical element {n} is represented by what symbol?",
                                       f"Which chemical symbol is used for element numbered {n}?")))+tuple(
                 GenerationCase(f"ood-{n}","relocated-ood",f"Chemical element {n} is represented by what symbol?",(v,))
                 for n,v in {1:"H",2:"He",6:"C",8:"O",26:"Fe",79:"Au"}.items())

def fit(arm,anchor,x,y,ids,eos):
    if arm!="radius_1_25":raise ValueError("unexpected cap")
    return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos,radius_cap=1.25)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6091])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}-phase.json"
        original=qp.phase_innovations;state=dict(enabled=True,slot=None,keys=None,phase_sha=None,counts={})
        def configure(core,train):
            r=calibrate(core,train)
            prompts=[f.prompt for key,f in train if key.endswith("-0")]
            vec=np.stack([torch.stack([core.get_vec64(t) for t in core.encode_text(p)]).numpy() for p in prompts])
            slot,keys=fit_role_vectors(vec,core.voice_phase_map)
            state.update(slot=slot,keys=keys,phase_sha=data_sha256(core.voice_phase_map))
            return dict(**r,role_reference_position=slot,observed_input_filler_count=len(keys),role_key_sha256=data_sha256(torch.from_numpy(keys.copy())),unknown_fallback="stock_phase",answer_mapping=False)
        def wrapper(token_vectors,phase):
            if not state["enabled"]:return original(token_vectors,phase)
            if data_sha256(phase)!=state["phase_sha"]:raise RuntimeError("phase calibration pin drift")
            resolved,info=resolve_role_phase(token_vectors,phase,state["slot"],state["keys"])
            s=info["status"];state["counts"][s]=state["counts"].get(s,0)+1
            return resolved if resolved is not None else original(token_vectors,phase)
        def evaluate(core,cases,mode,cache):
            prior=state["enabled"];state["enabled"]=mode!="phase_stock_shift";before=dict(state["counts"])
            try:r=evaluate_mode(core,cases,"phase",cache=cache)
            finally:state["enabled"]=prior
            r["experimental_query_control"]=mode
            r["role_resolution_counts"]={k:v-before.get(k,0) for k,v in state["counts"].items()}
            return r
        qp.phase_innovations=wrapper
        try:
            run(seed,a.assets,path,"phase",fit_arms=("radius_1_25",),held_fn=heldouts,infer_modes=("phase_stock_shift","phase_role"),
                extra_fit=fit,configure=configure,capture_mode="phase",evaluation_adaptor=evaluate,
                fit_infer_modes=("phase_stock_shift","phase_role"))
        finally:qp.phase_innovations=original
        d=json.loads(path.read_text());print(seed,[(k,v["completed_correct"],v["empty"]) for k,v in d["arms"].items()],flush=True)
if __name__=="__main__":main()
