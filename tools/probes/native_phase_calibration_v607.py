#!/usr/bin/env python3
"""Train-only sensory phase calibration, independent wording and OOD controls."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.cognition.language.query_preparation import fit_phase_map,validate_phase_map
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_mode_learning_v600 import run
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

def calibrate(core,train):
    # Input-only fixed family, explicitly not held-out wording or answer.
    prompts=tuple(f.prompt for key,f in train if key.endswith("-0"))
    ids=[core.encode_text(p) for p in prompts]
    phase=fit_phase_map(core,prompts)
    core.voice_phase_map=validate_phase_map(phase)
    return dict(training_prompt_count=len(prompts),prompt_ids_sha256=data_sha256(ids),
                reference_length=len(ids[0]),active_positions=int((phase["rms"]>0).sum()),
                phase_map_sha256=data_sha256(phase),training_only=True,answers_used=False)

def heldouts():
    facts={**NEW,**STABLE}
    return tuple(GenerationCase(f"{n}-phase-{i}",f"phase-{i}",p,(v,)) for n,v in sorted(facts.items())
                 for i,p in enumerate((f"What symbol belongs to chemical element {n}?",
                                       f"For atomic number {n}, give its chemical symbol.")))+tuple(
                 GenerationCase(f"ood-{n}","phase-ood",f"For atomic number {n}, give its chemical symbol.",(v,)) for n,v in {1:"H",2:"He",6:"C",8:"O",26:"Fe",79:"Au"}.items())

def fit(arm,anchor,x,y,ids,eos):
    cap={"radius_1":1.,"radius_1_25":1.25}[arm]
    return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos,radius_cap=cap)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6071])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}-phase.json"
        run(seed,a.assets,path,"phase",fit_arms=("radius_1","radius_1_25"),held_fn=heldouts,infer_modes=("consistent","phase"),
            extra_fit=fit,configure=calibrate,capture_mode="phase")
        d=json.loads(path.read_text());print(seed,d["sensory_calibration"],[(k,v["completed_correct"],v["empty"]) for k,v in d["arms"].items()],flush=True)
if __name__=="__main__":main()
